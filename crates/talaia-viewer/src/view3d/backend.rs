//! What traces the 3D view (llevant `view3d/backend.rs`, decisions 0006 and 0013): the
//! GPU (`talaia-gpu` on a device of its own) or the CPU (exact first hits). Both take
//! one batch at a time on a thread of their own: a batch sent while one is traced
//! waits, and replaces any batch still waiting, so stale cameras are given up.
//! [`TraceBackend::cancel_full_before`] also drops a waiting full-resolution batch of an
//! older camera.
//!
//! First version (design note 2026-11-25): a batch is traced whole and lands at once;
//! landing in blocks from the centre out comes with the GPU job's slices.

use std::sync::{Arc, Condvar, Mutex};
use std::time::Instant;

use talaia::{Camera, Geometry, Hits, Visibility};

/// A camera to trace: the whole view at full resolution or a reduced preview.
#[derive(Clone, Debug)]
pub struct Batch {
    pub generation: u64,
    pub camera: Camera,
    pub preview: bool,
}

/// A batch traced.
pub struct Finished {
    pub generation: u64,
    pub camera: Camera,
    pub preview: bool,
    pub hits: Hits,
    /// Seconds the trace took.
    pub seconds: f64,
}

/// What a backend reports back.
pub enum Landed {
    Done(Box<Finished>),
    /// The backend failed (a lost device, out of memory): the view falls back to the
    /// CPU, saying why.
    Failed(String),
}

pub trait TraceBackend {
    /// `gpu` or `cpu`, and the device's name.
    fn name(&self) -> String;
    fn is_gpu(&self) -> bool;
    /// Trace `b` after the batch in flight, replacing any still waiting.
    fn start(&mut self, b: Batch);
    /// Drop a waiting full-resolution batch of a generation before `g`.
    fn cancel_full_before(&mut self, g: u64);
    /// What landed since the last call.
    fn poll(&mut self) -> Vec<Landed>;
    /// A batch is in flight or waiting.
    fn busy(&self) -> bool;
}

/// The slot a worker takes its next batch from.
#[derive(Default)]
struct Slot {
    waiting: Option<Batch>,
    in_flight: bool,
    closed: bool,
}

struct Shared {
    slot: Mutex<Slot>,
    wake: Condvar,
}

/// A thread tracing batches with `trace`, one at a time.
struct Worker {
    shared: Arc<Shared>,
    rx: std::sync::mpsc::Receiver<Landed>,
}

impl Worker {
    fn new(
        name: &str,
        repaint: Option<egui::Context>,
        mut trace: impl FnMut(&Batch) -> Result<Hits, String> + Send + 'static,
    ) -> Worker {
        let shared = Arc::new(Shared {
            slot: Mutex::new(Slot::default()),
            wake: Condvar::new(),
        });
        let (tx, rx) = std::sync::mpsc::channel();
        let s = shared.clone();
        std::thread::Builder::new()
            .name(format!("talaia-{name}"))
            .spawn(move || {
                loop {
                    let batch = {
                        let mut slot = s.slot.lock().expect("slot");
                        loop {
                            if slot.closed {
                                return;
                            }
                            if let Some(b) = slot.waiting.take() {
                                slot.in_flight = true;
                                break b;
                            }
                            slot = s.wake.wait(slot).expect("slot");
                        }
                    };
                    let t = Instant::now();
                    let landed = match trace(&batch) {
                        Ok(hits) => Landed::Done(Box::new(Finished {
                            generation: batch.generation,
                            camera: batch.camera,
                            preview: batch.preview,
                            hits,
                            seconds: t.elapsed().as_secs_f64(),
                        })),
                        Err(e) => Landed::Failed(e),
                    };
                    let failed = matches!(landed, Landed::Failed(_));
                    s.slot.lock().expect("slot").in_flight = false;
                    if tx.send(landed).is_err() {
                        return;
                    }
                    if let Some(r) = &repaint {
                        r.request_repaint();
                    }
                    if failed {
                        return;
                    }
                }
            })
            .expect("a thread");
        Worker { shared, rx }
    }

    fn start(&self, b: Batch) {
        self.shared.slot.lock().expect("slot").waiting = Some(b);
        self.shared.wake.notify_one();
    }

    fn cancel_full_before(&self, g: u64) {
        let mut slot = self.shared.slot.lock().expect("slot");
        if slot
            .waiting
            .as_ref()
            .is_some_and(|b| !b.preview && b.generation < g)
        {
            slot.waiting = None;
        }
    }

    fn poll(&self) -> Vec<Landed> {
        self.rx.try_iter().collect()
    }

    fn busy(&self) -> bool {
        let slot = self.shared.slot.lock().expect("slot");
        slot.in_flight || slot.waiting.is_some()
    }
}

impl Drop for Worker {
    fn drop(&mut self) {
        self.shared.slot.lock().expect("slot").closed = true;
        self.shared.wake.notify_all();
    }
}

/// Exact first hits on the CPU, with what the view shows ([`Visibility::solid`]: gas
/// and vacuum see-through, as `talaia render`).
pub struct CpuBackend {
    worker: Worker,
}

impl CpuBackend {
    pub fn new(g: Arc<Geometry>, repaint: Option<egui::Context>) -> CpuBackend {
        let worker = Worker::new("cpu-trace", repaint, move |b: &Batch| {
            let vis = Visibility::solid(&g);
            g.render(&b.camera, &vis)
        });
        CpuBackend { worker }
    }
}

impl TraceBackend for CpuBackend {
    fn name(&self) -> String {
        format!("CPU, {} threads", rayon::current_num_threads())
    }
    fn is_gpu(&self) -> bool {
        false
    }
    fn start(&mut self, b: Batch) {
        self.worker.start(b);
    }
    fn cancel_full_before(&mut self, g: u64) {
        self.worker.cancel_full_before(g);
    }
    fn poll(&mut self) -> Vec<Landed> {
        self.worker.poll()
    }
    fn busy(&self) -> bool {
        self.worker.busy()
    }
}

/// The geometry on a GPU device of its own, ready to trace.
pub struct GpuReady {
    pub gpu: Arc<talaia_gpu::Gpu>,
    pub geometry: Arc<talaia_gpu::GpuGeometry>,
    /// Upload and shader compile, seconds.
    pub seconds: f64,
}

/// Upload `g` to a device of its own on `adapter` and compile the shader (seconds,
/// once): what the GPU backend needs. An error when this adapter or geometry cannot be
/// drawn on the GPU (too deep, a software adapter under `auto`, no memory).
pub fn prepare_gpu(
    g: &Geometry,
    adapter: &wgpu::Adapter,
    allow_software: bool,
) -> Result<GpuReady, String> {
    let t = Instant::now();
    let info = adapter.get_info();
    if !allow_software && info.device_type == wgpu::DeviceType::Cpu {
        return Err(format!("{} is a software adapter", info.name));
    }
    let gpu = talaia_gpu::Gpu::from_adapter(adapter, wgpu::Features::empty())
        .map_err(|e| e.to_string())?;
    let e = g.export();
    let vis = Visibility::solid(g);
    let rules = talaia_gpu::InstanceRules {
        hide: &[],
        only: None,
    };
    let gvis = talaia_gpu::GpuVisibility::with_rules(g, &e, &vis, &rules).map_err(|u| u.0)?;
    let gg = talaia_gpu::GpuGeometry::new(&gpu, &e).map_err(|e| e.to_string())?;
    gg.set_visibility(&gpu, &e, &gvis)
        .map_err(|e| e.to_string())?;
    Ok(GpuReady {
        gpu: Arc::new(gpu),
        geometry: Arc::new(gg),
        seconds: t.elapsed().as_secs_f64(),
    })
}

/// First hits on the GPU (f32, approximate, design §7.2).
pub struct GpuBackend {
    worker: Worker,
    name: String,
}

impl GpuBackend {
    pub fn new(ready: &GpuReady, repaint: Option<egui::Context>) -> GpuBackend {
        let (gpu, gg) = (ready.gpu.clone(), ready.geometry.clone());
        let name = format!("GPU, {}", gpu.info.name);
        let worker = Worker::new("gpu-trace", repaint, move |b: &Batch| {
            let frame = gg.render(&gpu, &b.camera).map_err(|e| e.to_string())?;
            Ok(gg.to_hits(&frame.hits))
        });
        GpuBackend { worker, name }
    }
}

impl TraceBackend for GpuBackend {
    fn name(&self) -> String {
        self.name.clone()
    }
    fn is_gpu(&self) -> bool {
        true
    }
    fn start(&mut self, b: Batch) {
        self.worker.start(b);
    }
    fn cancel_full_before(&mut self, g: u64) {
        self.worker.cancel_full_before(g);
    }
    fn poll(&mut self) -> Vec<Landed> {
        self.worker.poll()
    }
    fn busy(&self) -> bool {
        self.worker.busy()
    }
}
