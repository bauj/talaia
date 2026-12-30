//! What traces the 3D view (llevant `view3d/backend.rs`, decisions 0006 and 0013): the
//! GPU (`talaia-gpu` on a device of its own) or the CPU (exact first hits). Both take
//! one batch at a time on a thread of their own: a batch sent while one is traced
//! waits, and replaces any batch still waiting, so stale cameras are given up.
//! [`TraceBackend::cancel_full_before`] also drops a waiting full-resolution batch of an
//! older camera.
//!
//! First version (design note 2026-11-25): a batch is traced whole and lands at once;
//! landing in blocks from the centre out comes with the GPU job's slices.

use std::sync::mpsc::{self, Receiver};
use std::sync::{Arc, Condvar, Mutex};
use std::time::{Duration, Instant};

use talaia::{Camera, Geometry, Hits, Visibility};
use talaia_scene::CompiledHiding;

use super::passes::{PackedBlock, pack_cpu_hits, pack_gpu_block, pack_gpu_hits};

/// A camera to trace: the whole view at full resolution or a reduced preview.
#[derive(Clone, Debug)]
pub struct Batch {
    pub generation: u64,
    pub camera: Camera,
    pub preview: bool,
    pub hiding: Arc<CompiledHiding>,
}

/// Program words a preview ray walks at most before taking its nearest finished
/// neighbour's hit (design note 2026-11-25). High enough that dense detectors (e.g.
/// ALICE ITS ladders) still resolve while orbiting instead of blanking out.
pub const PREVIEW_WORK: u32 = 8192;

/// Minimum interval between partial full-resolution UI updates on the GPU backend.
const PARTIAL_FLUSH_INTERVAL: Duration = Duration::from_millis(80);

/// Packed G-buffer data ready for GPU display upload (or direct zero-copy binding when
/// `talaia-gpu` shares `eframe`'s `wgpu::Device`).
pub enum ShotPayload {
    /// Whole image packed into `G_WORDS * w * h` (+ optional `GHOST_WORDS * w * h`) words.
    Full(Vec<u32>),
    /// Incremental 8 × 8 block updates for the current full-resolution generation.
    Blocks {
        blocks: Vec<PackedBlock>,
        reset_mask: bool,
    },
    /// Zero-copy preview hit buffer already resident on `eframe`'s GPU device.
    GpuBuffer {
        buffer: Arc<wgpu::Buffer>,
        entry_vol: Arc<wgpu::Buffer>,
    },
    /// Zero-copy full-resolution hit buffer already resident on `eframe`'s GPU device,
    /// paired with the per-8×8-block completion mask (`1` = finished, `0` = pending).
    GpuBlocks {
        buffer: Arc<wgpu::Buffer>,
        entry_vol: Arc<wgpu::Buffer>,
        mask: Vec<u32>,
    },
}

/// A batch traced (or an intermediate full-resolution block chunk when `complete` is
/// false).
pub struct Finished {
    pub generation: u64,
    pub camera: Camera,
    pub preview: bool,
    /// `true` when every pixel of this batch has landed.
    pub complete: bool,
    /// CPU-side hits, populated only when the CPU display fallback needs them.
    pub hits: Option<Hits>,
    /// Packed G-buffer words (whole image or incremental 8 × 8 blocks).
    pub payload: ShotPayload,
    /// Whether `payload` (and `hits`, if present) includes ghost records.
    pub has_ghosts: bool,
    /// Present only when `!complete` and `hits.is_some()`: which pixels have landed.
    pub filled: Option<Vec<bool>>,
    /// Seconds the trace took so far.
    pub seconds: f64,
}

/// What a backend reports back.
pub enum Landed {
    Done(Box<Finished>),
    /// The backend failed (a lost device, out of memory): the view falls back to the
    /// CPU, saying why.
    Failed(String),
}

/// An in-place GPU geometry patch (placement move or solid parameter edit).
pub enum GpuPatch {
    Placement(talaia::draft::DraftPatch),
    Solid {
        patch: talaia::draft::SolidPatch,
        commit: bool,
    },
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
    /// Apply an in-place GPU draft patch before the next trace batch (GPU backend).
    fn apply_patch(&mut self, _patch: GpuPatch) {}
    /// Swap the CPU geometry used for subsequent traces (CPU backend).
    fn set_geometry(&mut self, _g: Arc<Geometry>) {}
}

/// The slot a worker takes its next batch from.
#[derive(Default)]
struct Slot {
    waiting: Option<Batch>,
    pending_patch: Option<GpuPatch>,
    in_flight: bool,
    closed: bool,
}

#[derive(Default)]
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
        mut trace: impl FnMut(&Batch) -> Result<(Hits, Vec<u32>), String> + Send + 'static,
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
                        Ok((hits, packed)) => {
                            let has_ghosts = !hits.ghosts.is_empty();
                            Landed::Done(Box::new(Finished {
                                generation: batch.generation,
                                camera: batch.camera,
                                preview: batch.preview,
                                complete: true,
                                hits: Some(hits),
                                payload: ShotPayload::Full(packed),
                                has_ghosts,
                                filled: None,
                                seconds: t.elapsed().as_secs_f64(),
                            }))
                        }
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
    geom: Arc<Mutex<Arc<Geometry>>>,
}

impl CpuBackend {
    pub fn new(g: Arc<Geometry>, repaint: Option<egui::Context>) -> CpuBackend {
        let geom = Arc::new(Mutex::new(g));
        let g_slot = geom.clone();
        let worker = Worker::new("cpu-trace", repaint, move |b: &Batch| {
            let g = g_slot.lock().expect("cpu geom").clone();
            let hits = b.hiding.with_visibility(&g, |vis| g.render(&b.camera, vis))?;
            let packed = pack_cpu_hits(&g, &hits);
            Ok((hits, packed))
        });
        CpuBackend { worker, geom }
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
    fn set_geometry(&mut self, g: Arc<Geometry>) {
        *self.geom.lock().expect("cpu geom") = g;
    }
}

/// The geometry on a GPU device, ready to trace.
#[derive(Clone)]
pub struct GpuReady {
    pub gpu: Arc<talaia_gpu::Gpu>,
    pub export: Arc<talaia::export::Export>,
    pub geometry: Arc<talaia_gpu::GpuGeometry>,
    /// `true` when `gpu` shares `eframe`'s `wgpu::Device`, enabling zero-copy display.
    pub shared_device: bool,
    /// Upload and shader compile, seconds.
    pub seconds: f64,
}

impl GpuReady {
    /// Upload `hiding` to the GPU geometry without recompiling the shader. Returns `Err`
    /// if the rules require more than one state bit per level (caller falls back to CPU).
    pub fn apply_hiding(&self, g: &Geometry, hiding: &CompiledHiding) -> Result<(), String> {
        let vis = hiding.base_visibility();
        let rules = talaia_gpu::InstanceRules {
            hide: &hiding.hide,
            only: hiding.isolate.as_ref(),
        };
        let gvis = talaia_gpu::GpuVisibility::with_rules(g, &self.export, &vis, &rules)
            .map_err(|u| u.0)?;
        self.geometry
            .set_visibility(&self.gpu, &self.export, &gvis)
            .map_err(|e| e.to_string())
    }
}

/// Upload `g` onto a [`talaia_gpu::Gpu`] and compile the shader (seconds, once).
fn upload_gpu(g: &Geometry, gpu: talaia_gpu::Gpu, shared_device: bool) -> Result<GpuReady, String> {
    let t = Instant::now();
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
        export: Arc::new(e),
        geometry: Arc::new(gg),
        shared_device,
        seconds: t.elapsed().as_secs_f64(),
    })
}

/// Upload `g` to a device of its own on `adapter` and compile the shader (seconds,
/// once): what the GPU backend needs when no shared `eframe` `RenderState` is available.
pub fn prepare_gpu(
    g: &Geometry,
    adapter: &wgpu::Adapter,
    allow_software: bool,
) -> Result<GpuReady, String> {
    let info = adapter.get_info();
    if !allow_software && info.device_type == wgpu::DeviceType::Cpu {
        return Err(format!("{} is a software adapter", info.name));
    }
    let gpu = talaia_gpu::Gpu::from_adapter(adapter, wgpu::Features::empty())
        .map_err(|e| e.to_string())?;
    upload_gpu(g, gpu, false)
}

/// Upload `g` sharing `eframe`'s `wgpu::Device` and `wgpu::Queue`, enabling zero-copy
/// GPU previews and full-resolution refinement without GPU→CPU→GPU transfers.
pub fn prepare_gpu_shared(
    g: &Geometry,
    render_state: &egui_wgpu::RenderState,
    allow_software: bool,
) -> Result<GpuReady, String> {
    let info = render_state.adapter.get_info();
    if !allow_software && info.device_type == wgpu::DeviceType::Cpu {
        return Err(format!("{} is a software adapter", info.name));
    }
    if talaia_gpu::is_warp(&info) && std::env::var_os("WGPU_ADAPTER_NAME").is_none() {
        return Err(format!(
            "{} (D3D12's software adapter) is not supported: renders on it do not finish",
            info.name
        ));
    }
    let gpu = talaia_gpu::Gpu::from_parts(
        render_state.device.clone(),
        render_state.queue.clone(),
        info,
    );
    upload_gpu(g, gpu, true)
}

/// Replace preview rays that gave up (`Status::Steps`) with their nearest finished
/// neighbour within `MAX_RADIUS` pixels (design note: preview work cap).
pub fn resolve_preview_giveups(hits: &mut [talaia_gpu::Hit], width: usize, height: usize) {
    const MAX_RADIUS: i32 = 4;
    if !hits.iter().any(|h| h.status == talaia_gpu::Status::Steps) {
        return;
    }
    let orig = hits.to_vec();
    for y in 0..height {
        for x in 0..width {
            let k = y * width + x;
            if orig[k].status != talaia_gpu::Status::Steps {
                continue;
            }
            let mut best: Option<(i32, usize)> = None;
            for r in 1..=MAX_RADIUS {
                for dy in -r..=r {
                    let ny = y as i32 + dy;
                    if ny < 0 || ny >= height as i32 {
                        continue;
                    }
                    for dx in -r..=r {
                        if dx.abs().max(dy.abs()) != r {
                            continue;
                        }
                        let nx = x as i32 + dx;
                        if nx < 0 || nx >= width as i32 {
                            continue;
                        }
                        let nk = (ny as usize) * width + (nx as usize);
                        if orig[nk].status != talaia_gpu::Status::Steps {
                            let d2 = dx * dx + dy * dy;
                            if best.is_none_or(|(bd, _)| d2 < bd) {
                                best = Some((d2, nk));
                            }
                        }
                    }
                }
                if best.is_some() {
                    break;
                }
            }
            if let Some((_, nk)) = best {
                hits[k] = orig[nk];
            }
        }
    }
}

/// First hits on the GPU (f32, approximate, design §7.2): previews run with a work cap
/// ([`PREVIEW_WORK`]) and resolve gave-up rays from neighbours; full-resolution frames
/// land in 8 × 8 blocks from the centre out and abort immediately if a newer camera
/// arrives.
pub struct GpuBackend {
    shared: Arc<Shared>,
    rx: Receiver<Landed>,
    name: String,
}

impl GpuBackend {
    pub fn new(ready: &GpuReady, repaint: Option<egui::Context>, need_cpu_hits: bool) -> GpuBackend {
        let (gpu, gg) = (ready.gpu.clone(), ready.geometry.clone());
        let zero_copy = ready.shared_device && !need_cpu_hits;
        let name = format!("GPU, {}", gpu.info.name);
        let shared = Arc::new(Shared::default());
        let s = shared.clone();
        let (tx, rx) = mpsc::channel();
        std::thread::Builder::new()
            .name("gpu-trace".into())
            .spawn(move || {
                loop {
                    let (batch, patch) = {
                        let mut slot = s.slot.lock().expect("slot");
                        loop {
                            if slot.closed {
                                return;
                            }
                            if let Some(b) = slot.waiting.take() {
                                let p = slot.pending_patch.take();
                                slot.in_flight = true;
                                break (b, p);
                            }
                            if let Some(p) = slot.pending_patch.take() {
                                drop(slot);
                                if let Err(e) = apply_gpu_patch(&gpu, &gg, p) {
                                    let _ = send_landed(&tx, &repaint, Landed::Failed(e));
                                    return;
                                }
                                slot = s.slot.lock().expect("slot");
                                continue;
                            }
                            slot = s.wake.wait(slot).expect("slot");
                        }
                    };
                    if let Some(p) = patch
                        && let Err(e) = apply_gpu_patch(&gpu, &gg, p)
                    {
                        s.slot.lock().expect("slot").in_flight = false;
                        let _ = send_landed(&tx, &repaint, Landed::Failed(e));
                        return;
                    }
                    let failed = run_gpu_batch(
                        &gpu,
                        &gg,
                        &s,
                        &tx,
                        &repaint,
                        batch,
                        need_cpu_hits,
                        zero_copy,
                    );
                    s.slot.lock().expect("slot").in_flight = false;
                    if failed {
                        return;
                    }
                }
            })
            .expect("a thread");
        GpuBackend { shared, rx, name }
    }
}

fn apply_gpu_patch(
    gpu: &talaia_gpu::Gpu,
    gg: &talaia_gpu::GpuGeometry,
    patch: GpuPatch,
) -> Result<(), String> {
    match patch {
        GpuPatch::Placement(p) => {
            gg.patch(gpu, &p);
            Ok(())
        }
        GpuPatch::Solid { patch, commit } => gg
            .patch_solid(gpu, &patch, commit)
            .map_err(|e| e.to_string()),
    }
}

fn should_abort(s: &Shared) -> bool {
    let slot = s.slot.lock().expect("slot");
    slot.closed || slot.waiting.is_some() || slot.pending_patch.is_some()
}

fn send_landed(
    tx: &mpsc::Sender<Landed>,
    repaint: &Option<egui::Context>,
    landed: Landed,
) -> bool {
    let failed = matches!(landed, Landed::Failed(_));
    if tx.send(landed).is_err() {
        return true;
    }
    if let Some(r) = repaint {
        r.request_repaint();
    }
    failed
}

#[allow(clippy::too_many_arguments)]
fn run_gpu_batch(
    gpu: &talaia_gpu::Gpu,
    gg: &talaia_gpu::GpuGeometry,
    s: &Shared,
    tx: &mpsc::Sender<Landed>,
    repaint: &Option<egui::Context>,
    batch: Batch,
    need_cpu_hits: bool,
    zero_copy: bool,
) -> bool {
    let t = Instant::now();
    let max_work = batch.preview.then_some(PREVIEW_WORK);
    let job = match gg.start_camera(gpu, &batch.camera, max_work) {
        Ok(j) => j,
        Err(e) => return send_landed(tx, repaint, Landed::Failed(e.to_string())),
    };
    let (w, h) = (job.width(), job.height());
    if batch.preview {
        // Keep each GPU compute submission short (~3–8 ms) so eframe can run
        // reprojection and present at 60 FPS between slices, while always letting a
        // started preview finish so `low_buf` never goes stale.
        let mut slices = 2usize;
        loop {
            if s.slot.lock().expect("slot").closed {
                return false;
            }
            let step_t = Instant::now();
            let prog = match job.step(gpu, slices) {
                Ok(p) => p,
                Err(e) => return send_landed(tx, repaint, Landed::Failed(e.to_string())),
            };
            if prog.done {
                break;
            }
            let step_ms = step_t.elapsed().as_secs_f64() * 1e3;
            if step_ms < 3.0 {
                slices = (slices * 2).min(16);
            } else if step_ms > 8.0 {
                slices = (slices / 2).max(1);
            }
        }
        if zero_copy {
            return send_landed(
                tx,
                repaint,
                Landed::Done(Box::new(Finished {
                    generation: batch.generation,
                    camera: batch.camera,
                    preview: true,
                    complete: true,
                    hits: None,
                    payload: ShotPayload::GpuBuffer {
                        buffer: job.hits_buffer(),
                        entry_vol: gg.entry_volume_buffer(),
                    },
                    has_ghosts: job.has_ghosts(),
                    filled: None,
                    seconds: t.elapsed().as_secs_f64(),
                })),
            );
        }
        let (raw, ghosts) = match job.read_hits_and_ghosts(gpu) {
            Ok(h) => h,
            Err(e) => return send_landed(tx, repaint, Landed::Failed(e.to_string())),
        };
        let has_ghosts = !ghosts.is_empty();
        let packed = pack_gpu_hits(gg, &raw, &ghosts);
        let hits = need_cpu_hits.then(|| gg.to_hits_with_ghosts(&raw, ghosts));
        return send_landed(
            tx,
            repaint,
            Landed::Done(Box::new(Finished {
                generation: batch.generation,
                camera: batch.camera,
                preview: true,
                complete: true,
                hits,
                payload: ShotPayload::Full(packed),
                has_ghosts,
                filled: None,
                seconds: t.elapsed().as_secs_f64(),
            })),
        );
    }

    // Full-resolution: land 8 × 8 blocks from the centre out, aborting between
    // submissions if a newer camera arrives.
    let has_ghosts = job.has_ghosts();
    let blocks = job.blocks().to_vec();
    let mut landed_block = vec![false; blocks.len()];
    let mut slices = 2usize;
    let mut last_flush = Instant::now();
    let mut sent_any = false;

    if zero_copy {
        let bx = w.div_ceil(8);
        let by = h.div_ceil(8);
        let mut mask = vec![0u32; (bx * by).max(1)];
        let hits_buf = job.hits_buffer();
        let entry_vol = gg.entry_volume_buffer();
        let mut dirty = false;
        loop {
            if should_abort(s) {
                return false;
            }
            let step_t = Instant::now();
            let prog = match job.step(gpu, slices) {
                Ok(p) => p,
                Err(e) => return send_landed(tx, repaint, Landed::Failed(e.to_string())),
            };
            let step_ms = step_t.elapsed().as_secs_f64() * 1e3;
            for (k, &[b_x, b_y]) in blocks.iter().enumerate() {
                if !landed_block[k] && prog.blocks_left.get(k).copied().unwrap_or(0) == 0 {
                    landed_block[k] = true;
                    let midx = b_y as usize * bx + b_x as usize;
                    if midx < mask.len() {
                        mask[midx] = 1;
                    }
                    dirty = true;
                }
            }
            let done = prog.done;
            let flush =
                done || (dirty && (!sent_any || last_flush.elapsed() >= PARTIAL_FLUSH_INTERVAL));
            if flush {
                sent_any = true;
                dirty = false;
                last_flush = Instant::now();
                let stop = send_landed(
                    tx,
                    repaint,
                    Landed::Done(Box::new(Finished {
                        generation: batch.generation,
                        camera: batch.camera.clone(),
                        preview: false,
                        complete: done,
                        hits: None,
                        payload: ShotPayload::GpuBlocks {
                            buffer: hits_buf.clone(),
                            entry_vol: entry_vol.clone(),
                            mask: mask.clone(),
                        },
                        has_ghosts,
                        filled: None,
                        seconds: t.elapsed().as_secs_f64(),
                    })),
                );
                if stop || done {
                    return stop;
                }
            }
            if step_ms < 15.0 {
                slices = (slices * 2).min(32);
            } else if step_ms > 50.0 {
                slices = (slices / 2).max(1);
            }
        }
    }

    if !need_cpu_hits {
        let mut pending: Vec<PackedBlock> = Vec::new();
        loop {
            if should_abort(s) {
                return false;
            }
            let step_t = Instant::now();
            let prog = match job.step(gpu, slices) {
                Ok(p) => p,
                Err(e) => return send_landed(tx, repaint, Landed::Failed(e.to_string())),
            };
            let step_ms = step_t.elapsed().as_secs_f64() * 1e3;
            let newly: Vec<usize> = (0..blocks.len())
                .filter(|&k| !landed_block[k] && prog.blocks_left.get(k).copied().unwrap_or(0) == 0)
                .collect();
            if !newly.is_empty() {
                let read = match job.read_blocks_and_ghosts(gpu, &newly) {
                    Ok(r) => r,
                    Err(e) => return send_landed(tx, repaint, Landed::Failed(e.to_string())),
                };
                for (idx, b_hits, b_ghosts) in read {
                    landed_block[idx] = true;
                    let [bx, by] = blocks[idx];
                    let x0 = (bx * 8) as usize;
                    let y0 = (by * 8) as usize;
                    let bw = (w - x0).min(8) as u32;
                    let bh = (h - y0).min(8) as u32;
                    pending.push(pack_gpu_block(gg, bx, by, bw, bh, &b_hits, &b_ghosts));
                }
            }
            let done = prog.done;
            let flush = done
                || (!pending.is_empty()
                    && (!sent_any || last_flush.elapsed() >= PARTIAL_FLUSH_INTERVAL));
            if flush {
                let reset_mask = !sent_any;
                sent_any = true;
                last_flush = Instant::now();
                let chunk = std::mem::take(&mut pending);
                let stop = send_landed(
                    tx,
                    repaint,
                    Landed::Done(Box::new(Finished {
                        generation: batch.generation,
                        camera: batch.camera.clone(),
                        preview: false,
                        complete: done,
                        hits: None,
                        payload: ShotPayload::Blocks {
                            blocks: chunk,
                            reset_mask,
                        },
                        has_ghosts,
                        filled: None,
                        seconds: t.elapsed().as_secs_f64(),
                    })),
                );
                if stop || done {
                    return stop;
                }
            }
            if step_ms < 15.0 {
                slices = (slices * 2).min(32);
            } else if step_ms > 50.0 {
                slices = (slices / 2).max(1);
            }
        }
    }

    // CPU display fallback path: maintain full `raw` / `filled` buffers, throttled.
    let miss = talaia_gpu::Hit {
        t: f32::INFINITY,
        status: talaia_gpu::Status::Miss,
        entry: talaia_gpu::NONE,
        surface: talaia_gpu::NONE,
        levels: 0,
        path_len: 0,
        steps: 0,
        normal: [0.0; 3],
    };
    let mut raw = vec![miss; w * h];
    let mut raw_ghosts = if has_ghosts {
        vec![talaia::Ghost::default(); w * h]
    } else {
        Vec::new()
    };
    let mut filled = vec![false; w * h];
    let mut dirty = false;

    loop {
        if should_abort(s) {
            return false;
        }
        let step_t = Instant::now();
        let prog = match job.step(gpu, slices) {
            Ok(p) => p,
            Err(e) => return send_landed(tx, repaint, Landed::Failed(e.to_string())),
        };
        let step_ms = step_t.elapsed().as_secs_f64() * 1e3;
        let newly: Vec<usize> = (0..blocks.len())
            .filter(|&k| !landed_block[k] && prog.blocks_left.get(k).copied().unwrap_or(0) == 0)
            .collect();
        if !newly.is_empty() {
            let read = match job.read_blocks_and_ghosts(gpu, &newly) {
                Ok(r) => r,
                Err(e) => return send_landed(tx, repaint, Landed::Failed(e.to_string())),
            };
            for (idx, b_hits, b_ghosts) in read {
                landed_block[idx] = true;
                let [bx, by] = blocks[idx];
                let x0 = (bx * 8) as usize;
                let y0 = (by * 8) as usize;
                let bw = (w - x0).min(8);
                let bh = (h - y0).min(8);
                for dy in 0..bh {
                    for dx in 0..bw {
                        let dst = (y0 + dy) * w + (x0 + dx);
                        raw[dst] = b_hits[dy * bw + dx];
                        if has_ghosts {
                            raw_ghosts[dst] = b_ghosts[dy * bw + dx];
                        }
                        filled[dst] = true;
                    }
                }
            }
            dirty = true;
        }
        let done = prog.done;
        let flush =
            done || (dirty && (!sent_any || last_flush.elapsed() >= PARTIAL_FLUSH_INTERVAL));
        if flush {
            sent_any = true;
            dirty = false;
            last_flush = Instant::now();
            let packed = pack_gpu_hits(gg, &raw, &raw_ghosts);
            let hits = gg.to_hits_with_ghosts(&raw, raw_ghosts.clone());
            let stop = send_landed(
                tx,
                repaint,
                Landed::Done(Box::new(Finished {
                    generation: batch.generation,
                    camera: batch.camera.clone(),
                    preview: false,
                    complete: done,
                    hits: Some(hits),
                    payload: ShotPayload::Full(packed),
                    has_ghosts,
                    filled: (!done).then(|| filled.clone()),
                    seconds: t.elapsed().as_secs_f64(),
                })),
            );
            if stop || done {
                return stop;
            }
        }
        if step_ms < 15.0 {
            slices = (slices * 2).min(32);
        } else if step_ms > 50.0 {
            slices = (slices / 2).max(1);
        }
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
        self.shared.slot.lock().expect("slot").waiting = Some(b);
        self.shared.wake.notify_one();
    }
    fn cancel_full_before(&mut self, g: u64) {
        let mut slot = self.shared.slot.lock().expect("slot");
        if slot
            .waiting
            .as_ref()
            .is_some_and(|b| !b.preview && b.generation < g)
        {
            slot.waiting = None;
        }
    }
    fn poll(&mut self) -> Vec<Landed> {
        self.rx.try_iter().collect()
    }
    fn busy(&self) -> bool {
        let slot = self.shared.slot.lock().expect("slot");
        slot.in_flight || slot.waiting.is_some()
    }
    fn apply_patch(&mut self, patch: GpuPatch) {
        self.shared.slot.lock().expect("slot").pending_patch = Some(patch);
        self.shared.wake.notify_one();
    }
}

impl Drop for GpuBackend {
    fn drop(&mut self) {
        self.shared.slot.lock().expect("slot").closed = true;
        self.shared.wake.notify_all();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use talaia_gpu::{Hit, NONE, Status};

    fn hit(status: Status, entry: u32) -> Hit {
        Hit {
            t: 1.0,
            status,
            entry,
            surface: NONE,
            levels: 1,
            path_len: 1,
            steps: 1,
            normal: [0.0, 0.0, 1.0],
        }
    }

    #[test]
    fn preview_giveup_takes_nearest_finished_neighbour() {
        // 5x5 grid: (2,2) gave up, (2,1) is finished with entry 7, (0,0) with entry 3.
        let mut grid = vec![hit(Status::Steps, NONE); 25];
        grid[0] = hit(Status::Inside, 3);
        grid[5 + 2] = hit(Status::Inside, 7);
        resolve_preview_giveups(&mut grid, 5, 5);
        assert_eq!(grid[2 * 5 + 2].status, Status::Inside);
        assert_eq!(grid[2 * 5 + 2].entry, 7);
        assert_eq!(grid[0].entry, 3);
    }

    #[test]
    fn isolated_preview_giveup_beyond_radius_stays_steps() {
        let mut grid = vec![hit(Status::Steps, NONE); 11 * 11];
        grid[0] = hit(Status::Inside, 9);
        resolve_preview_giveups(&mut grid, 11, 11);
        // (10,10) is farther than MAX_RADIUS (4) from (0,0), so it stays Steps.
        assert_eq!(grid[10 * 11 + 10].status, Status::Steps);
    }
}
