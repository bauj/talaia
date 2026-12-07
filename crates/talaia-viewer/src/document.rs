//! One open geometry and everything shown of it (llevant `document.rs`): the scene and
//! its history, the camera, the two views, the pick and what is under the pointer.
//! Panels read it and change it through its methods; nothing here does geometry-sized
//! work on the UI thread (decision 0008): picks run on a worker, tracing in the views'
//! backends, the GPU copy on a task.

use std::path::PathBuf;
use std::sync::Arc;

use talaia::{Aabb, Camera, Cutaway, Geometry, Vec3};
use talaia_render::colours::ColourBy;

use crate::camera::Orbit;
use crate::pick::{self, Picked};
use crate::scene::{Edit, History, Scene};
use crate::slice::{SliceLook, SliceView};
use crate::tasks::{Latest, Task};
use crate::view3d::backend::{self, CpuBackend, GpuBackend, GpuReady};
use crate::view3d::{Look, View3d};

/// Where the 3D view traces (design §7.2): `auto` takes the GPU on a hardware adapter.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BackendChoice {
    Auto,
    Gpu,
    Cpu,
}

impl BackendChoice {
    pub fn parse(s: &str) -> Result<BackendChoice, String> {
        match s {
            "auto" => Ok(BackendChoice::Auto),
            "gpu" => Ok(BackendChoice::Gpu),
            "cpu" => Ok(BackendChoice::Cpu),
            _ => Err(format!("backend {s}: auto, gpu or cpu")),
        }
    }
}

/// Which view a pick came from.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Where {
    View3d,
    Slice,
}

/// A pick asked of the worker.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Why {
    Hover,
    Click,
}

struct PickDone {
    why: Why,
    at: Where,
    picked: Option<Picked>,
}

pub struct Document {
    pub path: PathBuf,
    pub g: Arc<Geometry>,
    pub notices: Vec<String>,
    /// What views frame: the box around the world's daughters.
    pub region: Aabb,
    pub scene: Scene,
    pub history: History,
    pub orbit: Orbit,
    pub view3d: View3d,
    pub slice: SliceView,
    /// The 3D view's camera at full size, as last drawn.
    pub camera: Option<Camera>,
    pub picked: Option<Picked>,
    pub hovered: Option<(Where, Picked)>,
    picker: Latest<PickDone>,
    gpu: Option<Task<Result<GpuReady, String>>>,
    /// What the 3D view's middle drag turns about.
    pub drag_pivot: Option<Vec3>,
    /// News for the status bar.
    pub messages: Vec<String>,
    /// Fit the 3D view at the next frame (its size is known only then).
    pub fit_pending: bool,
}

impl Document {
    pub fn new(
        path: PathBuf,
        g: Arc<Geometry>,
        looks: Arc<talaia_render::looks::Looks>,
        notices: Vec<String>,
        ctx: &egui::Context,
        choice: BackendChoice,
        adapter: Option<wgpu::Adapter>,
    ) -> Document {
        let region = talaia_scene::contents_box(&g).unwrap_or_else(|| g.bounds());
        let cpu = Box::new(CpuBackend::new(g.clone(), Some(ctx.clone())));
        let mut messages = Vec::new();
        let gpu = match (choice, adapter) {
            (BackendChoice::Cpu, _) => None,
            (_, None) => {
                messages.push("no GPU adapter: tracing on the CPU".into());
                None
            }
            (c, Some(a)) => {
                let g = g.clone();
                Some(Task::spawn("gpu-upload", Some(ctx.clone()), move |_, send| {
                    send(backend::prepare_gpu(&g, &a, c == BackendChoice::Gpu));
                }))
            }
        };
        Document {
            path,
            view3d: View3d::new(g.clone(), looks.clone(), cpu, Some(ctx.clone())),
            slice: SliceView::new(g.clone(), looks, region, ctx.clone()),
            orbit: Orbit::fit(&region, 1.5),
            region,
            notices,
            scene: Scene::default(),
            history: History::default(),
            camera: None,
            picked: None,
            hovered: None,
            picker: Latest::new("pick", Some(ctx.clone())),
            gpu,
            drag_pivot: None,
            messages,
            fit_pending: true,
            g,
        }
    }

    /// Take what landed: the GPU copy, picks.
    pub fn poll(&mut self, ctx: &egui::Context) {
        if let Some(t) = &self.gpu
            && let Some(r) = t.poll().pop()
        {
            match r {
                Ok(ready) => {
                    self.messages.push(format!(
                        "GPU ready in {:.1} s (upload and shader): tracing on {}",
                        ready.seconds, ready.gpu.info.name
                    ));
                    self.view3d
                        .set_backend(Box::new(GpuBackend::new(&ready, Some(ctx.clone()))));
                }
                Err(why) => self.messages.push(format!("tracing on the CPU: {why}")),
            }
            self.gpu = None;
        }
        self.messages.extend(self.view3d.take_notices());
        if let Some(done) = self.picker.latest() {
            match done.why {
                Why::Hover => self.hovered = done.picked.map(|p| (done.at, p)),
                Why::Click => self.picked = done.picked,
            }
        }
    }

    /// Waiting for the GPU copy.
    pub fn gpu_pending(&self) -> bool {
        self.gpu.is_some()
    }

    pub fn apply(&mut self, e: Edit) {
        self.history.apply(&mut self.scene, e);
    }

    pub fn undo(&mut self) {
        if let Some(n) = self.history.undo(&mut self.scene) {
            self.messages.push(format!("undid {n}"));
        }
    }

    pub fn redo(&mut self) {
        if let Some(n) = self.history.redo(&mut self.scene) {
            self.messages.push(format!("redid {n}"));
        }
    }

    pub fn colour_by(&self) -> ColourBy {
        self.scene.colour_by
    }

    /// What the 3D view highlights.
    pub fn look_3d(&self) -> Look {
        let g = &self.g;
        Look {
            by: self.scene.colour_by,
            picked_volume: self.picked.as_ref().and_then(|p| p.volume(g)),
            hovered_volume: self
                .hovered
                .as_ref()
                .and_then(|(_, p)| p.volume(g)),
        }
    }

    pub fn look_slice(&self) -> SliceLook {
        SliceLook {
            by: self.scene.colour_by,
            picked: self.picked.as_ref().map(|p| p.label.clone()),
            hovered: self.hovered.as_ref().map(|(_, p)| p.label.clone()),
        }
    }

    /// The camera of the 3D view for an image of `w × h` pixels.
    pub fn camera_for(&self, w: usize, h: usize) -> Camera {
        self.orbit.camera(w, h, Cutaway::none())
    }

    /// Ask what is at pixel `(i, j)` of the 3D view's camera.
    pub fn pick_3d(&self, i: usize, j: usize, click: bool) {
        let Some(cam) = self.camera.clone() else {
            return;
        };
        let g = self.g.clone();
        self.picker.send(move || PickDone {
            why: if click { Why::Click } else { Why::Hover },
            at: Where::View3d,
            picked: pick::pick_pixel(&g, &cam, i, j),
        });
    }

    /// Ask what is at point `p` of the slice.
    pub fn pick_slice(&self, p: Vec3, click: bool) {
        let g = self.g.clone();
        self.picker.send(move || PickDone {
            why: if click { Why::Click } else { Why::Hover },
            at: Where::Slice,
            picked: Some(pick::pick_point(&g, p)),
        });
    }

    pub fn clear_pick(&mut self) {
        self.picked = None;
    }

    /// Pick the ancestor of the pick whose path is `n` placements long.
    pub fn pick_ancestor(&mut self, n: usize) {
        if let Some(p) = &mut self.picked {
            p.label.path.truncate(n);
            p.label.status = talaia::Status::Inside;
            p.label.involved.clear();
            p.world_box = pick::instance_box(&self.g, &p.label.path);
        }
    }

    /// Frame the region in the 3D view for an image of `aspect`.
    pub fn fit_3d(&mut self, aspect: f64) {
        self.orbit = Orbit::fit(&self.region, aspect);
    }

    pub fn busy(&self) -> bool {
        self.view3d.busy() || self.slice.busy() || self.gpu.is_some()
    }
}
