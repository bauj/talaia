//! One open geometry and everything shown of it (llevant `document.rs`): the scene and
//! its history, the camera, the two views, the pick and what is under the pointer.
//! Panels read it and change it through its methods; nothing here does geometry-sized
//! work on the UI thread (decision 0008): picks run on a worker, tracing in the views'
//! backends, the GPU copy on a task.

use std::path::PathBuf;
use std::sync::Arc;

use talaia::check::{Check, CheckOptions};
use talaia::vec3::{dot, scale, sub};
use talaia::view::short_name;
use talaia::{Aabb, Camera, Clip, Cutaway, Geometry, Vec3};
use talaia_render::colours::ColourBy;
use talaia_scene::rule::Matcher;
use talaia_scene::{CompiledHiding, Rule};

use crate::camera::Orbit;
use crate::cuts::{self, CutState};
use crate::pick::{self, Picked};
use crate::ruler::{self, Ruler, RulerMode, Tool};
use crate::scene::{Edit, History, Pin, Scene};
use crate::slice::{SliceLook, SliceState, SliceView};
use crate::state::{self, DisplayState, SavedView, SceneData, SliceFileState, ViewState};
use crate::tasks::{Latest, Task};
use crate::view3d::backend::{self, CpuBackend, GpuBackend, GpuReady};
use crate::view3d::{Look, View3d};

/// Where the 3D view traces (design §7.2): `auto` takes the GPU on a hardware adapter.
#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "lowercase")]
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

/// A rule-based selection (from the Find panel).
#[derive(Clone)]
pub struct Selection {
    pub rule: Rule,
    pub matcher: Arc<Matcher>,
    /// Per logical volume: whether at least one reachable instance matches.
    pub volumes: Arc<Vec<bool>>,
    /// Matching volume indices, sorted by short name.
    pub volume_list: Vec<u32>,
}

/// Wrap `r` in `in (...)` unless it is already `Rule::Inside`, so hiding a volume or
/// selection hides its daughters too (as in llevant).
pub fn with_contents(r: Rule) -> Rule {
    match r {
        Rule::Inside(_) => r,
        other => Rule::Inside(Box::new(other)),
    }
}

/// Located geometry info cached for a [`Pin`] off the UI thread.
#[derive(Clone, Debug)]
pub struct PinInfo {
    pub picked: Picked,
    /// Short human-readable summary: volume and material (or status).
    pub summary: String,
}

/// A completed geometry check run stored on [`Document`].
pub struct CheckRun {
    pub check: Check,
    pub scope: String,
    pub h: f64,
    pub edges: bool,
    pub min_depth: f64,
    pub seconds: f64,
    /// Representative world bounding box for each `check.problems[i]`.
    pub world_boxes: Vec<Option<Aabb>>,
    /// Representative world bounding box for each `check.many[i]`.
    pub many_boxes: Vec<Option<Aabb>>,
}

pub struct Document {
    pub path: PathBuf,
    /// Where `File → Save view` (`Ctrl+S`) writes (`--state` or `<path>.view.json`).
    pub state_path: PathBuf,
    pub g: Arc<Geometry>,
    pub notices: Vec<String>,
    /// Maximum hierarchy depth of the geometry (for the Level selector).
    pub max_depth: u32,
    /// What views frame: the box around the world's daughters.
    pub region: Aabb,
    pub scene: Scene,
    /// Views saved by name (persisted in the view file, not undoable).
    pub views: Vec<SavedView>,
    /// Cached location/summary for each `scene.pins[i]` (populated off the UI thread).
    pub pin_info: Vec<Option<PinInfo>>,
    pin_worker: Latest<Vec<PinInfo>>,
    pub compiled_hiding: Arc<CompiledHiding>,
    pub history: History,
    pub orbit: Orbit,
    pub view3d: View3d,
    pub slice: SliceView,
    /// The 3D view's camera at full size, as last drawn.
    pub camera: Option<Camera>,
    pub picked: Option<Picked>,
    pub selection: Option<Selection>,
    selection_gen: u64,
    pub hovered: Option<(Where, Picked)>,
    /// Target snapshotted at the moment a right-click opens the context menu, so the
    /// menu never flickers as the pointer moves off the view onto the popup.
    pub context_target: Option<Picked>,
    picker: Latest<PickDone>,
    framer: Latest<Option<Aabb>>,
    gpu: Option<Task<Result<GpuReady, String>>>,
    gpu_ready: Option<GpuReady>,
    /// Whether the 3D view is currently using the CPU only because the active hiding
    /// rules or cuts exceed the GPU's limits (switches back automatically once they fit).
    gpu_fallback: bool,
    /// Show cut outlines and handles in the 3D view (selected cut is always shown).
    pub show_cuts: bool,
    /// Show the 2D slice plane rectangle and handles in the 3D view.
    pub slice_in_3d: bool,
    /// True while the user is dragging/editing the slice plane position/angle in its header.
    pub slice_moving: bool,
    /// Cut away the side of the 2D slice plane facing the eye in 3D.
    pub cut_at_slice: bool,
    /// Currently selected cut index (expanded in Section menu; rings shown in 3D).
    pub cut_selected: Option<usize>,
    /// Whether the 3D slice plane handle is selected (rings shown in 3D).
    pub slice_selected: bool,
    /// Last rendered height of the 3D view in logical points (for constant-size handles).
    pub view3d_height: f32,
    /// What the 3D view's middle drag turns about.
    pub drag_pivot: Option<Vec3>,
    /// Last completed overlap/protrusion check, if any.
    pub check_run: Option<CheckRun>,
    check_task: Option<Task<Result<Option<CheckRun>, String>>>,
    /// Draw found problem boxes and slice-seen overlap markers over the 3D view.
    pub problems_on_top: bool,
    /// Active left-mouse tool (Select or Ruler).
    pub tool: Tool,
    /// How the Ruler tool lays a line.
    pub ruler_mode: RulerMode,
    /// In Layers mode, stop at the first air/vacuum/gas gap (wall thickness).
    pub ruler_stop_at_air: bool,
    /// Measured ruler line, if any (navigation state: not undoable, not saved).
    pub ruler: Option<Ruler>,
    /// First point of a TwoPoints ruler while waiting for the second point.
    pub ruler_anchor: Option<Vec3>,
    /// Short feedback note shown inside the Ruler window (e.g. click closer to an edge).
    pub ruler_note: Option<String>,
    /// Snapped slice boundary `(point, inward_normal)` under the cursor in Layers mode.
    pub ruler_slice_hover: Option<(Vec3, Vec3)>,
    ruler_worker: Latest<Result<Ruler, String>>,
    ruler_anchor_worker: Latest<Option<Vec3>>,
    ruler_probe_worker: Latest<Option<(Vec3, Vec3)>>,
    /// News for the status bar.
    pub messages: Vec<String>,
    /// Fit the 3D view at the next frame (its size is known only then).
    pub fit_pending: bool,
    /// Pending box to frame in 3D and slice on the next frame (once aspect ratios are known).
    pub frame_box_pending: Option<Aabb>,
    ctx: egui::Context,
}

impl Document {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        path: PathBuf,
        g: Arc<Geometry>,
        looks: Arc<talaia_render::looks::Looks>,
        notices: Vec<String>,
        ctx: &egui::Context,
        choice: BackendChoice,
        adapter: Option<wgpu::Adapter>,
        render_state: Option<egui_wgpu::RenderState>,
    ) -> Document {
        let region = talaia_scene::contents_box(&g).unwrap_or_else(|| g.bounds());
        let max_depth = g.depth() as u32;
        let compiled_hiding = Arc::new(CompiledHiding::solid(&g));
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
        let state_path = state::default_state_path(&path);
        Document {
            path,
            state_path,
            view3d: View3d::new(g.clone(), looks.clone(), cpu, Some(ctx.clone()), render_state),
            slice: SliceView::new(g.clone(), looks, region, ctx.clone()),
            orbit: Orbit::fit(&region, 1.5),
            max_depth,
            region,
            notices,
            scene: Scene::default(),
            views: Vec::new(),
            pin_info: Vec::new(),
            pin_worker: Latest::new("pins", Some(ctx.clone())),
            compiled_hiding,
            history: History::default(),
            camera: None,
            picked: None,
            selection: None,
            selection_gen: 0,
            hovered: None,
            context_target: None,
            picker: Latest::new("pick", Some(ctx.clone())),
            framer: Latest::new("frame", Some(ctx.clone())),
            gpu,
            gpu_ready: None,
            gpu_fallback: false,
            show_cuts: true,
            slice_in_3d: false,
            slice_moving: false,
            cut_at_slice: false,
            cut_selected: None,
            slice_selected: false,
            view3d_height: 600.0,
            drag_pivot: None,
            check_run: None,
            check_task: None,
            problems_on_top: false,
            tool: Tool::Select,
            ruler_mode: RulerMode::TwoPoints,
            ruler_stop_at_air: true,
            ruler: None,
            ruler_anchor: None,
            ruler_note: None,
            ruler_slice_hover: None,
            ruler_worker: Latest::new("ruler", Some(ctx.clone())),
            ruler_anchor_worker: Latest::new("ruler-anchor", Some(ctx.clone())),
            ruler_probe_worker: Latest::new("ruler-probe", Some(ctx.clone())),
            messages,
            fit_pending: true,
            frame_box_pending: None,
            ctx: ctx.clone(),
            g,
        }
    }

    /// Take what landed: the GPU copy, picks, framing boxes.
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
                    self.gpu_ready = Some(ready);
                    self.sync_gpu_visibility(ctx);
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
        if let Some(boxed) = self.framer.latest() {
            match boxed {
                Some(b) => self.frame_box_pending = Some(b),
                None => self.messages.push("selection has no finite box to frame".into()),
            }
        }
        if let Some(res) = self.ruler_worker.latest() {
            match res {
                Ok(r) => {
                    self.ruler = Some(r);
                    self.ruler_note = None;
                }
                Err(why) => {
                    self.ruler_note = Some(why);
                }
            }
        }
        if let Some(pt) = self.ruler_anchor_worker.latest() {
            match pt {
                Some(p) => {
                    self.ruler_anchor = Some(p);
                    self.ruler_note = None;
                }
                None => self.ruler_note = Some("Click on the geometry.".into()),
            }
        }
        if let Some(probed) = self.ruler_probe_worker.latest() {
            self.ruler_slice_hover = probed;
        }
        if let Some(infos) = self.pin_worker.latest()
            && infos.len() == self.scene.pins.len()
        {
            self.pin_info = infos.into_iter().map(Some).collect();
        }
        if let Some(t) = &self.check_task
            && let Some(res) = t.poll().pop()
        {
            self.check_task = None;
            match res {
                Ok(Some(run)) => {
                    let n = run.check.problems.len();
                    let m = run.check.many.len();
                    let extra = if m > 0 {
                        format!(", {m} MANY protrusions")
                    } else {
                        String::new()
                    };
                    self.messages.push(format!(
                        "check ({}): {n} problem{}{extra} in {:.1} s",
                        run.scope,
                        if n == 1 { "" } else { "s" },
                        run.seconds
                    ));
                    self.check_run = Some(run);
                }
                Ok(None) => self.messages.push("check cancelled".into()),
                Err(e) => self.messages.push(format!("check failed: {e}")),
            }
        }
    }

    /// Waiting for the GPU copy.
    pub fn gpu_pending(&self) -> bool {
        self.gpu.is_some()
    }

    pub fn apply(&mut self, e: Edit) {
        let old_hiding = self.scene.hiding.clone();
        let old_cuts = (self.scene.cuts.clone(), self.scene.cuts_off.clone());
        let old_pin_pts: Vec<Vec3> = self.scene.pins.iter().map(|p| p.point).collect();
        let isolate_target = match &e {
            Edit::Isolate(Some(r)) => Some(r.clone()),
            _ => None,
        };
        let added_cut = matches!(&e, Edit::AddCut(_));
        let cleared_cuts = matches!(&e, Edit::ClearCuts);
        let removed_cut = match &e {
            Edit::RemoveCut(k) => Some(*k),
            _ => None,
        };
        if self.history.apply(&mut self.scene, e) {
            if added_cut {
                self.select_cut(self.scene.cuts.len().checked_sub(1));
            } else if cleared_cuts {
                self.cut_selected = None;
            } else if let Some(k) = removed_cut {
                self.cut_selected = match self.cut_selected {
                    Some(sel) if sel == k => None,
                    Some(sel) if sel > k => Some(sel - 1),
                    other => other,
                };
            } else {
                self.clamp_cut_selection();
            }
            if self.scene.hiding != old_hiding {
                self.sync_hiding();
                if let Some(r) = isolate_target {
                    self.frame_rule(&r);
                }
            } else if (self.scene.cuts.clone(), self.scene.cuts_off.clone()) != old_cuts {
                let ctx = self.ctx.clone();
                self.sync_gpu_visibility(&ctx);
            }
            let new_pin_pts: Vec<Vec3> = self.scene.pins.iter().map(|p| p.point).collect();
            if new_pin_pts != old_pin_pts {
                self.refresh_pins();
            }
        }
    }

    pub fn undo(&mut self) {
        let old_hiding = self.scene.hiding.clone();
        let old_cuts = (self.scene.cuts.clone(), self.scene.cuts_off.clone());
        let old_pin_pts: Vec<Vec3> = self.scene.pins.iter().map(|p| p.point).collect();
        if let Some(n) = self.history.undo(&mut self.scene) {
            self.messages.push(format!("undid {n}"));
            self.clamp_cut_selection();
            if self.scene.hiding != old_hiding {
                self.sync_hiding();
            } else if (self.scene.cuts.clone(), self.scene.cuts_off.clone()) != old_cuts {
                let ctx = self.ctx.clone();
                self.sync_gpu_visibility(&ctx);
            }
            let new_pin_pts: Vec<Vec3> = self.scene.pins.iter().map(|p| p.point).collect();
            if new_pin_pts != old_pin_pts {
                self.refresh_pins();
            }
        }
    }

    pub fn redo(&mut self) {
        let old_hiding = self.scene.hiding.clone();
        let old_cuts = (self.scene.cuts.clone(), self.scene.cuts_off.clone());
        let old_pin_pts: Vec<Vec3> = self.scene.pins.iter().map(|p| p.point).collect();
        if let Some(n) = self.history.redo(&mut self.scene) {
            self.messages.push(format!("redid {n}"));
            self.clamp_cut_selection();
            if self.scene.hiding != old_hiding {
                self.sync_hiding();
            } else if (self.scene.cuts.clone(), self.scene.cuts_off.clone()) != old_cuts {
                let ctx = self.ctx.clone();
                self.sync_gpu_visibility(&ctx);
            }
            let new_pin_pts: Vec<Vec3> = self.scene.pins.iter().map(|p| p.point).collect();
            if new_pin_pts != old_pin_pts {
                self.refresh_pins();
            }
        }
    }

    fn clamp_cut_selection(&mut self) {
        if self.cut_selected.is_some_and(|k| k >= self.scene.cuts.len()) {
            self.cut_selected = None;
        }
    }

    pub fn select_cut(&mut self, k: Option<usize>) {
        self.cut_selected = k.filter(|&i| i < self.scene.cuts.len());
        if self.cut_selected.is_some() {
            self.slice_selected = false;
        }
    }

    pub fn select_slice(&mut self, on: bool) {
        self.slice_selected = on;
        if on {
            self.cut_selected = None;
        }
    }

    /// Update cut `k` in place during a live 3D handle drag (without pushing an undo step).
    pub fn set_cut_live(&mut self, k: usize, cut: CutState) {
        if let Some(slot) = self.scene.cuts.get_mut(k) {
            *slot = cut;
        }
    }

    /// Commit a completed 3D handle drag as a single undo step and refresh GPU fallback.
    pub fn commit_cut_drag(&mut self, before: Scene, name: String) {
        if self.history.push_from(before, &self.scene, name) {
            let ctx = self.ctx.clone();
            self.sync_gpu_visibility(&ctx);
        }
    }

    pub fn set_cut_at_slice(&mut self, on: bool) {
        if self.cut_at_slice != on {
            self.cut_at_slice = on;
            let ctx = self.ctx.clone();
            self.sync_gpu_visibility(&ctx);
        }
    }

    pub fn slice_shown_in_3d(&self) -> bool {
        self.slice_in_3d || self.slice_moving
    }

    /// Combined cutaway of all enabled scene cuts plus the slice plane (if `cut_at_slice`).
    pub fn cutaway(&self) -> Cutaway {
        let mut c = self.scene.cutaway();
        if self.cut_at_slice {
            let f = self.slice.frame();
            let eye = self.orbit.eye();
            let n = if dot(sub(eye, f.origin), f.n) < 0.0 {
                scale(f.n, -1.0)
            } else {
                f.n
            };
            c = c.union(Cutaway::plane(Clip {
                point: f.origin,
                normal: n,
            }));
        }
        c
    }

    fn sync_hiding(&mut self) {
        match self.scene.hiding.compile(&self.g) {
            Ok(compiled) => {
                self.compiled_hiding = Arc::new(compiled);
                self.slice.set_depth(self.compiled_hiding.depth());
                self.view3d.set_hiding(self.compiled_hiding.clone());
                let ctx = self.ctx.clone();
                self.sync_gpu_visibility(&ctx);
            }
            Err(why) => {
                self.messages.push(format!("visibility rule error: {why}"));
            }
        }
    }

    /// Upload the current visibility to the GPU if available, falling back to CPU when
    /// the rules or active cuts exceed the GPU's limits and switching back once they fit.
    fn sync_gpu_visibility(&mut self, ctx: &egui::Context) {
        let Some(ready) = &self.gpu_ready else {
            return;
        };
        let cut = self.cutaway();
        let res = if !cuts::fits_gpu(&cut) {
            let (r, p) = cuts::gpu_cut_counts(&cut);
            Err(format!(
                "cutaways exceed GPU limit ({r} regions / {p} planes; max {} / {})",
                cuts::GPU_MAX_CUT_REGIONS,
                cuts::GPU_MAX_CUT_PLANES,
            ))
        } else {
            ready.apply_hiding(&self.g, &self.compiled_hiding)
        };
        match res {
            Ok(()) => {
                if !self.view3d.on_gpu() {
                    if self.gpu_fallback {
                        self.messages.push(format!(
                            "back on GPU ({})",
                            ready.gpu.info.name
                        ));
                    }
                    self.gpu_fallback = false;
                    self.view3d
                        .set_backend(Box::new(GpuBackend::new(ready, Some(ctx.clone()))));
                }
            }
            Err(why) => {
                if self.view3d.on_gpu() || !self.gpu_fallback {
                    self.messages
                        .push(format!("tracing on the CPU: {why}"));
                }
                self.gpu_fallback = true;
                if self.view3d.on_gpu() {
                    self.view3d.set_backend(Box::new(CpuBackend::new(
                        self.g.clone(),
                        Some(ctx.clone()),
                    )));
                }
            }
        }
    }

    pub fn colour_by(&self) -> ColourBy {
        self.scene.colour_by
    }

    /// Select all instances matching `rule`.
    pub fn select_rule(&mut self, rule: Rule) -> Result<(), String> {
        let matcher = rule.compile(&self.g)?;
        let volumes = matcher.matching_volumes(&self.g);
        let mut volume_list: Vec<u32> = volumes
            .iter()
            .enumerate()
            .filter_map(|(i, &m)| m.then_some(i as u32))
            .collect();
        volume_list.sort_by(|&a, &b| {
            short_name(&self.g.volumes[a as usize].name)
                .cmp(short_name(&self.g.volumes[b as usize].name))
        });
        self.selection_gen += 1;
        self.selection = Some(Selection {
            rule,
            matcher: Arc::new(matcher),
            volumes: Arc::new(volumes),
            volume_list,
        });
        Ok(())
    }

    pub fn clear_selection(&mut self) {
        self.selection = None;
        self.selection_gen += 1;
    }

    /// The rule currently targeted by `H` / `Shift+H` / `F`: the Find rule selection if
    /// active, else the picked volume (`lv <name>`).
    pub fn target_rule(&self) -> Option<Rule> {
        if let Some(sel) = &self.selection {
            return Some(sel.rule.clone());
        }
        let v = self.picked.as_ref()?.volume(&self.g)?;
        Some(Rule::Volumes(vec![self.g.volumes[v as usize].name.clone()]))
    }

    /// Frame all instances matching `rule` in 3D and slice (off the UI thread).
    pub fn frame_rule(&mut self, rule: &Rule) {
        let Ok(matcher) = rule.compile(&self.g) else {
            return;
        };
        let g = self.g.clone();
        self.framer.send(move || {
            let mut b = Aabb::EMPTY;
            talaia_scene::for_each_placed(&g, &matcher, |_, _, _, placed| {
                b = b.union(&placed.global);
            });
            (!b.is_empty() && b.is_finite()).then_some(b)
        });
    }

    /// Frame the current selection or pick (or the whole region if nothing is selected).
    pub fn frame_target(&mut self) {
        if let Some(sel) = &self.selection {
            let g = self.g.clone();
            let matcher = sel.matcher.clone();
            self.framer.send(move || {
                let mut b = Aabb::EMPTY;
                talaia_scene::for_each_placed(&g, &matcher, |_, _, _, placed| {
                    b = b.union(&placed.global);
                });
                (!b.is_empty() && b.is_finite()).then_some(b)
            });
            return;
        }
        if let Some(iso) = self.scene.hiding.isolate.clone()
            && self.picked.is_none()
        {
            self.frame_rule(&iso);
            return;
        }
        if let Some(pk) = &self.picked
            && let Some(b) = pk.world_box.or_else(|| pick::instance_box(&self.g, &pk.label.path))
        {
            self.frame_box_pending = Some(b);
            return;
        }
        self.frame_box_pending = Some(self.region);
    }

    /// What the 3D view highlights.
    pub fn look_3d(&self) -> Look {
        let g = &self.g;
        Look {
            by: self.scene.colour_by,
            picked_volumes: self
                .picked
                .as_ref()
                .map_or_else(Vec::new, |p| p.volumes(g)),
            hovered_volumes: self
                .hovered
                .as_ref()
                .map_or_else(Vec::new, |(_, p)| p.volumes(g)),
            selection_gen: if self.selection.is_some() {
                self.selection_gen
            } else {
                0
            },
            selected_volumes: self.selection.as_ref().map(|s| s.volumes.clone()),
        }
    }

    pub fn look_slice(&self) -> SliceLook {
        SliceLook {
            by: self.scene.colour_by,
            outlines: self.slice.outlines,
            picked: self.picked.as_ref().map(|p| p.label.clone()),
            hovered: self.hovered.as_ref().map(|(_, p)| p.label.clone()),
            selection_gen: if self.selection.is_some() {
                self.selection_gen
            } else {
                0
            },
            selection: self.selection.as_ref().map(|s| s.matcher.clone()),
        }
    }

    /// The camera of the 3D view for an image of `w × h` pixels, with active cutaways.
    pub fn camera_for(&self, w: usize, h: usize) -> Camera {
        self.orbit.camera(w, h, self.cutaway())
    }

    /// Ask what is at pixel `(i, j)` of the 3D view's camera.
    pub fn pick_3d(&self, i: usize, j: usize, click: bool) {
        let Some(cam) = self.camera.clone() else {
            return;
        };
        let g = self.g.clone();
        let hiding = self.compiled_hiding.clone();
        self.picker.send(move || PickDone {
            why: if click { Why::Click } else { Why::Hover },
            at: Where::View3d,
            picked: pick::pick_pixel(&g, &cam, &hiding, i, j),
        });
    }

    /// Ask what is at point `p` of the slice.
    pub fn pick_slice(&self, p: Vec3, click: bool) {
        let g = self.g.clone();
        let depth = self.compiled_hiding.depth();
        self.picker.send(move || PickDone {
            why: if click { Why::Click } else { Why::Hover },
            at: Where::Slice,
            picked: Some(pick::pick_point(&g, p, depth)),
        });
    }

    pub fn clear_pick(&mut self) {
        self.picked = None;
    }

    pub fn clear_ruler(&mut self) {
        self.ruler = None;
        self.ruler_anchor = None;
        self.ruler_note = None;
        self.ruler_slice_hover = None;
    }

    /// Pending ruler preview `(start, optional_end)` while placing the second point.
    pub fn ruler_pending(&self) -> Option<(Vec3, Option<Vec3>)> {
        let a = self.ruler_anchor?;
        let b = self.hovered.as_ref().map(|(_, p)| p.point);
        Some((a, b))
    }

    /// Measure a two-point ruler from `a` to `b` off the UI thread.
    pub fn measure_ruler(&mut self, a: Vec3, b: Vec3) {
        let g = self.g.clone();
        let depth = self.compiled_hiding.depth();
        self.ruler_worker.send(move || {
            ruler::measure(&g, a, b, RulerMode::TwoPoints, depth)
                .ok_or_else(|| "Points are too close.".to_string())
        });
    }

    /// Set the first point of a two-point ruler from 3D pixel `(i, j)`.
    pub fn set_ruler_anchor_3d(&mut self, i: usize, j: usize) {
        let Some(cam) = self.camera.clone() else {
            return;
        };
        let g = self.g.clone();
        let hiding = self.compiled_hiding.clone();
        self.ruler_anchor_worker
            .send(move || pick::pick_pixel(&g, &cam, &hiding, i, j).map(|p| p.point));
    }

    /// Measure a two-point ruler from `a` to the 3D hit at pixel `(i, j)`.
    pub fn measure_ruler_to_3d(&mut self, a: Vec3, i: usize, j: usize) {
        let Some(cam) = self.camera.clone() else {
            return;
        };
        let g = self.g.clone();
        let hiding = self.compiled_hiding.clone();
        self.ruler_worker.send(move || {
            let pk = pick::pick_pixel(&g, &cam, &hiding, i, j)
                .ok_or_else(|| "Click on the geometry.".to_string())?;
            ruler::measure(&g, a, pk.point, RulerMode::TwoPoints, hiding.depth())
                .ok_or_else(|| "Points are too close.".to_string())
        });
    }

    /// "Through the layers" ruler from a 3D click at pixel `(i, j)`.
    pub fn ruler_layers_3d(&mut self, i: usize, j: usize) {
        let Some(cam) = self.camera.clone() else {
            return;
        };
        let g = self.g.clone();
        let hiding = self.compiled_hiding.clone();
        let stop_at_air = self.ruler_stop_at_air;
        self.ruler_worker.send(move || {
            ruler::through_layers_3d(&g, &cam, &hiding, i, j, stop_at_air)
        });
    }

    /// "Through the layers" ruler from a slice click near a boundary.
    pub fn ruler_layers_slice(&mut self, p: Vec3, radius: f64) {
        let g = self.g.clone();
        let frame = self.slice.frame();
        let depth = self.compiled_hiding.depth();
        let stop_at_air = self.ruler_stop_at_air;
        self.ruler_worker.send(move || {
            ruler::through_layers_slice(&g, &frame, p, radius, depth, stop_at_air)
        });
    }

    /// Probe the nearest slice boundary under the cursor for the live Layers arrow.
    pub fn probe_ruler_slice(&self, p: Vec3, radius: f64) {
        let g = self.g.clone();
        let frame = self.slice.frame();
        let depth = self.compiled_hiding.depth();
        self.ruler_probe_worker
            .send(move || ruler::slice_boundary_at(&g, &frame, p, radius, depth));
    }

    /// Reverse the normal direction of an active `Layers` ruler and re-measure.
    pub fn flip_ruler(&mut self) {
        let Some((p, n)) = self.ruler.as_ref().and_then(|r| r.origin) else {
            return;
        };
        let g = self.g.clone();
        let depth = self.compiled_hiding.depth();
        let stop_at_air = self.ruler_stop_at_air;
        let flipped = scale(n, -1.0);
        self.ruler_worker.send(move || {
            ruler::through_layers(&g, p, flipped, depth, stop_at_air)
        });
    }

    /// Re-measure an active `Layers` ruler after changing `ruler_stop_at_air`.
    pub fn remeasure_ruler_layers(&mut self) {
        let Some((p, n)) = self.ruler.as_ref().and_then(|r| r.origin) else {
            return;
        };
        let g = self.g.clone();
        let depth = self.compiled_hiding.depth();
        let stop_at_air = self.ruler_stop_at_air;
        self.ruler_worker.send(move || {
            ruler::through_layers(&g, p, n, depth, stop_at_air)
        });
    }

    /// Frame the active ruler line in 3D and centre the slice on its midpoint.
    pub fn frame_ruler(&mut self) {
        let Some(r) = &self.ruler else {
            return;
        };
        let pad = (0.25 * r.length()).max(5.0);
        let b = Aabb {
            lo: [0, 1, 2].map(|i| r.a[i].min(r.b[i]) - pad),
            hi: [0, 1, 2].map(|i| r.a[i].max(r.b[i]) + pad),
        };
        let mid = [0, 1, 2].map(|i| 0.5 * (r.a[i] + r.b[i]));
        self.frame_box_pending = Some(b);
        self.slice.slice_through(mid);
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

    /// Start an overlap/protrusion check on a background thread.
    pub fn start_check(&mut self, scope_selected: bool, opts: CheckOptions) {
        if self.check_task.is_some() {
            return;
        }
        let (volumes, scope) = if scope_selected {
            match &self.selection {
                Some(sel) if !sel.volume_list.is_empty() => (
                    Some(sel.volume_list.clone()),
                    format!("selection ({})", sel.volume_list.len()),
                ),
                _ => {
                    self.messages.push("no volumes selected to check".into());
                    return;
                }
            }
        } else {
            (None, "all volumes".to_string())
        };
        let g = self.g.clone();
        let h = opts.h;
        let edges = opts.edges;
        let min_depth = opts.min_depth;
        self.check_task = Some(Task::spawn(
            "check",
            Some(self.ctx.clone()),
            move |prog, send| {
                let t0 = std::time::Instant::now();
                let res = g.check_with_progress(
                    volumes.as_deref(),
                    &opts,
                    prog.cancel_flag(),
                    &mut |step| prog.set_step(step),
                );
                let out = res.map(|maybe| {
                    maybe.map(|check| {
                        let world_boxes = check
                            .problems
                            .iter()
                            .map(|p| p.world_bbox(&g))
                            .collect();
                        let many_boxes =
                            check.many.iter().map(|p| p.world_bbox(&g)).collect();
                        CheckRun {
                            check,
                            scope,
                            h,
                            edges,
                            min_depth,
                            seconds: t0.elapsed().as_secs_f64(),
                            world_boxes,
                            many_boxes,
                        }
                    })
                });
                send(out);
            },
        ));
    }

    pub fn cancel_check(&mut self) {
        if let Some(t) = self.check_task.take() {
            t.progress().cancel();
            self.messages.push("cancelling check…".into());
        }
    }

    /// If a check is currently running, returns `(step_text, elapsed_seconds)`.
    pub fn check_running(&self) -> Option<(String, f64)> {
        self.check_task
            .as_ref()
            .map(|t| (t.progress().step(), t.started().elapsed().as_secs_f64()))
    }

    /// Navigate to a problem: frame its box in 3D, slice through its world point,
    /// pick the point for the inspector, and select the involved volumes.
    pub fn go_to_problem(
        &mut self,
        world_point: Vec3,
        world_box: Option<Aabb>,
        volume_names: Vec<String>,
    ) {
        let b = world_box
            .filter(|b| !b.is_empty())
            .map(|b| {
                // Ensure a non-degenerate box around tiny overlaps so framing works nicely.
                let min_half = 5.0;
                let c = b.center();
                Aabb {
                    lo: [0, 1, 2].map(|i| b.lo[i].min(c[i] - min_half)),
                    hi: [0, 1, 2].map(|i| b.hi[i].max(c[i] + min_half)),
                }
            })
            .unwrap_or_else(|| {
                let r = (0.05
                    * (0..3)
                        .map(|k| self.region.hi[k] - self.region.lo[k])
                        .fold(0.0, f64::max))
                .max(10.0);
                Aabb {
                    lo: world_point.map(|x| x - r),
                    hi: world_point.map(|x| x + r),
                }
            });
        self.frame_box_pending = Some(b);
        self.slice.slice_through(world_point);
        self.pick_slice(world_point, true);
        if !volume_names.is_empty() {
            let _ = self.select_rule(Rule::Volumes(volume_names));
        }
    }

    pub fn busy(&self) -> bool {
        self.view3d.busy()
            || self.slice.busy()
            || self.gpu.is_some()
            || self.check_task.is_some()
    }

    /// Snapshot the current viewer state for saving to a `.view.json` file.
    pub fn capture_view_state(&self, choice: BackendChoice) -> ViewState {
        ViewState {
            geometry: Some(self.path.clone()),
            camera: Some(self.orbit.state),
            scene: SceneData::from_scene(&self.scene, true),
            slice: SliceFileState::from_slice(&self.slice.state, self.slice.outlines),
            display: DisplayState {
                outlines: self.view3d.outlines,
                reproject: self.view3d.reproject,
                show_cuts: self.show_cuts,
                slice_in_3d: self.slice_in_3d,
                cut_at_slice: self.cut_at_slice,
                problems_on_top: self.problems_on_top,
            },
            backend: Some(choice),
            views: self.views.clone(),
        }
    }

    /// Apply a loaded [`ViewState`] to this document. When `undoable` is true (e.g.
    /// `File → Open view…`), the scene change is recorded on the undo stack; on initial
    /// open it is applied directly. Returns any non-fatal warnings (e.g. stale rules).
    pub fn apply_view_state(&mut self, state: &ViewState, undoable: bool) -> Vec<String> {
        let (scene, warnings) = state.scene.to_scene(&self.g);
        if undoable {
            self.apply(Edit::ApplyScene {
                name: "open view".into(),
                scene: Box::new(scene),
                keep_pins: false,
            });
        } else {
            self.scene = scene;
            self.clamp_cut_selection();
            self.sync_hiding();
            self.refresh_pins();
        }
        if let Some(cam) = state.camera
            && cam.distance.is_finite()
            && cam.distance > 0.0
            && cam.fov_deg.is_finite()
            && cam.fov_deg > 0.0
        {
            self.orbit.state = cam;
            self.fit_pending = false;
        }
        let base_slice = if let Some(r) = state.slice.radial {
            SliceState::fit_radial(&self.region, state.slice.axis.into(), r, self.slice.last_aspect)
        } else {
            SliceState::fit(&self.region, state.slice.axis.into(), self.slice.last_aspect)
        };
        let fitted = state.slice.at.is_some()
            || state.slice.centre.is_some()
            || state.slice.width.is_some();
        self.slice
            .set_state(state.slice.apply_to(&base_slice), fitted);
        self.slice.outlines = state.slice.outlines.into();
        self.view3d.outlines = state.display.outlines;
        self.view3d.reproject = state.display.reproject;
        self.show_cuts = state.display.show_cuts;
        self.slice_in_3d = state.display.slice_in_3d;
        self.set_cut_at_slice(state.display.cut_at_slice);
        self.problems_on_top = state.display.problems_on_top;
        self.views = state.views.clone();
        warnings
    }

    /// Append a named snapshot of the current camera, slice, and scene (without pins).
    pub fn save_named_view(&mut self, name: String) {
        self.views.push(SavedView {
            name: name.clone(),
            camera: self.orbit.state,
            slice: SliceFileState::from_slice(&self.slice.state, self.slice.outlines),
            scene: SceneData::from_scene(&self.scene, false),
        });
        self.messages.push(format!("saved view \"{name}\""));
    }

    /// Restore saved view `index` (camera, slice, and scene as one undoable edit, keeping
    /// current pins intact).
    pub fn go_to_view(&mut self, index: usize) {
        let Some(v) = self.views.get(index).cloned() else {
            return;
        };
        let (scene, warnings) = v.scene.to_scene(&self.g);
        for w in warnings {
            self.messages.push(w);
        }
        self.apply(Edit::ApplyScene {
            name: format!("go to view {}", v.name),
            scene: Box::new(scene),
            keep_pins: true,
        });
        if v.camera.distance.is_finite() && v.camera.distance > 0.0 {
            self.orbit.state = v.camera;
            self.fit_pending = false;
        }
        let base_slice = if let Some(r) = v.slice.radial {
            SliceState::fit_radial(&self.region, v.slice.axis.into(), r, self.slice.last_aspect)
        } else {
            SliceState::fit(&self.region, v.slice.axis.into(), self.slice.last_aspect)
        };
        let fitted =
            v.slice.at.is_some() || v.slice.centre.is_some() || v.slice.width.is_some();
        self.slice.set_state(v.slice.apply_to(&base_slice), fitted);
        self.slice.outlines = v.slice.outlines.into();
        self.messages.push(format!("view \"{}\"", v.name));
    }

    pub fn rename_view(&mut self, index: usize, name: String) {
        if let Some(v) = self.views.get_mut(index) {
            v.name = name;
        }
    }

    pub fn delete_view(&mut self, index: usize) {
        if index < self.views.len() {
            let removed = self.views.remove(index);
            self.messages.push(format!("deleted view \"{}\"", removed.name));
        }
    }

    /// Add a pin at `point` (undoable) and start locating it off the UI thread.
    pub fn add_pin(&mut self, point: Vec3) {
        self.apply(Edit::AddPin(Pin {
            point,
            note: String::new(),
        }));
    }

    /// Navigate to pin `index`: slice through its point and select what is there.
    pub fn go_to_pin(&mut self, index: usize) {
        let Some(pin) = self.scene.pins.get(index) else {
            return;
        };
        let point = pin.point;
        self.slice.slice_through(point);
        if let Some(Some(info)) = self.pin_info.get(index) {
            self.picked = Some(info.picked.clone());
        } else {
            self.pick_slice(point, true);
        }
    }

    /// Re-locate every pin in `self.scene.pins` off the UI thread.
    pub fn refresh_pins(&mut self) {
        let points: Vec<Vec3> = self.scene.pins.iter().map(|p| p.point).collect();
        self.pin_info.resize(points.len(), None);
        if points.is_empty() {
            return;
        }
        let g = self.g.clone();
        let depth = self.compiled_hiding.depth();
        self.pin_worker.send(move || {
            points
                .into_iter()
                .map(|p| {
                    let picked = pick::pick_point(&g, p, depth);
                    let summary = pin_summary(&g, &picked);
                    PinInfo { picked, summary }
                })
                .collect()
        });
    }
}

fn pin_summary(g: &Geometry, pk: &Picked) -> String {
    use talaia::geometry::VolumeKind;
    use talaia::Status;
    if pk.label.status != Status::Inside {
        return talaia::describe(g, &pk.label);
    }
    let Some(v) = pk.volume(g) else {
        return pk.label.status.name().to_string();
    };
    let vol = &g.volumes[v as usize];
    let vname = short_name(&vol.name);
    match vol.kind {
        VolumeKind::Solid { material, .. } => {
            let mname = short_name(&g.materials[material as usize].name);
            format!("{vname} · {mname}")
        }
        VolumeKind::Assembly => vname.to_string(),
    }
}
