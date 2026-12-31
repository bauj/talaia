//! One open geometry and everything shown of it (llevant `document.rs`): the scene and
//! its history, the camera, the two views, the pick and what is under the pointer.
//! Panels read it and change it through its methods; nothing here does geometry-sized
//! work on the UI thread (decision 0008): picks run on a worker, tracing in the views'
//! backends, the GPU copy on a task.

use std::path::{Path, PathBuf};
use std::sync::{Arc, Condvar, Mutex, mpsc};

use talaia::check::{
    Check, CheckOptions, FixSuggestion, LocalCheck, REPORT_DEPTH, SolidFixSuggestion,
};
use talaia::draft::{DraftPatch, FaceDraft, PlacementDraft, SolidDraft, SolidPatch};
use talaia::solid::Solid;
use talaia::vec3::{dot, scale, sub};
use talaia::view::short_name;
use talaia::{Aabb, Affine, Camera, Clip, Cutaway, Geometry, Vec3};
use talaia_render::colours::ColourBy;
use talaia_scene::gdml_write::{self, GdmlEdit};
use talaia_scene::open::Reader;
use talaia_scene::root_edits::{
    ClonedSolid, ClonedVolume, EditFile, RootEdit, RootMatrix, RootSolid, UniqueStep,
};
use talaia_scene::rule::Matcher;
use talaia_scene::tripoli_write::{self, TripoliEdit};
use talaia_scene::{CompiledHiding, Rule};

use crate::camera::Orbit;
use crate::cuts::{self, CutState};
use crate::pick::{self, Picked};
use crate::ruler::{self, Ruler, RulerMode, Tool};
use crate::scene::{Edit, History, Pin, Scene};
use crate::slice::{SliceLook, SliceState, SliceView};
use crate::state::{self, DisplayState, SavedView, SceneData, SliceFileState, ViewState};
use crate::tasks::{Latest, Task};
use crate::view3d::backend::{self, CpuBackend, GpuBackend, GpuPatch, GpuReady};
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

/// Result of re-checking one mother volume after a placement edit.
struct MotherRecheck {
    mother: u32,
    check: Check,
    world_boxes: Vec<Option<Aabb>>,
    many_boxes: Vec<Option<Aabb>>,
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

/// Reference frame for the 3D placement gizmo.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum GizmoFrame {
    /// Axes of the mother volume (matches inspector position coordinates).
    #[default]
    Mother,
    /// Axes of the daughter placement itself.
    Local,
}

/// Which operand of a [`Solid::Boolean`] or [`Solid::MultiUnion`] is currently selected
/// for editing.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum OperandSide {
    Left,
    Right,
    Node(usize),
}

/// Active boolean operand target in the inspector and 3D gizmo.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct OperandTarget {
    /// Top-level solid of the picked volume.
    pub root_solid: u32,
    /// Parent [`Solid::Boolean`] holding the operand transform (`ta` or `tb`).
    pub bool_solid: u32,
    /// Whether editing operand A (`ta`) or operand B (`tb`).
    pub side: OperandSide,
    /// Solid index of the selected operand (`a` or `b`).
    pub operand_solid: u32,
}

/// One step in a recorded `MakeUnique` edit (used for GDML & ROOT write-back).
#[derive(Clone)]
pub struct UniqueStepRecord {
    pub mother: String,
    pub physvol_index: usize,
    pub node: String,
    pub copy: i64,
}

/// An undoable geometry edit (interleaved with scene [`Edit`]s in [`Document`]).
#[derive(Clone)]
pub enum GeomEdit {
    MovePlacement {
        placement: u32,
        mother_name: String,
        physvol_index: usize,
        node_name: String,
        copy_number: i64,
        before: Box<Affine>,
        after: Box<Affine>,
    },
    MakeUnique {
        before_g: Arc<Geometry>,
        after_g: Arc<Geometry>,
        before_path: Vec<u32>,
        after_path: Vec<u32>,
        before_hiding: Box<talaia_scene::Hiding>,
        after_hiding: Box<talaia_scene::Hiding>,
        steps: Vec<UniqueStepRecord>,
        cloned: Vec<(String, String)>,
        cloned_solid: Option<(String, String)>,
        solid_owner: Option<String>,
    },
    EditSolid {
        solid: u32,
        solid_name: String,
        before: Box<Solid>,
        after: Box<Solid>,
    },
    /// Atomic solid-parameter + optional compensating placement shift (Alt-drag face edit
    /// or one-sided parameter-shrinking suggestion).
    EditFace {
        solid: u32,
        solid_name: String,
        before_solid: Box<Solid>,
        after_solid: Box<Solid>,
        placement: Option<u32>,
        mother_name: String,
        physvol_index: usize,
        node_name: String,
        copy_number: i64,
        before_tf: Option<Box<Affine>>,
        after_tf: Option<Box<Affine>>,
    },
}

enum UndoEntry {
    Scene,
    Geom(Box<GeomEdit>, String),
}

#[derive(Default)]
struct DraftSlot {
    target: Option<Affine>,
    commit: bool,
    cancel: bool,
}

enum DraftMsg {
    Step {
        g: Arc<Geometry>,
        patch: DraftPatch,
        transform: Affine,
    },
    Committed {
        g: Arc<Geometry>,
        patch: Option<DraftPatch>,
        transform: Affine,
    },
    Reverted {
        patch: DraftPatch,
    },
}

/// Active background live-drag session owning a [`PlacementDraft`].
struct DraftSession {
    placement: u32,
    original_g: Arc<Geometry>,
    original_tf: Affine,
    latest_tf: Affine,
    slot: Arc<(Mutex<DraftSlot>, Condvar)>,
    rx: mpsc::Receiver<DraftMsg>,
}

impl DraftSession {
    fn start(g: Arc<Geometry>, placement: u32, ctx: egui::Context) -> DraftSession {
        let original_tf = g.placements[placement as usize].transform;
        let slot = Arc::new((Mutex::new(DraftSlot::default()), Condvar::new()));
        let s = slot.clone();
        let (tx, rx) = mpsc::channel();
        let g_bg = g.clone();
        std::thread::Builder::new()
            .name("talaia-draft".into())
            .spawn(move || {
                let mut draft = PlacementDraft::begin(&g_bg, placement);
                let mut cur_tf = original_tf;
                loop {
                    let (target, commit, cancel) = {
                        let (lock, cv) = &*s;
                        let mut st = lock.lock().expect("draft slot");
                        loop {
                            if st.cancel || st.commit || st.target.is_some() {
                                let t = st.target.take();
                                break (t, st.commit, st.cancel);
                            }
                            st = cv.wait(st).expect("draft slot");
                        }
                    };
                    if cancel {
                        let patch = draft.revert();
                        let _ = tx.send(DraftMsg::Reverted { patch });
                        ctx.request_repaint();
                        return;
                    }
                    let mut last_patch = None;
                    if let Some(tf) = target {
                        cur_tf = tf;
                        last_patch = Some(draft.set(tf));
                    }
                    if commit {
                        let g_final = Arc::new(draft.into_geometry());
                        let _ = tx.send(DraftMsg::Committed {
                            g: g_final,
                            patch: last_patch,
                            transform: cur_tf,
                        });
                        ctx.request_repaint();
                        return;
                    }
                    if let Some(patch) = last_patch {
                        let g_snap = Arc::new(draft.geometry().clone());
                        if tx
                            .send(DraftMsg::Step {
                                g: g_snap,
                                patch,
                                transform: cur_tf,
                            })
                            .is_err()
                        {
                            return;
                        }
                        ctx.request_repaint();
                    }
                }
            })
            .expect("draft thread");
        DraftSession {
            placement,
            original_g: g,
            original_tf,
            latest_tf: original_tf,
            slot,
            rx,
        }
    }

    fn set(&mut self, tf: Affine) {
        self.latest_tf = tf;
        let (lock, cv) = &*self.slot;
        lock.lock().expect("draft slot").target = Some(tf);
        cv.notify_one();
    }

    fn poll_steps(&mut self) -> Option<(Arc<Geometry>, DraftPatch, Affine)> {
        let mut latest = None;
        while let Ok(msg) = self.rx.try_recv() {
            if let DraftMsg::Step {
                g,
                patch,
                transform,
            } = msg
            {
                latest = Some((g, patch, transform));
            }
        }
        latest
    }

    fn commit(self) -> Option<(Arc<Geometry>, Option<DraftPatch>, Affine)> {
        {
            let (lock, cv) = &*self.slot;
            lock.lock().expect("draft slot").commit = true;
            cv.notify_one();
        }
        let mut last_step_patch = None;
        while let Ok(msg) = self.rx.recv() {
            match msg {
                DraftMsg::Step { patch, .. } => {
                    last_step_patch = Some(patch);
                }
                DraftMsg::Committed {
                    g,
                    patch,
                    transform,
                } => {
                    return Some((g, patch.or(last_step_patch), transform));
                }
                DraftMsg::Reverted { .. } => {}
            }
        }
        None
    }

    fn cancel(self) -> Option<DraftPatch> {
        {
            let (lock, cv) = &*self.slot;
            lock.lock().expect("draft slot").cancel = true;
            cv.notify_one();
        }
        while let Ok(msg) = self.rx.recv() {
            if let DraftMsg::Reverted { patch } = msg {
                return Some(patch);
            }
        }
        None
    }
}

#[derive(Default)]
struct SolidDraftSlot {
    target: Option<Solid>,
    commit: bool,
    cancel: bool,
}

enum SolidDraftMsg {
    Step {
        g: Arc<Geometry>,
        patch: SolidPatch,
        solid: Solid,
    },
    Committed {
        g: Arc<Geometry>,
        patch: Option<SolidPatch>,
        solid: Solid,
    },
    Reverted {
        patch: SolidPatch,
    },
}

/// Active background live-drag session owning a [`SolidDraft`].
struct SolidDraftSession {
    solid: u32,
    original_g: Arc<Geometry>,
    original_solid: Solid,
    latest_solid: Solid,
    slot: Arc<(Mutex<SolidDraftSlot>, Condvar)>,
    rx: mpsc::Receiver<SolidDraftMsg>,
}

impl SolidDraftSession {
    fn start(g: Arc<Geometry>, solid: u32, ctx: egui::Context) -> SolidDraftSession {
        let original_solid = g.solids[solid as usize].solid.clone();
        let slot = Arc::new((Mutex::new(SolidDraftSlot::default()), Condvar::new()));
        let s = slot.clone();
        let (tx, rx) = mpsc::channel();
        let g_bg = g.clone();
        let orig_bg = original_solid.clone();
        std::thread::Builder::new()
            .name("talaia-solid-draft".into())
            .spawn(move || {
                let mut draft = SolidDraft::begin(&g_bg, solid);
                let mut cur_solid = orig_bg;
                loop {
                    let (target, commit, cancel) = {
                        let (lock, cv) = &*s;
                        let mut st = lock.lock().expect("solid draft slot");
                        loop {
                            if st.cancel || st.commit || st.target.is_some() {
                                let t = st.target.take();
                                break (t, st.commit, st.cancel);
                            }
                            st = cv.wait(st).expect("solid draft slot");
                        }
                    };
                    if cancel {
                        if let Ok(patch) = draft.revert() {
                            let _ = tx.send(SolidDraftMsg::Reverted { patch });
                        }
                        ctx.request_repaint();
                        return;
                    }
                    let mut last_patch = None;
                    if let Some(val) = target
                        && let Ok(patch) = draft.set(val.clone())
                    {
                        cur_solid = val;
                        last_patch = Some(patch);
                    }
                    if commit {
                        let g_final = Arc::new(draft.into_geometry());
                        let _ = tx.send(SolidDraftMsg::Committed {
                            g: g_final,
                            patch: last_patch,
                            solid: cur_solid,
                        });
                        ctx.request_repaint();
                        return;
                    }
                    if let Some(patch) = last_patch {
                        let g_snap = Arc::new(draft.geometry().clone());
                        if tx
                            .send(SolidDraftMsg::Step {
                                g: g_snap,
                                patch,
                                solid: cur_solid.clone(),
                            })
                            .is_err()
                        {
                            return;
                        }
                        ctx.request_repaint();
                    }
                }
            })
            .expect("solid draft thread");
        SolidDraftSession {
            solid,
            original_g: g,
            original_solid: original_solid.clone(),
            latest_solid: original_solid,
            slot,
            rx,
        }
    }

    fn set(&mut self, val: Solid) {
        self.latest_solid = val.clone();
        let (lock, cv) = &*self.slot;
        lock.lock().expect("solid draft slot").target = Some(val);
        cv.notify_one();
    }

    fn poll_steps(&mut self) -> Option<(Arc<Geometry>, SolidPatch, Solid)> {
        let mut latest = None;
        while let Ok(msg) = self.rx.try_recv() {
            if let SolidDraftMsg::Step { g, patch, solid } = msg {
                latest = Some((g, patch, solid));
            }
        }
        latest
    }

    fn commit(self) -> Option<(Arc<Geometry>, Option<SolidPatch>, Solid)> {
        {
            let (lock, cv) = &*self.slot;
            lock.lock().expect("solid draft slot").commit = true;
            cv.notify_one();
        }
        let mut last_step_patch = None;
        while let Ok(msg) = self.rx.recv() {
            match msg {
                SolidDraftMsg::Step { patch, .. } => {
                    last_step_patch = Some(patch);
                }
                SolidDraftMsg::Committed { g, patch, solid } => {
                    return Some((g, patch.or(last_step_patch), solid));
                }
                SolidDraftMsg::Reverted { .. } => {}
            }
        }
        None
    }

    fn cancel(self) -> Option<SolidPatch> {
        {
            let (lock, cv) = &*self.slot;
            lock.lock().expect("solid draft slot").cancel = true;
            cv.notify_one();
        }
        while let Ok(msg) = self.rx.recv() {
            if let SolidDraftMsg::Reverted { patch } = msg {
                return Some(patch);
            }
        }
        None
    }
}

#[derive(Default)]
struct FaceDraftSlot {
    target: Option<(Solid, Option<Affine>)>,
    commit: bool,
    cancel: bool,
}

enum FaceDraftMsg {
    Step {
        g: Arc<Geometry>,
        patch: SolidPatch,
        solid: Solid,
        tf: Option<Affine>,
    },
    Committed {
        g: Arc<Geometry>,
        patch: Option<SolidPatch>,
        solid: Solid,
        tf: Option<Affine>,
    },
    Reverted {
        patch: SolidPatch,
    },
}

/// Active background live-drag session owning a [`FaceDraft`].
struct FaceDraftSession {
    solid: u32,
    placement: Option<u32>,
    original_g: Arc<Geometry>,
    original_solid: Solid,
    original_tf: Option<Affine>,
    latest_solid: Solid,
    latest_tf: Option<Affine>,
    slot: Arc<(Mutex<FaceDraftSlot>, Condvar)>,
    rx: mpsc::Receiver<FaceDraftMsg>,
}

impl FaceDraftSession {
    fn start(
        g: Arc<Geometry>,
        solid: u32,
        placement: Option<u32>,
        ctx: egui::Context,
    ) -> FaceDraftSession {
        let original_solid = g.solids[solid as usize].solid.clone();
        let original_tf = placement.map(|p| g.placements[p as usize].transform);
        let slot = Arc::new((Mutex::new(FaceDraftSlot::default()), Condvar::new()));
        let s = slot.clone();
        let (tx, rx) = mpsc::channel();
        let g_bg = g.clone();
        let orig_s = original_solid.clone();
        std::thread::Builder::new()
            .name("talaia-face-draft".into())
            .spawn(move || {
                let mut draft = FaceDraft::begin(&g_bg, solid, placement);
                let mut cur_solid = orig_s;
                let mut cur_tf = original_tf;
                loop {
                    let (target, commit, cancel) = {
                        let (lock, cv) = &*s;
                        let mut st = lock.lock().expect("face draft slot");
                        loop {
                            if st.cancel || st.commit || st.target.is_some() {
                                let t = st.target.take();
                                break (t, st.commit, st.cancel);
                            }
                            st = cv.wait(st).expect("face draft slot");
                        }
                    };
                    if cancel {
                        if let Ok(patch) = draft.revert() {
                            let _ = tx.send(FaceDraftMsg::Reverted { patch });
                        }
                        ctx.request_repaint();
                        return;
                    }
                    let mut last_patch = None;
                    if let Some((val, tf)) = target
                        && let Ok(patch) = draft.set(val.clone(), tf)
                    {
                        cur_solid = val;
                        if tf.is_some() {
                            cur_tf = tf;
                        }
                        last_patch = Some(patch);
                    }
                    if commit {
                        let g_final = Arc::new(draft.into_geometry());
                        let _ = tx.send(FaceDraftMsg::Committed {
                            g: g_final,
                            patch: last_patch,
                            solid: cur_solid,
                            tf: cur_tf,
                        });
                        ctx.request_repaint();
                        return;
                    }
                    if let Some(patch) = last_patch {
                        let g_snap = Arc::new(draft.geometry().clone());
                        if tx
                            .send(FaceDraftMsg::Step {
                                g: g_snap,
                                patch,
                                solid: cur_solid.clone(),
                                tf: cur_tf,
                            })
                            .is_err()
                        {
                            return;
                        }
                        ctx.request_repaint();
                    }
                }
            })
            .expect("face draft thread");
        FaceDraftSession {
            solid,
            placement,
            original_g: g,
            original_solid: original_solid.clone(),
            original_tf,
            latest_solid: original_solid,
            latest_tf: original_tf,
            slot,
            rx,
        }
    }

    fn set(&mut self, val: Solid, tf: Option<Affine>) {
        self.latest_solid = val.clone();
        if tf.is_some() {
            self.latest_tf = tf;
        }
        let (lock, cv) = &*self.slot;
        lock.lock().expect("face draft slot").target = Some((val, tf));
        cv.notify_one();
    }

    fn poll_steps(&mut self) -> Option<(Arc<Geometry>, SolidPatch, Solid, Option<Affine>)> {
        let mut latest = None;
        while let Ok(msg) = self.rx.try_recv() {
            if let FaceDraftMsg::Step {
                g,
                patch,
                solid,
                tf,
            } = msg
            {
                latest = Some((g, patch, solid, tf));
            }
        }
        latest
    }

    #[allow(clippy::type_complexity)]
    fn commit(self) -> Option<(Arc<Geometry>, Option<SolidPatch>, Solid, Option<Affine>)> {
        {
            let (lock, cv) = &*self.slot;
            lock.lock().expect("face draft slot").commit = true;
            cv.notify_one();
        }
        let mut last_step_patch = None;
        while let Ok(msg) = self.rx.recv() {
            match msg {
                FaceDraftMsg::Step { patch, .. } => {
                    last_step_patch = Some(patch);
                }
                FaceDraftMsg::Committed {
                    g,
                    patch,
                    solid,
                    tf,
                } => {
                    return Some((g, patch.or(last_step_patch), solid, tf));
                }
                FaceDraftMsg::Reverted { .. } => {}
            }
        }
        None
    }

    fn cancel(self) -> Option<SolidPatch> {
        {
            let (lock, cv) = &*self.slot;
            lock.lock().expect("face draft slot").cancel = true;
            cv.notify_one();
        }
        while let Ok(msg) = self.rx.recv() {
            if let FaceDraftMsg::Reverted { patch } = msg {
                return Some(patch);
            }
        }
        None
    }
}

pub struct Document {
    pub path: PathBuf,
    pub reader: Reader,
    /// Where `File → Save view` (`Ctrl+S`) writes (`--state` or `<path>.view.json`).
    pub state_path: PathBuf,
    pub g: Arc<Geometry>,
    /// Snapshot of `g` at open and after each successful save (for Discard).
    saved_g: Arc<Geometry>,
    /// Number of `UndoEntry::Geom` entries in `undo_order` at the last save; `None` if
    /// the user undid past the saved point and made a new geometry edit.
    saved_geom_len: Option<usize>,
    /// Snapshot of active geometry edits at the last save (restored on Discard).
    saved_geom_edits: Vec<(GeomEdit, String)>,
    /// Original GDML source text read before the first GDML save.
    base_gdml_source: Option<String>,
    pub notices: Vec<String>,
    /// Maximum hierarchy depth of the geometry (for the Level selector).
    pub max_depth: u32,
    /// What views frame: the box around the world's daughters.
    pub region: Aabb,
    /// Cached world bounding box of the currently active `isolate` rule, if any.
    pub isolated_box: Option<Aabb>,
    pub scene: Scene,
    /// Views saved by name (persisted in the view file, not undoable).
    pub views: Vec<SavedView>,
    /// Cached location/summary for each `scene.pins[i]` (populated off the UI thread).
    pub pin_info: Vec<Option<PinInfo>>,
    pin_worker: Latest<Vec<PinInfo>>,
    pub compiled_hiding: Arc<CompiledHiding>,
    pub history: History,
    undo_order: Vec<UndoEntry>,
    redo_order: Vec<UndoEntry>,
    draft: Option<DraftSession>,
    solid_draft: Option<SolidDraftSession>,
    face_draft: Option<FaceDraftSession>,
    /// Shown when the user Alt-drags a placement-shifting face on a shared volume/solid.
    pub shared_face_prompt: Option<String>,
    /// Selected operand inside a `Solid::Boolean` for inspector / 3D gizmo editing.
    pub edit_operand: Option<OperandTarget>,
    pub gizmo_frame: GizmoFrame,
    backend_choice: BackendChoice,
    adapter: Option<wgpu::Adapter>,
    render_state: Option<egui_wgpu::RenderState>,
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
    gpu_fallback_reason: Option<String>,
    /// Show cut outlines and handles in the 3D view (selected cut is always shown).
    pub show_cuts: bool,
    /// Show moveable bottom-left XYZ triad in the 3D view (default on).
    pub show_axes_3d: bool,
    /// Show moveable bottom-left 3D XYZ triad in the 2D slice view (default on).
    pub show_axes_slice: bool,
    /// Bottom-left offset (points) of the moveable XYZ triad in the 3D view.
    pub axes_offset_3d: egui::Vec2,
    /// Bottom-left offset (points) of the moveable XYZ triad in the 2D slice view.
    pub axes_offset_slice: egui::Vec2,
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
    /// Depth (mm along view forward) snapshotted at the start of a 3D pan drag so the
    /// grabbed surface follows the cursor 1:1.
    pub pan_depth: Option<f64>,
    /// Last completed overlap/protrusion check, if any.
    pub check_run: Option<CheckRun>,
    check_task: Option<Task<Result<Option<CheckRun>, String>>>,
    /// Live local check & overlap-breaking suggestions for the picked/edited placement.
    pub local_check: Option<LocalCheck>,
    pub local_fixes: Vec<FixSuggestion>,
    pub local_solid_fixes: Vec<SolidFixSuggestion>,
    #[allow(clippy::type_complexity)]
    local_check_worker: Latest<(LocalCheck, Vec<FixSuggestion>, Vec<SolidFixSuggestion>)>,
    mother_recheck_worker: Latest<MotherRecheck>,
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
    /// Snapped slice face `(point, outward_normal, label)` under the cursor while Alt is held.
    pub face_slice_hover: Option<(Vec3, Vec3, String)>,
    ruler_worker: Latest<Result<Ruler, String>>,
    ruler_anchor_worker: Latest<Option<Vec3>>,
    ruler_probe_worker: Latest<Option<(Vec3, Vec3)>>,
    face_slice_probe_worker: Latest<Option<(Vec3, Vec3, String)>>,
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
        reader: Reader,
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
        let gpu = match (choice, render_state.as_ref(), adapter.as_ref()) {
            (BackendChoice::Cpu, _, _) => None,
            (c, Some(rs), _) => {
                let g = g.clone();
                let rs = rs.clone();
                Some(Task::spawn("gpu-upload", Some(ctx.clone()), move |_, send| {
                    send(backend::prepare_gpu_shared(&g, &rs, c == BackendChoice::Gpu));
                }))
            }
            (c, None, Some(a)) => {
                let g = g.clone();
                let a = a.clone();
                Some(Task::spawn("gpu-upload", Some(ctx.clone()), move |_, send| {
                    send(backend::prepare_gpu(&g, &a, c == BackendChoice::Gpu));
                }))
            }
            (_, None, None) => {
                messages.push("no GPU adapter: tracing on the CPU".into());
                None
            }
        };
        let state_path = state::default_state_path(&path);
        let saved_g = g.clone();
        Document {
            path,
            reader,
            state_path,
            view3d: View3d::new(
                g.clone(),
                looks.clone(),
                cpu,
                Some(ctx.clone()),
                render_state.clone(),
                choice,
            ),
            slice: SliceView::new(g.clone(), looks, region, ctx.clone()),
            orbit: Orbit::fit(&region, 1.5),
            max_depth,
            region,
            isolated_box: None,
            saved_g,
            saved_geom_len: Some(0),
            saved_geom_edits: Vec::new(),
            base_gdml_source: None,
            notices,
            scene: Scene::default(),
            views: Vec::new(),
            pin_info: Vec::new(),
            pin_worker: Latest::new("pins", Some(ctx.clone())),
            compiled_hiding,
            history: History::default(),
            undo_order: Vec::new(),
            redo_order: Vec::new(),
            draft: None,
            solid_draft: None,
            face_draft: None,
            shared_face_prompt: None,
            edit_operand: None,
            gizmo_frame: GizmoFrame::Mother,
            backend_choice: choice,
            adapter,
            render_state,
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
            gpu_fallback_reason: None,
            show_cuts: true,
            show_axes_3d: true,
            show_axes_slice: true,
            axes_offset_3d: egui::vec2(10.0, 10.0),
            axes_offset_slice: egui::vec2(10.0, 10.0),
            slice_in_3d: false,
            slice_moving: false,
            cut_at_slice: false,
            cut_selected: None,
            slice_selected: false,
            view3d_height: 600.0,
            drag_pivot: None,
            pan_depth: None,
            check_run: None,
            check_task: None,
            local_check: None,
            local_fixes: Vec::new(),
            local_solid_fixes: Vec::new(),
            local_check_worker: Latest::new("local-check", Some(ctx.clone())),
            mother_recheck_worker: Latest::new("mother-recheck", Some(ctx.clone())),
            problems_on_top: false,
            tool: Tool::Select,
            ruler_mode: RulerMode::TwoPoints,
            ruler_stop_at_air: true,
            ruler: None,
            ruler_anchor: None,
            ruler_note: None,
            ruler_slice_hover: None,
            face_slice_hover: None,
            ruler_worker: Latest::new("ruler", Some(ctx.clone())),
            ruler_anchor_worker: Latest::new("ruler-anchor", Some(ctx.clone())),
            ruler_probe_worker: Latest::new("ruler-probe", Some(ctx.clone())),
            face_slice_probe_worker: Latest::new("face-slice-probe", Some(ctx.clone())),
            messages,
            fit_pending: true,
            frame_box_pending: None,
            ctx: ctx.clone(),
            g,
        }
    }

    /// Take what landed: the GPU copy, picks, framing boxes.
    pub fn poll(&mut self, ctx: &egui::Context) {
        if let Some(d) = &mut self.draft
            && let Some((g, patch, _)) = d.poll_steps()
        {
            self.apply_live_geometry(g, Some(GpuPatch::Placement(patch)), true);
        }
        if let Some(d) = &mut self.solid_draft
            && let Some((g, patch, _)) = d.poll_steps()
        {
            self.apply_live_geometry(
                g,
                Some(GpuPatch::Solid {
                    patch,
                    commit: false,
                }),
                true,
            );
        }
        if let Some(d) = &mut self.face_draft
            && let Some((g, patch, _, _)) = d.poll_steps()
        {
            self.apply_live_geometry(
                g,
                Some(GpuPatch::Solid {
                    patch,
                    commit: false,
                }),
                true,
            );
        }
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
                Why::Click => {
                    self.picked = done.picked;
                    self.refresh_local_check(true);
                }
            }
        }
        if let Some((chk, fixes, solid_fixes)) = self.local_check_worker.latest() {
            let current_p = self
                .picked
                .as_ref()
                .and_then(|pk| pk.edit_path().last().copied());
            if current_p == Some(chk.placement) {
                self.local_check = Some(chk);
                self.local_fixes = fixes;
                self.local_solid_fixes = solid_fixes;
            }
        }
        if let Some(m) = self.mother_recheck_worker.latest()
            && let Some(run) = &mut self.check_run
        {
            splice_mother_check(run, m);
        }
        if let Some(boxed) = self.framer.latest() {
            match boxed {
                Some(b) => {
                    if self.scene.hiding.isolate.is_some() {
                        self.isolated_box = Some(b);
                    }
                    self.frame_box_pending = Some(b);
                }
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
        if let Some(probed) = self.face_slice_probe_worker.latest() {
            self.face_slice_hover = probed;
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
            self.undo_order.push(UndoEntry::Scene);
            self.redo_order.clear();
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

    pub fn undo_name(&self) -> Option<&str> {
        match self.undo_order.last()? {
            UndoEntry::Scene => self.history.undo_name(),
            UndoEntry::Geom(_, name) => Some(name.as_str()),
        }
    }

    pub fn redo_name(&self) -> Option<&str> {
        match self.redo_order.last()? {
            UndoEntry::Scene => self.history.redo_name(),
            UndoEntry::Geom(_, name) => Some(name.as_str()),
        }
    }

    pub fn undo(&mut self) {
        if self.draft.is_some() {
            self.cancel_placement_drag();
            return;
        }
        let Some(entry) = self.undo_order.pop() else {
            return;
        };
        match entry {
            UndoEntry::Scene => {
                let old_hiding = self.scene.hiding.clone();
                let old_cuts = (self.scene.cuts.clone(), self.scene.cuts_off.clone());
                let old_pin_pts: Vec<Vec3> = self.scene.pins.iter().map(|p| p.point).collect();
                if let Some(n) = self.history.undo(&mut self.scene) {
                    self.redo_order.push(UndoEntry::Scene);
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
            UndoEntry::Geom(edit, name) => {
                self.apply_geom_edit(&edit, false);
                self.messages.push(format!("undid {name}"));
                self.redo_order.push(UndoEntry::Geom(edit, name));
            }
        }
    }

    pub fn redo(&mut self) {
        if self.draft.is_some() {
            return;
        }
        let Some(entry) = self.redo_order.pop() else {
            return;
        };
        match entry {
            UndoEntry::Scene => {
                let old_hiding = self.scene.hiding.clone();
                let old_cuts = (self.scene.cuts.clone(), self.scene.cuts_off.clone());
                let old_pin_pts: Vec<Vec3> = self.scene.pins.iter().map(|p| p.point).collect();
                if let Some(n) = self.history.redo(&mut self.scene) {
                    self.undo_order.push(UndoEntry::Scene);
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
            UndoEntry::Geom(edit, name) => {
                self.apply_geom_edit(&edit, true);
                self.messages.push(format!("redid {name}"));
                self.undo_order.push(UndoEntry::Geom(edit, name));
            }
        }
    }

    /// Whether a live placement drag is currently in flight.
    pub fn is_dragging_placement(&self) -> bool {
        self.draft.is_some()
    }

    /// Whether a live solid-parameter drag is currently in flight.
    pub fn is_dragging_solid(&self) -> bool {
        self.solid_draft.is_some()
    }

    /// Whether a live Alt-drag face edit is currently in flight.
    pub fn is_dragging_face(&self) -> bool {
        self.face_draft.is_some()
    }

    /// Begin a live-drag draft for placement `p`.
    pub fn begin_placement_drag(&mut self, p: u32) {
        if self.draft.is_some() {
            self.cancel_placement_drag();
        }
        if self.solid_draft.is_some() {
            self.cancel_solid_drag();
        }
        if self.face_draft.is_some() {
            self.cancel_face_drag();
        }
        self.shared_face_prompt = None;
        if (p as usize) >= self.g.placements.len() {
            return;
        }
        self.draft = Some(DraftSession::start(self.g.clone(), p, self.ctx.clone()));
    }

    /// Update the active placement drag to `transform` (coalesced on the draft worker).
    pub fn step_placement_drag(&mut self, transform: Affine) {
        if let Some(d) = &mut self.draft {
            d.set(transform);
        }
    }

    /// Commit the active placement drag as one undoable edit.
    pub fn commit_placement_drag(&mut self) {
        let Some(d) = self.draft.take() else {
            return;
        };
        let p = d.placement;
        let before = d.original_tf;
        let orig_g = d.original_g.clone();
        if d.latest_tf == before {
            if let Some(patch) = d.cancel() {
                self.apply_live_geometry(orig_g, Some(GpuPatch::Placement(patch)), false);
            }
            return;
        }
        if let Some((g_final, patch, after)) = d.commit() {
            self.apply_live_geometry(g_final, patch.map(GpuPatch::Placement), false);
            let pname = short_name(&self.g.placements[p as usize].name).to_string();
            let name = format!("move {pname}");
            let (mother_name, physvol_index, node_name, copy_number) =
                placement_mother_info(&self.g, p);
            self.push_geom_edit(
                GeomEdit::MovePlacement {
                    placement: p,
                    mother_name,
                    physvol_index,
                    node_name,
                    copy_number,
                    before: Box::new(before),
                    after: Box::new(after),
                },
                name,
            );
            self.refresh_mother_for_placement(p);
        }
    }

    /// Cancel the active placement drag and restore the original geometry & GPU octrees.
    pub fn cancel_placement_drag(&mut self) {
        let Some(d) = self.draft.take() else {
            return;
        };
        let orig_g = d.original_g.clone();
        if let Some(patch) = d.cancel() {
            self.apply_live_geometry(orig_g, Some(GpuPatch::Placement(patch)), false);
        }
    }

    /// Begin a live-drag draft editing solid `solid`.
    pub fn begin_solid_drag(&mut self, solid: u32) {
        if self.draft.is_some() {
            self.cancel_placement_drag();
        }
        if self.solid_draft.is_some() {
            self.cancel_solid_drag();
        }
        if (solid as usize) >= self.g.solids.len() {
            return;
        }
        self.solid_draft = Some(SolidDraftSession::start(
            self.g.clone(),
            solid,
            self.ctx.clone(),
        ));
    }

    /// Update the active solid drag to `value` (coalesced on the solid draft worker).
    pub fn step_solid_drag(&mut self, value: Solid) {
        if let Some(d) = &mut self.solid_draft {
            d.set(value);
        }
    }

    /// Commit the active solid drag as one undoable edit.
    pub fn commit_solid_drag(&mut self) {
        let Some(d) = self.solid_draft.take() else {
            return;
        };
        let s = d.solid;
        let before = d.original_solid.clone();
        let orig_g = d.original_g.clone();
        if d.latest_solid == before {
            if let Some(patch) = d.cancel() {
                self.apply_live_geometry(
                    orig_g,
                    Some(GpuPatch::Solid {
                        patch,
                        commit: false,
                    }),
                    false,
                );
            }
            return;
        }
        if let Some((g_final, patch, after)) = d.commit() {
            let gp = patch.map(|patch| GpuPatch::Solid {
                patch,
                commit: true,
            });
            self.apply_live_geometry(g_final, gp, false);
            let sname = self.g.solids[s as usize].name.clone();
            let name = format!("edit {}", short_name(&sname));
            self.push_geom_edit(
                GeomEdit::EditSolid {
                    solid: s,
                    solid_name: sname,
                    before: Box::new(before),
                    after: Box::new(after),
                },
                name,
            );
            if let Some(p) = self
                .picked
                .as_ref()
                .and_then(|pk| pk.edit_path().last().copied())
            {
                self.refresh_mother_for_placement(p);
            }
        }
    }

    /// Cancel the active solid drag and restore the original geometry & GPU octrees.
    pub fn cancel_solid_drag(&mut self) {
        let Some(d) = self.solid_draft.take() else {
            return;
        };
        let orig_g = d.original_g.clone();
        if let Some(patch) = d.cancel() {
            self.apply_live_geometry(
                orig_g,
                Some(GpuPatch::Solid {
                    patch,
                    commit: false,
                }),
                false,
            );
        }
    }

    /// Begin a live Alt-drag face edit on `solid` (and optionally `placement`).
    pub fn begin_face_drag(&mut self, solid: u32, placement: Option<u32>) {
        if self.draft.is_some() {
            self.cancel_placement_drag();
        }
        if self.solid_draft.is_some() {
            self.cancel_solid_drag();
        }
        if self.face_draft.is_some() {
            self.cancel_face_drag();
        }
        self.shared_face_prompt = None;
        if (solid as usize) >= self.g.solids.len() {
            return;
        }
        if let Some(p) = placement
            && (p as usize) >= self.g.placements.len()
        {
            return;
        }
        self.face_draft = Some(FaceDraftSession::start(
            self.g.clone(),
            solid,
            placement,
            self.ctx.clone(),
        ));
    }

    /// Update the active face drag to `(value, placement_tf)`.
    pub fn step_face_drag(&mut self, value: Solid, placement_tf: Option<Affine>) {
        if let Some(d) = &mut self.face_draft {
            d.set(value, placement_tf);
        }
    }

    /// Commit the active face drag as one atomic undoable edit.
    pub fn commit_face_drag(&mut self, label: Option<String>) {
        let Some(d) = self.face_draft.take() else {
            return;
        };
        let s = d.solid;
        let p_opt = d.placement;
        let before_solid = d.original_solid.clone();
        let before_tf = d.original_tf;
        let unchanged = d.latest_solid == before_solid && d.latest_tf == before_tf;
        if unchanged {
            let orig_g = d.original_g.clone();
            if let Some(patch) = d.cancel() {
                self.apply_live_geometry(
                    orig_g,
                    Some(GpuPatch::Solid {
                        patch,
                        commit: false,
                    }),
                    false,
                );
            }
            return;
        }
        if let Some((g_final, patch, after_solid, after_tf)) = d.commit() {
            let gp = patch.map(|patch| GpuPatch::Solid {
                patch,
                commit: true,
            });
            self.apply_live_geometry(g_final, gp, false);
            let sname = self.g.solids[s as usize].name.clone();
            let (mother_name, physvol_index, node_name, copy_number) = p_opt
                .map(|p| placement_mother_info(&self.g, p))
                .unwrap_or_else(|| (String::new(), 0, String::new(), 0));
            let name = label.unwrap_or_else(|| format!("resize {}", short_name(&sname)));
            self.push_geom_edit(
                GeomEdit::EditFace {
                    solid: s,
                    solid_name: sname,
                    before_solid: Box::new(before_solid),
                    after_solid: Box::new(after_solid),
                    placement: p_opt,
                    mother_name,
                    physvol_index,
                    node_name,
                    copy_number,
                    before_tf: before_tf.map(Box::new),
                    after_tf: after_tf.map(Box::new),
                },
                name,
            );
            if let Some(p) = p_opt.or_else(|| {
                self.picked
                    .as_ref()
                    .and_then(|pk| pk.edit_path().last().copied())
            }) {
                self.refresh_mother_for_placement(p);
            }
        }
    }

    /// Cancel the active face drag and restore the original geometry & GPU octrees.
    pub fn cancel_face_drag(&mut self) {
        let Some(d) = self.face_draft.take() else {
            return;
        };
        let orig_g = d.original_g.clone();
        if let Some(patch) = d.cancel() {
            self.apply_live_geometry(
                orig_g,
                Some(GpuPatch::Solid {
                    patch,
                    commit: false,
                }),
                false,
            );
        }
    }

    /// Apply a discrete atomic face edit (solid parameter + optional compensating
    /// placement transform), e.g. from a one-click parameter-shrinking suggestion.
    pub fn apply_face_edit(
        &mut self,
        solid: u32,
        value: Solid,
        placement: Option<(u32, Affine)>,
        label: String,
    ) {
        if (solid as usize) >= self.g.solids.len() {
            return;
        }
        let before_solid = self.g.solids[solid as usize].solid.clone();
        let p_opt = placement.map(|(p, _)| p);
        let before_tf = p_opt.map(|p| self.g.placements[p as usize].transform);
        let after_tf = placement.map(|(_, tf)| tf);
        if before_solid == value && before_tf == after_tf {
            return;
        }
        let mut draft = FaceDraft::begin(&self.g, solid, p_opt);
        let patch = match draft.set(value.clone(), after_tf) {
            Ok(p) => p,
            Err(why) => {
                self.messages.push(format!("invalid solid edit: {why}"));
                return;
            }
        };
        let new_g = Arc::new(draft.into_geometry());
        self.apply_live_geometry(
            new_g,
            Some(GpuPatch::Solid {
                patch,
                commit: true,
            }),
            false,
        );
        let sname = self.g.solids[solid as usize].name.clone();
        let (mother_name, physvol_index, node_name, copy_number) = p_opt
            .map(|p| placement_mother_info(&self.g, p))
            .unwrap_or_else(|| (String::new(), 0, String::new(), 0));
        self.push_geom_edit(
            GeomEdit::EditFace {
                solid,
                solid_name: sname,
                before_solid: Box::new(before_solid),
                after_solid: Box::new(value),
                placement: p_opt,
                mother_name,
                physvol_index,
                node_name,
                copy_number,
                before_tf: before_tf.map(Box::new),
                after_tf: after_tf.map(Box::new),
            },
            label,
        );
        if let Some(p) = p_opt.or_else(|| {
            self.picked
                .as_ref()
                .and_then(|pk| pk.edit_path().last().copied())
        }) {
            self.refresh_mother_for_placement(p);
        }
    }

    /// Apply a single discrete solid parameter edit (e.g. typed in the inspector).
    pub fn set_solid(&mut self, solid: u32, value: Solid) {
        if (solid as usize) >= self.g.solids.len() {
            return;
        }
        let before = self.g.solids[solid as usize].solid.clone();
        if before == value {
            return;
        }
        let mut draft = SolidDraft::begin(&self.g, solid);
        let patch = match draft.set(value.clone()) {
            Ok(p) => p,
            Err(why) => {
                self.messages.push(format!("invalid solid parameter: {why}"));
                return;
            }
        };
        let new_g = Arc::new(draft.into_geometry());
        self.apply_live_geometry(
            new_g,
            Some(GpuPatch::Solid {
                patch,
                commit: true,
            }),
            false,
        );
        let sname = self.g.solids[solid as usize].name.clone();
        let name = format!("edit {}", short_name(&sname));
        self.push_geom_edit(
            GeomEdit::EditSolid {
                solid,
                solid_name: sname,
                before: Box::new(before),
                after: Box::new(value),
            },
            name,
        );
        if let Some(p) = self
            .picked
            .as_ref()
            .and_then(|pk| pk.edit_path().last().copied())
        {
            self.refresh_mother_for_placement(p);
        }
    }

    /// Apply a single discrete placement transform edit (e.g. typed in the inspector).
    pub fn set_placement_transform(&mut self, p: u32, transform: Affine) {
        if (p as usize) >= self.g.placements.len() {
            return;
        }
        let before = self.g.placements[p as usize].transform;
        if before == transform {
            return;
        }
        let mut draft = PlacementDraft::begin(&self.g, p);
        let patch = draft.set(transform);
        let new_g = Arc::new(draft.into_geometry());
        self.apply_live_geometry(new_g, Some(GpuPatch::Placement(patch)), false);
        let pname = short_name(&self.g.placements[p as usize].name).to_string();
        let name = format!("move {pname}");
        let (mother_name, physvol_index, node_name, copy_number) =
            placement_mother_info(&self.g, p);
        self.push_geom_edit(
            GeomEdit::MovePlacement {
                placement: p,
                mother_name,
                physvol_index,
                node_name,
                copy_number,
                before: Box::new(before),
                after: Box::new(transform),
            },
            name,
        );
        self.refresh_mother_for_placement(p);
    }

    /// Clone the minimal chain of shared mother volumes along the picked placement path
    /// so editing the picked placement affects only 1 physical instance.
    pub fn make_unique_picked(&mut self) {
        if self.draft.is_some() {
            self.cancel_placement_drag();
        }
        let Some(pk) = &self.picked else {
            return;
        };
        let before_path = pk.edit_path();
        let before_g = self.g.clone();
        match self.g.make_unique_along(&before_path) {
            Ok(Some(mu)) => {
                let after_g = Arc::new(mu.geometry);
                let after_path = mu.new_path;
                let steps = make_unique_steps(&before_g, &before_path, mu.cloned.len());
                let cloned = mu.cloned;
                let desc = if cloned.is_empty() {
                    "make unique".to_string()
                } else {
                    let names: Vec<&str> =
                        cloned.iter().map(|(_, n)| short_name(n)).collect();
                    format!("make unique ({})", names.join(", "))
                };
                let before_hiding = Box::new(self.scene.hiding.clone());
                if let Some(iso) = &mut self.scene.hiding.isolate {
                    rewrite_rule_for_clones(iso, &cloned, None);
                }
                let after_hiding = Box::new(self.scene.hiding.clone());
                self.swap_geometry_full(after_g.clone(), Some(&after_path));
                self.messages.push(desc.clone());
                self.push_geom_edit(
                    GeomEdit::MakeUnique {
                        before_g,
                        after_g,
                        before_path,
                        after_path,
                        before_hiding,
                        after_hiding,
                        steps,
                        cloned,
                        cloned_solid: None,
                        solid_owner: None,
                    },
                    desc,
                );
            }
            Ok(None) => {
                self.messages
                    .push("this placement already affects only 1 instance".into());
            }
            Err(why) => {
                self.messages.push(format!("make unique failed: {why}"));
            }
        }
    }

    /// Clone the minimal chain of shared volumes (including the picked volume itself) and
    /// its solid so editing the solid affects only this single physical instance.
    pub fn make_unique_solid_picked(&mut self) {
        if self.draft.is_some() {
            self.cancel_placement_drag();
        }
        if self.solid_draft.is_some() {
            self.cancel_solid_drag();
        }
        if self.face_draft.is_some() {
            self.cancel_face_drag();
        }
        self.shared_face_prompt = None;
        let Some(pk) = &self.picked else {
            return;
        };
        let before_path = pk.edit_path();
        let before_g = self.g.clone();
        match self.g.make_unique_solid_along(&before_path) {
            Ok(Some(mu)) => {
                let after_g = Arc::new(mu.geometry);
                let after_path = mu.new_path;
                let steps = make_unique_solid_steps(&before_g, &before_path, mu.cloned.len());
                let cloned = mu.cloned;
                let cloned_solid = mu.cloned_solid;
                let solid_owner = if cloned.is_empty() {
                    let target_v = before_path
                        .last()
                        .map(|&p| before_g.placements[p as usize].volume)
                        .unwrap_or(before_g.world);
                    Some(before_g.volumes[target_v as usize].name.clone())
                } else {
                    None
                };
                let mut parts: Vec<String> = cloned
                    .iter()
                    .map(|(_, n)| short_name(n).to_string())
                    .collect();
                if let Some((_, ns)) = &cloned_solid {
                    parts.push(short_name(ns).to_string());
                }
                let desc = if parts.is_empty() {
                    "make solid unique".to_string()
                } else {
                    format!("make unique ({})", parts.join(", "))
                };
                let before_hiding = Box::new(self.scene.hiding.clone());
                if let Some(iso) = &mut self.scene.hiding.isolate {
                    rewrite_rule_for_clones(iso, &cloned, cloned_solid.as_ref());
                }
                let after_hiding = Box::new(self.scene.hiding.clone());
                self.swap_geometry_full(after_g.clone(), Some(&after_path));
                self.messages.push(desc.clone());
                self.push_geom_edit(
                    GeomEdit::MakeUnique {
                        before_g,
                        after_g,
                        before_path,
                        after_path,
                        before_hiding,
                        after_hiding,
                        steps,
                        cloned,
                        cloned_solid,
                        solid_owner,
                    },
                    desc,
                );
            }
            Ok(None) => {
                self.messages
                    .push("this solid already affects only 1 instance".into());
            }
            Err(why) => {
                self.messages.push(format!("make unique failed: {why}"));
            }
        }
    }

    fn push_geom_edit(&mut self, edit: GeomEdit, name: String) {
        let cur_geom_len = self.active_geom_len();
        if self.saved_geom_len.is_some_and(|s| s > cur_geom_len) {
            self.saved_geom_len = None;
        }
        self.history.clear_redo();
        self.redo_order.clear();
        self.undo_order.push(UndoEntry::Geom(Box::new(edit), name));
    }

    fn active_geom_len(&self) -> usize {
        self.undo_order
            .iter()
            .filter(|e| matches!(e, UndoEntry::Geom(_, _)))
            .count()
    }

    /// Whether there are unsaved geometry edits relative to the last saved state.
    pub fn is_dirty(&self) -> bool {
        self.unsaved_edit_count() > 0
    }

    /// Number of unsaved geometry edits relative to the last saved state.
    pub fn unsaved_edit_count(&self) -> usize {
        let cur = self.active_geom_len();
        match self.saved_geom_len {
            Some(saved) => cur.abs_diff(saved),
            None => cur.max(1),
        }
    }

    /// Default path for saving geometry edits (`self.path` for GDML; `<stem>.edits.json`
    /// next to `self.path` for ROOT).
    pub fn default_save_path(&self) -> PathBuf {
        match self.reader {
            Reader::Gdml => self.path.clone(),
            Reader::Root => {
                let name = self
                    .path
                    .file_name()
                    .and_then(|n| n.to_str())
                    .unwrap_or("geometry");
                let stem = name
                    .strip_suffix(".talaia.json")
                    .or_else(|| name.strip_suffix(".root"))
                    .or_else(|| name.strip_suffix(".json"))
                    .unwrap_or(name);
                self.path.with_file_name(format!("{stem}.edits.json"))
            }
            Reader::Tripoli => self.path.clone(),
        }
    }

    /// Write active geometry edits to disk (`dest` or [`Self::default_save_path`]).
    pub fn save_geometry(&mut self, dest: Option<PathBuf>) -> Result<PathBuf, String> {
        if self.draft.is_some() {
            self.commit_placement_drag();
        }
        if self.solid_draft.is_some() {
            self.commit_solid_drag();
        }
        if self.face_draft.is_some() {
            self.commit_face_drag(None);
        }
        let is_save_as = dest.is_some();
        let target = dest.unwrap_or_else(|| self.default_save_path());
        let active: Vec<&GeomEdit> = self
            .undo_order
            .iter()
            .filter_map(|e| match e {
                UndoEntry::Geom(g, _) => Some(g.as_ref()),
                UndoEntry::Scene => None,
            })
            .collect();

        match self.reader {
            Reader::Tripoli => {
                let mut tripoli_edits = Vec::with_capacity(active.len());
                for e in &active {
                    match e {
                        GeomEdit::MakeUnique { .. } => {
                            tripoli_edits.push(TripoliEdit::MakeUnique);
                        }
                        GeomEdit::MovePlacement {
                            mother_name,
                            copy_number,
                            after,
                            ..
                        } => {
                            tripoli_edits.push(TripoliEdit::SetPlacement {
                                mother: mother_name.clone(),
                                copy_number: *copy_number,
                                transform: **after,
                            });
                        }
                        GeomEdit::EditSolid {
                            solid_name, after, ..
                        } => {
                            tripoli_edits.push(TripoliEdit::SetSolid {
                                solid: solid_name.clone(),
                                value: (**after).clone(),
                            });
                        }
                        GeomEdit::EditFace {
                            solid_name,
                            after_solid,
                            placement,
                            mother_name,
                            copy_number,
                            after_tf,
                            ..
                        } => {
                            tripoli_edits.push(TripoliEdit::SetSolid {
                                solid: solid_name.clone(),
                                value: (**after_solid).clone(),
                            });
                            if placement.is_some()
                                && let Some(tf) = after_tf
                            {
                                tripoli_edits.push(TripoliEdit::SetPlacement {
                                    mother: mother_name.clone(),
                                    copy_number: *copy_number,
                                    transform: **tf,
                                });
                            }
                        }
                    }
                }
                let patched = tripoli_write::apply_edits_file(&self.path, &tripoli_edits)?;
                if is_save_as {
                    tripoli_write::save_as(&patched, &target)?;
                    self.path = target.clone();
                    self.messages
                        .push(format!("saved TRIPOLI-4 to {}", target.display()));
                } else {
                    let written = tripoli_write::save_in_place(&patched, &self.path)?;
                    if written.len() == 1 {
                        self.messages
                            .push(format!("saved TRIPOLI-4 to {}", written[0].display()));
                    } else {
                        self.messages.push(format!(
                            "saved TRIPOLI-4 ({} files updated)",
                            written.len()
                        ));
                    }
                }
                // Rebuild Geometry from the patched .t4 so SMASH holes and placements sync immediately.
                let t4_doc = talaia_scene::tripoli::read_file(&target)?;
                let (rebuilt, _notices) =
                    talaia_scene::tripoli::build_against(&t4_doc, Some(&self.saved_g))?;
                let rebuilt = Arc::new(rebuilt);
                self.picked = None;
                self.hovered = None;
                self.swap_geometry_full(rebuilt.clone(), None);
                self.saved_g = rebuilt;
                self.undo_order.retain(|e| matches!(e, UndoEntry::Scene));
                self.redo_order.retain(|e| matches!(e, UndoEntry::Scene));
            }
            Reader::Gdml => {
                if self.base_gdml_source.is_none() {
                    let src = std::fs::read_to_string(&self.path)
                        .map_err(|e| format!("{}: {e}", self.path.display()))?;
                    self.base_gdml_source = Some(src);
                }
                let base = self.base_gdml_source.as_deref().unwrap();
                let mut gdml_edits = Vec::with_capacity(active.len());
                for e in &active {
                    match e {
                        GeomEdit::MakeUnique {
                            steps,
                            cloned,
                            cloned_solid,
                            solid_owner,
                            ..
                        } => {
                            gdml_edits.push(GdmlEdit::MakeUnique {
                                steps: steps
                                    .iter()
                                    .map(|s| (s.mother.clone(), s.physvol_index))
                                    .collect(),
                                cloned: cloned.clone(),
                                cloned_solid: cloned_solid.clone(),
                                solid_owner: solid_owner.clone(),
                            });
                        }
                        GeomEdit::MovePlacement {
                            mother_name,
                            physvol_index,
                            after,
                            ..
                        } => {
                            gdml_edits.push(GdmlEdit::SetPlacement {
                                mother: mother_name.clone(),
                                physvol_index: *physvol_index,
                                transform: **after,
                            });
                        }
                        GeomEdit::EditSolid {
                            solid_name, after, ..
                        } => {
                            gdml_edits.push(GdmlEdit::SetSolid {
                                solid: solid_name.clone(),
                                value: (**after).clone(),
                            });
                        }
                        GeomEdit::EditFace {
                            solid_name,
                            after_solid,
                            placement,
                            mother_name,
                            physvol_index,
                            after_tf,
                            ..
                        } => {
                            gdml_edits.push(GdmlEdit::SetSolid {
                                solid: solid_name.clone(),
                                value: (**after_solid).clone(),
                            });
                            if placement.is_some()
                                && let Some(tf) = after_tf
                            {
                                gdml_edits.push(GdmlEdit::SetPlacement {
                                    mother: mother_name.clone(),
                                    physvol_index: *physvol_index,
                                    transform: **tf,
                                });
                            }
                        }
                    }
                }
                let patched = gdml_write::apply_edits(base, &gdml_edits)?;
                write_atomic(&target, &patched)?;
                self.path = target.clone();
                self.messages
                    .push(format!("saved GDML to {}", target.display()));
            }
            Reader::Root => {
                let mut root_edits = Vec::with_capacity(active.len());
                for e in &active {
                    match e {
                        GeomEdit::MakeUnique {
                            steps,
                            cloned,
                            cloned_solid,
                            solid_owner,
                            ..
                        } => {
                            root_edits.push(RootEdit::MakeUnique {
                                steps: steps
                                    .iter()
                                    .map(|s| UniqueStep {
                                        mother: s.mother.clone(),
                                        node: s.node.clone(),
                                        copy: s.copy,
                                    })
                                    .collect(),
                                cloned: cloned
                                    .iter()
                                    .map(|(from, to)| ClonedVolume {
                                        from: from.clone(),
                                        to: to.clone(),
                                    })
                                    .collect(),
                                cloned_solid: cloned_solid.as_ref().map(|(from, to)| ClonedSolid {
                                    from: from.clone(),
                                    to: to.clone(),
                                    owner: solid_owner.clone(),
                                }),
                            });
                        }
                        GeomEdit::MovePlacement {
                            mother_name,
                            node_name,
                            copy_number,
                            before,
                            after,
                            ..
                        } => {
                            root_edits.push(RootEdit::MovePlacement {
                                mother: mother_name.clone(),
                                node: node_name.clone(),
                                copy: *copy_number,
                                old_matrix: RootMatrix::from_affine(before),
                                new_matrix: RootMatrix::from_affine(after),
                            });
                        }
                        GeomEdit::EditSolid {
                            solid_name,
                            before,
                            after,
                            ..
                        } => {
                            root_edits.push(RootEdit::SetSolid {
                                solid: solid_name.clone(),
                                old_solid: RootSolid::from_solid(before)?,
                                new_solid: RootSolid::from_solid(after)?,
                            });
                        }
                        GeomEdit::EditFace {
                            solid_name,
                            before_solid,
                            after_solid,
                            placement,
                            mother_name,
                            node_name,
                            copy_number,
                            before_tf,
                            after_tf,
                            ..
                        } => {
                            root_edits.push(RootEdit::SetSolid {
                                solid: solid_name.clone(),
                                old_solid: RootSolid::from_solid(before_solid)?,
                                new_solid: RootSolid::from_solid(after_solid)?,
                            });
                            if placement.is_some()
                                && let (Some(btf), Some(atf)) = (before_tf, after_tf)
                            {
                                root_edits.push(RootEdit::MovePlacement {
                                    mother: mother_name.clone(),
                                    node: node_name.clone(),
                                    copy: *copy_number,
                                    old_matrix: RootMatrix::from_affine(btf),
                                    new_matrix: RootMatrix::from_affine(atf),
                                });
                            }
                        }
                    }
                }
                let source_name = self
                    .path
                    .file_name()
                    .map_or_else(|| self.path.display().to_string(), |n| {
                        n.to_string_lossy().into_owned()
                    });
                let edit_file = EditFile::new(source_name, &root_edits);
                let json = edit_file.to_json_pretty()?;
                write_atomic(&target, &json)?;
                self.messages.push(format!(
                    "saved ROOT edits to {} — apply with: python3 tools/root-export/apply.py {} {} -o out.root",
                    target.display(),
                    self.path.display(),
                    target.display()
                ));
            }
        }

        if !Arc::ptr_eq(&self.g, &self.saved_g) {
            let mut clean = (*self.g).clone();
            clean.rebuild_search(&self.saved_g, talaia::GridMode::Auto);
            let clean = Arc::new(clean);
            self.swap_geometry_full(clean.clone(), None);
            self.saved_g = clean;
        }
        self.saved_geom_len = Some(self.active_geom_len());
        self.saved_geom_edits = self
            .undo_order
            .iter()
            .filter_map(|e| match e {
                UndoEntry::Geom(g, name) => Some(((**g).clone(), name.clone())),
                UndoEntry::Scene => None,
            })
            .collect();
        Ok(target)
    }

    /// Revert all unsaved geometry edits back to the last saved geometry.
    pub fn discard_geometry_edits(&mut self) {
        if self.draft.is_some() {
            self.cancel_placement_drag();
        }
        if self.solid_draft.is_some() {
            self.cancel_solid_drag();
        }
        if self.face_draft.is_some() {
            self.cancel_face_drag();
        }
        self.shared_face_prompt = None;
        if !self.is_dirty() {
            return;
        }
        let target_g = self.saved_g.clone();
        // Rebuild undo_order keeping scene entries intact and restoring saved geom entries.
        self.undo_order
            .retain(|e| matches!(e, UndoEntry::Scene));
        for (edit, name) in &self.saved_geom_edits {
            self.undo_order
                .push(UndoEntry::Geom(Box::new(edit.clone()), name.clone()));
        }
        self.redo_order.clear();
        self.saved_geom_len = Some(self.saved_geom_edits.len());
        self.picked = None;
        self.hovered = None;
        self.swap_geometry_full(target_g, None);
        self.messages.push("discarded unsaved geometry edits".into());
    }

    fn apply_geom_edit(&mut self, edit: &GeomEdit, forward: bool) {
        match edit {
            GeomEdit::MovePlacement {
                placement,
                before,
                after,
                ..
            } => {
                let tf = if forward { **after } else { **before };
                let mut draft = PlacementDraft::begin(&self.g, *placement);
                let patch = draft.set(tf);
                let new_g = Arc::new(draft.into_geometry());
                self.apply_live_geometry(new_g, Some(GpuPatch::Placement(patch)), false);
                self.refresh_mother_for_placement(*placement);
            }
            GeomEdit::MakeUnique {
                before_g,
                after_g,
                before_path,
                after_path,
                before_hiding,
                after_hiding,
                ..
            } => {
                let (g, path, hiding) = if forward {
                    (after_g.clone(), after_path.as_slice(), (**after_hiding).clone())
                } else {
                    (before_g.clone(), before_path.as_slice(), (**before_hiding).clone())
                };
                self.scene.hiding = hiding;
                self.swap_geometry_full(g, Some(path));
            }
            GeomEdit::EditSolid {
                solid,
                before,
                after,
                ..
            } => {
                let val = if forward {
                    (**after).clone()
                } else {
                    (**before).clone()
                };
                let mut draft = SolidDraft::begin(&self.g, *solid);
                if let Ok(patch) = draft.set(val) {
                    let new_g = Arc::new(draft.into_geometry());
                    self.apply_live_geometry(
                        new_g,
                        Some(GpuPatch::Solid {
                            patch,
                            commit: true,
                        }),
                        false,
                    );
                    if let Some(p) = self
                        .picked
                        .as_ref()
                        .and_then(|pk| pk.edit_path().last().copied())
                    {
                        self.refresh_mother_for_placement(p);
                    }
                }
            }
            GeomEdit::EditFace {
                solid,
                before_solid,
                after_solid,
                placement,
                before_tf,
                after_tf,
                ..
            } => {
                let val = if forward {
                    (**after_solid).clone()
                } else {
                    (**before_solid).clone()
                };
                let tf = if forward {
                    after_tf.as_deref().copied()
                } else {
                    before_tf.as_deref().copied()
                };
                let mut draft = FaceDraft::begin(&self.g, *solid, *placement);
                if let Ok(patch) = draft.set(val, tf) {
                    let new_g = Arc::new(draft.into_geometry());
                    self.apply_live_geometry(
                        new_g,
                        Some(GpuPatch::Solid {
                            patch,
                            commit: true,
                        }),
                        false,
                    );
                    if let Some(p) = placement.or_else(|| {
                        self.picked
                            .as_ref()
                            .and_then(|pk| pk.edit_path().last().copied())
                    }) {
                        self.refresh_mother_for_placement(p);
                    }
                }
            }
        }
    }

    /// Update `self.g` after a placement move or solid edit (in-place GPU patch).
    fn apply_live_geometry(
        &mut self,
        g: Arc<Geometry>,
        patch: Option<GpuPatch>,
        preview_only: bool,
    ) {
        self.g = g.clone();
        if let Some(pk) = &mut self.picked {
            let ep = pk.edit_path();
            pk.world_box = pick::instance_box(&self.g, &ep);
        }
        // Keep a parked `gpu_ready` in sync when editing on the CPU so switching back to
        // GPU immediately shows the edited geometry.
        if !self.view3d.on_gpu()
            && let Some(ready) = &self.gpu_ready
            && let Some(p) = &patch
        {
            let err = match p {
                GpuPatch::Placement(dp) => {
                    ready.geometry.patch(&ready.gpu, dp);
                    None
                }
                GpuPatch::Solid { patch: sp, commit } => {
                    ready.geometry.patch_solid(&ready.gpu, sp, *commit).err()
                }
            };
            if err.is_some() {
                // Slack full or patch error: force a fresh GPU upload if user switches back.
                self.gpu_ready = None;
            }
        }
        self.view3d.set_geometry(g.clone(), patch, preview_only);
        self.slice.set_geometry(g);
        self.refresh_local_check(!preview_only);
    }

    /// Run a fast local check (and optionally fix suggestions) for the picked placement
    /// on the background `Latest` worker.
    pub fn refresh_local_check(&mut self, with_fixes: bool) {
        let Some(pk) = &self.picked else {
            self.local_check = None;
            self.local_fixes.clear();
            self.local_solid_fixes.clear();
            return;
        };
        let ep = pk.edit_path();
        let Some(&p) = ep.last() else {
            self.local_check = None;
            self.local_fixes.clear();
            self.local_solid_fixes.clear();
            return;
        };
        if (p as usize) >= self.g.placements.len() {
            self.local_check = None;
            self.local_fixes.clear();
            self.local_solid_fixes.clear();
            return;
        }
        let g = self.g.clone();
        let min_depth = self
            .check_run
            .as_ref()
            .map_or(REPORT_DEPTH, |r| r.min_depth);
        self.local_check_worker.send(move || {
            let chk = g.check_placement_and_daughters(p, Some(&ep), min_depth);
            let (fixes, solid_fixes) = if with_fixes && !chk.problems.is_empty() {
                let pf = g.suggest_placement_fixes(p, &chk, min_depth);
                let vol = g.placements[p as usize].volume;
                let allow_shift = g.placement_instance_count(p) <= 1
                    && match g.volumes[vol as usize].kind {
                        talaia::geometry::VolumeKind::Solid { solid, .. } => {
                            g.solid_usage(solid).0 <= 1
                        }
                        talaia::geometry::VolumeKind::Assembly => false,
                    };
                let sf = g.suggest_solid_fixes(p, &chk, min_depth, allow_shift);
                (pf, sf)
            } else {
                (Vec::new(), Vec::new())
            };
            (chk, fixes, solid_fixes)
        });
    }

    /// If a check run is active, re-check the mother volume containing `placement` in the
    /// background so fixed problems disappear from the Problems panel automatically.
    fn refresh_mother_for_placement(&mut self, placement: u32) {
        let Some(run) = &self.check_run else {
            return;
        };
        let Some(mother_v) = self
            .local_check
            .as_ref()
            .filter(|c| c.placement == placement)
            .map(|c| c.mother)
            .or_else(|| {
                self.g
                    .volumes
                    .iter()
                    .enumerate()
                    .find_map(|(vi, v)| {
                        (v.placements.start <= placement && placement < v.placements.end)
                            .then_some(vi as u32)
                    })
            })
        else {
            return;
        };
        let g = self.g.clone();
        let mut opts = CheckOptions::new(run.h);
        opts.edges = run.edges;
        opts.min_depth = run.min_depth;
        self.mother_recheck_worker.send(move || {
            let check = g.check(Some(&[mother_v]), &opts).unwrap_or_default();
            let world_boxes: Vec<Option<Aabb>> =
                check.problems.iter().map(|p| p.world_bbox(&g)).collect();
            let many_boxes: Vec<Option<Aabb>> =
                check.many.iter().map(|p| p.world_bbox(&g)).collect();
            MotherRecheck {
                mother: mother_v,
                check,
                world_boxes,
                many_boxes,
            }
        });
    }

    /// Replace `self.g` after a structural change (`MakeUnique` or its undo/redo):
    /// recompiles hiding/selection, refreshes picked path, switches to CPU while a
    /// background GPU upload runs.
    fn swap_geometry_full(&mut self, g: Arc<Geometry>, update_picked_path: Option<&[u32]>) {
        self.g = g.clone();
        if let Some(new_path) = update_picked_path
            && let Some(pk) = &mut self.picked
        {
            pk.label.status = talaia::Status::Inside;
            pk.label.path = new_path.to_vec();
            pk.label.involved.clear();
            pk.world_box = pick::instance_box(&self.g, new_path);
        }
        // Recompile active Find rule selection if any.
        if let Some(rule) = self.selection.as_ref().map(|s| s.rule.clone())
            && self.select_rule(rule).is_err()
        {
            self.clear_selection();
        }
        // Switch 3D to CPU immediately and kick off fresh GPU upload if enabled.
        self.gpu_ready = None;
        self.gpu_fallback = false;
        let cpu = Box::new(CpuBackend::new(g.clone(), Some(self.ctx.clone())));
        self.view3d.set_backend(cpu);
        self.view3d.set_geometry(g.clone(), None, false);
        self.slice.set_geometry(g.clone());
        self.sync_hiding();
        if self.backend_choice != BackendChoice::Cpu {
            let allow_sw = self.backend_choice == BackendChoice::Gpu;
            let ctx = self.ctx.clone();
            if let Some(rs) = self.render_state.clone() {
                self.gpu = Some(Task::spawn("gpu-upload", Some(ctx), move |_, send| {
                    send(backend::prepare_gpu_shared(&g, &rs, allow_sw));
                }));
            } else if let Some(a) = self.adapter.clone() {
                self.gpu = Some(Task::spawn("gpu-upload", Some(ctx), move |_, send| {
                    send(backend::prepare_gpu(&g, &a, allow_sw));
                }));
            }
        }
        self.refresh_local_check(true);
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
            self.undo_order.push(UndoEntry::Scene);
            self.redo_order.clear();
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
        if self.scene.hiding.isolate.is_none() {
            self.isolated_box = None;
        }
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
        if self.backend_choice == BackendChoice::Cpu {
            return;
        }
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
                    self.gpu_fallback_reason = None;
                    let need_cpu_hits = !self.view3d.has_gpu_display();
                    self.view3d.set_backend(Box::new(GpuBackend::new(
                        ready,
                        Some(ctx.clone()),
                        need_cpu_hits,
                    )));
                }
            }
            Err(why) => {
                if self.view3d.on_gpu() || !self.gpu_fallback {
                    self.messages
                        .push(format!("tracing on the CPU: {why}"));
                }
                self.gpu_fallback = true;
                self.gpu_fallback_reason = Some(why);
                if self.view3d.on_gpu() {
                    self.view3d.set_backend(Box::new(CpuBackend::new(
                        self.g.clone(),
                        Some(ctx.clone()),
                    )));
                }
            }
        }
    }

    pub fn backend_choice(&self) -> BackendChoice {
        self.backend_choice
    }

    pub fn gpu_fallback_reason(&self) -> Option<&str> {
        self.gpu_fallback_reason.as_deref()
    }

    /// Switch the 3D tracing backend live between GPU and exact CPU.
    pub fn set_backend_choice(&mut self, choice: BackendChoice) {
        self.backend_choice = choice;
        let ctx = self.ctx.clone();
        match choice {
            BackendChoice::Cpu => {
                self.gpu = None;
                self.gpu_fallback = false;
                self.gpu_fallback_reason = None;
                if self.view3d.on_gpu() {
                    self.view3d.set_backend(Box::new(CpuBackend::new(
                        self.g.clone(),
                        Some(ctx),
                    )));
                }
                self.messages
                    .push("switched 3D backend to CPU (exact)".into());
            }
            BackendChoice::Auto | BackendChoice::Gpu => {
                if self.gpu_ready.is_some() {
                    let was_on_gpu = self.view3d.on_gpu();
                    self.gpu_fallback = false;
                    self.sync_gpu_visibility(&ctx);
                    if !was_on_gpu && self.view3d.on_gpu()
                        && let Some(ready) = &self.gpu_ready
                    {
                        self.messages.push(format!(
                            "switched 3D backend to GPU ({})",
                            ready.gpu.info.name
                        ));
                    }
                } else if self.gpu.is_none() {
                    let allow_sw = choice == BackendChoice::Gpu;
                    if let Some(rs) = self.render_state.clone() {
                        let g = self.g.clone();
                        self.gpu = Some(Task::spawn(
                            "gpu-prepare",
                            Some(ctx),
                            move |_, send| send(backend::prepare_gpu_shared(&g, &rs, allow_sw)),
                        ));
                        self.messages.push("preparing GPU backend…".into());
                    } else if let Some(a) = self.adapter.clone() {
                        let g = self.g.clone();
                        self.gpu = Some(Task::spawn(
                            "gpu-prepare",
                            Some(ctx),
                            move |_, send| send(backend::prepare_gpu(&g, &a, allow_sw)),
                        ));
                        self.messages.push("preparing GPU backend…".into());
                    } else {
                        self.messages.push("no GPU adapter available".into());
                    }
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
        let mut cam = self.orbit.camera(w, h, self.cutaway());
        // Never clip rays before the far side of the geometry even after framing a tiny
        // volume or overlap (both CPU and GPU clip rays to `world_box` anyway).
        let b = self.g.bounds();
        let box_ref = if b.is_finite() && !b.is_empty() {
            b
        } else {
            self.region
        };
        if box_ref.is_finite() && !box_ref.is_empty() {
            let mut far = 0.0f64;
            for k in 0..8 {
                let c = [
                    if k & 1 == 0 { box_ref.lo[0] } else { box_ref.hi[0] },
                    if k & 2 == 0 { box_ref.lo[1] } else { box_ref.hi[1] },
                    if k & 4 == 0 { box_ref.lo[2] } else { box_ref.hi[2] },
                ];
                let d = sub(c, cam.eye);
                far = far.max(dot(d, d).sqrt());
            }
            cam.reach = cam.reach.max(far * 1.05 + 1.0);
        }
        cam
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
        self.local_check = None;
        self.local_fixes.clear();
        self.local_solid_fixes.clear();
        self.edit_operand = None;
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

    /// Probe the nearest solid face in the 2D slice for Alt-hover face-drag preview.
    pub fn probe_face_slice(&self, p: Vec3, radius: f64) {
        let g = self.g.clone();
        let frame = self.slice.frame();
        let depth = self.compiled_hiding.depth();
        self.face_slice_probe_worker.send(move || {
            let (pk, face, world_normal) =
                pick::pick_slice_face(&g, frame.u, frame.v, p, radius, depth)?;
            let ep = pk.edit_path();
            let (w2s, _) = crate::edit::face_solid_frame(&g, &ep, face.solid)?;
            let s = &g.solids[face.solid as usize].solid;
            let lp = w2s.apply(pk.point);
            let ln = talaia::vec3::normalize(w2s.apply_dir(world_normal));
            let lbl = talaia::solid::face_label(s, face.face, lp, ln)?;
            Some((pk.point, world_normal, lbl))
        });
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
        self.refresh_local_check(true);
    }

    /// Pick a specific placement path (e.g. clicking an overlapping sibling or daughter in
    /// the inspector). If an overlap-isolation view is active (multiple isolated volumes
    /// with ghosts), swap which volume is solid and which is ghosted.
    pub fn pick_path(&mut self, path: Vec<u32>, point: Option<Vec3>) {
        if let Some(Rule::Volumes(iso)) = self.scene.hiding.isolate.clone()
            && iso.len() > 1
            && !self.scene.hiding.ghost.is_empty()
            && let Some(new_v) = path.last().map(|&p| self.g.placements[p as usize].volume)
        {
            let new_name = self.g.volumes[new_v as usize].name.clone();
            if iso.contains(&new_name) {
                let others: Vec<String> = iso.into_iter().filter(|n| n != &new_name).collect();
                self.scene.hiding.ghost = if others.is_empty() {
                    Vec::new()
                } else {
                    vec![Rule::Volumes(others)]
                };
                self.sync_hiding();
            }
        }
        let world_box = pick::instance_box(&self.g, &path);
        let pt = point
            .or_else(|| world_box.map(|b| b.center()))
            .or_else(|| self.picked.as_ref().map(|p| p.point))
            .unwrap_or([0.0; 3]);
        self.picked = Some(Picked {
            point: pt,
            label: talaia::Label {
                status: talaia::Status::Inside,
                path,
                involved: Vec::new(),
            },
            world_box,
            normal: None,
            face: None,
        });
        self.edit_operand = None;
        self.refresh_local_check(true);
    }

    /// Isolate `all_vols` (e.g. an overlapping pair or mother + protruding daughter),
    /// ghosting the partner volume(s) other than `solid_vol` so both can be seen clearly
    /// in 3D, and frame them.
    pub fn isolate_problem(&mut self, all_vols: Vec<String>, solid_vol: Option<String>) {
        if all_vols.is_empty() {
            return;
        }
        let mut next = self.scene.clone();
        let rule = Rule::Volumes(all_vols.clone());
        next.hiding.hide.clear();
        next.hiding.isolate = Some(rule.clone());
        if let Some(sv) = solid_vol
            && all_vols.len() > 1
        {
            let others: Vec<String> = all_vols.into_iter().filter(|n| n != &sv).collect();
            if !others.is_empty() {
                next.hiding.ghost = vec![Rule::Volumes(others)];
            }
        }
        self.apply(Edit::ApplyScene {
            name: "isolate problem".into(),
            scene: Box::new(next),
            keep_pins: true,
        });
        self.frame_rule(&rule);
    }

    /// Frame the region in the 3D view for an image of `aspect`.
    pub fn fit_3d(&mut self, aspect: f64) {
        self.orbit = Orbit::fit(&self.region, aspect);
    }

    /// Frame the 3D view on the currently picked volume's box (or active Find rule),
    /// keeping the current perspective/ortho mode.
    pub fn fit_selection_3d(&mut self, aspect: f64) {
        if let Some(b) = self
            .picked
            .as_ref()
            .and_then(|p| p.world_box)
            .filter(|b| !b.is_empty() && b.is_finite())
        {
            let ortho = self.orbit.state.ortho;
            self.orbit = Orbit::fit(&b, aspect);
            self.orbit.state.ortho = ortho;
        } else if self.selection.is_some() {
            self.frame_target();
        }
    }

    /// Bounding box of the active isolated zone when isolating, else the full detector
    /// region.
    pub fn active_region(&self) -> Aabb {
        if self.scene.hiding.isolate.is_some()
            && let Some(b) = self
                .isolated_box
                .or_else(|| self.picked.as_ref().and_then(|p| p.world_box))
                .filter(|b| !b.is_empty() && b.is_finite())
        {
            return b;
        }
        self.region
    }

    /// Default center / axis point for new sections (plane, wedge, radial slice): the
    /// center of the isolated zone when isolating, else [`cuts::default_axis_point`].
    pub fn section_center(&self) -> Vec3 {
        if self.scene.hiding.isolate.is_some() {
            self.active_region().center()
        } else {
            cuts::default_axis_point(&self.region)
        }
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
                show_axes: self.show_axes_3d,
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
        self.show_axes_3d = state.display.show_axes;
        self.show_axes_slice = state.display.show_axes;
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

/// Find `(mother_name, physvol_index, node_name, copy_number)` for placement `p`.
fn placement_mother_info(g: &Geometry, p: u32) -> (String, usize, String, i64) {
    let pl = &g.placements[p as usize];
    for vol in &g.volumes {
        if vol.placements.start <= p && p < vol.placements.end {
            return (
                vol.name.clone(),
                (p - vol.placements.start) as usize,
                pl.name.clone(),
                pl.copy_number,
            );
        }
    }
    (String::new(), 0, pl.name.clone(), pl.copy_number)
}

/// Build the `UniqueStepRecord` chain for `Geometry::make_unique_along`'s `cloned` list.
fn make_unique_steps(g: &Geometry, before_path: &[u32], cloned_len: usize) -> Vec<UniqueStepRecord> {
    if cloned_len == 0 || before_path.len() < cloned_len {
        return Vec::new();
    }
    let mut mothers = Vec::with_capacity(before_path.len());
    let mut cur = g.world;
    for &p in before_path {
        mothers.push(cur);
        cur = g.placements[p as usize].volume;
    }
    let top = before_path.len() - cloned_len;
    let mut steps = Vec::with_capacity(cloned_len);
    for k in 0..cloned_len {
        let idx = top - 1 + k;
        let mother_v = mothers[idx];
        let p = before_path[idx];
        let mv = &g.volumes[mother_v as usize];
        let pl = &g.placements[p as usize];
        steps.push(UniqueStepRecord {
            mother: mv.name.clone(),
            physvol_index: (p - mv.placements.start) as usize,
            node: pl.name.clone(),
            copy: pl.copy_number,
        });
    }
    steps
}

/// Build the `UniqueStepRecord` chain for `Geometry::make_unique_solid_along`'s `cloned`
/// list (which includes the target volume itself at the end of `before_path`).
fn make_unique_solid_steps(
    g: &Geometry,
    before_path: &[u32],
    cloned_len: usize,
) -> Vec<UniqueStepRecord> {
    if cloned_len == 0 || before_path.len() < cloned_len {
        return Vec::new();
    }
    let mut mothers = Vec::with_capacity(before_path.len());
    let mut cur = g.world;
    for &p in before_path {
        mothers.push(cur);
        cur = g.placements[p as usize].volume;
    }
    let start = before_path.len() - cloned_len;
    let mut steps = Vec::with_capacity(cloned_len);
    for idx in start..before_path.len() {
        let mother_v = mothers[idx];
        let p = before_path[idx];
        let mv = &g.volumes[mother_v as usize];
        let pl = &g.placements[p as usize];
        steps.push(UniqueStepRecord {
            mother: mv.name.clone(),
            physvol_index: (p - mv.placements.start) as usize,
            node: pl.name.clone(),
            copy: pl.copy_number,
        });
    }
    steps
}

/// Write `contents` to `path` atomically via a temp file in the same directory.
fn write_atomic(path: &Path, contents: &str) -> Result<(), String> {
    let dir = path
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."));
    let fname = path
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or("talaia");
    let pid = std::process::id();
    let tmp = dir.join(format!(".{fname}.talaia-tmp-{pid}"));
    std::fs::write(&tmp, contents).map_err(|e| format!("{}: {e}", tmp.display()))?;
    std::fs::rename(&tmp, path).map_err(|e| {
        let _ = std::fs::remove_file(&tmp);
        format!("{}: {e}", path.display())
    })
}

/// Replace `m.mother`'s problem entries in `run` with the freshly checked results.
fn splice_mother_check(run: &mut CheckRun, m: MotherRecheck) {
    let mother_v = m.mother;
    let mut kept_p = Vec::with_capacity(run.check.problems.len());
    let mut kept_wb = Vec::with_capacity(run.world_boxes.len());
    for (p, wb) in run
        .check
        .problems
        .drain(..)
        .zip(run.world_boxes.drain(..))
    {
        if p.volume != mother_v && !p.volumes.contains(&mother_v) {
            kept_p.push(p);
            kept_wb.push(wb);
        }
    }
    kept_p.extend(m.check.problems);
    kept_wb.extend(m.world_boxes);
    let mut pairs: Vec<_> = kept_p.into_iter().zip(kept_wb).collect();
    pairs.sort_by(|a, b| b.0.depth.total_cmp(&a.0.depth));
    let (ps, wbs): (Vec<_>, Vec<_>) = pairs.into_iter().unzip();
    run.check.problems = ps;
    run.world_boxes = wbs;

    let mut kept_m = Vec::with_capacity(run.check.many.len());
    let mut kept_mb = Vec::with_capacity(run.many_boxes.len());
    for (p, mb) in run.check.many.drain(..).zip(run.many_boxes.drain(..)) {
        if p.volume != mother_v && !p.volumes.contains(&mother_v) {
            kept_m.push(p);
            kept_mb.push(mb);
        }
    }
    kept_m.extend(m.check.many);
    kept_mb.extend(m.many_boxes);
    let mut mpairs: Vec<_> = kept_m.into_iter().zip(kept_mb).collect();
    mpairs.sort_by(|a, b| b.0.depth.total_cmp(&a.0.depth));
    let (ms, mbs): (Vec<_>, Vec<_>) = mpairs.into_iter().unzip();
    run.check.many = ms;
    run.many_boxes = mbs;
}

/// Replace cloned volume/solid names inside an active `isolate` rule so making an
/// isolated shared volume unique keeps only the newly unique clone (plus any isolated
/// partner volumes) visible.
fn rewrite_rule_for_clones(
    rule: &mut Rule,
    cloned_vols: &[(String, String)],
    cloned_solid: Option<&(String, String)>,
) {
    match rule {
        Rule::Volumes(names) => {
            for name in names.iter_mut() {
                if let Some((_, new_name)) = cloned_vols
                    .iter()
                    .find(|(orig, _)| orig == name || short_name(orig) == name.as_str())
                {
                    *name = new_name.clone();
                }
            }
        }
        Rule::Solids(names) => {
            if let Some((orig, new_name)) = cloned_solid {
                for name in names.iter_mut() {
                    if orig == name || short_name(orig) == name.as_str() {
                        *name = new_name.clone();
                    }
                }
            }
        }
        Rule::Inside(inner) | Rule::Not(inner) => {
            rewrite_rule_for_clones(inner, cloned_vols, cloned_solid);
        }
        Rule::And(a, b) | Rule::Or(a, b) => {
            rewrite_rule_for_clones(a, cloned_vols, cloned_solid);
            rewrite_rule_for_clones(b, cloned_vols, cloned_solid);
        }
        _ => {}
    }
}
