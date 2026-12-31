//! The application (llevant `app/`), first version: a start screen, loading in the
//! background, then one fixed layout: the menu bar and tool row on top, the 3D view and
//! the slice side by side, the inspector on the right and the status bar below.

use std::path::PathBuf;
use std::sync::Arc;
use std::time::{Duration, Instant};

use talaia::geometry::VolumeKind;
use talaia::view::short_name;
use talaia::Axis;
use talaia_render::colours::{ColourBy, Outlines};
use talaia_scene::Rule;
use talaia_scene::open::MaterialSource;

use crate::cuts::{self, CutState};
use crate::document::{BackendChoice, Document, Where, with_contents};
use crate::edit::PlacementGizmo;
use crate::handles::{CutHandles, Proj};
use crate::loading::{self, LoadOutcome, Loading, RootChoice};
use crate::places::{self, PlacesAction};
use crate::problems::{self, ProblemsAction};
use crate::ruler::{self, RulerMode, Tool};
use crate::scene::Edit;
use crate::settings::Settings;
use crate::sidebar::{self, SidebarAction, SidebarState};
use crate::slice::{Radial, axis_name, plane_axes};
use crate::state::{self, ViewState};
use crate::view3d::{PICKED, project};
use crate::{gizmo, inspector, navigation};

/// Hooks for tests and timings.
#[derive(Clone, Debug, Default)]
pub struct DevOptions {
    /// Save the window as a PNG once traced, then quit.
    pub screenshot: Option<PathBuf>,
    /// Orbit smoothly for this many seconds, then wait for full resolution, report
    /// timings on stderr and quit.
    pub orbit: Option<f64>,
    /// If set, skip the ROOT materials popup and always use this source.
    pub root_materials: Option<MaterialSource>,
    /// Explicit view file (`--state FILE`) to load on initial open.
    pub state: Option<PathBuf>,
    /// Whether `--backend` was explicitly passed on the CLI (overrides view file's backend).
    pub backend_explicit: bool,
    /// Window renderer choice (`--renderer auto|wgpu|glow`).
    pub renderer: crate::RendererChoice,
}

enum OrbitPhase {
    Waiting,
    Orbiting {
        started: Instant,
        last_frame: Instant,
        previews_start: u64,
        frame_ms: Vec<f64>,
        ui_ms: Vec<f64>,
    },
    Settling {
        stopped: Instant,
        elapsed_s: f64,
        previews: u64,
        frame_ms: Vec<f64>,
        ui_ms: Vec<f64>,
    },
    Done,
}

enum Screen {
    Start { error: Option<String> },
    Loading { path: PathBuf, task: Loading },
    ChooseRootMaterials {
        choice: RootChoice,
        selected: MaterialSource,
    },
    Ready(Box<Document>),
}

pub struct ViewerApp {
    screen: Screen,
    choice: BackendChoice,
    adapter: Option<wgpu::Adapter>,
    render_state: Option<egui_wgpu::RenderState>,
    dev: DevOptions,
    /// The last status message and when it came.
    message: Option<(String, Instant)>,
    log: Vec<String>,
    settings: Settings,
    sidebar: SidebarState,
    cut_handles: CutHandles,
    placement_gizmo: PlacementGizmo,
    /// View state queued to apply once the geometry currently loading finishes opening.
    pending_state: Option<(PathBuf, ViewState)>,
    screenshot_asked: bool,
    orbit_phase: OrbitPhase,
    maximised: Option<Where>,
}

/// The window device's settings: the adapter's own limits, as llevant's.
pub fn wgpu_options() -> egui_wgpu::WgpuConfiguration {
    use egui_wgpu::{WgpuSetup, WgpuSetupCreateNew};
    let mut setup = WgpuSetupCreateNew::without_display_handle();
    setup.device_descriptor = Arc::new(|adapter| wgpu::DeviceDescriptor {
        label: Some("talaia viewer"),
        required_limits: adapter.limits(),
        required_features: adapter.features() & wgpu::Features::PIPELINE_CACHE,
        ..Default::default()
    });
    setup.native_adapter_selector = Some(Arc::new(|adapters, surface| {
        let mut ok: Vec<&wgpu::Adapter> = adapters
            .iter()
            .filter(|a| surface.is_none_or(|s| a.is_surface_supported(s)))
            .collect();
        ok.sort_by_key(|a| talaia_gpu::adapter_rank(&a.get_info()));
        ok.first().map(|a| (*a).clone()).ok_or_else(|| {
            let details: Vec<(String, wgpu::Backend, wgpu::DeviceType, bool)> = adapters
                .iter()
                .map(|a| {
                    let info = a.get_info();
                    let ok = surface.is_none_or(|s| a.is_surface_supported(s));
                    (info.name, info.backend, info.device_type, ok)
                })
                .collect();
            format_no_adapter_error(&details)
        })
    }));
    egui_wgpu::WgpuConfiguration {
        wgpu_setup: WgpuSetup::CreateNew(setup),
        ..Default::default()
    }
}

impl ViewerApp {
    pub fn new(
        cc: &eframe::CreationContext<'_>,
        input: Option<PathBuf>,
        choice: BackendChoice,
        dev: DevOptions,
    ) -> ViewerApp {
        let render_state = cc.wgpu_render_state.clone();
        let adapter = render_state.as_ref().map(|rs| rs.adapter.clone());
        let settings = Settings::load();
        cc.egui_ctx.set_theme(settings.theme());
        let mut app = ViewerApp {
            screen: Screen::Start { error: None },
            choice,
            adapter,
            render_state,
            dev,
            message: None,
            log: Vec::new(),
            settings,
            sidebar: SidebarState::default(),
            cut_handles: CutHandles::default(),
            placement_gizmo: PlacementGizmo::default(),
            pending_state: None,
            screenshot_asked: false,
            orbit_phase: OrbitPhase::Waiting,
            maximised: None,
        };
        let initial_state = app.dev.state.clone();
        if let Some(p) = input {
            if initial_state.is_none() && state::is_view_file(&p) {
                app.open(p, &cc.egui_ctx);
            } else {
                app.open_with_state(p, initial_state, &cc.egui_ctx);
            }
        }
        app
    }

    pub fn document(&self) -> Option<&Document> {
        match &self.screen {
            Screen::Ready(d) => Some(d),
            _ => None,
        }
    }

    pub fn document_mut(&mut self) -> Option<&mut Document> {
        match &mut self.screen {
            Screen::Ready(d) => Some(d),
            _ => None,
        }
    }

    pub fn error(&self) -> Option<&str> {
        match &self.screen {
            Screen::Start { error } => error.as_deref(),
            _ => None,
        }
    }

    pub fn awaiting_root_materials(&self) -> bool {
        matches!(self.screen, Screen::ChooseRootMaterials { .. })
    }

    fn open(&mut self, path: PathBuf, ctx: &egui::Context) {
        if state::is_view_file(&path) {
            if matches!(self.screen, Screen::Ready(_)) {
                if let Err(e) = self.open_view_from(path) {
                    self.say(format!("open view failed: {e}"));
                }
                return;
            }
            match ViewState::load(&path) {
                Ok(vs) => {
                    if let Some(geom) = state::resolve_geometry(&path, &vs) {
                        self.open_with_state(geom, Some(path), ctx);
                    } else {
                        let msg = format!(
                            "{} is a view file — open its geometry first, then use File → Open view… (or pass --state)",
                            path.display()
                        );
                        self.say(msg.clone());
                        self.screen = Screen::Start { error: Some(msg) };
                    }
                }
                Err(e) => {
                    let msg = format!("open view failed: {e}");
                    self.say(msg.clone());
                    self.screen = Screen::Start { error: Some(msg) };
                }
            }
            return;
        }
        self.open_with_state(path, None, ctx);
    }

    fn open_with_state(
        &mut self,
        path: PathBuf,
        explicit_state: Option<PathBuf>,
        ctx: &egui::Context,
    ) {
        self.pending_state = None;
        if let Some(sp) = explicit_state {
            match ViewState::load(&sp) {
                Ok(vs) => self.pending_state = Some((sp, vs)),
                Err(e) => self.say(format!("view file error: {e}")),
            }
        } else {
            let def = state::default_state_path(&path);
            if def.exists() {
                match ViewState::load(&def) {
                    Ok(vs) => self.pending_state = Some((def, vs)),
                    Err(e) => self.say(format!("view file ignored: {e}")),
                }
            }
        }
        self.say(format!("opening {}", path.display()));
        let root_materials = self.dev.root_materials.or_else(|| {
            (self.dev.screenshot.is_some() || self.dev.orbit.is_some())
                .then_some(MaterialSource::Material)
        });
        let task = loading::start(path.clone(), root_materials, ctx.clone());
        self.screen = Screen::Loading { path, task };
    }

    /// Save the current document's view to `path` (defaulting to `doc.state_path`).
    pub fn save_view_to(&mut self, path: Option<PathBuf>) -> Result<PathBuf, String> {
        let Screen::Ready(doc) = &mut self.screen else {
            return Err("no geometry open".into());
        };
        let target = path.unwrap_or_else(|| doc.state_path.clone());
        let vs = doc.capture_view_state(self.choice);
        vs.save(&target)?;
        doc.state_path = target.clone();
        Ok(target)
    }

    /// Load a view file and apply it to the currently open document (undoable).
    pub fn open_view_from(&mut self, path: PathBuf) -> Result<(), String> {
        let vs = ViewState::load(&path)?;
        let Screen::Ready(doc) = &mut self.screen else {
            return Err("no geometry open".into());
        };
        let warnings = doc.apply_view_state(&vs, true);
        doc.state_path = path.clone();
        for w in warnings {
            self.say(w);
        }
        self.say(format!("loaded view from {}", path.display()));
        Ok(())
    }

    fn say(&mut self, m: String) {
        log::info!("{m}");
        self.log.push(m.clone());
        if self.log.len() > 50 {
            self.log.remove(0);
        }
        self.message = Some((m, Instant::now()));
    }

    fn open_dialog(&mut self, ctx: &egui::Context) {
        if let Some(p) = rfd::FileDialog::new()
            .add_filter("geometries", &["gdml", "json", "root", "t4", "tripoli", "t4g"])
            .pick_file()
        {
            self.open(p, ctx);
        }
    }

    fn save_geometry_as_dialog(&mut self) {
        let Some(doc) = self.document() else {
            return;
        };
        let def = doc.default_save_path();
        let (label, exts): (&str, &[&str]) = match doc.reader {
            talaia_scene::open::Reader::Gdml => ("GDML files", &["gdml"]),
            talaia_scene::open::Reader::Root => ("Talaia ROOT edit lists", &["json"]),
            talaia_scene::open::Reader::Tripoli => {
                self.say("Tripoli-4 write-back is not supported yet (read-only)".to_string());
                return;
            }
        };
        let mut dialog = rfd::FileDialog::new().add_filter(label, exts);
        if let Some(dir) = def.parent()
            && !dir.as_os_str().is_empty()
        {
            dialog = dialog.set_directory(dir);
        }
        if let Some(name) = def.file_name() {
            dialog = dialog.set_file_name(name.to_string_lossy());
        }
        if let Some(p) = dialog.save_file()
            && let Screen::Ready(doc) = &mut self.screen
            && let Err(e) = doc.save_geometry(Some(p))
        {
            self.say(format!("save geometry failed: {e}"));
        }
    }
}

impl eframe::App for ViewerApp {
    fn ui(&mut self, ui: &mut egui::Ui, _frame: &mut eframe::Frame) {
        let frame_start = Instant::now();
        let ctx = ui.ctx().clone();
        // Files dropped on the window.
        if let Some(p) = ctx.input(|i| i.raw.dropped_files.first().map(|f| f.path().to_path_buf()).filter(|p| !p.as_os_str().is_empty())) {
            self.open(p, &ctx);
        }
        self.poll(&ctx);
        self.menu(ui, &ctx);
        match &mut self.screen {
            Screen::Start { error } => {
                let error = error.clone();
                let recent = self.settings.recent.clone();
                let mut picked_file = None;
                let mut want_open = false;
                start_screen(
                    ui,
                    error.as_deref(),
                    &recent,
                    &mut want_open,
                    &mut picked_file,
                );
                if want_open || ui.input(|i| i.key_pressed(egui::Key::O) && i.modifiers.command) {
                    self.open_dialog(&ctx);
                } else if let Some(p) = picked_file {
                    self.open(p, &ctx);
                }
            }
            Screen::Loading { path, task } => {
                let step = task.progress().step();
                let secs = task.started().elapsed().as_secs_f64();
                let mut cancel = false;
                egui::CentralPanel::default_margins().show(ui, |ui| {
                    ui.vertical_centered(|ui| {
                        ui.add_space(ui.available_height() * 0.35);
                        ui.heading(format!("Opening {}", path.display()));
                        ui.add(egui::Spinner::new());
                        ui.label(format!("{step} {secs:.1} s"));
                        cancel = ui.button("Cancel").clicked();
                    });
                });
                if cancel {
                    self.screen = Screen::Start { error: None };
                }
                ctx.request_repaint_after(Duration::from_millis(100));
            }
            Screen::ChooseRootMaterials { choice, selected } => {
                egui::CentralPanel::default_margins().show(ui, |_| {});
                let mut confirm = ui.input(|i| i.key_pressed(egui::Key::Enter));
                let mut cancel = ui.input(|i| i.key_pressed(egui::Key::Escape));
                let file_name = choice
                    .path
                    .file_name()
                    .map_or_else(|| choice.path.display().to_string(), |n| {
                        n.to_string_lossy().into_owned()
                    });
                let mat_count = choice.summary.material_names.len();
                let med_count = choice.summary.medium_names.len();
                let mat_samples = sample_names(&choice.summary.material_names);
                let med_samples = sample_names(&choice.summary.medium_names);
                egui::Window::new(format!("ROOT materials — {file_name}"))
                    .id(egui::Id::new("root_materials_popup"))
                    .collapsible(false)
                    .resizable(false)
                    .anchor(egui::Align2::CENTER_CENTER, [0.0, 0.0])
                    .show(&ctx, |ui| {
                        ui.set_min_width(420.0);
                        ui.label("How should Talaia name materials for this geometry?");
                        ui.add_space(8.0);
                        ui.radio_value(
                            selected,
                            MaterialSource::Material,
                            format!(
                                "Material (TGeoMaterial) — {} {}",
                                mat_count,
                                if mat_count == 1 { "name" } else { "names" }
                            ),
                        );
                        if !mat_samples.is_empty() {
                            ui.indent("mat_samples", |ui| {
                                ui.weak(mat_samples);
                            });
                        }
                        ui.add_space(6.0);
                        ui.radio_value(
                            selected,
                            MaterialSource::Medium,
                            format!(
                                "Medium (TGeoMedium) — {} {}",
                                med_count,
                                if med_count == 1 { "name" } else { "names" }
                            ),
                        );
                        if !med_samples.is_empty() {
                            ui.indent("med_samples", |ui| {
                                ui.weak(med_samples);
                            });
                        }
                        ui.add_space(12.0);
                        ui.horizontal(|ui| {
                            ui.with_layout(
                                egui::Layout::right_to_left(egui::Align::Center),
                                |ui| {
                                    if ui.button("Open").clicked() {
                                        confirm = true;
                                    }
                                    if ui.button("Cancel").clicked() {
                                        cancel = true;
                                    }
                                },
                            );
                        });
                    });
                if cancel {
                    self.screen = Screen::Start { error: None };
                } else if confirm {
                    let prev =
                        std::mem::replace(&mut self.screen, Screen::Start { error: None });
                    if let Screen::ChooseRootMaterials { choice, selected } = prev {
                        let path = choice.path.clone();
                        let task = loading::finish_root(choice, selected, ctx.clone());
                        self.screen = Screen::Loading { path, task };
                    }
                }
            }
            Screen::Ready(_) => self.document_ui(ui, &ctx),
        }
        let ui_ms = frame_start.elapsed().as_secs_f64() * 1e3;
        if ui_ms > 8.0 {
            log::debug!(target: "talaia_viewer::frames", "slow UI frame: {ui_ms:.2} ms");
        }
        self.dev_hooks(&ctx, ui_ms);
    }

    fn on_exit(&mut self, _gl: Option<&eframe::glow::Context>) {
        self.settings.save();
    }
}

impl ViewerApp {
    fn poll(&mut self, ctx: &egui::Context) {
        if let Screen::Loading { task, .. } = &self.screen
            && let Some(r) = task.poll().pop()
        {
            match r {
                Ok(LoadOutcome::ChooseRootMaterials(choice)) => {
                    self.screen = Screen::ChooseRootMaterials {
                        choice,
                        selected: MaterialSource::Material,
                    };
                }
                Ok(LoadOutcome::Opened(o)) => {
                    let g = &o.geometry;
                    self.say(format!(
                        "opened {} ({} volumes, {} placements) in {:.2} s{}",
                        o.path.display(),
                        g.volumes.len(),
                        g.placements.len(),
                        o.seconds,
                        if o.cached { " from the cache" } else { "" }
                    ));
                    let title = format!(
                        "talaia: {}",
                        o.path
                            .file_name()
                            .map_or_else(|| o.path.display().to_string(), |n| {
                                n.to_string_lossy().into()
                            })
                    );
                    ctx.send_viewport_cmd(egui::ViewportCommand::Title(title));
                    self.settings.opened(&o.path);
                    self.settings.save();
                    let pending = self.pending_state.take();
                    let effective_choice = if self.dev.backend_explicit {
                        self.choice
                    } else {
                        pending
                            .as_ref()
                            .and_then(|(_, vs)| vs.backend)
                            .unwrap_or(self.choice)
                    };
                    let mut doc = Document::new(
                        o.path,
                        o.reader,
                        o.geometry,
                        o.looks,
                        o.notices,
                        ctx,
                        effective_choice,
                        self.adapter.clone(),
                        self.render_state.clone(),
                    );
                    if let Some((sp, vs)) = pending {
                        let warnings = doc.apply_view_state(&vs, false);
                        doc.state_path = sp.clone();
                        for w in warnings {
                            self.say(w);
                        }
                        self.say(format!("loaded view from {}", sp.display()));
                    }
                    self.screen = Screen::Ready(Box::new(doc));
                }
                Err(e) => {
                    self.say(e.clone());
                    self.screen = Screen::Start { error: Some(e) };
                }
            }
        }
        if let Screen::Ready(doc) = &mut self.screen {
            doc.poll(ctx);
            let news: Vec<String> = doc.messages.drain(..).collect();
            for m in news {
                self.say(m);
            }
        }
    }

    fn menu(&mut self, ui: &mut egui::Ui, ctx: &egui::Context) {
        let mut open = false;
        let mut open_path: Option<PathBuf> = None;
        let mut save_geom = false;
        let mut save_geom_as = false;
        let mut save_view = false;
        let mut save_view_as = false;
        let mut open_view = false;
        let mut new_theme: Option<egui::ThemePreference> = None;
        let has_doc = matches!(self.screen, Screen::Ready(_));
        let is_dirty = self.document().is_some_and(Document::is_dirty);
        egui::Panel::top("menu").show(ui, |ui| {
            egui::MenuBar::new().ui(ui, |ui| {
                ui.menu_button("File", |ui| {
                    if ui.button("Open…  Ctrl+O").clicked() {
                        open = true;
                        ui.close();
                    }
                    if !self.settings.recent.is_empty() {
                        ui.menu_button("Open recent", |ui| {
                            for p in &self.settings.recent {
                                let label = p
                                    .file_name()
                                    .map_or_else(|| p.display().to_string(), |n| {
                                        n.to_string_lossy().into()
                                    });
                                if ui
                                    .button(label)
                                    .on_hover_text(p.display().to_string())
                                    .clicked()
                                {
                                    open_path = Some(p.clone());
                                    ui.close();
                                }
                            }
                        });
                    }
                    if has_doc {
                        ui.separator();
                        if ui
                            .add_enabled(
                                is_dirty,
                                egui::Button::new("Save geometry  Ctrl+Shift+S"),
                            )
                            .clicked()
                        {
                            save_geom = true;
                            ui.close();
                        }
                        if ui.button("Save geometry as…").clicked() {
                            save_geom_as = true;
                            ui.close();
                        }
                        ui.separator();
                        if ui.button("Save view  Ctrl+S").clicked() {
                            save_view = true;
                            ui.close();
                        }
                        if ui.button("Save view as…").clicked() {
                            save_view_as = true;
                            ui.close();
                        }
                        if ui.button("Open view…").clicked() {
                            open_view = true;
                            ui.close();
                        }
                    }
                    ui.separator();
                    if ui.button("Quit").clicked() {
                        ctx.send_viewport_cmd(egui::ViewportCommand::Close);
                    }
                });
                if let Screen::Ready(doc) = &mut self.screen {
                    ui.menu_button("Edit", |ui| {
                        let u = doc.undo_name().map(|n| format!("Undo {n}"));
                        if ui
                            .add_enabled(u.is_some(), egui::Button::new(u.unwrap_or("Undo".into())))
                            .clicked()
                        {
                            doc.undo();
                        }
                        let r = doc.redo_name().map(|n| format!("Redo {n}"));
                        if ui
                            .add_enabled(r.is_some(), egui::Button::new(r.unwrap_or("Redo".into())))
                            .clicked()
                        {
                            doc.redo();
                        }
                    });
                }
                ui.menu_button("View", |ui| {
                    let mut open_sb = self.settings.sidebar_open.unwrap_or(true);
                    if ui
                        .checkbox(&mut open_sb, "Sidebar  Ctrl+[")
                        .changed()
                    {
                        self.settings.sidebar_open = Some(open_sb);
                        self.settings.save();
                    }
                    if let Screen::Ready(doc) = &mut self.screen {
                        ui.separator();
                        let on_cpu = doc.backend_choice() == BackendChoice::Cpu;
                        if ui
                            .selectable_label(!on_cpu, "3D backend: GPU (fast)")
                            .on_hover_text("Fast f32 GPU ray tracer")
                            .clicked()
                        {
                            self.choice = BackendChoice::Auto;
                            doc.set_backend_choice(BackendChoice::Auto);
                        }
                        if ui
                            .selectable_label(on_cpu, "3D backend: CPU (exact, shows overlaps)")
                            .on_hover_text("Exact f64 CPU ray tracer; draws magenta overlap stripes")
                            .clicked()
                        {
                            self.choice = BackendChoice::Cpu;
                            doc.set_backend_choice(BackendChoice::Cpu);
                        }
                    }
                    ui.separator();
                    let cur = self.settings.theme();
                    for (t, name) in [
                        (egui::ThemePreference::Dark, "Dark"),
                        (egui::ThemePreference::Light, "Light"),
                        (egui::ThemePreference::System, "System"),
                    ] {
                        if ui.selectable_label(cur == t, name).clicked() {
                            new_theme = Some(t);
                            ui.close();
                        }
                    }
                });
            });
        });
        if let Some(t) = new_theme {
            self.settings.set_theme(t);
            self.settings.save();
            ctx.set_theme(t);
        }
        if let Some(p) = open_path {
            self.open(p, ctx);
        } else if open || ctx.input(|i| i.key_pressed(egui::Key::O) && i.modifiers.command) {
            self.open_dialog(ctx);
        } else if has_doc
            && (save_geom
                || (is_dirty
                    && ctx.input(|i| {
                        i.key_pressed(egui::Key::S) && i.modifiers.command && i.modifiers.shift
                    })))
        {
            if let Screen::Ready(doc) = &mut self.screen
                && let Err(e) = doc.save_geometry(None)
            {
                self.say(format!("save geometry failed: {e}"));
            }
        } else if has_doc && save_geom_as {
            self.save_geometry_as_dialog();
        } else if has_doc
            && (save_view
                || ctx.input(|i| i.key_pressed(egui::Key::S) && i.modifiers.command && !i.modifiers.shift))
        {
            match self.save_view_to(None) {
                Ok(p) => self.say(format!("saved view to {}", p.display())),
                Err(e) => self.say(format!("save view failed: {e}")),
            }
        } else if has_doc && save_view_as {
            let mut dialog = rfd::FileDialog::new().add_filter("view files", &["json"]);
            if let Some(doc) = self.document() {
                if let Some(dir) = doc.state_path.parent()
                    && !dir.as_os_str().is_empty()
                {
                    dialog = dialog.set_directory(dir);
                }
                if let Some(name) = doc.state_path.file_name() {
                    dialog = dialog.set_file_name(name.to_string_lossy());
                }
            }
            if let Some(p) = dialog.save_file() {
                match self.save_view_to(Some(p)) {
                    Ok(saved) => self.say(format!("saved view to {}", saved.display())),
                    Err(e) => self.say(format!("save view failed: {e}")),
                }
            }
        } else if has_doc && open_view {
            let mut dialog = rfd::FileDialog::new().add_filter("view files", &["json"]);
            if let Some(doc) = self.document()
                && let Some(dir) = doc.state_path.parent()
                && !dir.as_os_str().is_empty()
            {
                dialog = dialog.set_directory(dir);
            }
            if let Some(p) = dialog.pick_file()
                && let Err(e) = self.open_view_from(p)
            {
                self.say(format!("open view failed: {e}"));
            }
        }
    }

    fn document_ui(&mut self, ui: &mut egui::Ui, ctx: &egui::Context) {
        let Screen::Ready(doc) = &mut self.screen else {
            return;
        };
        // Shortcuts (undo/redo, Esc, Hide/Isolate/Show all, Frame, Move, Ruler, Sidebar).
        let (undo, redo, esc, toggle_sb, key_h, key_shift_h, key_alt_h, key_g, key_f, key_t, key_m) =
            ctx.input(|i| {
                (
                    i.key_pressed(egui::Key::Z) && i.modifiers.command && !i.modifiers.shift,
                    (i.key_pressed(egui::Key::Z) && i.modifiers.command && i.modifiers.shift)
                        || (i.key_pressed(egui::Key::Y) && i.modifiers.command),
                    i.key_pressed(egui::Key::Escape),
                    i.key_pressed(egui::Key::OpenBracket) && i.modifiers.command,
                    i.key_pressed(egui::Key::H)
                        && !i.modifiers.command
                        && !i.modifiers.shift
                        && !i.modifiers.alt,
                    i.key_pressed(egui::Key::H)
                        && !i.modifiers.command
                        && i.modifiers.shift
                        && !i.modifiers.alt,
                    i.key_pressed(egui::Key::H)
                        && !i.modifiers.command
                        && !i.modifiers.shift
                        && i.modifiers.alt,
                    i.key_pressed(egui::Key::G)
                        && !i.modifiers.command
                        && !i.modifiers.shift
                        && !i.modifiers.alt,
                    i.key_pressed(egui::Key::F)
                        && !i.modifiers.command
                        && !i.modifiers.shift
                        && !i.modifiers.alt,
                    i.key_pressed(egui::Key::T)
                        && !i.modifiers.command
                        && !i.modifiers.shift
                        && !i.modifiers.alt,
                    i.key_pressed(egui::Key::M)
                        && !i.modifiers.command
                        && !i.modifiers.shift
                        && !i.modifiers.alt,
                )
            });
        if toggle_sb {
            let cur = self.settings.sidebar_open.unwrap_or(true);
            self.settings.sidebar_open = Some(!cur);
            self.settings.save();
        }
        if !ctx.egui_wants_keyboard_input() {
            if undo {
                doc.undo();
            }
            if redo {
                doc.redo();
            }
            if esc {
                if self.placement_gizmo.dragging()
                    || doc.is_dragging_placement()
                    || doc.is_dragging_solid()
                    || doc.is_dragging_face()
                {
                    self.placement_gizmo.cancel(doc);
                    doc.cancel_placement_drag();
                    doc.cancel_solid_drag();
                    doc.cancel_face_drag();
                } else if doc.shared_face_prompt.is_some() {
                    doc.shared_face_prompt = None;
                } else if doc.ruler_anchor.is_some() {
                    doc.ruler_anchor = None;
                } else if doc.tool != Tool::Select {
                    doc.tool = Tool::Select;
                } else if doc.cut_selected.is_some() || doc.slice_selected {
                    doc.select_cut(None);
                    doc.select_slice(false);
                } else {
                    doc.clear_pick();
                    doc.clear_selection();
                }
            }
            if key_t {
                doc.tool = Tool::Move;
            }
            if key_m {
                doc.tool = Tool::Ruler;
            }
            if key_h
                && let Some(r) = doc.target_rule()
            {
                doc.apply(Edit::HideRule(with_contents(r)));
            }
            if key_shift_h
                && let Some(r) = doc.target_rule()
            {
                doc.apply(Edit::Isolate(Some(r)));
            }
            if key_alt_h {
                doc.apply(Edit::ShowAll);
            }
            if key_g
                && let Some(r) = doc.target_rule()
            {
                doc.apply(Edit::GhostRule(r));
            }
            if key_f {
                doc.frame_target();
            }
        }
        // Tool row.
        egui::Panel::top("tools").show(ui, |ui| {
            ui.horizontal(|ui| {
                if ui
                    .selectable_label(doc.tool == Tool::Select, "Select")
                    .on_hover_text("Select tool (Esc): click to pick a volume")
                    .clicked()
                {
                    doc.tool = Tool::Select;
                    doc.ruler_anchor = None;
                }
                if ui
                    .selectable_label(doc.tool == Tool::Move, "Move")
                    .on_hover_text(
                        "Move/rotate tool (T): drag 3D arrows/rings or drag in the slice",
                    )
                    .clicked()
                {
                    doc.tool = Tool::Move;
                    doc.ruler_anchor = None;
                }
                if ui
                    .selectable_label(doc.tool == Tool::Ruler, "Ruler")
                    .on_hover_text("Ruler tool (M): measure distances and layers")
                    .clicked()
                {
                    doc.tool = Tool::Ruler;
                }
                ui.separator();
                ui.label("Colour");
                let mut by = doc.colour_by();
                egui::ComboBox::from_id_salt("colour")
                    .selected_text(by.name())
                    .show_ui(ui, |ui| {
                        for b in [
                            ColourBy::Volume,
                            ColourBy::Material,
                            ColourBy::Depth,
                            ColourBy::Realistic,
                        ] {
                            ui.selectable_value(&mut by, b, b.name());
                        }
                    });
                if by != doc.colour_by() {
                    doc.apply(Edit::Colour(by));
                }
                ui.separator();
                let mut show_air = !doc.scene.hiding.hide_air;
                if ui
                    .toggle_value(&mut show_air, "Air/Gas")
                    .on_hover_text("Show or hide air, vacuum and gas volumes")
                    .changed()
                {
                    doc.apply(Edit::HideAir(!show_air));
                }
                ui.separator();
                ui.label("Level");
                let mut level = doc.scene.hiding.level;
                let level_label = match level {
                    None => "All".to_string(),
                    Some(n) => format!("{n}"),
                };
                egui::ComboBox::from_id_salt("level")
                    .selected_text(level_label)
                    .width(56.0)
                    .show_ui(ui, |ui| {
                        ui.selectable_value(&mut level, None, "All");
                        for n in 0..=doc.max_depth {
                            ui.selectable_value(&mut level, Some(n), format!("{n}"));
                        }
                    });
                if level != doc.scene.hiding.level {
                    doc.apply(Edit::Level(level));
                }
                if doc.scene.hiding.hides_more_than_air() {
                    ui.separator();
                    if ui
                        .button("Show all")
                        .on_hover_text("Clear hidden rules, hidden materials and isolate (Alt+H)")
                        .clicked()
                    {
                        doc.apply(Edit::ShowAll);
                    }
                }
                if doc.scene.hiding.has_ghosts() {
                    ui.separator();
                    if ui
                        .button("No ghosts")
                        .on_hover_text("Remove all ghost shells")
                        .clicked()
                    {
                        doc.apply(Edit::ClearGhosts);
                    }
                }
            });
        });
        // Unsaved geometry edits banner.
        let mut banner_save_as = false;
        if doc.is_dirty() {
            let n = doc.unsaved_edit_count();
            let mut banner_err: Option<String> = None;
            let frame = egui::Frame::new()
                .fill(egui::Color32::from_rgb(78, 54, 16))
                .inner_margin(egui::Margin::symmetric(10, 4));
            egui::Panel::top("unsaved_banner")
                .frame(frame)
                .show(ui, |ui| {
                    ui.horizontal(|ui| {
                        let plural = if n == 1 { "" } else { "s" };
                        let suffix = match doc.reader {
                            talaia_scene::open::Reader::Gdml => "",
                            talaia_scene::open::Reader::Root => " (writes .edits.json)",
                            talaia_scene::open::Reader::Tripoli => " (read-only)",
                        };
                        ui.colored_label(
                            egui::Color32::from_rgb(255, 214, 128),
                            format!("● {n} unsaved geometry edit{plural}{suffix}"),
                        );
                        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                            if ui.button("Discard").clicked() {
                                doc.discard_geometry_edits();
                            }
                            if ui.button("Save as…").clicked() {
                                banner_save_as = true;
                            }
                            if ui.button("Save").clicked()
                                && let Err(e) = doc.save_geometry(None)
                            {
                                banner_err = Some(format!("save geometry failed: {e}"));
                            }
                        });
                    });
                });
            if let Some(err) = banner_err {
                doc.messages.push(err);
            }
        }
        // Prompt when Alt-dragging a placement-shifting face on a shared volume/solid.
        if let Some(msg) = doc.shared_face_prompt.clone() {
            let mut do_make_unique = false;
            let mut dismiss = false;
            let frame = egui::Frame::new()
                .fill(egui::Color32::from_rgb(28, 60, 86))
                .inner_margin(egui::Margin::symmetric(10, 4));
            egui::Panel::top("shared_face_banner")
                .frame(frame)
                .show(ui, |ui| {
                    ui.horizontal(|ui| {
                        ui.colored_label(egui::Color32::from_rgb(180, 230, 255), msg);
                        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                            if ui.button("Dismiss").clicked() {
                                dismiss = true;
                            }
                            if ui.button("Make unique").clicked() {
                                do_make_unique = true;
                            }
                        });
                    });
                });
            if do_make_unique {
                doc.make_unique_solid_picked();
            } else if dismiss {
                doc.shared_face_prompt = None;
            }
        }
        // Status bar.
        let message = self
            .message
            .as_ref()
            .filter(|(_, at)| at.elapsed() < Duration::from_secs(8))
            .map(|(m, _)| m.clone());
        let log = &self.log;
        egui::Panel::bottom("status").show(ui, |ui| {
            ui.horizontal(|ui| {
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    let s = doc.view3d.stats;
                    let on_gpu = doc.view3d.on_gpu();
                    let compiling = doc.gpu_pending();
                    let stats_tip = format!(
                        "{}\npreview {:.1} ms ({} so far), full {:.1} ms ({}), composing {:.1} ms\n\
                         preview scale {} (GPU) / {} (CPU)",
                        doc.view3d.backend_name(),
                        1e3 * s.preview_s,
                        s.previews,
                        1e3 * s.full_s,
                        s.fulls,
                        1e3 * s.compose_s,
                        doc.view3d.preview_scale_gpu,
                        doc.view3d.preview_scale_cpu
                    );
                    // Right-to-left layout: GPU on the far right, then CPU, then detail text.
                    let gpu_tip = match doc.gpu_fallback_reason() {
                        Some(why) => format!("GPU fallback active: {why}\n{stats_tip}"),
                        None => format!("Fast f32 GPU ray tracer\n{stats_tip}"),
                    };
                    if ui
                        .selectable_label(on_gpu, "GPU")
                        .on_hover_text(gpu_tip)
                        .clicked()
                        && (!on_gpu || doc.backend_choice() == BackendChoice::Cpu)
                    {
                        self.choice = BackendChoice::Auto;
                        doc.set_backend_choice(BackendChoice::Auto);
                    }
                    if ui
                        .selectable_label(!on_gpu, "CPU")
                        .on_hover_text(format!(
                            "Exact f64 CPU ray tracer (shows magenta overlap stripes)\n{stats_tip}"
                        ))
                        .clicked()
                        && (on_gpu || doc.backend_choice() != BackendChoice::Cpu)
                    {
                        self.choice = BackendChoice::Cpu;
                        doc.set_backend_choice(BackendChoice::Cpu);
                    }
                    if compiling {
                        ui.weak("GPU compiling…");
                        ui.spinner();
                    } else if let Some(why) = doc.gpu_fallback_reason() {
                        ui.colored_label(ui.visuals().warn_fg_color, "CPU (fallback)")
                            .on_hover_text(why);
                    } else {
                        ui.weak(doc.view3d.backend_name())
                            .on_hover_text(stats_tip);
                    }
                    ui.separator();
                    if let Some((step, secs)) = doc.check_running() {
                        if ui.small_button("Cancel").clicked() {
                            doc.cancel_check();
                        }
                        let text = if step.is_empty() {
                            format!("check: {secs:.1} s")
                        } else {
                            format!("check: {step} ({secs:.1} s)")
                        };
                        ui.label(text);
                        ui.spinner();
                        ui.separator();
                    }
                    if let Some(m) = &message {
                        ui.label(m).on_hover_text(log.join("\n"));
                    } else if !log.is_empty() {
                        ui.weak("log").on_hover_text(log.join("\n"));
                    }
                    ui.separator();
                    ui.with_layout(egui::Layout::left_to_right(egui::Align::Center), |ui| {
                        let text = match &doc.hovered {
                            Some((_, p)) => {
                                let g = &doc.g;
                                let mut t = talaia::describe(g, &p.label);
                                if let Some(talaia::geometry::VolumeKind::Solid { material, .. }) =
                                    p.label.volume(g).map(|v| &g.volumes[v as usize].kind)
                                {
                                    t += &format!("  ·  {}", g.materials[*material as usize].name);
                                }
                                t
                            }
                            None => "—".into(),
                        };
                        ui.add(egui::Label::new(egui::RichText::new(text).monospace()).truncate());
                    });
                });
            });
        });
        // Left sidebar (Find / Materials).
        if self.settings.sidebar_open.unwrap_or(true) {
            let mut sb_action = None;
            let sb_resp = egui::Panel::left("sidebar")
                .resizable(true)
                .default_size(self.settings.sidebar_width.unwrap_or(260.0))
                .show(ui, |ui| {
                    ui.add_space(4.0);
                    sb_action = sidebar::ui(ui, &mut self.sidebar, doc);
                });
            self.settings.sidebar_width = Some(sb_resp.response.rect.width());
            if let Some(act) = sb_action {
                match act {
                    SidebarAction::SelectRule(r) => {
                        if let Err(e) = doc.select_rule(r) {
                            self.sidebar.rule_error = Some(e);
                        }
                    }
                    SidebarAction::ClearSelection => doc.clear_selection(),
                    SidebarAction::HideRule(r) => doc.apply(Edit::HideRule(r)),
                    SidebarAction::RemoveHideRule(i) => doc.apply(Edit::RemoveHideRule(i)),
                    SidebarAction::GhostRule(r) => doc.apply(Edit::GhostRule(r)),
                    SidebarAction::RemoveGhostRule(i) => doc.apply(Edit::RemoveGhostRule(i)),
                    SidebarAction::ClearGhosts => doc.apply(Edit::ClearGhosts),
                    SidebarAction::Isolate(r) => doc.apply(Edit::Isolate(r)),
                    SidebarAction::Frame => doc.frame_target(),
                    SidebarAction::ShowAll => doc.apply(Edit::ShowAll),
                    SidebarAction::ToggleMaterial(m) => doc.apply(Edit::ToggleMaterial(m)),
                    SidebarAction::Problems(pa) => match pa {
                        ProblemsAction::ToggleOnTop(on) => doc.problems_on_top = on,
                        ProblemsAction::StartCheck {
                            scope_selected,
                            opts,
                        } => doc.start_check(scope_selected, opts),
                        ProblemsAction::CancelCheck => doc.cancel_check(),
                        ProblemsAction::GoTo {
                            point,
                            bbox,
                            volumes,
                        } => doc.go_to_problem(point, bbox, volumes),
                        ProblemsAction::IsolateVolumes(volumes) => {
                            if !volumes.is_empty() {
                                doc.apply(Edit::Isolate(Some(Rule::Volumes(volumes))));
                            }
                        }
                    },
                    SidebarAction::Places(pa) => match pa {
                        PlacesAction::SaveView(name) => doc.save_named_view(name),
                        PlacesAction::GoToView(k) => doc.go_to_view(k),
                        PlacesAction::RenameView(k, name) => doc.rename_view(k, name),
                        PlacesAction::DeleteView(k) => doc.delete_view(k),
                        PlacesAction::PinNote(k, note) => doc.apply(Edit::PinNote(k, note)),
                        PlacesAction::GoToPin(k) => doc.go_to_pin(k),
                        PlacesAction::RemovePin(k) => doc.apply(Edit::RemovePin(k)),
                        PlacesAction::ClearPins => doc.apply(Edit::ClearPins),
                    },
                }
            }
        }
        // Inspector.
        let inspector_resp = egui::Panel::right("inspector")
            .resizable(true)
            .default_size(self.settings.inspector_width.unwrap_or(320.0))
            .show(ui, |ui| {
                ui.add_space(4.0);
                if let Some(asked) = inspector::ui(
                    ui,
                    &doc.g,
                    doc.picked.as_ref(),
                    &doc.compiled_hiding,
                    doc.gizmo_frame,
                    doc.is_dragging_placement(),
                    doc.is_dragging_solid(),
                    doc.edit_operand,
                    doc.local_check.as_ref(),
                    &doc.local_fixes,
                    &doc.local_solid_fixes,
                ) {
                    match asked {
                        inspector::Asked::Ancestor(n) => doc.pick_ancestor(n),
                        inspector::Asked::PickPath(path, pt) => doc.pick_path(path, pt),
                        inspector::Asked::HideVolume(name) => {
                            doc.apply(Edit::HideRule(with_contents(Rule::Volumes(vec![name]))));
                        }
                        inspector::Asked::IsolateVolume(name) => {
                            doc.apply(Edit::Isolate(Some(Rule::Volumes(vec![name]))));
                        }
                        inspector::Asked::IsolateProblem { all, solid } => {
                            doc.isolate_problem(all, solid);
                        }
                        inspector::Asked::GhostVolume(name) => {
                            doc.apply(Edit::GhostRule(Rule::Volumes(vec![name])));
                        }
                        inspector::Asked::UnghostVolume(name) => {
                            doc.apply(Edit::UnghostRule(Rule::Volumes(vec![name])));
                        }
                        inspector::Asked::ToggleMaterial(name) => {
                            doc.apply(Edit::ToggleMaterial(name));
                        }
                        inspector::Asked::IsolateMaterial(name) => {
                            doc.apply(Edit::Isolate(Some(Rule::Materials(vec![name]))));
                        }
                        inspector::Asked::Frame => doc.frame_target(),
                        inspector::Asked::Pin(pt) => doc.add_pin(pt),
                        inspector::Asked::MakeUnique => doc.make_unique_picked(),
                        inspector::Asked::BeginPlacementDrag(p) => doc.begin_placement_drag(p),
                        inspector::Asked::StepPlacementDrag(tf) => doc.step_placement_drag(tf),
                        inspector::Asked::CommitPlacementDrag => doc.commit_placement_drag(),
                        inspector::Asked::SetPlacementTransform(p, tf) => {
                            doc.set_placement_transform(p, tf);
                        }
                        inspector::Asked::SetGizmoFrame(f) => doc.gizmo_frame = f,
                        inspector::Asked::MakeUniqueSolid => doc.make_unique_solid_picked(),
                        inspector::Asked::BeginSolidDrag(s) => doc.begin_solid_drag(s),
                        inspector::Asked::StepSolidDrag(val) => doc.step_solid_drag(val),
                        inspector::Asked::CommitSolidDrag => doc.commit_solid_drag(),
                        inspector::Asked::SetSolid(s, val) => doc.set_solid(s, val),
                        inspector::Asked::SelectOperand(op) => doc.edit_operand = op,
                        inspector::Asked::ApplyFaceEdit {
                            solid,
                            new_solid,
                            placement,
                            label,
                        } => doc.apply_face_edit(solid, *new_solid, placement, label),
                    }
                }
            });
        self.settings.inspector_width = Some(inspector_resp.response.rect.width());
        // The views.
        let maximised = &mut self.maximised;
        let cut_handles = &mut self.cut_handles;
        let placement_gizmo = &mut self.placement_gizmo;
        egui::CentralPanel::default_margins().show(ui, |ui| {
            let rect = ui.available_rect_before_wrap();
            let gap = 4.0;
            let (left, right) = match *maximised {
                Some(Where::View3d) => (Some(rect), None),
                Some(Where::Slice) => (None, Some(rect)),
                None => {
                    let mid = rect.center().x;
                    (
                        Some(egui::Rect::from_min_max(rect.min, egui::pos2(mid - gap, rect.max.y))),
                        Some(egui::Rect::from_min_max(egui::pos2(mid + gap, rect.min.y), rect.max)),
                    )
                }
            };
            // Apply a pending frame box to both views once their rects are known.
            if let Some(b) = doc.frame_box_pending.take() {
                let a3 = left
                    .map(|r| (r.width() / r.height().max(1.0)) as f64)
                    .unwrap_or(1.5);
                let as_ = right
                    .map(|r| (r.width() / r.height().max(1.0)) as f64)
                    .unwrap_or(1.0);
                doc.orbit = crate::camera::Orbit::fit(&b, a3);
                doc.slice.frame_box(&b, as_);
            }
            if let Some(r) = left {
                let mut child = ui.new_child(egui::UiBuilder::new().max_rect(r));
                view3d_ui(&mut child, doc, cut_handles, placement_gizmo, maximised);
            }
            if let Some(r) = right {
                let mut child = ui.new_child(egui::UiBuilder::new().max_rect(r));
                slice_ui(&mut child, doc, placement_gizmo, maximised);
            }
        });
        ruler::window(ctx, doc);
        if doc.busy() {
            ctx.request_repaint_after(Duration::from_millis(16));
        }
        if banner_save_as {
            self.save_geometry_as_dialog();
        }
    }

    fn dev_hooks(&mut self, ctx: &egui::Context, ui_ms: f64) {
        if let Some(secs) = self.dev.orbit {
            self.orbit_hook(ctx, secs, ui_ms);
        }
        let Some(out) = self.dev.screenshot.clone() else {
            return;
        };
        let shot = ctx.input(|i| {
            i.raw.events.iter().find_map(|e| match e {
                egui::Event::Screenshot { image, .. } => Some(image.clone()),
                _ => None,
            })
        });
        if let Some(img) = shot {
            let [w, h] = img.size;
            let rgb: Vec<u8> = img.pixels.iter().flat_map(|c| [c.r(), c.g(), c.b()]).collect();
            match talaia_render::png::write_png(&out, w, h, &rgb) {
                Ok(()) => eprintln!("wrote {}", out.display()),
                Err(e) => eprintln!("{e}"),
            }
            ctx.send_viewport_cmd(egui::ViewportCommand::Close);
            return;
        }
        let ready = match &self.screen {
            Screen::Ready(doc) => !doc.busy() && doc.view3d.shot().is_some(),
            Screen::Start { error: Some(e) } => {
                eprintln!("{e}");
                ctx.send_viewport_cmd(egui::ViewportCommand::Close);
                false
            }
            _ => false,
        };
        if ready && !self.screenshot_asked {
            self.screenshot_asked = true;
            ctx.send_viewport_cmd(egui::ViewportCommand::Screenshot(Default::default()));
        }
        ctx.request_repaint_after(Duration::from_millis(30));
    }

    fn orbit_hook(&mut self, ctx: &egui::Context, target_s: f64, ui_ms: f64) {
        match &mut self.screen {
            Screen::Start { error: Some(e) } => {
                eprintln!("{e}");
                ctx.send_viewport_cmd(egui::ViewportCommand::Close);
            }
            Screen::Ready(doc) => {
                let ready = !doc.gpu_pending() && doc.view3d.shot().is_some();
                let now = Instant::now();
                match &mut self.orbit_phase {
                    OrbitPhase::Waiting => {
                        if ready {
                            self.orbit_phase = OrbitPhase::Orbiting {
                                started: now,
                                last_frame: now,
                                previews_start: doc.view3d.stats.previews,
                                frame_ms: Vec::new(),
                                ui_ms: Vec::new(),
                            };
                        }
                        ctx.request_repaint();
                    }
                    OrbitPhase::Orbiting {
                        started,
                        last_frame,
                        previews_start,
                        frame_ms,
                        ui_ms: ui_samples,
                    } => {
                        let dt = now.duration_since(*last_frame).as_secs_f64();
                        *last_frame = now;
                        frame_ms.push(dt * 1e3);
                        ui_samples.push(ui_ms);
                        let elapsed = started.elapsed().as_secs_f64();
                        if elapsed >= target_s {
                            let previews =
                                doc.view3d.stats.previews.saturating_sub(*previews_start);
                            let frame_ms = std::mem::take(frame_ms);
                            let ui_ms = std::mem::take(ui_samples);
                            self.orbit_phase = OrbitPhase::Settling {
                                stopped: now,
                                elapsed_s: elapsed,
                                previews,
                                frame_ms,
                                ui_ms,
                            };
                        } else {
                            // Smooth orbit at 45 deg/s around the target.
                            doc.orbit.state.yaw_deg =
                                (doc.orbit.state.yaw_deg + 45.0 * dt).rem_euclid(360.0);
                        }
                        ctx.request_repaint();
                    }
                    OrbitPhase::Settling {
                        stopped,
                        elapsed_s,
                        previews,
                        frame_ms,
                        ui_ms: ui_samples,
                    } => {
                        let settled = !doc.view3d.busy()
                            && doc
                                .view3d
                                .shot()
                                .is_some_and(|s| !s.preview && s.complete);
                        if settled {
                            let still_ms = stopped.elapsed().as_secs_f64() * 1e3;
                            let p50 = percentile(frame_ms, 0.50);
                            let p95 = percentile(frame_ms, 0.95);
                            let ui_p95 = percentile(ui_samples, 0.95);
                            let pps = *previews as f64 / (*elapsed_s).max(1e-6);
                            eprintln!(
                                "orbit ({}): {:.2} s, {} frames, frame p50={p50:.1} ms p95={p95:.1} ms, \
                                 ui p95={ui_p95:.2} ms, previews={previews} ({pps:.1}/s), \
                                 still-to-full={still_ms:.1} ms",
                                doc.view3d.backend_name(),
                                *elapsed_s,
                                frame_ms.len(),
                            );
                            self.orbit_phase = OrbitPhase::Done;
                            ctx.send_viewport_cmd(egui::ViewportCommand::Close);
                        } else {
                            ctx.request_repaint_after(Duration::from_millis(8));
                        }
                    }
                    OrbitPhase::Done => {}
                }
            }
            _ => {
                ctx.request_repaint_after(Duration::from_millis(30));
            }
        }
    }
}

fn percentile(samples: &[f64], p: f64) -> f64 {
    if samples.is_empty() {
        return 0.0;
    }
    let mut s = samples.to_vec();
    s.sort_by(|a, b| a.total_cmp(b));
    let idx = ((s.len() as f64 - 1.0) * p).round() as usize;
    s[idx.min(s.len() - 1)]
}

fn start_screen(
    ui: &mut egui::Ui,
    error: Option<&str>,
    recent: &[PathBuf],
    want_open: &mut bool,
    picked: &mut Option<PathBuf>,
) {
    egui::CentralPanel::default_margins().show(ui, |ui| {
        ui.vertical_centered(|ui| {
            ui.add_space(ui.available_height() * 0.25);
            ui.heading("talaia");
            ui.add_space(8.0);
            if ui.button("Open…").clicked() {
                *want_open = true;
            }
            ui.add_space(4.0);
            ui.weak("Or drop a .gdml, .talaia.json, .root or .t4 file on the window (Ctrl+O).");
            if let Some(e) = error {
                ui.add_space(12.0);
                ui.colored_label(ui.visuals().error_fg_color, e);
            }
            if !recent.is_empty() {
                ui.add_space(16.0);
                ui.strong("Recent");
                for p in recent {
                    let label = p
                        .file_name()
                        .map_or_else(|| p.display().to_string(), |n| n.to_string_lossy().into());
                    if ui
                        .link(label)
                        .on_hover_text(p.display().to_string())
                        .clicked()
                    {
                        *picked = Some(p.clone());
                    }
                }
            }
        });
    });
}

/// A view's header: its name, its own controls, and maximise.
fn header(
    ui: &mut egui::Ui,
    which: Where,
    maximised: &mut Option<Where>,
    add: impl FnOnce(&mut egui::Ui),
) {
    ui.horizontal(|ui| {
        add(ui);
        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
            let full = *maximised == Some(which);
            if ui
                .small_button(if full { "Restore" } else { "Maximise" })
                .clicked()
            {
                *maximised = if full { None } else { Some(which) };
            }
        });
    });
}

/// A popup button for settings that stays open while widgets inside it are clicked
/// (unlike `ui.menu_button`, which closes on any click), closing only on click outside
/// or `Esc`.
fn settings_button(
    ui: &mut egui::Ui,
    text: impl Into<egui::WidgetText>,
    content: impl FnOnce(&mut egui::Ui),
) -> egui::Response {
    let config = egui::containers::menu::MenuConfig::new()
        .close_behavior(egui::PopupCloseBehavior::CloseOnClickOutside);
    egui::containers::menu::MenuButton::new(text.into())
        .config(config)
        .ui(ui, content)
        .0
}

fn section_label(doc: &Document) -> String {
    let n = doc.scene.cuts.len();
    let on = doc.scene.cuts_on().count();
    match (n, on) {
        (0, _) => "Section".to_string(),
        (n, on) if on == n => format!("Section · {n}"),
        (n, on) => format!("Section · {on} of {n}"),
    }
}

fn section_menu_ui(ui: &mut egui::Ui, doc: &mut Document) {
    ui.set_min_width(300.0);
    let mut add_cut: Option<CutState> = None;
    let mut toggle_cut: Option<(usize, bool)> = None;
    let mut set_cut: Option<(usize, CutState)> = None;
    let mut remove_cut: Option<usize> = None;
    let mut clear_cuts = false;
    let mut select_cut: Option<Option<usize>> = None;

    ui.horizontal_wrapped(|ui| {
        let zone_box = if doc.scene.hiding.isolate.is_some() {
            Some(doc.active_region())
        } else {
            doc.picked
                .as_ref()
                .and_then(|p| p.world_box)
                .filter(|b| !b.is_empty() && b.is_finite())
        };
        let focus = if doc.scene.hiding.isolate.is_some() {
            doc.section_center()
        } else {
            doc.picked
                .as_ref()
                .map_or(doc.region.center(), |p| p.point)
        };
        if ui
            .button("+ plane")
            .on_hover_text("Through the isolated zone centre (or picked point), cutting away the side facing you")
            .clicked()
        {
            add_cut = Some(cuts::plane_facing(doc, focus, zone_box));
        }
        if ui
            .button("+ wedge")
            .on_hover_text("A quarter wedge about z, open towards you")
            .clicked()
        {
            let p = if doc.scene.hiding.isolate.is_some() {
                doc.section_center()
            } else {
                zone_box.map_or_else(|| doc.section_center(), |b| b.center())
            };
            add_cut = Some(cuts::wedge_facing(doc, p, zone_box));
        }
        if ui
            .button("+ section box")
            .on_hover_text("Only what is inside: around the picked volume, or the middle half")
            .clicked()
        {
            add_cut = Some(cuts::section_box(doc));
        }
        if !doc.scene.cuts.is_empty()
            && ui
                .button("Remove all")
                .on_hover_text("Remove every cut (undoable with Ctrl+Z)")
                .clicked()
        {
            clear_cuts = true;
        }
    });

    if !doc.scene.cuts.is_empty() {
        ui.separator();
    }
    let speed = 0.002 * doc.orbit.radius;
    for (k, c) in doc.scene.cuts.iter().enumerate() {
        let selected = doc.cut_selected == Some(k);
        let on = doc.scene.cut_on(k);
        let id = ui.make_persistent_id(("cut_row", k));
        let mut state = egui::collapsing_header::CollapsingState::load_with_default_open(
            ui.ctx(),
            id,
            selected,
        );
        state.set_open(selected);
        let (toggle_resp, header_resp, _) = state
            .show_header(ui, |ui| {
                let mut want = on;
                if ui
                    .checkbox(&mut want, "")
                    .on_hover_text(if on {
                        "On: click to turn off (kept, cutting nothing)"
                    } else {
                        "Off: click to enable again"
                    })
                    .changed()
                {
                    toggle_cut = Some((k, want));
                }
                let mut title = egui::RichText::new(format!("{}  {}", k + 1, c.describe()));
                title = if on { title.strong() } else { title.weak() };
                ui.selectable_label(selected, title)
            })
            .body(|ui| {
                let mut next = *c;
                let mut changed = false;
                if ui.small_button("Remove").clicked() {
                    remove_cut = Some(k);
                }
                let drag = |ui: &mut egui::Ui, v: &mut f64, prefix: &str, spd: f64| {
                    ui.add(egui::DragValue::new(v).prefix(prefix).speed(spd))
                        .changed()
                };
                match &mut next {
                    CutState::Plane { point, normal, .. } => {
                        ui.horizontal(|ui| {
                            ui.weak("point");
                            for (i, p) in point.iter_mut().enumerate() {
                                changed |= drag(ui, p, ["x ", "y ", "z "][i], speed);
                            }
                        });
                        ui.horizontal(|ui| {
                            ui.weak("normal");
                            for (i, n) in normal.iter_mut().enumerate() {
                                changed |= drag(ui, n, ["x ", "y ", "z "][i], 0.01);
                            }
                            if ui.small_button("flip").clicked() {
                                *normal = normal.map(|x| -x);
                                changed = true;
                            }
                        });
                        let n = talaia::vec3::normalize(*normal);
                        let radial_key = ui.make_persistent_id(("cut_radial_axis", k));
                        let stored_radial: Option<usize> = ui
                            .ctx()
                            .data(|d| d.get_temp::<usize>(radial_key))
                            .filter(|&ax| cuts::radial_angle(ax, n).is_some());
                        let aligned = if stored_radial.is_some() {
                            None
                        } else {
                            cuts::along_axis(n)
                        };
                        let radial = if let Some(ax) = stored_radial {
                            cuts::radial_angle(ax, n).map(|phi| (ax, phi))
                        } else if aligned.is_some() {
                            None
                        } else {
                            [2, 0, 1]
                                .into_iter()
                                .find_map(|ax| cuts::radial_angle(ax, n).map(|phi| (ax, phi)))
                        };
                        ui.horizontal(|ui| {
                            ui.weak("plane");
                            for (name, ax) in [("x", 0), ("y", 1), ("z", 2)] {
                                if ui.selectable_label(aligned == Some(ax), name).clicked() {
                                    ui.ctx().data_mut(|d| d.remove::<usize>(radial_key));
                                    let mut e = [0.0; 3];
                                    e[ax] = if n[ax] < 0.0 { -1.0 } else { 1.0 };
                                    *normal = e;
                                    changed = true;
                                }
                            }
                            if ui
                                .selectable_label(radial.is_some(), "radial")
                                .on_hover_text("Through an axis (z), turned to angle φ")
                                .clicked()
                                && radial.is_none()
                            {
                                ui.ctx().data_mut(|d| d.insert_temp(radial_key, 2usize));
                                if cuts::radial_angle(2, n).is_none() {
                                    *normal = cuts::radial_normal(2, 0.0);
                                    changed = true;
                                }
                            }
                            if ui
                                .small_button("view")
                                .on_hover_text("Facing the camera")
                                .clicked()
                            {
                                ui.ctx().data_mut(|d| d.remove::<usize>(radial_key));
                                *normal = doc.orbit.forward().map(|x| -x);
                                changed = true;
                            }
                        });
                        if let Some(ax) = aligned {
                            let (lo, hi) = (doc.region.lo[ax], doc.region.hi[ax]);
                            let was = point[ax];
                            ui.add(
                                egui::Slider::new(&mut point[ax], lo..=hi)
                                    .clamping(egui::SliderClamping::Never)
                                    .text("at (mm)"),
                            );
                            changed |= point[ax] != was;
                        }
                        if let Some((ax, phi)) = radial {
                            ui.horizontal(|ui| {
                                ui.weak("axis");
                                for (name, a) in [("z", 2), ("x", 0), ("y", 1)] {
                                    if ui.selectable_label(ax == a, name).clicked() && ax != a {
                                        ui.ctx().data_mut(|d| d.insert_temp(radial_key, a));
                                        *normal = cuts::radial_normal(a, 0.0);
                                        changed = true;
                                    }
                                }
                            });
                            let mut p = phi;
                            ui.add(
                                egui::Slider::new(&mut p, -180.0..=180.0)
                                    .clamping(egui::SliderClamping::Never)
                                    .text("φ °"),
                            );
                            if (p - phi).abs() > 1e-9 {
                                ui.ctx().data_mut(|d| d.insert_temp(radial_key, ax));
                                *normal = cuts::radial_normal(ax, p);
                                changed = true;
                            }
                        }
                    }
                    CutState::Wedge {
                        point,
                        axis,
                        zero,
                        from,
                        to,
                        ..
                    } => {
                        let cur_ax = cuts::along_axis(talaia::vec3::normalize(*axis));
                        ui.horizontal(|ui| {
                            ui.weak("axis");
                            for (name, k) in [("x", 0), ("y", 1), ("z", 2)] {
                                if ui.selectable_label(cur_ax == Some(k), name).clicked()
                                    && cur_ax != Some(k)
                                {
                                    let (ax, z0) = cuts::RADIAL[k];
                                    *axis = ax;
                                    *zero = z0;
                                    changed = true;
                                }
                            }
                        });
                        ui.horizontal(|ui| {
                            changed |= drag(ui, from, "from ", 0.5);
                            changed |= drag(ui, to, "to ", 0.5);
                            ui.label("°");
                        });
                        ui.horizontal(|ui| {
                            ui.weak("axis through");
                            changed |= drag(ui, &mut point[0], "x ", speed);
                            changed |= drag(ui, &mut point[1], "y ", speed);
                            changed |= drag(ui, &mut point[2], "z ", speed);
                        });
                    }
                    CutState::Box { lo, hi, keep } => {
                        ui.horizontal(|ui| {
                            ui.weak("center");
                            for (i, prefix) in ["x ", "y ", "z "].iter().enumerate() {
                                let old = 0.5 * (lo[i] + hi[i]);
                                let mut c = old;
                                if drag(ui, &mut c, prefix, speed) {
                                    let d = c - old;
                                    lo[i] += d;
                                    hi[i] += d;
                                    changed = true;
                                }
                            }
                        });
                        for (name, v) in [("min", lo), ("max", hi)] {
                            ui.horizontal(|ui| {
                                ui.weak(name);
                                for (i, x) in v.iter_mut().enumerate() {
                                    changed |= drag(ui, x, ["x ", "y ", "z "][i], speed);
                                }
                            });
                        }
                        changed |= ui.checkbox(keep, "keep only the inside").changed();
                    }
                }
                if changed {
                    set_cut = Some((k, next));
                }
            });
        if toggle_resp.clicked() || header_resp.inner.clicked() {
            select_cut = Some(if selected { None } else { Some(k) });
        }
    }

    if let Some(c) = add_cut {
        doc.apply(Edit::AddCut(c));
    }
    if let Some((k, on)) = toggle_cut {
        doc.apply(Edit::CutOn(k, on));
    }
    if let Some((k, c)) = set_cut {
        doc.apply(Edit::SetCut(k, c));
    }
    if let Some(k) = remove_cut {
        doc.apply(Edit::RemoveCut(k));
    }
    if clear_cuts {
        doc.apply(Edit::ClearCuts);
    }
    if let Some(sel) = select_cut {
        doc.select_cut(sel);
    }

    ui.separator();
    ui.checkbox(&mut doc.show_cuts, "Show cuts in 3D")
        .on_hover_text("Outlines and handles (off: they still cut; the selected cut stays shown)");
    ui.checkbox(&mut doc.slice_in_3d, "Slice plane in 3D")
        .on_hover_text("Show the 2D slice plane rectangle and its 3D handles");
    let mut cut_slice = doc.cut_at_slice;
    if ui
        .checkbox(&mut cut_slice, "Cut 3D at the slice")
        .on_hover_text("Cut away the side of the 2D slice plane facing the camera")
        .changed()
    {
        doc.set_cut_at_slice(cut_slice);
    }
}

fn view3d_ui(
    ui: &mut egui::Ui,
    doc: &mut Document,
    cut_handles: &mut CutHandles,
    placement_gizmo: &mut PlacementGizmo,
    maximised: &mut Option<Where>,
) {
    let mut fit = false;
    let mut fit_selection = false;
    let sec_label = section_label(doc);
    header(ui, Where::View3d, maximised, |ui| {
        ui.strong("3D");
        fit = ui.small_button("Fit").clicked();
        let has_selection = doc
            .picked
            .as_ref()
            .and_then(|p| p.world_box)
            .is_some_and(|b| !b.is_empty() && b.is_finite())
            || doc.selection.is_some();
        fit_selection = ui
            .add_enabled(has_selection, egui::Button::new("Fit sel.").small())
            .on_hover_text("Fit to selection: frame the 3D view on the selected volume or Find rule")
            .clicked();
        let mut ortho = doc.orbit.state.ortho;
        if ui.toggle_value(&mut ortho, "Ortho").changed() {
            doc.orbit.state.ortho = ortho;
        }
        settings_button(ui, sec_label, |ui| section_menu_ui(ui, doc));
        settings_button(ui, "Display", |ui| {
            ui.checkbox(&mut doc.view3d.outlines, "Outlines");
            ui.checkbox(&mut doc.view3d.reproject, "Reproject while moving");
            ui.checkbox(&mut doc.show_axes_3d, "XYZ axes")
                .on_hover_text("Draw world-origin XYZ coordinate frame axes");
            ui.separator();
            ui.checkbox(&mut doc.problems_on_top, "Show problems in 3D")
                .on_hover_text("Draw found problem boxes and slice-seen markers over everything");
        });
    });
    let rect = ui.available_rect_before_wrap();
    doc.view3d_height = rect.height().max(1.0);
    let response = ui.allocate_rect(rect, egui::Sense::click_and_drag());
    response.widget_info(|| egui::WidgetInfo::labeled(egui::WidgetType::Other, true, "3D view"));
    let ppp = ui.ctx().pixels_per_point();
    let (w, h) = (
        ((rect.width() * ppp).round() as usize).max(1),
        ((rect.height() * ppp).round() as usize).max(1),
    );
    if doc.fit_pending {
        doc.fit_3d(w as f64 / h as f64);
        doc.fit_pending = false;
    } else if fit {
        if let Some(iso) = doc.scene.hiding.isolate.clone() {
            doc.frame_rule(&iso);
        } else {
            doc.fit_3d(w as f64 / h as f64);
        }
    } else if fit_selection {
        doc.fit_selection_3d(w as f64 / h as f64);
    }
    let mut over_gizmo = gizmo::ui(ui, rect, &mut doc.orbit);
    if doc.show_axes_3d
        && let Some(tr) = gizmo::triad_rect(rect, doc.axes_offset_3d)
        && ui
            .input(|i| i.pointer.hover_pos().or_else(|| i.pointer.interact_pos()))
            .is_some_and(|p| tr.contains(p))
    {
        over_gizmo = true;
    }
    if !over_gizmo {
        navigation::navigate_3d(ui, &response, rect, doc);
    }
    let mut cam = doc.camera_for(w, h);
    let handle_taken = if !over_gizmo {
        let proj = Proj {
            cam: &cam,
            rect,
            ppp,
        };
        placement_gizmo.input_face_3d(&proj, &response, doc)
            || placement_gizmo.input_3d(&proj, &response, doc)
            || cut_handles.input(&proj, &response, doc)
    } else {
        false
    };
    if handle_taken {
        cam = doc.camera_for(w, h);
    }
    doc.camera = Some(cam.clone());
    let proj = Proj {
        cam: &cam,
        rect,
        ppp,
    };
    if !over_gizmo && !handle_taken {
        if response.dragged() {
            if matches!(doc.hovered, Some((Where::View3d, _))) {
                doc.hovered = None;
            }
        } else if let Some((i, j)) = response.hover_pos().and_then(|p| proj.pixel(p)) {
            doc.pick_3d(i, j, false);
        } else if matches!(doc.hovered, Some((Where::View3d, _))) {
            doc.hovered = None;
        }
        match doc.tool {
            Tool::Select | Tool::Move => {
                if response.clicked_by(egui::PointerButton::Primary)
                    && let Some((i, j)) =
                        response.interact_pointer_pos().and_then(|p| proj.pixel(p))
                {
                    doc.pick_3d(i, j, true);
                }
            }
            Tool::Ruler => match doc.ruler_mode {
                RulerMode::TwoPoints => {
                    if response.drag_started_by(egui::PointerButton::Primary)
                        && let Some((i, j)) =
                            response.interact_pointer_pos().and_then(|p| proj.pixel(p))
                    {
                        if let Some((Where::View3d, pk)) = &doc.hovered {
                            doc.ruler_anchor = Some(pk.point);
                        } else {
                            doc.set_ruler_anchor_3d(i, j);
                        }
                    }
                    if response.drag_stopped_by(egui::PointerButton::Primary)
                        && let Some(a) = doc.ruler_anchor.take()
                        && let Some((i, j)) =
                            response.interact_pointer_pos().and_then(|p| proj.pixel(p))
                    {
                        doc.measure_ruler_to_3d(a, i, j);
                    }
                    if response.clicked_by(egui::PointerButton::Primary)
                        && let Some((i, j)) =
                            response.interact_pointer_pos().and_then(|p| proj.pixel(p))
                    {
                        if let Some(a) = doc.ruler_anchor.take() {
                            doc.measure_ruler_to_3d(a, i, j);
                        } else {
                            doc.set_ruler_anchor_3d(i, j);
                        }
                    }
                }
                RulerMode::Layers => {
                    if response.clicked_by(egui::PointerButton::Primary)
                        && let Some((i, j)) =
                            response.interact_pointer_pos().and_then(|p| proj.pixel(p))
                    {
                        doc.ruler_layers_3d(i, j);
                    }
                }
            },
        }
    }
    if response.secondary_clicked() {
        doc.context_target = doc
            .hovered
            .as_ref()
            .map(|(_, p)| p.clone())
            .or_else(|| doc.picked.clone());
    }
    response.context_menu(|ui| view_context_menu(ui, doc));
    let painter = ui.painter_at(rect);
    painter.rect_filled(
        rect,
        0.0,
        egui::Color32::from_rgb(
            crate::view3d::BACKGROUND[0],
            crate::view3d::BACKGROUND[1],
            crate::view3d::BACKGROUND[2],
        ),
    );
    let look = doc.look_3d();
    doc.view3d.frame(&painter, rect, cam.clone(), look);
    // Cut outlines, 3D slice plane rectangle, and interactive handles.
    cut_handles.overlay(&proj, &response, doc, &painter);
    // 3D placement move/rotate gizmo (when Move tool is active) and Alt-drag face overlay.
    placement_gizmo.overlay_3d(&proj, &response, doc, &painter);
    placement_gizmo.overlay_face_3d(&proj, &response, doc, &painter);
    // Found problem boxes and slice-seen overlap markers (when enabled).
    problems::draw_overlay(&proj, doc, &painter);
    // Ruler line, boundary ticks, and live preview.
    ruler::draw_3d(&proj, doc.ruler.as_ref(), doc.ruler_pending(), &painter);
    // Pins and their banners.
    places::draw_pins_3d(&proj, doc, &painter);
    if doc.tool == Tool::Ruler
        && doc.ruler_mode == RulerMode::Layers
        && let Some((Where::View3d, pk)) = &doc.hovered
        && let Some(n) = pk.normal
    {
        ruler::draw_hover_normal_3d(&proj, pk.point, talaia::vec3::scale(n, -1.0), &painter);
    }
    // The picked instance's box, and the pivot of a drag.
    let to_screen = |p: talaia::Vec3| {
        project(&cam, p).map(|[x, y]| egui::pos2(rect.min.x + x as f32 / ppp, rect.min.y + y as f32 / ppp))
    };
    if let Some(b) = doc.picked.as_ref().and_then(|p| p.world_box) {
        let corner = |k: usize| {
            [
                if k & 1 == 0 { b.lo[0] } else { b.hi[0] },
                if k & 2 == 0 { b.lo[1] } else { b.hi[1] },
                if k & 4 == 0 { b.lo[2] } else { b.hi[2] },
            ]
        };
        let c = egui::Color32::from_rgb(PICKED[0], PICKED[1], PICKED[2]);
        for a in 0..8usize {
            for bit in [1usize, 2, 4] {
                let bb = a | bit;
                if bb == a {
                    continue;
                }
                if let (Some(p), Some(q)) = (to_screen(corner(a)), to_screen(corner(bb))) {
                    painter.line_segment([p, q], egui::Stroke::new(3.0, egui::Color32::BLACK));
                    painter.line_segment([p, q], egui::Stroke::new(1.5, c));
                }
            }
        }
    }
    if let Some(p) = doc.drag_pivot.and_then(to_screen) {
        painter.circle_stroke(p, 5.0, egui::Stroke::new(2.0, egui::Color32::from_rgb(90, 150, 255)));
    }
    if doc.show_axes_3d {
        let [f, r, u] = cam.basis();
        let out_n = [-f[0], -f[1], -f[2]];
        gizmo::triad_widget(
            ui,
            "axes_3d",
            rect,
            r,
            u,
            out_n,
            &mut doc.axes_offset_3d,
        );
    }
}

fn slice_ui(
    ui: &mut egui::Ui,
    doc: &mut Document,
    placement_gizmo: &mut PlacementGizmo,
    maximised: &mut Option<Where>,
) {
    let rect = ui.available_rect_before_wrap();
    let aspect = (rect.width() / rect.height().max(1.0)) as f64;
    let mut moving = false;
    header(ui, Where::Slice, maximised, |ui| {
        ui.strong("Slice");
        let is_radial = doc.slice.state.radial.is_some();
        for (a, n) in [(Axis::X, "x"), (Axis::Y, "y"), (Axis::Z, "z")] {
            if ui
                .selectable_label(!is_radial && doc.slice.state.axis == a, n)
                .on_hover_text(format!("The plane {n} = const"))
                .clicked()
            {
                doc.slice.set_axis(a, aspect);
            }
        }
        if ui
            .selectable_label(is_radial, "radial")
            .on_hover_text("A plane through an axis (z), turned to angle φ")
            .clicked()
            && !is_radial
        {
            let p = doc.section_center();
            doc.slice.set_radial(Radial::about_z(p, 0.0), aspect);
        }
        let (lo, hi) = doc.slice.at_range();
        let span = (hi - lo).abs().max(1.0);
        if let Some(r) = &mut doc.slice.state.radial {
            let resp = ui
                .add(
                    egui::DragValue::new(&mut r.phi)
                        .range(-180.0..=180.0)
                        .speed(0.25)
                        .prefix("φ ")
                        .suffix("°")
                        .max_decimals(2),
                )
                .on_hover_text("Plane angle about its axis (PageUp / PageDown: 1°, Shift: 10°)");
            moving = resp.dragged() || resp.has_focus();
            settings_button(ui, "Axis", |ui| {
                let cur_ax = r.axis_index();
                ui.horizontal(|ui| {
                    ui.weak("along");
                    for (name, k) in [("x", 0), ("y", 1), ("z", 2)] {
                        if ui.selectable_label(cur_ax == Some(k), name).clicked()
                            && cur_ax != Some(k)
                        {
                            let (ax, zero) = cuts::RADIAL[k];
                            r.axis = ax;
                            r.zero = zero;
                        }
                    }
                });
                let spd = span / 500.0;
                ui.horizontal(|ui| {
                    ui.weak("point");
                    for (i, prefix) in ["x ", "y ", "z "].iter().enumerate() {
                        ui.add(egui::DragValue::new(&mut r.point[i]).prefix(*prefix).speed(spd));
                    }
                });
                ui.horizontal(|ui| {
                    ui.weak("offset");
                    ui.add(
                        egui::DragValue::new(&mut doc.slice.state.at)
                            .speed(spd)
                            .suffix(" mm"),
                    );
                });
            })
            .on_hover_text("Axis and offset of the radial plane");
        } else {
            let axis = doc.slice.state.axis;
            let resp = ui
                .add(
                    egui::DragValue::new(&mut doc.slice.state.at)
                        .speed(span / 500.0)
                        .suffix(" mm")
                        .max_decimals(3),
                )
                .on_hover_text(format!(
                    "where the plane cuts {} (drag, or PageUp / PageDown over the slice)",
                    axis_name(axis.index())
                ));
            moving = resp.dragged() || resp.has_focus();
        }
        if ui.small_button("Fit").clicked() {
            if let Some(iso) = doc.scene.hiding.isolate.clone() {
                doc.frame_rule(&iso);
            } else {
                doc.slice.fit(aspect);
            }
        }
        settings_button(ui, "Display", |ui| {
            let mut on = doc.slice.outlines.is_some();
            if ui
                .checkbox(&mut on, "Outlines")
                .on_hover_text("Draw boundary edges between volumes or materials")
                .changed()
            {
                doc.slice.outlines = if on { Some(Outlines::Volume) } else { None };
            }
            if let Some(mode) = &mut doc.slice.outlines {
                ui.indent("slice_outlines_by", |ui| {
                    ui.radio_value(mode, Outlines::Volume, "Between volumes");
                    ui.radio_value(mode, Outlines::Material, "Between materials");
                });
            }
            ui.separator();
            ui.checkbox(&mut doc.show_axes_slice, "XYZ axes")
                .on_hover_text("Draw projected origin axes and corner axis triad");
        });
        if let Some(r) = doc.slice.state.radial {
            let up = r.axis_index().map_or("axis", axis_name);
            ui.weak(format!("r right, {up} up"));
        } else {
            let (a, b) = plane_axes(doc.slice.state.axis);
            ui.weak(format!("{} right, {} up", axis_name(a), axis_name(b)));
        }
    });
    if moving != doc.slice_moving {
        doc.slice_moving = moving;
        ui.ctx().request_repaint();
    }
    let look = doc.look_slice();
    let (events, response) = doc.slice.ui(ui, look);
    let slice_painter = ui.painter_at(response.rect);
    let over_slice_axes = if doc.show_axes_slice {
        let fr = doc.slice.state.frame();
        gizmo::triad_widget(
            ui,
            "axes_slice",
            response.rect,
            fr.u,
            fr.v,
            fr.n,
            &mut doc.axes_offset_slice,
        )
    } else {
        false
    };
    ruler::draw_slice(
        &doc.slice.state,
        response.rect,
        doc.ruler.as_ref(),
        doc.ruler_pending(),
        &slice_painter,
    );
    places::draw_pins_slice(&slice_painter, response.rect, doc);
    if doc.tool == Tool::Ruler
        && doc.ruler_mode == RulerMode::Layers
        && let Some((pt, n)) = doc.ruler_slice_hover
    {
        ruler::draw_hover_normal_slice(&doc.slice.state, response.rect, pt, n, &slice_painter);
    }
    if response.secondary_clicked() {
        doc.context_target = doc
            .hovered
            .as_ref()
            .map(|(_, p)| p.clone())
            .or_else(|| doc.picked.clone());
    }
    response.context_menu(|ui| view_context_menu(ui, doc));
    let mpp = doc.slice.state.width / response.rect.width().max(1.0) as f64;
    let snap_radius = (16.0 * mpp).max(1e-3);
    let alt_down = ui.input(|i| i.modifiers.alt);
    if let Some(p) = events.hovered {
        doc.pick_slice(p, false);
        if doc.tool == Tool::Ruler && doc.ruler_mode == RulerMode::Layers {
            doc.probe_ruler_slice(p, snap_radius);
        } else {
            doc.ruler_slice_hover = None;
        }
        if alt_down && !doc.is_dragging_face() {
            doc.probe_face_slice(p, snap_radius);
        } else if !alt_down {
            doc.face_slice_hover = None;
        }
    } else if matches!(doc.hovered, Some((Where::Slice, _))) {
        doc.hovered = None;
        doc.ruler_slice_hover = None;
        doc.face_slice_hover = None;
    } else if !alt_down {
        doc.face_slice_hover = None;
    }
    let slice_face_taken = !over_slice_axes
        && placement_gizmo.input_face_slice(&events, &response, snap_radius, doc);
    placement_gizmo.overlay_face_slice(
        &doc.slice.state,
        response.rect,
        &response,
        doc,
        &slice_painter,
    );
    if !over_slice_axes && !slice_face_taken {
        match doc.tool {
            Tool::Select => {
                if let Some(p) = events.clicked {
                    doc.pick_slice(p, true);
                }
            }
            Tool::Move => {
                placement_gizmo.input_slice(&events, doc);
            }
            Tool::Ruler => match doc.ruler_mode {
                RulerMode::TwoPoints => {
                    if let Some(p) = events.drag_started {
                        doc.ruler_anchor = Some(p);
                    }
                    if let Some(p) = events.drag_stopped
                        && let Some(a) = doc.ruler_anchor.take()
                    {
                        doc.measure_ruler(a, p);
                    }
                    if let Some(p) = events.clicked {
                        if let Some(a) = doc.ruler_anchor.take() {
                            doc.measure_ruler(a, p);
                        } else {
                            doc.ruler_anchor = Some(p);
                        }
                    }
                }
                RulerMode::Layers => {
                    if let Some(p) = events.clicked {
                        doc.ruler_layers_slice(p, snap_radius);
                    }
                }
            },
        }
    }
}

fn view_context_menu(ui: &mut egui::Ui, doc: &mut Document) {
    let target = doc.context_target.clone();
    let target_v = target.as_ref().and_then(|pk| pk.volume(&doc.g));
    let picked_v = doc.picked.as_ref().and_then(|pk| pk.volume(&doc.g));
    if let Some(v) = target_v {
        let (vname, mname) = {
            let vol = &doc.g.volumes[v as usize];
            let mname = match vol.kind {
                VolumeKind::Solid { material, .. } => Some(doc.g.materials[material as usize].name.clone()),
                VolumeKind::Assembly => None,
            };
            (vol.name.clone(), mname)
        };
        let short = short_name(&vname).to_string();
        if ui
            .add(egui::Button::new(format!("Hide {short}")).shortcut_text("H"))
            .clicked()
        {
            doc.apply(Edit::HideRule(with_contents(Rule::Volumes(vec![vname.clone()]))));
            ui.close();
        }
        if ui
            .add(egui::Button::new(format!("Isolate {short}")).shortcut_text("Shift+H"))
            .clicked()
        {
            doc.apply(Edit::Isolate(Some(Rule::Volumes(vec![vname.clone()]))));
            ui.close();
        }
        if let Some(pv) = picked_v
            && pv != v
        {
            let pvname = doc.g.volumes[pv as usize].name.clone();
            let pshort = short_name(&pvname).to_string();
            if ui.button(format!("Isolate selected {pshort}")).clicked() {
                doc.apply(Edit::Isolate(Some(Rule::Volumes(vec![pvname]))));
                ui.close();
            }
        }
        if doc.compiled_hiding.is_ghost(v) {
            if ui.button(format!("Unghost {short}")).clicked() {
                doc.apply(Edit::UnghostRule(Rule::Volumes(vec![vname])));
                ui.close();
            }
        } else if ui
            .add(egui::Button::new(format!("Ghost {short}")).shortcut_text("G"))
            .clicked()
        {
            doc.apply(Edit::GhostRule(Rule::Volumes(vec![vname])));
            ui.close();
        }
        if let Some(mname) = mname {
            let mshort = short_name(&mname).to_string();
            let hidden = doc.scene.hiding.is_material_hidden(&mname);
            let label = if hidden {
                format!("Show material {mshort}")
            } else {
                format!("Hide material {mshort}")
            };
            if ui.button(label).clicked() {
                doc.apply(Edit::ToggleMaterial(mname.clone()));
                ui.close();
            }
            if ui.button(format!("Isolate material {mshort}")).clicked() {
                doc.apply(Edit::Isolate(Some(Rule::Materials(vec![mname]))));
                ui.close();
            }
        }
        ui.separator();
    }
    if let Some(pk) = &target {
        let p = pk.point;
        if ui.button("Slice here").clicked() {
            doc.slice.slice_through(p);
            ui.close();
        }
        if ui.button("Radial slice through here").clicked() {
            let axis_pt = doc.section_center();
            let aspect = doc.slice.last_aspect;
            doc.slice.radial_through(p, axis_pt, aspect);
            ui.close();
        }
        if ui.button("Pin here").clicked() {
            doc.add_pin(p);
            ui.close();
        }
        ui.menu_button("Cut here", |ui| {
            let cut_box = target
                .as_ref()
                .and_then(|t| t.world_box)
                .filter(|b| !b.is_empty() && b.is_finite());
            if ui
                .button("Plane facing view")
                .on_hover_text("Perpendicular to the 3D camera, cutting away the side in front")
                .clicked()
            {
                let cut = cuts::plane_facing(doc, p, cut_box);
                doc.apply(Edit::AddCut(cut));
                ui.close();
            }
            for (label, ax) in [("Plane x", 0), ("Plane y", 1), ("Plane z", 2)] {
                if ui.button(label).clicked() {
                    let eye = doc.orbit.eye();
                    let mut normal = [0.0; 3];
                    normal[ax] = if eye[ax] >= p[ax] { 1.0 } else { -1.0 };
                    doc.apply(Edit::AddCut(CutState::Plane {
                        point: p,
                        normal,
                        max_radius: cut_box.as_ref().and_then(cuts::box_half_extent),
                    }));
                    ui.close();
                }
            }
            ui.separator();
            if ui.button("Wedge here").clicked() {
                let cut = cuts::wedge_facing(doc, p, cut_box);
                doc.apply(Edit::AddCut(cut));
                ui.close();
            }
        });
        ui.separator();
    }
    if ui
        .add(egui::Button::new("Frame").shortcut_text("F"))
        .clicked()
    {
        doc.frame_target();
        ui.close();
    }
    if doc.scene.hiding.hides_more_than_air()
        && ui
            .add(egui::Button::new("Show all").shortcut_text("Alt+H"))
            .clicked()
    {
        doc.apply(Edit::ShowAll);
        ui.close();
    }
    if doc.scene.hiding.has_ghosts() && ui.button("No ghosts").clicked() {
        doc.apply(Edit::ClearGhosts);
        ui.close();
    }
}

fn sample_names(names: &[String]) -> String {
    const LIMIT: usize = 5;
    if names.is_empty() {
        return String::new();
    }
    let shown: Vec<&str> = names.iter().take(LIMIT).map(|s| short_name(s)).collect();
    if names.len() > LIMIT {
        format!("e.g. {}, …", shown.join(", "))
    } else {
        format!("e.g. {}", shown.join(", "))
    }
}

/// Format a diagnostic when no wgpu adapter can present to the window surface.
pub(crate) fn format_no_adapter_error(
    adapters: &[(String, wgpu::Backend, wgpu::DeviceType, bool)],
) -> String {
    use std::fmt::Write as _;
    let mut out = String::from("no GPU adapter can show the window\nEnumerated adapters:");
    if adapters.is_empty() {
        out.push_str("\n  (none)");
    } else {
        for (name, backend, device_type, surface_ok) in adapters {
            let _ = write!(
                out,
                "\n  - {name} ({backend:?}, {device_type:?}, surface_supported={surface_ok})"
            );
        }
    }
    out.push_str(
        "\nHints (e.g. over forwarded X11 / MobaXterm without DRI3):\n  \
         - retry with `--renderer glow` (OpenGL/GLX fallback)\n  \
         - set `LIBGL_ALWAYS_SOFTWARE=1` or `WGPU_BACKEND=gl`\n  \
         - install `mesa-vulkan-drivers` for software Vulkan (lavapipe)",
    );
    out
}

#[cfg(test)]
mod tests {
    use super::format_no_adapter_error;

    #[test]
    fn no_adapter_error_lists_empty_and_hints() {
        let msg = format_no_adapter_error(&[]);
        assert!(msg.contains("no GPU adapter can show the window"));
        assert!(msg.contains("(none)"));
        assert!(msg.contains("--renderer glow"));
        assert!(msg.contains("LIBGL_ALWAYS_SOFTWARE=1"));
        assert!(msg.contains("WGPU_BACKEND=gl"));
        assert!(msg.contains("mesa-vulkan-drivers"));
    }

    #[test]
    fn no_adapter_error_lists_enumerated_adapters() {
        let msg = format_no_adapter_error(&[(
            "NVIDIA GeForce RTX 4090".into(),
            wgpu::Backend::Vulkan,
            wgpu::DeviceType::DiscreteGpu,
            false,
        )]);
        assert!(msg.contains("NVIDIA GeForce RTX 4090"));
        assert!(msg.contains("Vulkan"));
        assert!(msg.contains("DiscreteGpu"));
        assert!(msg.contains("surface_supported=false"));
    }
}
