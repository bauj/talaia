//! The talaia viewer (milestone 6, design.md §8.1; design note
//! `docs/superpowers/specs/2026-11-25-viewer-design.md`): a 3D view and an exact 2D
//! slice of a GDML or ROOT geometry side by side, picking exactly, after llevant's
//! viewer. The views are egui widgets ([`view3d::View3d`], [`slice::SliceView`]).

pub mod app;
pub mod camera;
pub mod cuts;
pub mod document;
pub mod edit;
pub mod gizmo;
pub mod handles;
pub mod inspector;
pub mod loading;
pub mod navigation;
pub mod pick;
pub mod places;
pub mod problems;
pub mod ruler;
pub mod scene;
pub mod settings;
pub mod sidebar;
pub mod slice;
pub mod state;
pub mod tasks;
pub mod view3d;

pub use app::{DevOptions, ViewerApp, wgpu_options};
pub use document::BackendChoice;
pub use state::ViewState;

/// Show the viewer window, on `input` or on the start screen, until it is closed.
pub fn run(
    input: Option<std::path::PathBuf>,
    choice: BackendChoice,
    dev: DevOptions,
) -> Result<(), String> {
    if let Some(sp) = &dev.state {
        if input.is_none() {
            return Err("--state requires an input geometry file".into());
        }
        // Fail fast on unreadable or malformed explicit --state before opening a window.
        ViewState::load(sp)?;
    }
    let options = eframe::NativeOptions {
        renderer: eframe::Renderer::Wgpu,
        wgpu_options: wgpu_options(),
        viewport: egui::ViewportBuilder::default()
            .with_title("talaia")
            .with_inner_size([1500.0, 860.0]),
        ..Default::default()
    };
    eframe::run_native(
        "talaia",
        options,
        Box::new(move |cc| Ok(Box::new(ViewerApp::new(cc, input, choice, dev)))),
    )
    .map_err(|e| e.to_string())
}
