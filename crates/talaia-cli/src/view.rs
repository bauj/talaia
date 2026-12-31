//! `talaia view [FILE]`: launch the interactive viewer window (behind feature `viewer`).

use std::path::PathBuf;

use clap::Args;

#[derive(Args)]
pub(crate) struct ViewArgs {
    /// A .gdml file, a .talaia.json export, or a .root file (exported with ROOT,
    /// found through TALAIA_ROOT). Without one, the start screen.
    input: Option<PathBuf>,
    /// Where the 3D view traces: auto (the GPU on a hardware adapter), gpu or cpu.
    #[arg(long)]
    backend: Option<String>,
    /// Window renderer: auto (wgpu, falling back to glow/OpenGL), wgpu or glow.
    #[arg(long)]
    renderer: Option<String>,
    /// Open the geometry at a saved view file (JSON).
    #[arg(long)]
    state: Option<PathBuf>,
    /// Save the window as a PNG once it is traced, then quit.
    #[arg(long)]
    screenshot: Option<PathBuf>,
    /// Orbit for this many seconds, then refine to full resolution, print timings and quit.
    #[arg(long)]
    orbit: Option<f64>,
}

impl ViewArgs {
    pub(crate) fn run(
        self,
        root_materials: Option<talaia_scene::open::MaterialSource>,
    ) -> Result<u8, String> {
        let backend_explicit = self.backend.is_some();
        let choice = talaia_viewer::BackendChoice::parse(self.backend.as_deref().unwrap_or("auto"))?;
        let renderer =
            talaia_viewer::RendererChoice::parse(self.renderer.as_deref().unwrap_or("auto"))?;
        talaia_viewer::run(
            self.input,
            choice,
            talaia_viewer::DevOptions {
                screenshot: self.screenshot,
                orbit: self.orbit,
                root_materials,
                state: self.state,
                backend_explicit,
                renderer,
            },
        )?;
        Ok(0)
    }
}
