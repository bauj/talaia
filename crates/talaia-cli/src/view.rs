//! `talaia view [FILE]`: launch the interactive viewer window (behind feature `viewer`).

use std::path::PathBuf;

use clap::Args;

#[derive(Args)]
pub(crate) struct ViewArgs {
    /// A .gdml file, a .talaia.json export, or a .root file (exported with ROOT,
    /// found through TALAIA_ROOT). Without one, the start screen.
    input: Option<PathBuf>,
    /// Where the 3D view traces: auto (the GPU on a hardware adapter), gpu or cpu.
    #[arg(long, default_value = "auto")]
    backend: String,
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
        let choice = talaia_viewer::BackendChoice::parse(&self.backend)?;
        talaia_viewer::run(
            self.input,
            choice,
            talaia_viewer::DevOptions {
                screenshot: self.screenshot,
                orbit: self.orbit,
                root_materials,
            },
        )?;
        Ok(0)
    }
}
