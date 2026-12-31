//! `talaia-viewer [FILE] [--backend auto|gpu|cpu]`: the viewer window.

use std::path::PathBuf;

use clap::Parser;

#[derive(Parser)]
#[command(version, about = "Interactive viewer of GDML and ROOT geometries")]
struct Args {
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
    /// For ROOT inputs, skip the popup and name materials from `material` or `medium`.
    #[arg(long)]
    root_materials: Option<String>,
}

fn main() -> std::process::ExitCode {
    env_logger::Builder::from_env(env_logger::Env::default().default_filter_or("warn")).init();
    let args = Args::parse();
    let backend_explicit = args.backend.is_some();
    let backend_str = args.backend.as_deref().unwrap_or("auto");
    let renderer_str = args.renderer.as_deref().unwrap_or("auto");
    let run = talaia_viewer::BackendChoice::parse(backend_str)
        .and_then(|choice| {
            let renderer = talaia_viewer::RendererChoice::parse(renderer_str)?;
            let root_materials = args
                .root_materials
                .as_deref()
                .map(talaia_scene::open::MaterialSource::parse)
                .transpose()?;
            Ok((choice, renderer, root_materials))
        })
        .and_then(|(choice, renderer, root_materials)| {
            talaia_viewer::run(
                args.input,
                choice,
                talaia_viewer::DevOptions {
                    screenshot: args.screenshot,
                    orbit: args.orbit,
                    root_materials,
                    state: args.state,
                    backend_explicit,
                    renderer,
                },
            )
        });
    match run {
        Ok(()) => std::process::ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("talaia-viewer: {e}");
            std::process::ExitCode::FAILURE
        }
    }
}
