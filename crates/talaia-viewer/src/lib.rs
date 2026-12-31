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

/// Which window renderer `eframe` uses: `auto` tries wgpu and falls back to Glow
/// (OpenGL/GLX) on wgpu initialization failure (e.g. forwarded X11 / MobaXterm without
/// DRI3).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum RendererChoice {
    #[default]
    Auto,
    Wgpu,
    Glow,
}

impl RendererChoice {
    pub fn parse(s: &str) -> Result<RendererChoice, String> {
        match s {
            "auto" => Ok(RendererChoice::Auto),
            "wgpu" => Ok(RendererChoice::Wgpu),
            "glow" => Ok(RendererChoice::Glow),
            _ => Err(format!("renderer {s}: auto, wgpu or glow")),
        }
    }
}

fn native_options(renderer: eframe::Renderer) -> eframe::NativeOptions {
    eframe::NativeOptions {
        renderer,
        wgpu_options: wgpu_options(),
        viewport: egui::ViewportBuilder::default()
            .with_title("talaia")
            .with_inner_size([1500.0, 860.0]),
        ..Default::default()
    }
}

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
    match dev.renderer {
        RendererChoice::Glow => eframe::run_native(
            "talaia",
            native_options(eframe::Renderer::Glow),
            Box::new(move |cc| Ok(Box::new(ViewerApp::new(cc, input, choice, dev)))),
        )
        .map_err(|e| e.to_string()),
        RendererChoice::Wgpu => eframe::run_native(
            "talaia",
            native_options(eframe::Renderer::Wgpu),
            Box::new(move |cc| Ok(Box::new(ViewerApp::new(cc, input, choice, dev)))),
        )
        .map_err(|e| e.to_string()),
        RendererChoice::Auto => {
            let input_fb = input.clone();
            let dev_fb = dev.clone();
            match eframe::run_native(
                "talaia",
                native_options(eframe::Renderer::Wgpu),
                Box::new(move |cc| Ok(Box::new(ViewerApp::new(cc, input, choice, dev)))),
            ) {
                Ok(()) => Ok(()),
                Err(eframe::Error::Wgpu(err)) => {
                    eprintln!(
                        "talaia-viewer: wgpu initialization failed ({err}); falling back to OpenGL (glow)"
                    );
                    eframe::run_native(
                        "talaia",
                        native_options(eframe::Renderer::Glow),
                        Box::new(move |cc| {
                            Ok(Box::new(ViewerApp::new(cc, input_fb, choice, dev_fb)))
                        }),
                    )
                    .map_err(|glow_err| {
                        format!("wgpu failed ({err}); glow fallback also failed ({glow_err})")
                    })
                }
                Err(e) => Err(e.to_string()),
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::RendererChoice;

    #[test]
    fn renderer_choice_parse() {
        assert_eq!(RendererChoice::parse("auto"), Ok(RendererChoice::Auto));
        assert_eq!(RendererChoice::parse("wgpu"), Ok(RendererChoice::Wgpu));
        assert_eq!(RendererChoice::parse("glow"), Ok(RendererChoice::Glow));
        let err = RendererChoice::parse("vulkan").unwrap_err();
        assert!(err.contains("auto, wgpu or glow"), "unexpected err: {err}");
    }
}
