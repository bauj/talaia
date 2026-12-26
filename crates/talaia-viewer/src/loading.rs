//! Opening an input in the background (llevant `app/loading.rs`): read and build, or
//! read back from the cache ([`talaia_scene::open`]). A `.root` file is exported with
//! ROOT first ([`talaia_scene::root_export`]).

use std::path::{Path, PathBuf};
use std::sync::Arc;

use talaia::Geometry;
use talaia_scene::open::{MaterialSource, MaterialSummary, OpenOptions, Reader};

use crate::tasks::{Progress, Task};

/// A geometry opened.
pub struct Opened {
    pub path: PathBuf,
    pub reader: Reader,
    pub geometry: Arc<Geometry>,
    /// What each material looks like in realistic colours.
    pub looks: Arc<talaia_render::looks::Looks>,
    pub notices: Vec<String>,
    pub cached: bool,
    pub seconds: f64,
}

/// A ROOT export (or `.talaia.json`) whose `TGeoMedium` names differ from its
/// `TGeoMaterial` names, waiting for the user to choose which one to use.
pub struct RootChoice {
    /// Original path the user opened (`.root` or `.talaia.json`).
    pub path: PathBuf,
    /// Path to the `.talaia.json` to build from.
    pub json_path: PathBuf,
    pub summary: MaterialSummary,
    pub notices: Vec<String>,
    pub elapsed_s: f64,
}

/// What a background load step produced.
pub enum LoadOutcome {
    Opened(Opened),
    ChooseRootMaterials(RootChoice),
}

pub type Loading = Task<Result<LoadOutcome, String>>;

/// Start opening `path`. If `root_materials` is `None` and the input is a ROOT file or
/// `.talaia.json` whose `TGeoMedium` names differ from its `TGeoMaterial` names, this
/// stops after export/inspection and returns [`LoadOutcome::ChooseRootMaterials`].
pub fn start(
    path: PathBuf,
    root_materials: Option<MaterialSource>,
    wake: egui::Context,
) -> Loading {
    Task::spawn("load", Some(wake), move |progress, send| {
        send(open_stage1(&path, root_materials, progress));
    })
}

/// Finish opening a ROOT geometry after the user picked `source` in the popup.
pub fn finish_root(
    choice: RootChoice,
    source: MaterialSource,
    wake: egui::Context,
) -> Loading {
    Task::spawn("load", Some(wake), move |progress, send| {
        let t = std::time::Instant::now();
        let store = talaia_scene::Store::from_env();
        let res = build_opened(
            &choice.path,
            &choice.json_path,
            source,
            choice.notices,
            &store,
            choice.elapsed_s,
            t,
            progress,
        )
        .map(LoadOutcome::Opened);
        send(res);
    })
}

fn open_stage1(
    path: &Path,
    root_materials: Option<MaterialSource>,
    progress: &Progress,
) -> Result<LoadOutcome, String> {
    let t = std::time::Instant::now();
    let store = talaia_scene::Store::from_env();
    let mut notices = Vec::new();
    let json_path: PathBuf = if talaia_scene::open::is_root_file(path) {
        progress.set_step("Exporting with ROOT…");
        let exported =
            talaia_scene::root_export::export(path, &store, &|| progress.cancelled())?;
        if exported.reused {
            notices.push(format!(
                "read ROOT's export of {} from the cache",
                path.display()
            ));
        }
        exported.path().to_path_buf()
    } else {
        path.to_path_buf()
    };
    if progress.cancelled() {
        return Err("cancelled".into());
    }
    let source = match root_materials {
        Some(s) => s,
        None if Reader::of(&json_path) == Some(Reader::Root) => {
            progress.set_step("Inspecting ROOT materials…");
            let summary = talaia_scene::open::root_material_summary(&json_path)?;
            if progress.cancelled() {
                return Err("cancelled".into());
            }
            if summary.differs {
                return Ok(LoadOutcome::ChooseRootMaterials(RootChoice {
                    path: path.to_path_buf(),
                    json_path,
                    summary,
                    notices,
                    elapsed_s: t.elapsed().as_secs_f64(),
                }));
            }
            MaterialSource::Material
        }
        None => MaterialSource::Material,
    };
    build_opened(path, &json_path, source, notices, &store, 0.0, t, progress)
        .map(LoadOutcome::Opened)
}

#[allow(clippy::too_many_arguments)]
fn build_opened(
    display_path: &Path,
    input: &Path,
    root_materials: MaterialSource,
    mut notices: Vec<String>,
    store: &talaia_scene::Store,
    prior_s: f64,
    started: std::time::Instant,
    progress: &Progress,
) -> Result<Opened, String> {
    if progress.cancelled() {
        return Err("cancelled".into());
    }
    progress.set_step("Reading and building…");
    let (loaded, reader) =
        talaia_scene::open::open_with(input, store, OpenOptions { root_materials })?;
    notices.extend(loaded.notices);
    let looks = talaia_render::looks::Looks::new(&loaded.geometry, &[])?;
    Ok(Opened {
        path: display_path.to_path_buf(),
        reader,
        looks: Arc::new(looks),
        geometry: Arc::new(loaded.geometry),
        notices,
        cached: loaded.cached,
        seconds: prior_s + started.elapsed().as_secs_f64(),
    })
}
