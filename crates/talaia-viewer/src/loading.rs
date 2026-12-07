//! Opening an input in the background (llevant `app/loading.rs`): read and build, or
//! read back from the cache ([`talaia_scene::open`]). A `.root` file is exported with
//! ROOT first ([`talaia_scene::root_export`]).

use std::path::{Path, PathBuf};
use std::sync::Arc;

use talaia::Geometry;

use crate::tasks::{Progress, Task};

/// A geometry opened.
pub struct Opened {
    pub path: PathBuf,
    pub geometry: Arc<Geometry>,
    /// What each material looks like in realistic colours.
    pub looks: Arc<talaia_render::looks::Looks>,
    pub notices: Vec<String>,
    pub cached: bool,
    pub seconds: f64,
}

pub type Loading = Task<Result<Opened, String>>;

/// Start opening `path`.
pub fn start(path: PathBuf, wake: egui::Context) -> Loading {
    Task::spawn("load", Some(wake), move |progress, send| {
        send(open(&path, progress));
    })
}

fn open(path: &Path, progress: &Progress) -> Result<Opened, String> {
    let t = std::time::Instant::now();
    let store = talaia_scene::Store::from_env();
    let mut notices = Vec::new();
    let exported;
    let input: &Path = if talaia_scene::open::is_root_file(path) {
        progress.set_step("Exporting with ROOT…");
        exported = talaia_scene::root_export::export(path, &store, &|| progress.cancelled())?;
        if exported.reused {
            notices.push(format!(
                "read ROOT's export of {} from the cache",
                path.display()
            ));
        }
        exported.path()
    } else {
        path
    };
    if progress.cancelled() {
        return Err("cancelled".into());
    }
    progress.set_step("Reading and building…");
    let (loaded, _reader) = talaia_scene::open::open(input, &store)?;
    notices.extend(loaded.notices);
    let looks = talaia_render::looks::Looks::new(&loaded.geometry, &[])?;
    Ok(Opened {
        path: path.to_path_buf(),
        looks: Arc::new(looks),
        geometry: Arc::new(loaded.geometry),
        notices,
        cached: loaded.cached,
        seconds: t.elapsed().as_secs_f64(),
    })
}
