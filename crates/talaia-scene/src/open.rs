//! Opening an input by its name, for every frontend (design.md, section 10: shared
//! frontend code goes down a layer): `.gdml` through talaia-gdml, `.talaia.json` (the
//! PyROOT exporter's file) through talaia-root, both through the cache of built
//! geometries ([`Store`]). A `.root` file is exported first ([`crate::root_export`]);
//! [`open`] alone refuses it with the command that exports it.

use std::path::Path;

pub use talaia_root::{MaterialSource, MaterialSummary};

use crate::store::{Built, Loaded, Store};

/// Options that affect how an input is built into a geometry.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct OpenOptions {
    /// Which ROOT object (`TGeoMaterial` or `TGeoMedium`) names materials for ROOT inputs.
    pub root_materials: MaterialSource,
}

/// Which reader read an input.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Reader {
    Gdml,
    Root,
    Tripoli,
}

impl Reader {
    pub fn name(self) -> &'static str {
        match self {
            Reader::Gdml => "gdml",
            Reader::Root => "root",
            Reader::Tripoli => "tripoli",
        }
    }

    /// The reader of the input at `path`, by its name: `None` for anything else (a
    /// `.root` file included: export it first).
    pub fn of(path: &Path) -> Option<Reader> {
        let name = path.to_string_lossy().to_ascii_lowercase();
        if name.ends_with(".gdml") {
            Some(Reader::Gdml)
        } else if name.ends_with(".json") {
            Some(Reader::Root)
        } else if talaia_tripoli::is_tripoli_path(path) {
            Some(Reader::Tripoli)
        } else {
            None
        }
    }
}

/// Whether `path` names a ROOT file, which needs exporting before it is read.
pub fn is_root_file(path: &Path) -> bool {
    path.to_string_lossy().to_ascii_lowercase().ends_with(".root")
}

/// The command that exports a `.root` file by hand.
pub fn export_command(path: &Path) -> String {
    format!(
        "python3 tools/root-export/export.py {} -o geometry.talaia.json",
        path.display()
    )
}

/// Read and build the input at `path` with default options, or read it back from `store`.
pub fn open(path: &Path, store: &Store) -> Result<(Loaded, Reader), String> {
    open_with(path, store, OpenOptions::default())
}

/// Read and build the input at `path` with `options`, or read it back from `store`.
pub fn open_with(
    path: &Path,
    store: &Store,
    options: OpenOptions,
) -> Result<(Loaded, Reader), String> {
    let text = |bytes: &[u8]| -> Result<String, String> {
        String::from_utf8(bytes.to_vec()).map_err(|e| format!("{}: {e}", path.display()))
    };
    let at = |e: &dyn std::fmt::Display| format!("{}: {e}", path.display());
    match Reader::of(path) {
        Some(Reader::Gdml) => {
            let key = format!("gdml {}", talaia_gdml::READER_HASH);
            let l = store.load_against(path, &key, |bytes, prev| {
                let doc = talaia_gdml::read_str(&text(bytes)?).map_err(|e| at(&e))?;
                let (g, built) = talaia_gdml::build_against(&doc, prev).map_err(|e| at(&e))?;
                let notices = doc
                    .notices
                    .iter()
                    .map(|n| n.message.clone())
                    .chain(built.into_iter().map(|n| n.message))
                    .collect();
                Ok(Built {
                    geometry: g,
                    notices,
                })
            })?;
            Ok((l, Reader::Gdml))
        }
        Some(Reader::Root) => {
            let key = match options.root_materials {
                MaterialSource::Material => format!("root {}", talaia_root::READER_HASH),
                MaterialSource::Medium => format!("root {} medium", talaia_root::READER_HASH),
            };
            let l = store.load_against(path, &key, |bytes, prev| {
                let doc = talaia_root::read_str(&text(bytes)?).map_err(|e| at(&e))?;
                let (g, built) =
                    talaia_root::build_with_against(&doc, options.root_materials, prev)
                        .map_err(|e| at(&e))?;
                Ok(Built {
                    geometry: g,
                    notices: built.into_iter().map(|n| n.message).collect(),
                })
            })?;
            Ok((l, Reader::Root))
        }
        Some(Reader::Tripoli) => {
            let t = std::time::Instant::now();
            let expanded = talaia_tripoli::read_expanded_text(path)?;
            let read_s = t.elapsed().as_secs_f64();
            let key = format!("tripoli {}", talaia_tripoli::READER_HASH);
            let base_dir = path.parent();
            let l = store.load_bytes_against(
                path,
                expanded.into_bytes(),
                read_s,
                &key,
                |bytes, prev| {
                    let doc = talaia_tripoli::read_str_with_base(&text(bytes)?, base_dir)
                        .map_err(|e| at(&e))?;
                    let (g, built) =
                        talaia_tripoli::build_against(&doc, prev).map_err(|e| at(&e))?;
                    let notices = doc
                        .notices
                        .iter()
                        .map(|n| n.message.clone())
                        .chain(built.into_iter().map(|n| n.message))
                        .collect();
                    Ok(Built {
                        geometry: g,
                        notices,
                    })
                },
            )?;
            Ok((l, Reader::Tripoli))
        }
        None if is_root_file(path) => Err(format!(
            "{}: export it first with ROOT: {}",
            path.display(),
            export_command(path)
        )),
        None => Err(format!(
            "{}: expected a .gdml, .talaia.json, or .t4/.tripoli/.t4g file",
            path.display()
        )),
    }
}

/// Inspect `TGeoMaterial` vs `TGeoMedium` names in a `.talaia.json` export.
pub fn root_material_summary(path: &Path) -> Result<MaterialSummary, String> {
    let doc = talaia_root::read_file(path)?;
    Ok(talaia_root::material_summary(&doc))
}
