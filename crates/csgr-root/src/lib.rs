//! csgr-root: reads the geometry files written by the PyROOT exporter
//! (`tools/root-export/export.py`, design.md section 3.2) and builds csgr's geometry.
//!
//! The exporter walks a ROOT geometry through ROOT's public API and writes ROOT's own
//! values (cm, degrees, raw node matrices); this crate is the only one that knows that
//! format. [`read_file`] and [`read_str`] give the [`Document`] as written, [`build`]
//! the engine's [`csgr::Geometry`].

pub mod build;
pub mod model;

pub use build::{BuildNotice, build};
pub use model::Document;

/// Read an exporter file.
pub fn read_file(path: &std::path::Path) -> Result<Document, String> {
    let text = std::fs::read_to_string(path).map_err(|e| format!("{}: {e}", path.display()))?;
    read_str(&text).map_err(|e| format!("{}: {e}", path.display()))
}

/// Read an exporter file's text.
pub fn read_str(text: &str) -> Result<Document, String> {
    serde_json::from_str(text).map_err(|e| e.to_string())
}
