//! `talaia-tripoli`: native TRIPOLI-4 v12 geometry and composition reader for Talaia.
//!
//! [`read_file`] and [`read_str`] parse a TRIPOLI-4 input deck into a plain-data
//! [`Document`]. [`build`] and [`build_against`] lower it directly into a
//! [`talaia::Geometry`] (mm, radians) using native `talaia::Solid` primitives,
//! `Solid::SurfaceRegion`, boolean operators, and shared lattice placements.

pub mod build;
pub mod lexer;
pub mod materials;
pub mod model;
pub mod parser;

use std::path::Path;

pub use build::{BuildNotice, build, build_against};
pub use lexer::{is_tripoli_bytes, is_tripoli_path, read_expanded_text};
pub use model::{
    Axis, Composition, CompositionKind, CopyDirective, CopyTarget, Document, GeomComp,
    LatticeKind, LowerCellLevel, Notice, OriginRef, ShapeType, ShapeTypeKind, Surface, SurfaceKind,
    SurfaceTransform, VolOp, Volume, VolumeBody,
};

/// Digest of this build of the reader (`build.rs`), carried in disk cache keys beside
/// [`talaia::saved::ENGINE_HASH`].
pub const READER_HASH: &str = env!("TALAIA_SOURCE_HASH");

/// Read and parse a TRIPOLI-4 input file from disk, expanding any `FILE` includes.
pub fn read_file(path: &Path) -> Result<Document, String> {
    let expanded = read_expanded_text(path)?;
    let toks = lexer::tokenize_str(&expanded)?;
    parser::parse_tokens(&toks, path.parent())
}

/// Read and parse a TRIPOLI-4 input deck from an in-memory string (no `FILE` includes).
pub fn read_str(src: &str) -> Result<Document, String> {
    let toks = lexer::tokenize_str(src)?;
    parser::parse_tokens(&toks, None)
}

/// Read and parse an already-expanded TRIPOLI-4 deck string with an optional base directory
/// for `COMPOSITION FILE` lookups.
pub fn read_str_with_base(src: &str, base_dir: Option<&Path>) -> Result<Document, String> {
    let toks = lexer::tokenize_str(src)?;
    parser::parse_tokens(&toks, base_dir)
}
