//! talaia-gdml: the GDML reader (design.md, sections 3.1 and 5).
//!
//! [`read_file`] and [`read_str`] give a [`Document`]: solids, volumes and placements with
//! every value evaluated (mm, radians) and the byte span of every element and value.
//! [`convention`] holds the transform convention, pinned against ROOT and Geant4.
//!
//! Ported from SHAPER's GDML reader (`ExchangePlugin_GDMLReader`, LGPL-2.1-or-later),
//! with expressions ([`eval`]) and source spans ([`xml`]) added.

pub mod build;
pub mod convention;
pub mod division;
pub mod eval;
pub mod model;
pub mod reader;
pub mod write;
pub mod xml;

pub use build::{BuildNotice, build, build_against};
pub use division::{CellCopy, Expansion};
pub use model::{
    Axis, BoolOp, Boolean, Component, Composition, Division, Document, Element, ElementKind,
    Isotope, Material, MultiUnionNode, Notice, Physvol, Placement, RzPoint, Section, Shape, Solid,
    Span, Src, State, Vertex2, Volume, VolumeKind, ZPlane,
};
pub use reader::{ReadError, read_file, read_str};

/// Digest of this build of the reader: its source, version and dependency versions
/// (`build.rs`). Caches of built geometries put it in their keys, beside
/// [`talaia::saved::ENGINE_HASH`], so that a changed reader never takes an old entry.
pub const READER_HASH: &str = env!("TALAIA_SOURCE_HASH");
