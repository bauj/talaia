//! talaia: an exact geometry engine for constructive solid geometry read from
//! GDML and ROOT (design.md).
//!
//! Milestone 1 holds the core maths, ported from llevant: points and
//! directions ([`vec3`]), affine maps ([`transform`]), boxes ([`bbox`]),
//! surfaces ([`surface`]), solid programs ([`expr`]) and the BVH ([`bvh`]).
//! The modules are public while the geometry model is built on them; the
//! API will narrow once queries exist.

pub mod bbox;
pub mod bvh;
pub mod check;
pub mod draft;
pub mod edges;
pub mod export;
pub mod expr;
pub mod geometry;
pub mod hit;
pub mod hull;
pub mod instance;
mod intern;
pub mod lattice;
pub mod locate;
pub mod lp;
pub mod octree;
pub mod placed;
pub mod reference;
pub mod saved;
pub mod solid;
pub mod surface;
/// Random scenes for tests, also of other crates (feature `testkit`).
#[cfg(any(test, feature = "testkit"))]
#[doc(hidden)]
pub mod testkit;
pub mod trace;
pub mod transform;
pub mod vec3;
pub mod view;

pub use bbox::Aabb;
pub use geometry::{Builder, Face, Geometry};
pub use hit::{Ghost, Hits, Visibility};
pub use locate::{GridMode, Locations, RebuildStats};
pub use placed::PlacedBox;
pub use reference::{Depth, Label, Status};
pub use trace::{Line, Segment, Tracing};
pub use transform::{Affine, Kind, TransformError};
pub use vec3::Vec3;
pub use view::{Axis, Camera, Clip, Cutaway, Slice, describe};
