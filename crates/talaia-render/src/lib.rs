//! talaia-render: images of talaia geometries, after `llevant-render` (design.md, sections 7
//! and 10).
//!
//! The engine answers geometry questions (labels along slice rows,
//! [`talaia::Geometry::slice`]); this crate turns them into 8-bit RGB images:
//!
//! - [`colours`]: a colour per label by volume, material or depth ([`colours::Paint`]),
//!   patterns for problems, and images of slices with outlines;
//! - [`render`]: images of 3D views, each pixel's first hit shaded flat, or lit;
//! - [`looks`]: what materials look like in realistic colours, from their composition;
//! - [`shading`]: physically based shading of realistic images;
//! - [`png`]: PNG files.
//!
//! Images are a function of the engine's answers and of a `Paint` the caller owns; the
//! geometry is never changed to draw it.

pub mod colours;
pub mod ghost;
pub mod looks;
pub mod png;
pub mod render;
pub mod shading;
