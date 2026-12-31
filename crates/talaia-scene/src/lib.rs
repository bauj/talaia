//! What frontends share above the engine (design.md, section 10), after
//! `llevant-scene`: selection rules ([`rule`]), where the instances they select are
//! ([`bounds`]), and the disk cache of built geometries ([`store`]). Hiding, looks and
//! the edit list come later. [`open`] opens an input by its name, for every frontend.

pub mod bounds;
pub mod hiding;
pub mod open;
pub mod root_export;
pub mod rule;
pub mod store;

pub use bounds::{contents_box, for_each_instance, for_each_placed, union_box};
pub use hiding::{CompiledHiding, Hiding};
pub use rule::Rule;
pub use store::Store;
pub use talaia_gdml::write as gdml_write;
pub use talaia_root::edits as root_edits;
pub use talaia_tripoli as tripoli;
pub use talaia_tripoli::write as tripoli_write;
