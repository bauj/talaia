//! What frontends share above the engine (design.md, section 10), after
//! `llevant-scene`: selection rules ([`rule`]), where the instances they select are
//! ([`bounds`]), and the disk cache of built geometries ([`store`]). Hiding, looks and
//! the edit list come later.

pub mod bounds;
pub mod rule;
pub mod store;

pub use bounds::{for_each_instance, for_each_placed, union_box};
pub use rule::Rule;
pub use store::Store;
