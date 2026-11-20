//! What frontends share above the engine (design.md, section 10): selection rules
//! ([`rule`]) and where the instances they select are ([`bounds`]). After
//! `llevant-scene`; hiding, looks, the edit list and the cache come later.

pub mod bounds;
pub mod rule;

pub use bounds::{for_each_instance, union_box};
pub use rule::Rule;
