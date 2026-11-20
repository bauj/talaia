//! Arguments several commands share: output formats, colours and outlines.

use clap::ValueEnum;
use csgr_render::colours::{ColourBy, Outlines};

#[derive(Clone, Copy, PartialEq, Eq, ValueEnum)]
pub(crate) enum Format {
    Text,
    Csv,
    Json,
}

/// What a colour stands for.
#[derive(Clone, Copy, PartialEq, Eq, ValueEnum)]
pub(crate) enum Colour {
    /// The volume holding the point (by name).
    Volume,
    /// Its material (by name).
    Material,
    /// How deep it is (the world is 0).
    Depth,
}

impl From<Colour> for ColourBy {
    fn from(c: Colour) -> ColourBy {
        match c {
            Colour::Volume => ColourBy::Volume,
            Colour::Material => ColourBy::Material,
            Colour::Depth => ColourBy::Depth,
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq, ValueEnum)]
pub(crate) enum OutlineBy {
    /// Between placed volumes.
    Volume,
    /// Between materials.
    Material,
}

impl From<OutlineBy> for Outlines {
    fn from(o: OutlineBy) -> Outlines {
        match o {
            OutlineBy::Volume => Outlines::Volume,
            OutlineBy::Material => Outlines::Material,
        }
    }
}
