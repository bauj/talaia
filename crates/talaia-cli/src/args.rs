//! Arguments several commands share: output formats, colours and outlines.

use clap::ValueEnum;
use talaia_render::colours::{ColourBy, Outlines};
use talaia_render::looks::{Looks, Spec, parse_specs};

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
    /// What its material is made of, lit physically in 3D (see `talaia materials`).
    Realistic,
}

impl From<Colour> for ColourBy {
    fn from(c: Colour) -> ColourBy {
        match c {
            Colour::Volume => ColourBy::Volume,
            Colour::Material => ColourBy::Material,
            Colour::Depth => ColourBy::Depth,
            Colour::Realistic => ColourBy::Realistic,
        }
    }
}

/// Changes to what materials look like in realistic colours.
#[derive(clap::Args, Clone, Default)]
pub(crate) struct LookArgs {
    /// A material's look: NAME=SPEC, the name as written or without ROOT's 0x… suffix;
    /// SPEC a category and/or keys, as `Iron=copper roughness=0.2` or
    /// `Wood=colour=#806040 metalness=0`. May be repeated; later ones win.
    #[arg(help_heading = "Looks", long = "look")]
    pub(crate) look: Vec<String>,
    /// A file of looks: one material per line, `NAME SPEC`; `#` starts a comment.
    #[arg(help_heading = "Looks", long)]
    pub(crate) looks: Option<std::path::PathBuf>,
}

impl LookArgs {
    /// The geometry's looks: the file's specs, then `--look`s.
    pub(crate) fn looks(&self, g: &talaia::Geometry) -> Result<Looks, String> {
        let mut specs: Vec<(String, Spec)> = Vec::new();
        if let Some(path) = &self.looks {
            let text = std::fs::read_to_string(path)
                .map_err(|e| format!("--looks {}: {e}", path.display()))?;
            specs = parse_specs(&text).map_err(|e| format!("--looks {}: {e}", path.display()))?;
        }
        for l in &self.look {
            let (name, spec) = l
                .split_once('=')
                .ok_or_else(|| format!("--look `{l}`: expected NAME=SPEC"))?;
            let spec: Spec = spec.parse().map_err(|e| format!("--look: {e}"))?;
            specs.push((name.to_string(), spec));
        }
        Looks::new(g, &specs)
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

/// Which ROOT object names materials for `.talaia.json` / `.root` inputs.
#[derive(Clone, Copy, PartialEq, Eq, ValueEnum)]
pub(crate) enum RootMaterials {
    /// `TGeoMaterial::GetName()` (default).
    Material,
    /// `TGeoMedium::GetName()`, keeping the underlying `TGeoMaterial`'s density and elements.
    Medium,
}

impl From<RootMaterials> for talaia_scene::open::MaterialSource {
    fn from(m: RootMaterials) -> Self {
        match m {
            RootMaterials::Material => Self::Material,
            RootMaterials::Medium => Self::Medium,
        }
    }
}
