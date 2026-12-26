//! Colours of slice images, after `llevant-render`'s `colours.rs`: 8-bit RGB, rows from
//! the top. Writing image files is left to the caller ([`crate::png`]).
//!
//! A colour depends only on a name (a volume's, a material's), never on an index, so it
//! stays the same between runs, between the GDML and ROOT forms of a geometry, and
//! across edits. Problems (overlaps, unsupported solids, too-deep nesting) are a pattern
//! fixed to the image's pixels, which no colour can be mistaken for. There are no gaps
//! to draw: in CSG a mother fills what its daughters leave.

use talaia::reference::{Label, Status};
use talaia::{Geometry, Slice};

use crate::looks::{Appearance, Category, Looks};

/// An 8-bit RGB colour.
pub type Rgb = [u8; 3];

/// What a colour stands for.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum ColourBy {
    /// The volume holding the point (by its name).
    #[default]
    Volume,
    /// That volume's material (by its name).
    Material,
    /// How deep the holding volume is (the world is 0), on a ramp from the world to the
    /// geometry's depth.
    Depth,
    /// What its material is made of ([`crate::looks`]): the look's albedo in slices, lit
    /// physically in 3D views ([`crate::shading`]).
    Realistic,
}

impl ColourBy {
    pub const ALL: [ColourBy; 4] = [
        ColourBy::Volume,
        ColourBy::Material,
        ColourBy::Depth,
        ColourBy::Realistic,
    ];

    pub fn name(self) -> &'static str {
        match self {
            ColourBy::Volume => "volume",
            ColourBy::Material => "material",
            ColourBy::Depth => "depth",
            ColourBy::Realistic => "realistic",
        }
    }
}

/// Overlaps, unsupported solids, too-deep nesting: stripes of this and
/// [`PROBLEM_STRIPE`] ([`problem`]).
pub const PROBLEM: Rgb = [255, 0, 255];
/// The dark stripes of problems.
pub const PROBLEM_STRIPE: Rgb = [45, 0, 45];
/// Width of the problems' stripes along a row (pixels; across them, this over √2).
pub const STRIPE_PX: i64 = 6;
/// Points within the tolerance of a surface that decides them.
pub const ON_SURFACE: Rgb = [90, 90, 90];
/// Lines along boundaries in slices.
pub const OUTLINE: Rgb = [40, 40, 40];
/// Outside the world.
pub const BACKGROUND: Rgb = [255, 255, 255];

/// Colour of pixel `(i, j)` (column, row from the top) in a problem: diagonal stripes,
/// so that the pattern stays put on screen and reads the same at any zoom (llevant's
/// `marked`). The stripes have no green, so a script finds them by green = 0.
pub fn problem(i: i64, j: i64) -> Rgb {
    if (i + j).div_euclid(STRIPE_PX) % 2 == 0 {
        PROBLEM
    } else {
        PROBLEM_STRIPE
    }
}

/// Whether a label is drawn as a problem.
pub fn is_problem(l: &Label) -> bool {
    matches!(
        l.status,
        Status::Overlap | Status::Unsupported | Status::TooDeep
    )
}

/// A colour that depends only on `(kind, name)`. Every channel is at least 64, so no
/// colour has green 0 (problems) or is the outline.
fn hashed(kind: u64, name: &str) -> Rgb {
    // FNV-1a over the name, then llevant's mix.
    let mut h: u64 = 0xcbf29ce484222325;
    for b in name.bytes() {
        h = (h ^ u64::from(b)).wrapping_mul(0x100000001b3);
    }
    let mut z = h.wrapping_add(kind << 56).wrapping_add(0x9e3779b97f4a7c15);
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d049bb133111eb);
    z ^= z >> 31;
    [
        z as u8 | 0x40,
        (z >> 8) as u8 | 0x40,
        (z >> 16) as u8 | 0x40,
    ]
}

/// The colour of a volume named `name` when coloured by volume.
pub fn volume_colour(name: &str) -> Rgb {
    hashed(1, name)
}

/// The colour of a material named `name` when coloured by material.
pub fn material_colour(name: &str) -> Rgb {
    hashed(2, name)
}

/// Stops of the depth ramp, dark to light (viridis at ninths).
const RAMP: [Rgb; 9] = [
    [68, 1, 84],
    [71, 44, 122],
    [59, 81, 139],
    [44, 113, 142],
    [33, 144, 141],
    [39, 173, 129],
    [92, 200, 99],
    [170, 220, 50],
    [253, 231, 37],
];

/// The ramp at `x` in [0, 1].
pub fn ramp(x: f64) -> Rgb {
    let x = x.clamp(0.0, 1.0) * (RAMP.len() - 1) as f64;
    let k = (x.floor() as usize).min(RAMP.len() - 2);
    let f = x - k as f64;
    [0, 1, 2].map(|c| {
        let (a, b) = (f64::from(RAMP[k][c]), f64::from(RAMP[k + 1][c]));
        (a + (b - a) * f).round() as u8
    })
}

/// How labels are coloured: the geometry and what a colour stands for. Every image of a
/// geometry takes its colours from one `Paint`, which the caller builds and owns.
#[derive(Clone, Copy)]
pub struct Paint<'a> {
    pub geometry: &'a Geometry,
    pub by: ColourBy,
    /// The geometry's depth, the top of the depth ramp.
    depth: usize,
    /// The materials' looks, for [`ColourBy::Realistic`] ([`Paint::with_looks`]); without
    /// them every material looks unknown.
    pub looks: Option<&'a Looks>,
}

impl<'a> Paint<'a> {
    pub fn new(geometry: &'a Geometry, by: ColourBy) -> Paint<'a> {
        let depth = if by == ColourBy::Depth {
            geometry.depth()
        } else {
            0
        };
        Paint {
            geometry,
            by,
            depth,
            looks: None,
        }
    }

    /// The same paint, with the looks realistic colours take.
    pub fn with_looks(self, looks: &'a Looks) -> Paint<'a> {
        Paint {
            looks: Some(looks),
            ..self
        }
    }

    /// The look of material `m` in realistic colours.
    pub fn look(&self, m: u32) -> Appearance {
        match self.looks {
            Some(l) => *l.material(m),
            None => Category::Unknown.appearance(),
        }
    }

    /// Colour of volume `vol` by itself (used for ghost shells and legends).
    pub fn volume_colour(&self, vol: u32) -> Rgb {
        let g = self.geometry;
        let Some(v) = g.volumes.get(vol as usize) else {
            return PROBLEM;
        };
        match (self.by, &v.kind) {
            (ColourBy::Volume, _) => volume_colour(&v.name),
            (ColourBy::Material, &talaia::geometry::VolumeKind::Solid { material, .. }) => {
                material_colour(&g.materials[material as usize].name)
            }
            (ColourBy::Realistic, &talaia::geometry::VolumeKind::Solid { material, .. }) => {
                self.look(material).srgb()
            }
            (ColourBy::Depth, _) => ramp(0.5),
            _ => [180, 180, 180],
        }
    }

    /// Colour of a label: its volume's (by name, material or depth) when inside one,
    /// [`ON_SURFACE`], [`BACKGROUND`] outside, [`PROBLEM`] for problems (images draw
    /// them as [`problem`]'s stripes instead).
    pub fn label_colour(&self, l: &Label) -> Rgb {
        let g = self.geometry;
        match l.status {
            Status::Inside => {
                let Some(v) = l.volume(g) else {
                    return PROBLEM;
                };
                match self.by {
                    ColourBy::Volume => volume_colour(&g.volumes[v as usize].name),
                    ColourBy::Material => match g.material_of(l) {
                        Some(m) => material_colour(&g.materials[m as usize].name),
                        None => PROBLEM,
                    },
                    ColourBy::Depth => ramp(l.path.len() as f64 / self.depth.max(1) as f64),
                    ColourBy::Realistic => match g.material_of(l) {
                        Some(m) => self.look(m).srgb(),
                        None => PROBLEM,
                    },
                }
            }
            Status::OnSurface => ON_SURFACE,
            Status::Outside => BACKGROUND,
            Status::Overlap | Status::Unsupported | Status::TooDeep => PROBLEM,
        }
    }
}

/// Which boundaries a slice's outlines are drawn along.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum Outlines {
    /// Between labels: every placed instance.
    #[default]
    Volume,
    /// Between the materials of the volumes holding the points: the boundaries that
    /// matter to transport.
    Material,
}

impl Outlines {
    pub const ALL: [Outlines; 2] = [Outlines::Volume, Outlines::Material];

    pub fn name(self) -> &'static str {
        match self {
            Outlines::Volume => "volume",
            Outlines::Material => "material",
        }
    }

    /// What tells the boundaries apart, per label: the label itself, or the material it
    /// is in. Labels not inside one volume are told apart as labels; the two kinds never
    /// match.
    pub fn classes(self, g: &Geometry, labels: &[Label]) -> Vec<u64> {
        labels
            .iter()
            .enumerate()
            .map(|(k, l)| {
                let own = k as u64 | 1 << 63;
                match (self, g.material_of(l)) {
                    (Outlines::Material, Some(m)) => u64::from(m),
                    _ => own,
                }
            })
            .collect()
    }
}

/// Image of `slice` from [`Slice::pixels`] ids into `labels`: each pixel coloured by
/// `paint` (problems as [`problem`]'s stripes), and with `outline` a line where what it
/// tells apart ([`Outlines::classes`]) changes from one pixel to the next (right or
/// below), except between pixels both outside the world. `3 · nx · ny` bytes.
pub fn slice_rgb(
    paint: &Paint,
    slice: &Slice,
    labels: &[Label],
    ids: &[u32],
    outline: Option<Outlines>,
) -> Vec<u8> {
    let (nx, ny) = (slice.nx, slice.ny);
    assert_eq!(ids.len(), nx * ny, "one label id per pixel");
    let cols: Vec<Rgb> = labels.iter().map(|l| paint.label_colour(l)).collect();
    let problems: Vec<bool> = labels.iter().map(is_problem).collect();
    let outside: Vec<bool> = labels.iter().map(|l| l.status == Status::Outside).collect();
    let class = outline.map_or_else(Vec::new, |o| o.classes(paint.geometry, labels));
    let differ = |a: u32, b: u32| {
        a != b
            && class[a as usize] != class[b as usize]
            && !(outside[a as usize] && outside[b as usize])
    };
    let outline = outline.is_some();
    let mut img = Vec::with_capacity(3 * nx * ny);
    for j in 0..ny {
        for i in 0..nx {
            let id = ids[j * nx + i];
            let edge = outline
                && ((i + 1 < nx && differ(ids[j * nx + i + 1], id))
                    || (j + 1 < ny && differ(ids[(j + 1) * nx + i], id)));
            let c = if edge {
                OUTLINE
            } else if problems[id as usize] {
                problem(i as i64, j as i64)
            } else {
                cols[id as usize]
            };
            img.extend_from_slice(&c);
        }
    }
    img
}

#[cfg(test)]
mod tests;
