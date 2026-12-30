//! Expanding a `<divisionvol>` into its copies (design.md, section 3.1).
//!
//! Geant4 (`G4ParameterisationBox`, `G4ParameterisationTubs`) and ROOT
//! (`TGeoBBox::Divide`, `TGeoTube::Divide`, `TGeoPcon::Divide`) agree on what is
//! supported here, and ROOT's nodes were compared with these copies on geomAtlas.gdml:
//!
//! - `offset` is measured from the low end of the axis: −half length, rmin or startphi;
//!   a tube, cone or polycone over a full turn starts at 0 whatever its startphi, as
//!   Geant4 resets it (ROOT agrees for tubes and cones, keeps it for polycones);
//! - when `number` is absent it is `⌊(extent − offset) / width⌋`, and when `width` is
//!   absent it is `(extent − offset) / number` (Geant4);
//! - copy `i` covers `[lo + offset + i·width, lo + offset + (i + 1)·width]`; over a full
//!   turn in φ the copies may wrap past 360°, as ROOT places them;
//! - each cell is the divided volume's solid cut to that range. For φ, the cell spans
//!   `[−width/2, width/2]` about x and is rotated about z to its centre, as ROOT builds
//!   it; for x, y, z it is centred and translated; for ρ it is a ring, one per copy;
//! - copies are numbered from 0, as Geant4 does (ROOT names them `<cell>_<i+1>`).
//!
//! Cones, polycones and polyhedra divide along z as ROOT's `TGeoCone::Divide` and
//! `TGeoPcon::Divide` do: each cell is the slice of the solid between its two z, its radii
//! interpolated, so the cells differ. A polycone or polyhedra's divided range must lie
//! between two consecutive planes (ROOT refuses otherwise). A polyhedra divides along φ
//! into cells of whole sides (ROOT asks that the count divide `numsides`; here each cell's
//! width must be a whole number of sides, from a side boundary).
//!
//! A `<replicavol>` (Geant4's replica) expands the same way once its offset is taken as
//! Geant4 does: along x, y, z the copies are centred in the mother (the offset is unused);
//! along ρ and φ it is measured from r = 0 and φ = 0. As ROOT does, the replicated
//! volume's solid is replaced by the cell (Geant4 asks that it be that cell already).
//!
//! Not supported: cones, polycones and polyhedra along ρ (ROOT refuses them too), and the
//! other solids.

use std::f64::consts::TAU;

use talaia::Affine;

use crate::convention::rotation;
use crate::model::{Axis, Division, Shape, Src, ZPlane};

/// The copies of a division: the cell shapes and, for each copy, which shape and where.
#[derive(Clone, Debug, PartialEq)]
pub struct Expansion {
    /// One shape when every copy has the same cell, else one per copy.
    pub shapes: Vec<Shape>,
    pub copies: Vec<CellCopy>,
    /// How far, in mm or rad, the copies go past the end of the axis, as written: 0 when
    /// they fit. ROOT builds such copies without a word (geomD0 has a 4 µm overrun); they
    /// stick out of the divided volume, which the checker reports.
    pub overrun: f64,
}

#[derive(Clone, Debug, PartialEq)]
pub struct CellCopy {
    /// Index in [`Expansion::shapes`].
    pub shape: usize,
    /// 0, 1, 2… as Geant4 numbers them.
    pub number: i64,
    /// Engine transform, mother → cell.
    pub transform: Affine,
}

/// Relative slack on the fit of the copies into the axis's extent.
const FIT_TOL: f64 = 1e-9;

/// Slack, in radians, on a polyhedra φ cell matching whole sides: ROOT's GDML export
/// truncates widths to 1e-4 degree (1.75e-6 rad).
const SIDE_TOL: f64 = 2e-6;

impl Division {
    /// The copies of this division of a volume whose solid is `mother`.
    pub fn expand(&self, mother: &Shape) -> Result<Expansion, String> {
        let unsupported = || {
            Err(format!(
                "division of a {} along {:?} is not supported yet",
                shape_name(mother),
                self.axis
            ))
        };
        // The low end and extent of the axis.
        let (lo, extent) = match (mother, self.axis) {
            (Shape::Box { x, .. }, Axis::X) => (-x / 2.0, *x),
            (Shape::Box { y, .. }, Axis::Y) => (-y / 2.0, *y),
            (Shape::Box { z, .. }, Axis::Z) => (-z / 2.0, *z),
            (Shape::Tube { z, .. } | Shape::Cone { z, .. }, Axis::Z) => (-z / 2.0, *z),
            (Shape::Polycone { planes, .. } | Shape::Polyhedra { planes, .. }, Axis::Z) => {
                let (lo, hi) = z_range(planes);
                (lo, hi - lo)
            }
            (Shape::Tube { rmin, rmax, .. }, Axis::Rho) => (*rmin, rmax - rmin),
            (
                Shape::Tube {
                    startphi, deltaphi, ..
                }
                | Shape::Cone {
                    startphi, deltaphi, ..
                }
                | Shape::Polycone {
                    startphi, deltaphi, ..
                },
                Axis::Phi,
            ) => {
                // A full turn starts at 0, whatever startphi says: Geant4 resets it
                // (G4Tubs, G4Cons, G4Polycone) and ROOT reads a full tube or cone as
                // TGeoTube or TGeoCone, with no start.
                if *deltaphi >= TAU * (1.0 - FIT_TOL) {
                    (0.0, TAU)
                } else {
                    (*startphi, *deltaphi)
                }
            }
            // A polyhedra's corners sit at startphi, full turn or not (Geant4 and ROOT).
            (
                Shape::Polyhedra {
                    startphi, deltaphi, ..
                },
                Axis::Phi,
            ) => (*startphi, deltaphi.min(TAU)),
            _ => return unsupported(),
        };
        // A replica's offset, as Geant4 takes it, from the axis's low end: along x, y, z
        // the copies are centred; along ρ and φ the offset is from r = 0 and φ = 0.
        let offset = match (self.replica, self.axis) {
            (false, _) => self.offset,
            (true, Axis::X | Axis::Y | Axis::Z) => (extent - self.number as f64 * self.width) / 2.0,
            (true, _) => self.offset - lo,
        };
        let (n, w, off, overrun) = self.count_and_width(extent, offset)?;
        let start = lo + off;
        let edge = |i: i64| start + i as f64 * w;
        let centre = |i: i64| start + (i as f64 + 0.5) * w;
        let one = |shape: Shape, place: &dyn Fn(i64) -> Affine| Expansion {
            overrun: 0.0,
            shapes: vec![shape],
            copies: (0..n)
                .map(|i| CellCopy {
                    shape: 0,
                    number: i,
                    transform: place(i),
                })
                .collect(),
        };
        let along = |axis: usize| {
            move |i: i64| {
                let mut t = [0.0; 3];
                t[axis] = centre(i);
                Affine::translation(t).inverse()
            }
        };
        let turned = |i: i64| {
            Affine::from_local_to_parent(rotation([0.0, 0.0, centre(i)]), [0.0; 3])
                .expect("a rotation about z")
        };
        let cell_phi = (-w / 2.0, w);
        let mut expansion = match (mother.clone(), self.axis) {
            (Shape::Box { y, z, .. }, Axis::X) => one(Shape::Box { x: w, y, z }, &along(0)),
            (Shape::Box { x, z, .. }, Axis::Y) => one(Shape::Box { x, y: w, z }, &along(1)),
            (Shape::Box { x, y, .. }, Axis::Z) => one(Shape::Box { x, y, z: w }, &along(2)),
            (
                Shape::Tube {
                    rmin,
                    rmax,
                    startphi,
                    deltaphi,
                    ..
                },
                Axis::Z,
            ) => one(
                Shape::Tube {
                    rmin,
                    rmax,
                    z: w,
                    startphi,
                    deltaphi,
                },
                &along(2),
            ),
            (
                Shape::Tube {
                    z,
                    startphi,
                    deltaphi,
                    ..
                },
                Axis::Rho,
            ) => Expansion {
                overrun: 0.0,
                shapes: (0..n)
                    .map(|i| Shape::Tube {
                        rmin: edge(i),
                        rmax: edge(i + 1),
                        z,
                        startphi,
                        deltaphi,
                    })
                    .collect(),
                copies: (0..n)
                    .map(|i| CellCopy {
                        shape: i as usize,
                        number: i,
                        transform: Affine::IDENTITY,
                    })
                    .collect(),
            },
            (Shape::Tube { rmin, rmax, z, .. }, Axis::Phi) => one(
                Shape::Tube {
                    rmin,
                    rmax,
                    z,
                    startphi: cell_phi.0,
                    deltaphi: cell_phi.1,
                },
                &turned,
            ),
            (
                Shape::Cone {
                    rmin1,
                    rmax1,
                    rmin2,
                    rmax2,
                    z,
                    ..
                },
                Axis::Phi,
            ) => one(
                Shape::Cone {
                    rmin1,
                    rmax1,
                    rmin2,
                    rmax2,
                    z,
                    startphi: cell_phi.0,
                    deltaphi: cell_phi.1,
                },
                &turned,
            ),
            (Shape::Polycone { planes, .. }, Axis::Phi) => one(
                Shape::Polycone {
                    startphi: cell_phi.0,
                    deltaphi: cell_phi.1,
                    planes,
                },
                &turned,
            ),
            (
                Shape::Cone {
                    rmin1,
                    rmax1,
                    rmin2,
                    rmax2,
                    z,
                    startphi,
                    deltaphi,
                },
                Axis::Z,
            ) => {
                let at = |r1: f64, r2: f64, zc: f64| r1 + (r2 - r1) * (zc + z / 2.0) / z;
                sliced(n, &along(2), |i| Shape::Cone {
                    rmin1: at(rmin1, rmin2, edge(i)),
                    rmax1: at(rmax1, rmax2, edge(i)),
                    rmin2: at(rmin1, rmin2, edge(i + 1)),
                    rmax2: at(rmax1, rmax2, edge(i + 1)),
                    z: w,
                    startphi,
                    deltaphi,
                })
            }
            (
                Shape::Polycone {
                    startphi,
                    deltaphi,
                    planes,
                },
                Axis::Z,
            ) => {
                let slab = slab_of(&planes, edge(0), edge(n))?;
                sliced(n, &along(2), |i| Shape::Polycone {
                    startphi,
                    deltaphi,
                    planes: slab.cut(edge(i), edge(i + 1), w),
                })
            }
            (
                Shape::Polyhedra {
                    startphi,
                    deltaphi,
                    numsides,
                    planes,
                },
                Axis::Z,
            ) => {
                let slab = slab_of(&planes, edge(0), edge(n))?;
                sliced(n, &along(2), |i| Shape::Polyhedra {
                    startphi,
                    deltaphi,
                    numsides,
                    planes: slab.cut(edge(i), edge(i + 1), w),
                })
            }
            (
                Shape::Polyhedra {
                    deltaphi,
                    numsides,
                    planes,
                    ..
                },
                Axis::Phi,
            ) => {
                // Cells of whole sides, starting on a side boundary.
                let side = deltaphi.min(TAU) / numsides as f64;
                let k = (w / side).round();
                let first = off / side;
                if k < 1.0
                    || (k * side - w).abs() > SIDE_TOL
                    || (first.round() - first).abs() * side > SIDE_TOL
                {
                    return Err(format!(
                        "a polyhedra of {numsides} sides over {deltaphi} rad divides along φ \
                         only into whole sides: width {w} and offset {off} rad are not"
                    ));
                }
                one(
                    Shape::Polyhedra {
                        startphi: cell_phi.0,
                        deltaphi: cell_phi.1,
                        numsides: k as u32,
                        planes,
                    },
                    &turned,
                )
            }
            _ => return unsupported(),
        };
        expansion.overrun = overrun;
        Ok(expansion)
    }

    /// The number of copies, their width, the offset, and how far the last copy goes past
    /// the axis's end (0 when they fit).
    fn count_and_width(&self, extent: f64, offset: f64) -> Result<(i64, f64, f64, f64), String> {
        let tol = FIT_TOL * extent.max(1.0);
        // A φ offset is an angle: -360° is 0°, as ROOT reads it.
        let off = match self.axis {
            Axis::Phi => {
                let o = offset.rem_euclid(TAU);
                if TAU - o <= tol { 0.0 } else { o }
            }
            _ => offset,
        };
        if self.replica && off < -tol {
            return Err(format!(
                "{} copies of width {} start before the axis's low end, by {}",
                self.number, self.width, -off
            ));
        }
        if off < -tol || off >= extent - tol {
            return Err(format!(
                "offset {} is outside the axis's extent [0, {extent}]",
                self.offset
            ));
        }
        let (n, w) = match (self.number, self.width) {
            (n, w) if n > 0 && w > 0.0 => (n, w),
            (n, w) if n > 0 && w == 0.0 => (n, (extent - off) / n as f64),
            (0, w) if w > 0.0 => (((extent - off) / w + FIT_TOL).floor() as i64, w),
            _ => {
                return Err(format!(
                    "number {} and width {}: one must be positive, neither negative",
                    self.number, self.width
                ));
            }
        };
        if n == 0 {
            return Err(format!(
                "width {w} is wider than the axis's extent {extent}"
            ));
        }
        // Over a full turn the copies may wrap past the end, as ROOT places them (geomD0
        // divides full tubes from 330°); else they should fit after the offset.
        let wraps = self.axis == Axis::Phi && extent >= TAU - tol;
        if self.axis == Axis::Phi && n as f64 * w > TAU + tol {
            return Err(format!(
                "{n} copies of width {w} rad go round more than once"
            ));
        }
        let used = if wraps { 0.0 } else { off };
        let overrun = used + n as f64 * w - extent;
        Ok((n, w, off, if overrun > tol { overrun } else { 0.0 }))
    }
}

/// One cell shape per copy, each placed by `place`.
fn sliced(n: i64, place: &dyn Fn(i64) -> Affine, cell: impl Fn(i64) -> Shape) -> Expansion {
    Expansion {
        overrun: 0.0,
        shapes: (0..n).map(cell).collect(),
        copies: (0..n)
            .map(|i| CellCopy {
                shape: i as usize,
                number: i,
                transform: place(i),
            })
            .collect(),
    }
}

/// The lowest and highest z of a polycone or polyhedra's planes.
fn z_range(planes: &[ZPlane]) -> (f64, f64) {
    let (a, b) = (planes[0].z, planes[planes.len() - 1].z);
    (a.min(b), a.max(b))
}

/// The part of a polycone or polyhedra between two consecutive planes, low z first.
struct Slab {
    z: [f64; 2],
    rmin: [f64; 2],
    rmax: [f64; 2],
}

/// The slab holding `[z1, z2]`, as ROOT's `TGeoPcon::Divide` asks.
fn slab_of(planes: &[ZPlane], z1: f64, z2: f64) -> Result<Slab, String> {
    let (lo, hi) = z_range(planes);
    let tol = FIT_TOL * (hi - lo).max(1.0);
    for p in planes.windows(2) {
        let (a, b) = if p[0].z <= p[1].z {
            (&p[0], &p[1])
        } else {
            (&p[1], &p[0])
        };
        if b.z > a.z && z1 >= a.z - tol && z2 <= b.z + tol {
            return Ok(Slab {
                z: [a.z, b.z],
                rmin: [a.rmin, b.rmin],
                rmax: [a.rmax, b.rmax],
            });
        }
    }
    Err(format!(
        "the divided range [{z1}, {z2}] in z is not between two consecutive planes \
         (ROOT divides only so)"
    ))
}

impl Slab {
    fn at(&self, r: [f64; 2], z: f64) -> f64 {
        r[0] + (r[1] - r[0]) * (z - self.z[0]) / (self.z[1] - self.z[0])
    }

    /// The slice from `z1` to `z2`, centred: planes at ∓w/2.
    fn cut(&self, z1: f64, z2: f64, w: f64) -> Vec<ZPlane> {
        [(z1, -w / 2.0), (z2, w / 2.0)]
            .into_iter()
            .map(|(z, zc)| ZPlane {
                z: zc,
                rmin: self.at(self.rmin, z),
                rmax: self.at(self.rmax, z),
                src: Src::default(),
            })
            .collect()
    }
}

fn shape_name(s: &Shape) -> &'static str {
    match s {
        Shape::Box { .. } => "box",
        Shape::Tube { .. } => "tube",
        Shape::CutTube { .. } => "cutTube",
        Shape::Cone { .. } => "cone",
        Shape::Polycone { .. } => "polycone",
        Shape::Polyhedra { .. } => "polyhedra",
        Shape::Xtru { .. } => "xtru",
        Shape::Sphere { .. } => "sphere",
        Shape::Torus { .. } => "torus",
        Shape::Eltube { .. } => "eltube",
        Shape::Ellipsoid { .. } => "ellipsoid",
        Shape::Trd { .. } => "trd",
        Shape::Para { .. } => "para",
        Shape::Trap { .. } => "trap",
        Shape::Arb8 { .. } => "arb8",
        Shape::Orb { .. } => "orb",
        Shape::Hype { .. } => "hype",
        Shape::Paraboloid { .. } => "paraboloid",
        Shape::Elcone { .. } => "elcone",
        Shape::GenericPolycone { .. } => "genericPolycone",
        Shape::Scaled { .. } => "scaledSolid",
        Shape::Reflected { .. } => "reflectedSolid",
        Shape::Boolean(_) => "boolean",
        Shape::MultiUnion(_) => "multiUnion",
    }
}
