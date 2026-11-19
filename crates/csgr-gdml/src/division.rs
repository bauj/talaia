//! Expanding a `<divisionvol>` into its copies (design.md, section 3.1).
//!
//! Geant4 (`G4ParameterisationBox`, `G4ParameterisationTubs`) and ROOT
//! (`TGeoBBox::Divide`, `TGeoTube::Divide`, `TGeoPcon::Divide`) agree on what is
//! supported here, and ROOT's nodes were compared with these copies on geomAtlas.gdml:
//!
//! - `offset` is measured from the low end of the axis: −half length, rmin or startphi;
//! - when `number` is absent it is `⌊(extent − offset) / width⌋`, and when `width` is
//!   absent it is `(extent − offset) / number` (Geant4);
//! - copy `i` covers `[lo + offset + i·width, lo + offset + (i + 1)·width]`;
//! - each cell is the divided volume's solid cut to that range. For φ, the cell spans
//!   `[−width/2, width/2]` about x and is rotated about z to its centre, as ROOT builds
//!   it; for x, y, z it is centred and translated; for ρ it is a ring, one per copy;
//! - copies are numbered from 0, as Geant4 does (ROOT names them `<cell>_<i+1>`).
//!
//! Not supported yet: cones and polycones along ρ or z (their cells differ per copy in
//! more than one radius), and the other solids.

use std::f64::consts::TAU;

use csgr::Affine;

use crate::convention::rotation;
use crate::model::{Axis, Division, Shape};

/// The copies of a division: the cell shapes and, for each copy, which shape and where.
#[derive(Clone, Debug, PartialEq)]
pub struct Expansion {
    /// One shape when every copy has the same cell, else one per copy.
    pub shapes: Vec<Shape>,
    pub copies: Vec<CellCopy>,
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
            (Shape::Tube { z, .. }, Axis::Z) => (-z / 2.0, *z),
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
            ) => (*startphi, deltaphi.min(TAU)),
            _ => return unsupported(),
        };
        let (n, w, off) = self.count_and_width(extent)?;
        let start = lo + off;
        let edge = |i: i64| start + i as f64 * w;
        let centre = |i: i64| start + (i as f64 + 0.5) * w;
        let one = |shape: Shape, place: &dyn Fn(i64) -> Affine| Expansion {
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
        Ok(match (mother.clone(), self.axis) {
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
            _ => return unsupported(),
        })
    }

    /// The number of copies, their width and the offset, checked against the extent.
    fn count_and_width(&self, extent: f64) -> Result<(i64, f64, f64), String> {
        let tol = FIT_TOL * extent.max(1.0);
        // A φ offset is an angle: -360° is 0°, as ROOT reads it.
        let off = match self.axis {
            Axis::Phi => {
                let o = self.offset.rem_euclid(TAU);
                if TAU - o <= tol { 0.0 } else { o }
            }
            _ => self.offset,
        };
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
        if off + n as f64 * w > extent + tol {
            return Err(format!(
                "{n} copies of width {w} from offset {off} overrun the axis's extent {extent}"
            ));
        }
        Ok((n, w, off))
    }
}

fn shape_name(s: &Shape) -> &'static str {
    match s {
        Shape::Box { .. } => "box",
        Shape::Tube { .. } => "tube",
        Shape::CutTube { .. } => "cutTube",
        Shape::Cone { .. } => "cone",
        Shape::Polycone { .. } => "polycone",
        Shape::Sphere { .. } => "sphere",
        Shape::Torus { .. } => "torus",
        Shape::Eltube { .. } => "eltube",
        Shape::Ellipsoid { .. } => "ellipsoid",
        Shape::Trd { .. } => "trd",
        Shape::Para { .. } => "para",
        Shape::Trap { .. } => "trap",
        Shape::Arb8 { .. } => "arb8",
        Shape::Boolean(_) => "boolean",
    }
}
