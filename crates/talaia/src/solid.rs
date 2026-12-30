//! Solids as the readers describe them, and their lowering to programs
//! (design.md, section 5).
//!
//! A [`Solid`] holds a solid's parameters in the engine's terms: half lengths in mm,
//! angles in radians, no file format in sight. The GDML reader and the ROOT reader both
//! convert to it, so each solid is lowered once, here. Trd, para and trap are arb8s with
//! particular vertices ([`Solid::trd`], [`Solid::para`], [`Solid::trap`]), as ROOT stores
//! a TGeoTrap; an orb is a sphere ([`Solid::orb`]).
//!
//! Lowering ([`lower`]) gives an [`Expr`] over shapes written in the solid's frame, true
//! inside. [`bbox`] gives a conservative box in the same frame.

use std::f64::consts::{FRAC_PI_2, PI, TAU};

use crate::bbox::Aabb;
use crate::expr::Expr;
use crate::surface::{Cone, Quadric, Shape};
use crate::transform::Affine;
use crate::vec3::{Vec3, cross, dot, norm, sub};

/// A φ range about z, from `start` over `delta` (radians). A `delta` of a full turn or
/// more is the whole turn.
#[derive(Clone, Copy, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct Phi {
    pub start: f64,
    pub delta: f64,
}

impl Phi {
    pub const FULL: Phi = Phi {
        start: 0.0,
        delta: TAU,
    };

    pub fn is_full(&self) -> bool {
        self.delta >= TAU * (1.0 - 1e-12)
    }
}

/// A z plane of a polycone or polyhedra.
#[derive(Clone, Copy, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct ZPlane {
    pub z: f64,
    pub rmin: f64,
    pub rmax: f64,
}

/// A z section of an xtru: the polygon scaled by `scale` about the origin, then moved by
/// `offset`.
#[derive(Clone, Copy, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct XSection {
    pub z: f64,
    pub offset: [f64; 2],
    pub scale: f64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub enum BoolOp {
    Union,
    Subtraction,
    Intersection,
}

/// A solid's parameters. Lengths are half lengths, in mm; angles in radians. Solids
/// referred to by index ([`Solid::Transformed`], [`Solid::Boolean`]) are entries of the
/// same list, earlier ones.
#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
pub enum Solid {
    Box {
        dx: f64,
        dy: f64,
        dz: f64,
    },
    /// rmin may be 0; empty when rmin ≥ rmax or dz = 0.
    Tube {
        rmin: f64,
        rmax: f64,
        dz: f64,
        phi: Phi,
    },
    /// Radii at −dz (1) and +dz (2).
    Cone {
        rmin1: f64,
        rmax1: f64,
        rmin2: f64,
        rmax2: f64,
        dz: f64,
        phi: Phi,
    },
    /// A tube whose ends are the planes through (0, 0, ∓dz) with outward normals `low`
    /// and `high` (any length).
    CutTube {
        rmin: f64,
        rmax: f64,
        dz: f64,
        phi: Phi,
        low: Vec3,
        high: Vec3,
    },
    /// θ from `theta_start` over `theta_delta`, measured from +z.
    Sphere {
        rmin: f64,
        rmax: f64,
        phi: Phi,
        theta_start: f64,
        theta_delta: f64,
    },
    /// Tube radii `rmin`, `rmax` about the circle of radius `rtor` in the z = 0 plane;
    /// empty when rmin ≥ rmax.
    Torus {
        rmin: f64,
        rmax: f64,
        rtor: f64,
        phi: Phi,
    },
    /// An elliptical tube: semi-axes `dx`, `dy`, half length `dz`.
    Eltube {
        dx: f64,
        dy: f64,
        dz: f64,
    },
    /// Semi-axes `ax`, `by`, `cz`, cut below `zlo` and above `zhi` when given.
    Ellipsoid {
        ax: f64,
        by: f64,
        cz: f64,
        zlo: Option<f64>,
        zhi: Option<f64>,
    },
    /// The (x, y) vertices at −dz (0–3) and +dz (4–7), joined by straight lines between
    /// matching vertices (TGeoArb8, G4GenericTrap). Either orientation.
    Arb8 {
        vertices: [[f64; 2]; 8],
        dz: f64,
    },
    /// A trapezoid with half lengths `dx1`, `dy1` at −dz and `dx2`, `dy2` at +dz.
    Trd {
        dx1: f64,
        dx2: f64,
        dy1: f64,
        dy2: f64,
        dz: f64,
    },
    /// A parallelepiped (G4Para, TGeoPara): half lengths `dx`, `dy`, `dz`, angles in rad.
    Para {
        dx: f64,
        dy: f64,
        dz: f64,
        alpha: f64,
        theta: f64,
        phi: f64,
    },
    /// A general trapezoid (G4Trap, TGeoTrap): half lengths in mm, angles in rad.
    Trap {
        dz: f64,
        theta: f64,
        phi: f64,
        dy1: f64,
        dx1: f64,
        dx2: f64,
        alpha1: f64,
        dy2: f64,
        dx3: f64,
        dx4: f64,
        alpha2: f64,
    },
    /// At least two planes, z never turning back; equal consecutive z is a step.
    Polycone {
        phi: Phi,
        planes: Vec<ZPlane>,
    },
    /// As a polycone, with sections of `sides` flat sides over the φ range, the first
    /// corner at φ.start; rmin and rmax are apothems.
    Polyhedra {
        phi: Phi,
        sides: u32,
        planes: Vec<ZPlane>,
    },
    /// A polygon (either orientation) extruded through sections, z never decreasing.
    Xtru {
        polygon: Vec<[f64; 2]>,
        sections: Vec<XSection>,
    },
    /// Inner and outer hyperboloids: radius `rmin` (`rmax`) at z = 0, stereo angle
    /// `inst` (`outst`).
    Hype {
        rmin: f64,
        rmax: f64,
        inst: f64,
        outst: f64,
        dz: f64,
    },
    /// Radius `rlo` at −dz and `rhi` at +dz.
    Paraboloid {
        rlo: f64,
        rhi: f64,
        dz: f64,
    },
    /// Semi-axes `dx·(zmax − z)`, `dy·(zmax − z)` at height z, cut at ±zcut (taken as at
    /// most zmax).
    Elcone {
        dx: f64,
        dy: f64,
        zmax: f64,
        zcut: f64,
    },
    /// The solid of revolution of an (r, z) outline: a simple polygon, either
    /// orientation, with r ≥ 0.
    GenericPolycone {
        phi: Phi,
        points: Vec<[f64; 2]>,
    },
    /// The points p with `(p − point)·normal < 0` (TGeoHalfSpace). Unbounded: only
    /// meant as a boolean operand.
    HalfSpace {
        point: Vec3,
        normal: Vec3,
    },
    /// Intersection of signed implicit surfaces: `(shape, true)` selects `f(p) > 0`
    /// (`PLUS`), `(shape, false)` selects `f(p) < 0` (`MINUS`). Used for surface-based
    /// volumes (e.g. Tripoli-4 `EQUA`).
    SurfaceRegion {
        surfaces: Vec<(Shape, bool)>,
    },
    /// A solid the reader could describe only by a box in its frame (a ROOT class with
    /// no lowering): never lowered, `what` says what it is.
    Unsupported {
        what: String,
        bbox: Aabb,
    },
    /// Solid `solid` seen through `transform` (this solid's frame → that solid's
    /// frame, the engine direction): scaled and reflected solids.
    Transformed {
        solid: u32,
        transform: Affine,
    },
    /// `a op b`, each operand through its transform (this solid's frame → the
    /// operand's frame).
    Boolean {
        op: BoolOp,
        a: u32,
        b: u32,
        ta: Affine,
        tb: Affine,
    },
    /// Union of N positioned/rotated solids (GDML `<multiUnion>` / Geant4 `G4MultiUnion`).
    /// Each entry `(solid, transform)` maps this solid's frame → the child solid's frame.
    MultiUnion(Vec<(u32, Affine)>),
}

impl Solid {
    /// A trd: half lengths `dx1`, `dy1` at −dz and `dx2`, `dy2` at +dz.
    pub fn trd(dx1: f64, dx2: f64, dy1: f64, dy2: f64, dz: f64) -> Solid {
        Solid::Trd {
            dx1,
            dx2,
            dy1,
            dy2,
            dz,
        }
    }

    /// A parallelepiped (G4Para, TGeoPara).
    pub fn para(dx: f64, dy: f64, dz: f64, alpha: f64, theta: f64, phi: f64) -> Solid {
        Solid::Para {
            dx,
            dy,
            dz,
            alpha,
            theta,
            phi,
        }
    }

    /// A trap with G4Trap's parameters (half lengths): `dx1` at −dy1 and `dx2` at +dy1
    /// on the face at −dz, `dx3`, `dx4` likewise on the face at +dz.
    #[allow(clippy::too_many_arguments)]
    pub fn trap(
        dz: f64,
        theta: f64,
        phi: f64,
        dy1: f64,
        dx1: f64,
        dx2: f64,
        alpha1: f64,
        dy2: f64,
        dx3: f64,
        dx4: f64,
        alpha2: f64,
    ) -> Solid {
        Solid::Trap {
            dz,
            theta,
            phi,
            dy1,
            dx1,
            dx2,
            alpha1,
            dy2,
            dx3,
            dx4,
            alpha2,
        }
    }

    /// Compute the 8 `(x, y)` vertices at `−dz` (0..4) and `+dz` (4..8) for a general
    /// trapezoid.
    #[allow(clippy::too_many_arguments)]
    pub fn trap_vertices(
        dz: f64,
        theta: f64,
        phi: f64,
        dy1: f64,
        dx1: f64,
        dx2: f64,
        alpha1: f64,
        dy2: f64,
        dx3: f64,
        dx4: f64,
        alpha2: f64,
    ) -> [[f64; 2]; 8] {
        let (tc, ts) = (theta.tan() * phi.cos(), theta.tan() * phi.sin());
        let face = |z: f64, dy: f64, dxa: f64, dxb: f64, alpha: f64| {
            let (cx, cy, ta) = (z * tc, z * ts, alpha.tan());
            [
                [cx - dy * ta - dxa, cy - dy],
                [cx - dy * ta + dxa, cy - dy],
                [cx + dy * ta + dxb, cy + dy],
                [cx + dy * ta - dxb, cy + dy],
            ]
        };
        let lo = face(-dz, dy1, dx1, dx2, alpha1);
        let hi = face(dz, dy2, dx3, dx4, alpha2);
        [lo[0], lo[1], lo[2], lo[3], hi[0], hi[1], hi[2], hi[3]]
    }

    /// If this solid is an Arb8, Trd, Para, or Trap, return its 8 `(x, y)` vertices and `dz`.
    pub fn arb8_vertices(&self) -> Option<([[f64; 2]; 8], f64)> {
        match *self {
            Solid::Arb8 { vertices, dz } => Some((vertices, dz)),
            Solid::Trd {
                dx1,
                dx2,
                dy1,
                dy2,
                dz,
            } => Some((
                Self::trap_vertices(dz, 0.0, 0.0, dy1, dx1, dx1, 0.0, dy2, dx2, dx2, 0.0),
                dz,
            )),
            Solid::Para {
                dx,
                dy,
                dz,
                alpha,
                theta,
                phi,
            } => Some((
                Self::trap_vertices(dz, theta, phi, dy, dx, dx, alpha, dy, dx, dx, alpha),
                dz,
            )),
            Solid::Trap {
                dz,
                theta,
                phi,
                dy1,
                dx1,
                dx2,
                alpha1,
                dy2,
                dx3,
                dx4,
                alpha2,
            } => Some((
                Self::trap_vertices(
                    dz, theta, phi, dy1, dx1, dx2, alpha1, dy2, dx3, dx4, alpha2,
                ),
                dz,
            )),
            _ => None,
        }
    }

    /// Short human-readable kind name of this solid.
    pub fn kind_name(&self) -> &'static str {
        match self {
            Solid::Box { .. } => "Box",
            Solid::Tube { .. } => "Tube",
            Solid::Cone { .. } => "Cone",
            Solid::CutTube { .. } => "CutTube",
            Solid::Sphere { .. } => "Sphere",
            Solid::Torus { .. } => "Torus",
            Solid::Eltube { .. } => "Eltube",
            Solid::Ellipsoid { .. } => "Ellipsoid",
            Solid::Arb8 { .. } => "Arb8",
            Solid::Trd { .. } => "Trd",
            Solid::Para { .. } => "Para",
            Solid::Trap { .. } => "Trap",
            Solid::Polycone { .. } => "Polycone",
            Solid::Polyhedra { .. } => "Polyhedra",
            Solid::Xtru { .. } => "Xtru",
            Solid::Hype { .. } => "Hype",
            Solid::Paraboloid { .. } => "Paraboloid",
            Solid::Elcone { .. } => "Elcone",
            Solid::GenericPolycone { .. } => "GenericPolycone",
            Solid::HalfSpace { .. } => "HalfSpace",
            Solid::SurfaceRegion { .. } => "SurfaceRegion",
            Solid::Unsupported { .. } => "Unsupported",
            Solid::Transformed { .. } => "Transformed",
            Solid::Boolean { op, .. } => match op {
                BoolOp::Union => "Union",
                BoolOp::Subtraction => "Subtraction",
                BoolOp::Intersection => "Intersection",
            },
            Solid::MultiUnion(_) => "MultiUnion",
        }
    }

    pub fn orb(r: f64) -> Solid {
        Solid::Sphere {
            rmin: 0.0,
            rmax: r,
            phi: Phi::FULL,
            theta_start: 0.0,
            theta_delta: PI,
        }
    }
}

/// Where lowering puts the shapes it makes.
pub trait ShapeSink {
    fn add(&mut self, shape: Shape) -> u32;
}

impl ShapeSink for Vec<Shape> {
    fn add(&mut self, shape: Shape) -> u32 {
        self.push(shape);
        (self.len() - 1) as u32
    }
}

/// Lower a solid that is not a [`Solid::Transformed`] or [`Solid::Boolean`] (those
/// need the other solids: the geometry builder lowers them). The expression is true
/// inside, over shapes in the solid's frame. An error is the reason the solid is
/// unsupported or invalid.
pub fn lower(solid: &Solid, out: &mut impl ShapeSink) -> Result<Expr, String> {
    let mut s = Sink { out };
    match *solid {
        Solid::Box { dx, dy, dz } => {
            positive(&[dx, dy, dz], "box half lengths")?;
            Ok(Expr::And(vec![
                s.slab(0, -dx, dx),
                s.slab(1, -dy, dy),
                s.slab(2, -dz, dz),
            ]))
        }
        Solid::Tube {
            rmin,
            rmax,
            dz,
            phi,
        } => {
            if !(rmin >= 0.0 && rmax > 0.0 && rmax.is_finite() && dz >= 0.0 && dz.is_finite()) {
                return Err(format!(
                    "tube needs rmin ≥ 0, rmax > 0 and a half length ≥ 0 \
                     (rmin {rmin}, rmax {rmax}, dz {dz})"
                ));
            }
            // Nothing between the radii, or no length: empty, as ROOT reads it
            // (TGeoTube::Contains; Geant4 refuses it). The readers notice it.
            if rmin >= rmax || dz == 0.0 {
                return Ok(s.empty());
            }
            let mut e = vec![s.slab(2, -dz, dz)];
            e.extend(s.radial(-dz, dz, (rmin, rmin), (rmax, rmax))?);
            e.extend(s.wedge(phi)?);
            Ok(Expr::And(e))
        }
        Solid::Cone {
            rmin1,
            rmax1,
            rmin2,
            rmax2,
            dz,
            phi,
        } => {
            for (a, b) in [(rmin1, rmax1), (rmin2, rmax2)] {
                if !(a >= 0.0 && b >= a && b.is_finite()) {
                    return Err(format!(
                        "cone radii must have 0 ≤ rmin ≤ rmax (rmin {a}, rmax {b})"
                    ));
                }
            }
            positive(&[dz], "cone half length")?;
            if rmax1 == 0.0 && rmax2 == 0.0 {
                return Err("cone with rmax 0 at both ends".into());
            }
            let mut e = vec![s.slab(2, -dz, dz)];
            e.extend(s.radial(-dz, dz, (rmin1, rmin2), (rmax1, rmax2))?);
            e.extend(s.wedge(phi)?);
            Ok(Expr::And(e))
        }
        Solid::CutTube {
            rmin,
            rmax,
            dz,
            phi,
            low,
            high,
        } => {
            radii(rmin, rmax)?;
            positive(&[dz], "cutTube half length")?;
            if !(low[2] < 0.0 && high[2] > 0.0) {
                return Err("cutTube normals must point down (low) and up (high)".into());
            }
            let lo = s.add(Shape::plane(low, -dz * low[2]));
            let hi = s.add(Shape::plane(high, dz * high[2]));
            let mut e = vec![Expr::neg(lo), Expr::neg(hi)];
            e.extend(s.radial(-dz, dz, (rmin, rmin), (rmax, rmax))?);
            e.extend(s.wedge(phi)?);
            Ok(Expr::And(e))
        }
        Solid::Sphere {
            rmin,
            rmax,
            phi,
            theta_start,
            theta_delta,
        } => {
            radii(rmin, rmax)?;
            if !(theta_start >= 0.0 && theta_delta > 0.0) {
                return Err("sphere θ range must start at 0 or more and be positive".into());
            }
            let mut e = vec![Expr::neg(
                s.add(Shape::Quadric(Quadric::sphere([0.0; 3], rmax))),
            )];
            if rmin > 0.0 {
                e.push(Expr::pos(
                    s.add(Shape::Quadric(Quadric::sphere([0.0; 3], rmin))),
                ));
            }
            let t1 = (theta_start + theta_delta).min(PI);
            if theta_start > ANGLE_EPS {
                e.push(s.theta(theta_start, true));
            }
            if t1 < PI - ANGLE_EPS {
                e.push(s.theta(t1, false));
            }
            e.extend(s.wedge(phi)?);
            Ok(Expr::And(e))
        }
        Solid::Torus {
            rmin,
            rmax,
            rtor,
            phi,
        } => {
            // rmin ≥ rmax leaves nothing between the two tori: an empty solid, as ROOT
            // reads it (TGeoTorus::Contains; Geant4 refuses it). The readers notice it.
            if !(rmin >= 0.0 && rmax > 0.0 && rmax.is_finite() && rmin.is_finite()) {
                return Err(format!(
                    "torus radii must have rmin ≥ 0 and rmax > 0 (rmin {rmin}, rmax {rmax})"
                ));
            }
            positive(&[rtor], "torus radius")?;
            let mut e = vec![Expr::neg(
                s.add(Shape::torus([0.0; 3], 2, rtor, rmax, rmax)?),
            )];
            if rmin > 0.0 {
                e.push(Expr::pos(
                    s.add(Shape::torus([0.0; 3], 2, rtor, rmin, rmin)?),
                ));
            }
            e.extend(s.wedge(phi)?);
            Ok(Expr::And(e))
        }
        Solid::Eltube { dx, dy, dz } => {
            positive(&[dx, dy, dz], "eltube half lengths")?;
            let q = Quadric {
                origin: [0.0; 3],
                a: [1.0 / (dx * dx), 1.0 / (dy * dy), 0.0, 0.0, 0.0, 0.0],
                b: [0.0; 3],
                c: -1.0,
            };
            Ok(Expr::And(vec![
                Expr::neg(s.add(Shape::Quadric(q))),
                s.slab(2, -dz, dz),
            ]))
        }
        Solid::Ellipsoid {
            ax,
            by,
            cz,
            zlo,
            zhi,
        } => {
            positive(&[ax, by, cz], "ellipsoid semi-axes")?;
            let q = Quadric {
                origin: [0.0; 3],
                a: [
                    1.0 / (ax * ax),
                    1.0 / (by * by),
                    1.0 / (cz * cz),
                    0.0,
                    0.0,
                    0.0,
                ],
                b: [0.0; 3],
                c: -1.0,
            };
            let mut e = vec![Expr::neg(s.add(Shape::Quadric(q)))];
            if let Some(z) = zlo.filter(|&z| z > -cz) {
                e.push(Expr::pos(s.add(Shape::plane([0.0, 0.0, 1.0], z))));
            }
            if let Some(z) = zhi.filter(|&z| z < cz) {
                e.push(Expr::neg(s.add(Shape::plane([0.0, 0.0, 1.0], z))));
            }
            // As G4Ellipsoid: a bottom cut at or above the top, a top cut at or below the
            // bottom, or crossed cuts leave nothing.
            let (lo, hi) = (zlo.unwrap_or(-cz), zhi.unwrap_or(cz));
            if !(lo < cz && hi > -cz && lo < hi) {
                return Err(format!("ellipsoid cuts leave nothing (zlo {lo}, zhi {hi})"));
            }
            Ok(Expr::And(e))
        }
        Solid::Arb8 { .. } | Solid::Trd { .. } | Solid::Para { .. } | Solid::Trap { .. } => {
            let (vertices, dz) = solid.arb8_vertices().expect("arb8-like");
            arb8(&mut s, &vertices, dz)
        }
        Solid::Polycone { phi, ref planes } => {
            check_planes(planes)?;
            let mut pieces = Vec::new();
            for w in planes.windows(2) {
                let (a, b) = if w[0].z <= w[1].z {
                    (w[0], w[1])
                } else {
                    (w[1], w[0])
                };
                if a.z == b.z || (a.rmax == 0.0 && b.rmax == 0.0) {
                    continue;
                }
                let mut e = vec![s.slab(2, a.z, b.z)];
                e.extend(s.radial(a.z, b.z, (a.rmin, b.rmin), (a.rmax, b.rmax))?);
                pieces.push(Expr::And(e));
            }
            sections(pieces, s.wedge(phi)?, "polycone")
        }
        Solid::Polyhedra {
            phi,
            sides,
            ref planes,
        } => {
            check_planes(planes)?;
            if sides == 0 {
                return Err("polyhedra with no sides".into());
            }
            let delta = if phi.is_full() { TAU } else { phi.delta };
            let step = delta / sides as f64;
            if step >= PI {
                return Err(format!(
                    "polyhedra sides span {:.1}° each; they must span less than 180°",
                    step.to_degrees()
                ));
            }
            let normals: Vec<[f64; 2]> = (0..sides)
                .map(|k| {
                    let a = phi.start + (k as f64 + 0.5) * step;
                    [a.cos(), a.sin()]
                })
                .collect();
            let mut pieces = Vec::new();
            for w in planes.windows(2) {
                let (a, b) = if w[0].z <= w[1].z {
                    (w[0], w[1])
                } else {
                    (w[1], w[0])
                };
                if a.z == b.z || (a.rmax == 0.0 && b.rmax == 0.0) {
                    continue;
                }
                let mut e = vec![s.slab(2, a.z, b.z)];
                // Side k: u_k·(x, y) = r(z), with r linear in z.
                let side = |s: &mut Sink<_>, r0: f64, r1: f64, u: [f64; 2]| {
                    let k = (r1 - r0) / (b.z - a.z);
                    s.add(Shape::plane([u[0], u[1], -k], r0 - k * a.z))
                };
                for &u in &normals {
                    let i = side(&mut s, a.rmax, b.rmax, u);
                    e.push(Expr::neg(i));
                }
                if a.rmin > 0.0 || b.rmin > 0.0 {
                    let inner = normals
                        .iter()
                        .map(|&u| Expr::pos(side(&mut s, a.rmin, b.rmin, u)))
                        .collect();
                    e.push(Expr::Or(inner));
                }
                pieces.push(Expr::And(e));
            }
            let wedge = if phi.is_full() { None } else { s.wedge(phi)? };
            sections(pieces, wedge, "polyhedra")
        }
        Solid::Xtru {
            ref polygon,
            ref sections,
        } => xtru(&mut s, polygon, sections),
        Solid::Hype {
            rmin,
            rmax,
            inst,
            outst,
            dz,
        } => {
            radii(rmin, rmax)?;
            positive(&[dz], "hype half length")?;
            let hyp = |r: f64, st: f64| {
                let t = st.tan();
                Shape::Quadric(Quadric {
                    origin: [0.0; 3],
                    a: [1.0, 1.0, -t * t, 0.0, 0.0, 0.0],
                    b: [0.0; 3],
                    c: -r * r,
                })
            };
            let mut e = vec![s.slab(2, -dz, dz), Expr::neg(s.add(hyp(rmax, outst)))];
            if rmin > 0.0 || inst != 0.0 {
                e.push(Expr::pos(s.add(hyp(rmin, inst))));
            }
            Ok(Expr::And(e))
        }
        Solid::Paraboloid { rlo, rhi, dz } => {
            positive(&[dz], "paraboloid half length")?;
            if !(rlo >= 0.0 && rhi >= 0.0) || rlo == rhi {
                return Err("paraboloid radii must be 0 or more and differ".into());
            }
            let k1 = (rhi * rhi - rlo * rlo) / (2.0 * dz);
            let k2 = (rhi * rhi + rlo * rlo) / 2.0;
            let q = Quadric {
                origin: [0.0; 3],
                a: [1.0, 1.0, 0.0, 0.0, 0.0, 0.0],
                b: [0.0, 0.0, -k1],
                c: -k2,
            };
            Ok(Expr::And(vec![
                s.slab(2, -dz, dz),
                Expr::neg(s.add(Shape::Quadric(q))),
            ]))
        }
        Solid::Elcone { dx, dy, zmax, zcut } => {
            positive(&[dx, dy, zmax, zcut], "elcone parameters")?;
            let zc = zcut.min(zmax);
            let q = Quadric {
                origin: [0.0, 0.0, zmax],
                a: [1.0 / (dx * dx), 1.0 / (dy * dy), -1.0, 0.0, 0.0, 0.0],
                b: [0.0; 3],
                c: 0.0,
            };
            Ok(Expr::And(vec![
                s.slab(2, -zc, zc),
                Expr::neg(s.add(Shape::Quadric(q))),
            ]))
        }
        Solid::GenericPolycone { phi, ref points } => generic_polycone(&mut s, phi, points),
        Solid::HalfSpace { point, normal } => {
            if !(normal.iter().any(|&c| c != 0.0) && normal.iter().all(|c| c.is_finite())) {
                return Err("half-space normal must be finite and not zero".into());
            }
            let d = normal[0] * point[0] + normal[1] * point[1] + normal[2] * point[2];
            Ok(Expr::neg(s.add(Shape::plane(normal, d))))
        }
        Solid::SurfaceRegion { ref surfaces } => {
            if surfaces.is_empty() {
                return Err("surface region has no surfaces".into());
            }
            let terms = surfaces
                .iter()
                .map(|(sh, pos)| {
                    let id = s.add(sh.clone());
                    if *pos { Expr::pos(id) } else { Expr::neg(id) }
                })
                .collect();
            Ok(Expr::And(terms))
        }
        Solid::Unsupported { ref what, .. } => Err(format!("{what} is not supported")),
        Solid::Transformed { .. } | Solid::Boolean { .. } | Solid::MultiUnion(_) => {
            Err("a transformed or boolean solid is lowered by the geometry builder".into())
        }
    }
}

/// Angles within this of 0, π/2 or π are taken as those.
const ANGLE_EPS: f64 = 1e-12;

struct Sink<'a, S: ShapeSink> {
    out: &'a mut S,
}

impl<S: ShapeSink> Sink<'_, S> {
    fn add(&mut self, shape: Shape) -> u32 {
        self.out.add(shape)
    }

    /// A solid holding nothing: one side of the plane z = 0 and the other.
    fn empty(&mut self) -> Expr {
        let a = self.add(Shape::Plane {
            n: [0.0, 0.0, 1.0],
            d: 0.0,
        });
        Expr::And(vec![Expr::pos(a), Expr::neg(a)])
    }

    /// `lo ≤ x_axis ≤ hi`.
    fn slab(&mut self, axis: usize, lo: f64, hi: f64) -> Expr {
        let mut n = [0.0; 3];
        n[axis] = 1.0;
        let a = self.add(Shape::Plane { n, d: lo });
        let b = self.add(Shape::Plane { n, d: hi });
        Expr::And(vec![Expr::pos(a), Expr::neg(b)])
    }

    /// Between an inner and an outer surface of revolution about z, their radii going
    /// linearly from the first value at `z0` to the second at `z1`. The inner one is
    /// left out where it is 0 at both ends.
    fn radial(
        &mut self,
        z0: f64,
        z1: f64,
        rmin: (f64, f64),
        rmax: (f64, f64),
    ) -> Result<Vec<Expr>, String> {
        let mut e = Vec::new();
        match revolution(z0, z1, rmax.0, rmax.1) {
            Some(sh) => e.push(Expr::neg(self.add(sh))),
            None => return Err("outer radius 0".into()),
        }
        if let Some(sh) = revolution(z0, z1, rmin.0, rmin.1) {
            e.push(Expr::pos(self.add(sh)));
        }
        Ok(e)
    }

    /// The φ wedge, or nothing for a full turn.
    fn wedge(&mut self, phi: Phi) -> Result<Option<Expr>, String> {
        if !(phi.delta > 0.0) {
            return Err("φ range must be positive".into());
        }
        if phi.is_full() {
            return Ok(None);
        }
        let (s, e) = (phi.start, phi.start + phi.delta);
        // Negative for φ in (s, s + π), and for φ in (e − π, e).
        let a = self.add(Shape::plane([s.sin(), -s.cos(), 0.0], 0.0));
        let b = self.add(Shape::plane([-e.sin(), e.cos(), 0.0], 0.0));
        let halves = vec![Expr::neg(a), Expr::neg(b)];
        Ok(Some(if phi.delta <= PI {
            Expr::And(halves)
        } else {
            Expr::Or(halves)
        }))
    }

    /// θ ≥ `t` (`above`) or θ ≤ `t`, with 0 < t < π.
    fn theta(&mut self, t: f64, above: bool) -> Expr {
        if (t - FRAC_PI_2).abs() <= ANGLE_EPS {
            let i = self.add(Shape::plane([0.0, 0.0, 1.0], 0.0));
            return if above { Expr::neg(i) } else { Expr::pos(i) };
        }
        // Inside the nappe about +z (t < π/2) is θ < t; about −z (t > π/2), θ > t.
        let (axis, half) = if t < FRAC_PI_2 {
            ([0.0, 0.0, 1.0], t)
        } else {
            ([0.0, 0.0, -1.0], PI - t)
        };
        let i = self.add(Shape::cone([0.0; 3], axis, half.tan()));
        let inside_is_below = t < FRAC_PI_2;
        if above == inside_is_below {
            Expr::pos(i)
        } else {
            Expr::neg(i)
        }
    }
}

/// The surface of revolution about z through radius `r0` at `z0` and `r1` at `z1`,
/// negative inside: a cylinder, or a one-nappe cone. `None` when both radii are 0.
fn revolution(z0: f64, z1: f64, r0: f64, r1: f64) -> Option<Shape> {
    if r0 == 0.0 && r1 == 0.0 {
        return None;
    }
    if r0 == r1 {
        return Some(Shape::Quadric(Quadric::cylinder(
            [0.0; 3],
            [0.0, 0.0, 1.0],
            r0,
        )));
    }
    // Written about (0, 0, z0) rather than the apex, which may be far away when the
    // slope is small: |d|² − d_z² − (r0 + k d_z)².
    let k = (r1 - r0) / (z1 - z0);
    let origin = [0.0, 0.0, z0];
    let q = Quadric {
        origin,
        a: [1.0, 1.0, -(k * k), 0.0, 0.0, 0.0],
        b: [0.0, 0.0, -2.0 * r0 * k],
        c: -r0 * r0,
    };
    let apex_z = z0 - r0 / k;
    Some(Shape::Cone(Box::new(Cone {
        q,
        apex: [0.0, 0.0, apex_z],
        axis: [0.0, 0.0, k.signum()],
    })))
}

fn positive(v: &[f64], what: &str) -> Result<(), String> {
    if v.iter().all(|&x| x > 0.0 && x.is_finite()) {
        Ok(())
    } else {
        Err(format!("{what} must be positive"))
    }
}

fn radii(rmin: f64, rmax: f64) -> Result<(), String> {
    if rmin >= 0.0 && rmax > rmin && rmax.is_finite() {
        Ok(())
    } else {
        Err(format!(
            "radii must have 0 ≤ rmin < rmax (rmin {rmin}, rmax {rmax})"
        ))
    }
}

fn check_planes(planes: &[ZPlane]) -> Result<(), String> {
    if planes.len() < 2 {
        return Err("fewer than two z planes".into());
    }
    let up = planes.last().unwrap().z >= planes[0].z;
    for w in planes.windows(2) {
        if (w[1].z < w[0].z) == up && w[1].z != w[0].z {
            return Err("z planes turn back".into());
        }
    }
    for p in planes {
        if !(p.rmin >= 0.0 && p.rmax >= p.rmin) {
            return Err(format!("z plane at {} has rmin > rmax", p.z));
        }
    }
    Ok(())
}

/// The union of the pieces, cut to the wedge.
fn sections(pieces: Vec<Expr>, wedge: Option<Expr>, what: &str) -> Result<Expr, String> {
    if pieces.is_empty() {
        return Err(format!("{what} with no volume"));
    }
    let union = Expr::Or(pieces);
    Ok(match wedge {
        Some(w) => Expr::And(vec![union, w]),
        None => union,
    })
}

/// Signed area (positive anticlockwise) of a polygon.
fn area(p: &[[f64; 2]]) -> f64 {
    let n = p.len();
    0.5 * (0..n)
        .map(|i| {
            let (a, b) = (p[i], p[(i + 1) % n]);
            a[0] * b[1] - a[1] * b[0]
        })
        .sum::<f64>()
}

fn cross2(a: [f64; 2], b: [f64; 2]) -> f64 {
    a[0] * b[1] - a[1] * b[0]
}

fn sub2(a: [f64; 2], b: [f64; 2]) -> [f64; 2] {
    [a[0] - b[0], a[1] - b[1]]
}

/// An arb8: the z slab and one ruled face per pair of matching edges, a plane when its
/// four corners lie in one, else the quadric of the ruled surface. Every z section must
/// be convex (design.md, section 5).
fn arb8<S: ShapeSink>(s: &mut Sink<S>, v: &[[f64; 2]; 8], dz: f64) -> Result<Expr, String> {
    positive(&[dz], "arb8 half height")?;
    let at = |i: usize, z: f64| -> [f64; 2] {
        let t = (z + dz) / (2.0 * dz);
        let (a, b) = (v[i], v[i + 4]);
        [a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t]
    };
    let mid: Vec<[f64; 2]> = (0..4).map(|i| at(i, 0.0)).collect();
    let a0 = area(&mid);
    let scale = v
        .iter()
        .flat_map(|p| p.iter())
        .fold(dz, |m, x| m.max(x.abs()));
    if a0.abs() <= 1e-12 * scale * scale {
        return Err("arb8 with no area at mid height".into());
    }
    let o = a0.signum();
    // Convexity: consecutive edges turn the same way at every z. Their cross product
    // is quadratic in z: check both ends and its extremum.
    let edge = |i: usize, z: f64| sub2(at((i + 1) % 4, z), at(i, z));
    let turn = |i: usize, z: f64| cross2(edge(i, z), edge((i + 1) % 4, z));
    for i in 0..4 {
        let (f0, f1, fm) = (turn(i, -dz), turn(i, dz), turn(i, 0.0));
        // Quadratic through (−dz, f0), (0, fm), (dz, f1).
        let a2 = (f0 + f1 - 2.0 * fm) / (2.0 * dz * dz);
        let a1 = (f1 - f0) / (2.0 * dz);
        let mut zs = vec![-dz, dz, 0.0];
        if a2 != 0.0 {
            let ze = -a1 / (2.0 * a2);
            if ze.abs() < dz {
                zs.push(ze);
            }
        }
        if zs.iter().any(|&z| o * turn(i, z) < -1e-9 * scale * scale) {
            return Err("arb8 with a non-convex z section".into());
        }
    }
    let centre = {
        let c = mid
            .iter()
            .fold([0.0; 2], |c, p| [c[0] + p[0] / 4.0, c[1] + p[1] / 4.0]);
        [c[0], c[1], 0.0]
    };
    let mut e = vec![s.slab(2, -dz, dz)];
    let tol = 1e-9 * scale;
    for i in 0..4 {
        let j = (i + 1) % 4;
        let corners = [
            [v[i][0], v[i][1], -dz],
            [v[j][0], v[j][1], -dz],
            [v[j + 4][0], v[j + 4][1], dz],
            [v[i + 4][0], v[i + 4][1], dz],
        ];
        let len = |a: Vec3, b: Vec3| norm(sub(a, b));
        let bottom = len(corners[0], corners[1]) <= tol;
        let top = len(corners[2], corners[3]) <= tol;
        if bottom && top {
            continue; // A collapsed edge: no face.
        }
        // Normal from the diagonals; planar when every corner lies on that plane.
        let n = cross(sub(corners[2], corners[0]), sub(corners[3], corners[1]));
        let ln = norm(n);
        let c4 = corners.iter().fold([0.0; 3], |c, p| {
            [c[0] + p[0] / 4.0, c[1] + p[1] / 4.0, c[2] + p[2] / 4.0]
        });
        let planar = ln > 0.0
            && corners
                .iter()
                .all(|p| (dot(n, sub(*p, c4)) / ln).abs() <= tol);
        if planar {
            let d = dot(n, c4);
            let sh = if dot(n, centre) < d {
                Shape::plane(n, d)
            } else {
                Shape::plane([-n[0], -n[1], -n[2]], -d)
            };
            e.push(Expr::neg(s.add(sh)));
            continue;
        }
        // The ruled face: −o·[(B − A) × (P − A)] with A, B linear in z, written about
        // the origin with z measured from the middle.
        let half = |k: usize| {
            let (lo, hi) = (v[k], v[k + 4]);
            (
                [(lo[0] + hi[0]) / 2.0, (lo[1] + hi[1]) / 2.0],
                [(hi[0] - lo[0]) / (2.0 * dz), (hi[1] - lo[1]) / (2.0 * dz)],
            )
        };
        let ((ax, ay), (adx, ady)) = {
            let (m, d) = half(i);
            ((m[0], m[1]), (d[0], d[1]))
        };
        let ((bx, by), (bdx, bdy)) = {
            let (m, d) = half(j);
            ((m[0], m[1]), (d[0], d[1]))
        };
        let (ex0, ey0, ex1, ey1) = (bx - ax, by - ay, bdx - adx, bdy - ady);
        // cross = ex·(y − Ay) − ey·(x − Ax), with ex = ex0 + ex1 z, Ay = ay + ady z, …
        let c_yz = ex1;
        let c_xz = -ey1;
        let c_zz = -ex1 * ady + ey1 * adx;
        let c_x = -ey0;
        let c_y = ex0;
        let c_z = -(ex0 * ady + ex1 * ay) + (ey0 * adx + ey1 * ax);
        let c_0 = -ex0 * ay + ey0 * ax;
        let k = -o;
        let q = Quadric {
            origin: [0.0; 3],
            a: [0.0, 0.0, k * c_zz, 0.0, k * c_yz / 2.0, k * c_xz / 2.0],
            b: [k * c_x, k * c_y, k * c_z],
            c: k * c_0,
        };
        e.push(Expr::neg(s.add(Shape::Quadric(q))));
    }
    Ok(Expr::And(e))
}

/// Whether a 2D `Xtru` polygon's edges cross each other.
pub fn xtru_self_crossing(polygon: &[[f64; 2]]) -> bool {
    self_crossing(polygon)
}

/// Whether a polygon's edges cross (other than consecutive ones at their shared vertex).
fn self_crossing(p: &[[f64; 2]]) -> bool {
    let n = p.len();
    let seg = |i: usize| (p[i], p[(i + 1) % n]);
    for i in 0..n {
        for j in i + 1..n {
            if j == i + 1 || (i == 0 && j == n - 1) {
                continue;
            }
            let ((a, b), (c, d)) = (seg(i), seg(j));
            let d1 = cross2(sub2(b, a), sub2(c, a));
            let d2 = cross2(sub2(b, a), sub2(d, a));
            let d3 = cross2(sub2(d, c), sub2(a, c));
            let d4 = cross2(sub2(d, c), sub2(b, c));
            if d1 * d2 < 0.0 && d3 * d4 < 0.0 {
                return true;
            }
        }
    }
    false
}

/// Whether polygon `idx` (indices into `p`, anticlockwise) is convex, collinear
/// corners allowed.
fn convex(p: &[[f64; 2]], idx: &[usize], eps: f64) -> bool {
    let n = idx.len();
    (0..n).all(|k| {
        let (a, b, c) = (p[idx[k]], p[idx[(k + 1) % n]], p[idx[(k + 2) % n]]);
        cross2(sub2(b, a), sub2(c, b)) >= -eps
    })
}

/// Split an anticlockwise simple polygon into convex pieces: ear clipping, then
/// diagonals removed while the merged pieces stay convex (Hertel–Mehlhorn).
fn convex_pieces(p: &[[f64; 2]], eps: f64) -> Result<Vec<Vec<usize>>, String> {
    let all: Vec<usize> = (0..p.len()).collect();
    if convex(p, &all, eps) {
        return Ok(vec![all]);
    }
    // Ear clipping.
    let mut ring = all;
    let mut tris: Vec<Vec<usize>> = Vec::new();
    while ring.len() > 3 {
        let n = ring.len();
        let ear = (0..n).find(|&k| {
            let (a, b, c) = (p[ring[(k + n - 1) % n]], p[ring[k]], p[ring[(k + 1) % n]]);
            if cross2(sub2(b, a), sub2(c, b)) <= eps {
                return false;
            }
            // No other vertex inside the triangle.
            ring.iter().enumerate().all(|(m, &i)| {
                if m == k || m == (k + n - 1) % n || m == (k + 1) % n {
                    return true;
                }
                let q = p[i];
                !(cross2(sub2(b, a), sub2(q, a)) >= -eps
                    && cross2(sub2(c, b), sub2(q, b)) >= -eps
                    && cross2(sub2(a, c), sub2(q, c)) >= -eps)
            })
        });
        let Some(k) = ear else {
            return Err("xtru polygon could not be split into convex pieces".into());
        };
        tris.push(vec![ring[(k + n - 1) % n], ring[k], ring[(k + 1) % n]]);
        ring.remove(k);
    }
    tris.push(ring);
    // Merge pieces across shared edges while the result stays convex.
    let mut pieces = tris;
    loop {
        let mut merged = false;
        'outer: for a in 0..pieces.len() {
            for b in a + 1..pieces.len() {
                if let Some(m) = merge(&pieces[a], &pieces[b])
                    && convex(p, &m, eps)
                {
                    pieces[a] = m;
                    pieces.remove(b);
                    merged = true;
                    break 'outer;
                }
            }
        }
        if !merged {
            return Ok(pieces);
        }
    }
}

/// Two anticlockwise pieces sharing edge (u, v) in `a` and (v, u) in `b`, joined.
fn merge(a: &[usize], b: &[usize]) -> Option<Vec<usize>> {
    let (na, nb) = (a.len(), b.len());
    for i in 0..na {
        let (u, v) = (a[i], a[(i + 1) % na]);
        for j in 0..nb {
            if b[j] == v && b[(j + 1) % nb] == u {
                // a from v round to u, then b after u round to before v.
                let mut out = Vec::with_capacity(na + nb - 2);
                for k in 0..na {
                    out.push(a[(i + 1 + k) % na]);
                }
                for k in 2..nb {
                    out.push(b[(j + k) % nb]);
                }
                return Some(out);
            }
        }
    }
    None
}

/// 2D even-odd point-in-polygon test (matching ROOT `TGeoXtru::Contains`).
fn even_odd_contains(poly: &[[f64; 2]], q: [f64; 2]) -> bool {
    let mut inside = false;
    let n = poly.len();
    for i in 0..n {
        let a = poly[i];
        let b = poly[(i + 1) % n];
        if (a[1] > q[1]) != (b[1] > q[1]) {
            let xc = a[0] + (q[1] - a[1]) * (b[0] - a[0]) / (b[1] - a[1]);
            if q[0] < xc {
                inside = !inside;
            }
        }
    }
    inside
}

/// Find a point strictly inside an anticlockwise simple polygon (centroid of its first
/// valid ear triangle, or vertex average as fallback).
fn interior_point(p: &[[f64; 2]], eps: f64) -> [f64; 2] {
    let n = p.len();
    for k in 0..n {
        let a = p[(k + n - 1) % n];
        let b = p[k];
        let c = p[(k + 1) % n];
        if cross2(sub2(b, a), sub2(c, b)) <= eps {
            continue;
        }
        let empty = (0..n).all(|m| {
            if m == k || m == (k + n - 1) % n || m == (k + 1) % n {
                return true;
            }
            let q = p[m];
            !(cross2(sub2(b, a), sub2(q, a)) >= -eps
                && cross2(sub2(c, b), sub2(q, b)) >= -eps
                && cross2(sub2(a, c), sub2(q, c)) >= -eps)
        });
        if empty {
            return [(a[0] + b[0] + c[0]) / 3.0, (a[1] + b[1] + c[1]) / 3.0];
        }
    }
    let s = p.iter().fold([0.0; 2], |acc, v| [acc[0] + v[0], acc[1] + v[1]]);
    [s[0] / n as f64, s[1] / n as f64]
}

/// Decompose a self-crossing 2D polygon into anticlockwise convex pieces covering its
/// exact even-odd interior (matching ROOT `TGeoXtru::Contains`).
fn even_odd_pieces(
    polygon: &[[f64; 2]],
    size: f64,
    eps_area: f64,
) -> Result<Vec<Vec<[f64; 2]>>, String> {
    use std::collections::BTreeSet;

    let n = polygon.len();
    let eps_pt = 1e-9 * size.max(1.0);
    let eps_pt2 = eps_pt * eps_pt;
    let dist2 = |a: [f64; 2], b: [f64; 2]| {
        let dx = a[0] - b[0];
        let dy = a[1] - b[1];
        dx * dx + dy * dy
    };

    // 1. Split every edge at all intersections with other edges, deduplicating vertices
    //    and cancelling overlapping undirected edges modulo 2 (even-odd parity).
    let mut verts: Vec<[f64; 2]> = Vec::new();
    let mut add_vert = |p: [f64; 2]| -> usize {
        if let Some(i) = verts.iter().position(|&v| dist2(v, p) <= eps_pt2) {
            i
        } else {
            verts.push(p);
            verts.len() - 1
        }
    };
    let mut edges: BTreeSet<(usize, usize)> = BTreeSet::new();

    for i in 0..n {
        let a = polygon[i];
        let b = polygon[(i + 1) % n];
        let ab = sub2(b, a);
        let len_ab2 = ab[0] * ab[0] + ab[1] * ab[1];
        if len_ab2 <= eps_pt2 {
            continue;
        }
        let len_ab = len_ab2.sqrt();
        let mut ts = vec![0.0f64, 1.0f64];
        for j in 0..n {
            if j == i {
                continue;
            }
            let c = polygon[j];
            let d = polygon[(j + 1) % n];
            let cd = sub2(d, c);
            let len_cd2 = cd[0] * cd[0] + cd[1] * cd[1];
            if len_cd2 <= eps_pt2 {
                continue;
            }
            let denom = cross2(ab, cd);
            if denom.abs() > 1e-12 * len_ab * len_cd2.sqrt() {
                let ac = sub2(c, a);
                let t = cross2(ac, cd) / denom;
                let u = cross2(ac, ab) / denom;
                if t > 1e-9 && t < 1.0 - 1e-9 && (-1e-9..=1.0 + 1e-9).contains(&u) {
                    ts.push(t);
                }
            } else {
                // Collinear / overlapping edge: split at endpoints lying on (a, b).
                for &q in &[c, d] {
                    let aq = sub2(q, a);
                    if cross2(ab, aq).abs() <= eps_pt * len_ab {
                        let t = (aq[0] * ab[0] + aq[1] * ab[1]) / len_ab2;
                        if t > 1e-9 && t < 1.0 - 1e-9 {
                            ts.push(t);
                        }
                    }
                }
            }
        }
        ts.sort_by(f64::total_cmp);
        ts.dedup_by(|x, y| (*x - *y).abs() <= 1e-9);
        for w in ts.windows(2) {
            let p0 = [a[0] + w[0] * ab[0], a[1] + w[0] * ab[1]];
            let p1 = [a[0] + w[1] * ab[0], a[1] + w[1] * ab[1]];
            let v0 = add_vert(p0);
            let v1 = add_vert(p1);
            if v0 != v1 {
                let e = (v0.min(v1), v0.max(v1));
                if !edges.remove(&e) {
                    edges.insert(e);
                }
            }
        }
    }

    // 2. Build adjacency lists and prune dangling (degree < 2) vertices.
    let mut adj: Vec<Vec<usize>> = vec![Vec::new(); verts.len()];
    for &(u, v) in &edges {
        adj[u].push(v);
        adj[v].push(u);
    }
    loop {
        let mut pruned = false;
        for u in 0..adj.len() {
            if adj[u].len() == 1 {
                let v = adj[u].pop().unwrap();
                adj[v].retain(|&x| x != u);
                pruned = true;
            }
        }
        if !pruned {
            break;
        }
    }
    for (u, nbrs) in adj.iter_mut().enumerate() {
        let o = verts[u];
        nbrs.sort_by(|&a, &b| {
            let ang_a = (verts[a][1] - o[1]).atan2(verts[a][0] - o[0]);
            let ang_b = (verts[b][1] - o[1]).atan2(verts[b][0] - o[0]);
            ang_a.total_cmp(&ang_b)
        });
    }

    // 3. Walk minimal faces of the planar graph (turning sharpest right at each vertex
    //    traces bounded elementary faces CCW and the unbounded outer face CW).
    let mut visited: BTreeSet<(usize, usize)> = BTreeSet::new();
    let mut out: Vec<Vec<[f64; 2]>> = Vec::new();
    for u0 in 0..adj.len() {
        for &v0 in &adj[u0] {
            if visited.contains(&(u0, v0)) {
                continue;
            }
            let mut face_v = Vec::new();
            let (mut cu, mut cv) = (u0, v0);
            while visited.insert((cu, cv)) {
                face_v.push(cu);
                let nbrs = &adj[cv];
                let Some(pos) = nbrs.iter().position(|&x| x == cu) else {
                    face_v.clear();
                    break;
                };
                let next = nbrs[(pos + nbrs.len() - 1) % nbrs.len()];
                cu = cv;
                cv = next;
                if (cu, cv) == (u0, v0) {
                    break;
                }
            }
            if face_v.len() < 3 {
                continue;
            }
            // Remove consecutive collinear vertices so ear-clipping stays clean.
            let mut pts: Vec<[f64; 2]> = face_v.iter().map(|&i| verts[i]).collect();
            loop {
                let m = pts.len();
                if m < 3 {
                    break;
                }
                let mut removed = false;
                for k in 0..m {
                    let a = pts[(k + m - 1) % m];
                    let b = pts[k];
                    let c = pts[(k + 1) % m];
                    if cross2(sub2(b, a), sub2(c, b)).abs() <= eps_area
                        && (sub2(b, a)[0] * sub2(c, b)[0] + sub2(b, a)[1] * sub2(c, b)[1]) >= 0.0
                    {
                        pts.remove(k);
                        removed = true;
                        break;
                    }
                }
                if !removed {
                    break;
                }
            }
            if pts.len() < 3 || area(&pts) <= eps_area {
                continue;
            }
            let q = interior_point(&pts, eps_area);
            if !even_odd_contains(polygon, q) {
                continue;
            }
            let pieces = convex_pieces(&pts, eps_area)?;
            for piece in pieces {
                out.push(piece.into_iter().map(|i| pts[i]).collect());
            }
        }
    }
    if out.is_empty() {
        return Err("xtru polygon has no interior".into());
    }
    Ok(out)
}

/// An xtru: per pair of sections with distinct z, per convex piece of the polygon, the
/// AND of its swept edges (planes: the polygon is only scaled and moved) and the slab.
fn xtru<S: ShapeSink>(
    s: &mut Sink<S>,
    polygon: &[[f64; 2]],
    sections: &[XSection],
) -> Result<Expr, String> {
    if polygon.len() < 3 || sections.len() < 2 {
        return Err("xtru needs 3 vertices and 2 sections".into());
    }
    if sections.iter().any(|x| !(x.scale > 0.0)) {
        return Err("xtru section scale must be positive".into());
    }
    if sections.windows(2).any(|w| w[1].z < w[0].z) {
        return Err("xtru sections must not go down in z".into());
    }
    let size = polygon
        .iter()
        .flat_map(|p| p.iter())
        .fold(0.0f64, |m, x| m.max(x.abs()));
    let eps_area = 1e-12 * size * size;
    let pieces: Vec<Vec<[f64; 2]>> = if self_crossing(polygon) {
        even_odd_pieces(polygon, size, eps_area)?
    } else {
        let mut poly = polygon.to_vec();
        let a = area(&poly);
        if a.abs() <= eps_area {
            return Err("xtru polygon with no area".into());
        }
        if a < 0.0 {
            poly.reverse();
        }
        convex_pieces(&poly, eps_area)?
            .into_iter()
            .map(|piece| piece.into_iter().map(|i| poly[i]).collect())
            .collect()
    };
    let mut out = Vec::new();
    for w in sections.windows(2) {
        let (s0, s1) = (w[0], w[1]);
        if s0.z == s1.z {
            continue;
        }
        let place = |x: &XSection, v: [f64; 2]| {
            [
                x.offset[0] + x.scale * v[0],
                x.offset[1] + x.scale * v[1],
                x.z,
            ]
        };
        for piece in &pieces {
            let mut e = vec![s.slab(2, s0.z, s1.z)];
            let n = piece.len();
            let inner = {
                let c = piece.iter().fold([0.0; 2], |c, v| {
                    [c[0] + v[0] / n as f64, c[1] + v[1] / n as f64]
                });
                let mid = XSection {
                    z: (s0.z + s1.z) / 2.0,
                    offset: [
                        (s0.offset[0] + s1.offset[0]) / 2.0,
                        (s0.offset[1] + s1.offset[1]) / 2.0,
                    ],
                    scale: (s0.scale + s1.scale) / 2.0,
                };
                place(&mid, c)
            };
            for k in 0..n {
                let (va, vb) = (piece[k], piece[(k + 1) % n]);
                if sub2(vb, va) == [0.0, 0.0] {
                    continue;
                }
                let p0 = place(&s0, va);
                let p1 = place(&s0, vb);
                let p2 = place(&s1, va);
                let nrm = cross(sub(p1, p0), sub(p2, p0));
                let d = dot(nrm, p0);
                let sh = if dot(nrm, inner) < d {
                    Shape::plane(nrm, d)
                } else {
                    Shape::plane([-nrm[0], -nrm[1], -nrm[2]], -d)
                };
                e.push(Expr::neg(s.add(sh)));
            }
            out.push(Expr::And(e));
        }
    }
    if out.is_empty() {
        return Err("xtru with no volume".into());
    }
    Ok(Expr::Or(out))
}

/// A conservative box of a solid that is not a [`Solid::Transformed`] or
/// [`Solid::Boolean`], in its frame.
/// A genericPolycone, cut into z slabs at its vertices. In a slab, the edges crossing it
/// do not cross each other (the outline is simple), so taken by radius they pair into
/// rings, inner then outer; each ring is lowered as a polycone section.
fn generic_polycone<S: ShapeSink>(
    s: &mut Sink<S>,
    phi: Phi,
    points: &[[f64; 2]],
) -> Result<Expr, String> {
    if points.len() < 3 {
        return Err("genericPolycone with fewer than three points".into());
    }
    if !points
        .iter()
        .all(|p| p[0] >= 0.0 && p[0].is_finite() && p[1].is_finite())
    {
        return Err("genericPolycone needs finite points with r ≥ 0".into());
    }
    if area(points) == 0.0 {
        return Err("genericPolycone outline with no area".into());
    }
    if self_crossing(points) {
        return Err("genericPolycone outline crosses itself".into());
    }
    let mut zs: Vec<f64> = points.iter().map(|p| p[1]).collect();
    zs.sort_by(f64::total_cmp);
    zs.dedup();
    let n = points.len();
    let mut pieces = Vec::new();
    for w in zs.windows(2) {
        let (z0, z1) = (w[0], w[1]);
        // (r at z0, r at z1) of each edge crossing the slab.
        let mut ends: Vec<(f64, f64)> = Vec::new();
        for i in 0..n {
            let (a, b) = (points[i], points[(i + 1) % n]);
            let (a, b) = if a[1] <= b[1] { (a, b) } else { (b, a) };
            if !(a[1] <= z0 && z1 <= b[1]) {
                continue;
            }
            let r = |z: f64| {
                if z == a[1] {
                    a[0]
                } else if z == b[1] {
                    b[0]
                } else {
                    a[0] + (b[0] - a[0]) * (z - a[1]) / (b[1] - a[1])
                }
            };
            ends.push((r(z0), r(z1)));
        }
        ends.sort_by(|p, q| (p.0 + p.1).total_cmp(&(q.0 + q.1)));
        if !ends.len().is_multiple_of(2) {
            return Err(format!(
                "genericPolycone: odd number of edges between z {z0} and {z1}"
            ));
        }
        for ring in ends.chunks(2) {
            let (inner, outer) = (ring[0], ring[1]);
            if outer == (0.0, 0.0) {
                continue;
            }
            let mut e = vec![s.slab(2, z0, z1)];
            e.extend(s.radial(z0, z1, inner, outer)?);
            pieces.push(Expr::And(e));
        }
    }
    sections(pieces, s.wedge(phi)?, "genericPolycone")
}

pub fn bbox(solid: &Solid) -> Aabb {
    let b = |x: f64, y: f64, lo: f64, hi: f64| Aabb {
        lo: [-x, -y, lo],
        hi: [x, y, hi],
    };
    // A solid of revolution between radii `rin` and `rout` over `phi`: the box of that
    // annular sector, z from `lo` to `hi`.
    let ring = |rin: f64, rout: f64, phi: Phi, lo: f64, hi: f64| {
        let [x0, x1, y0, y1] = sector(rin.max(0.0), rout, phi);
        Aabb {
            lo: [x0, y0, lo],
            hi: [x1, y1, hi],
        }
    };
    let r = match *solid {
        Solid::Box { dx, dy, dz } => b(dx, dy, -dz, dz),
        Solid::Tube {
            rmin,
            rmax,
            dz,
            phi,
        } => ring(rmin, rmax, phi, -dz, dz),
        Solid::Cone {
            rmin1,
            rmax1,
            rmin2,
            rmax2,
            dz,
            phi,
        } => ring(rmin1.min(rmin2), rmax1.max(rmax2), phi, -dz, dz),
        Solid::CutTube {
            rmin,
            rmax,
            dz,
            phi,
            low,
            high,
        } => {
            let lift = |n: Vec3| rmax * n[0].hypot(n[1]) / n[2].abs();
            ring(rmin, rmax, phi, -dz - lift(low), dz + lift(high))
        }
        Solid::Sphere { rmax, phi, .. } => ring(0.0, rmax, phi, -rmax, rmax),
        Solid::Torus {
            rmax, rtor, phi, ..
        } => ring(rtor - rmax, rtor + rmax, phi, -rmax, rmax),
        Solid::Eltube { dx, dy, dz } => b(dx, dy, -dz, dz),
        Solid::Ellipsoid {
            ax,
            by,
            cz,
            zlo,
            zhi,
        } => b(
            ax,
            by,
            zlo.unwrap_or(-cz).max(-cz),
            zhi.unwrap_or(cz).min(cz),
        ),
        Solid::Arb8 { .. } | Solid::Trd { .. } | Solid::Para { .. } | Solid::Trap { .. } => {
            let (vertices, dz) = solid.arb8_vertices().expect("arb8-like");
            let mut a = Aabb::EMPTY;
            for v in vertices {
                a.grow_point([v[0], v[1], 0.0]);
            }
            Aabb {
                lo: [a.lo[0], a.lo[1], -dz],
                hi: [a.hi[0], a.hi[1], dz],
            }
        }
        Solid::Polycone { ref planes, phi } => {
            let r = planes.iter().fold(0.0f64, |m, p| m.max(p.rmax));
            let rin = planes.iter().fold(f64::INFINITY, |m, p| m.min(p.rmin));
            let (lo, hi) = z_range(planes);
            ring(rin, r, phi, lo, hi)
        }
        Solid::Polyhedra {
            ref planes,
            sides,
            phi,
        } => {
            let delta = if phi.is_full() { TAU } else { phi.delta };
            let c = (delta / sides.max(1) as f64 / 2.0).cos().max(1e-12);
            let r = planes.iter().fold(0.0f64, |m, p| m.max(p.rmax)) / c;
            // rmin is an apothem: no point of the solid is nearer the axis.
            let rin = planes.iter().fold(f64::INFINITY, |m, p| m.min(p.rmin));
            let (lo, hi) = z_range(planes);
            ring(rin, r, phi, lo, hi)
        }
        Solid::Xtru {
            ref polygon,
            ref sections,
        } => {
            let mut a = Aabb::EMPTY;
            for x in sections {
                for v in polygon {
                    a.grow_point([
                        x.offset[0] + x.scale * v[0],
                        x.offset[1] + x.scale * v[1],
                        x.z,
                    ]);
                }
            }
            a
        }
        Solid::Hype {
            rmax, outst, dz, ..
        } => {
            let r = (rmax * rmax + (outst.tan() * dz).powi(2)).sqrt();
            b(r, r, -dz, dz)
        }
        Solid::Paraboloid { rlo, rhi, dz } => {
            let r = rlo.max(rhi);
            b(r, r, -dz, dz)
        }
        Solid::Elcone { dx, dy, zmax, zcut } => {
            let zc = zcut.min(zmax);
            let h = zmax + zc;
            b(dx * h, dy * h, -zc, zc)
        }
        Solid::GenericPolycone { ref points, phi } => {
            let r = points.iter().fold(0.0f64, |m, p| m.max(p[0]));
            let rin = points.iter().fold(f64::INFINITY, |m, p| m.min(p[0]));
            let lo = points.iter().fold(f64::INFINITY, |m, p| m.min(p[1]));
            let hi = points.iter().fold(f64::NEG_INFINITY, |m, p| m.max(p[1]));
            ring(rin, r, phi, lo, hi)
        }
        Solid::Unsupported { bbox, .. } => bbox,
        Solid::SurfaceRegion { ref surfaces } => {
            if surfaces.is_empty() {
                return Aabb::EMPTY;
            }
            let shapes: Vec<Shape> = surfaces.iter().map(|(sh, _)| sh.clone()).collect();
            let expr = Expr::And(
                surfaces
                    .iter()
                    .enumerate()
                    .map(|(i, (_, pos))| {
                        if *pos {
                            Expr::pos(i as u32)
                        } else {
                            Expr::neg(i as u32)
                        }
                    })
                    .collect(),
            );
            let mut code = Vec::new();
            if crate::expr::lower(&expr, &mut code).is_err() {
                return Aabb::INFINITE;
            }
            let b = crate::bbox::Bounder::new(&shapes).bound(&code, Aabb::INFINITE);
            if b.is_empty()
                || !(b.lo.iter().all(|x| x.is_finite()) && b.hi.iter().all(|x| x.is_finite()))
            {
                return b;
            }
            b
        }
        Solid::HalfSpace { .. }
        | Solid::Transformed { .. }
        | Solid::Boolean { .. }
        | Solid::MultiUnion(_) => {
            return Aabb::INFINITE;
        }
    };
    r.widen()
}

/// `[xlo, xhi, ylo, yhi]` of the annular sector `rin ≤ ρ ≤ rout`, φ in `phi`: x and y
/// are linear in ρ, so their extremes are at `rin` or `rout`, at the ends of the range
/// or where φ crosses an axis (there at `rout`).
fn sector(rin: f64, rout: f64, phi: Phi) -> [f64; 4] {
    if phi.is_full() {
        return [-rout, rout, -rout, rout];
    }
    let mut out = [
        f64::INFINITY,
        f64::NEG_INFINITY,
        f64::INFINITY,
        f64::NEG_INFINITY,
    ];
    let mut grow = |r: f64, a: f64| {
        let (sn, cs) = a.sin_cos();
        out[0] = out[0].min(r * cs);
        out[1] = out[1].max(r * cs);
        out[2] = out[2].min(r * sn);
        out[3] = out[3].max(r * sn);
    };
    let (a0, a1) = (phi.start, phi.start + phi.delta);
    for r in [rin, rout] {
        grow(r, a0);
        grow(r, a1);
    }
    let quarter = std::f64::consts::FRAC_PI_2;
    let mut k = (a0 / quarter).ceil();
    while k * quarter <= a1 {
        // Exactly on the axis: cos and sin of k·π/2 rounded to 0 and ±1.
        let (sn, cs) = match (k as i64).rem_euclid(4) {
            0 => (0.0, 1.0),
            1 => (1.0, 0.0),
            2 => (0.0, -1.0),
            _ => (-1.0, 0.0),
        };
        out[0] = out[0].min(rout * cs);
        out[1] = out[1].max(rout * cs);
        out[2] = out[2].min(rout * sn);
        out[3] = out[3].max(rout * sn);
        k += 1.0;
    }
    // Rounding of sin and cos near the ends: widen by a few ulps of rout.
    let pad = 4.0 * f64::EPSILON * rout;
    [out[0] - pad, out[1] + pad, out[2] - pad, out[3] + pad]
}

fn z_range(planes: &[ZPlane]) -> (f64, f64) {
    planes
        .iter()
        .fold((f64::INFINITY, f64::NEG_INFINITY), |(lo, hi), p| {
            (lo.min(p.z), hi.max(p.z))
        })
}

#[cfg(test)]
mod tests;

pub mod face_drag;
pub use face_drag::{FaceEdit, apply_face_drag, face_label};
