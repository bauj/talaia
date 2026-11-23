//! From the exporter's [`Document`] to the engine's [`Geometry`] (design.md, section
//! 3.2): ROOT's values converted to mm and radians, each shape to a
//! [`talaia::solid::Solid`], each node matrix to an engine transform.
//!
//! Volumes keep the document's indices. A shape becomes one engine solid, or two for a
//! box with an origin offset (the box, then the box moved to its origin).

use talaia::Affine;
use talaia::geometry::{self, Builder, Geometry};
use talaia::solid::{BoolOp as EOp, Phi, Solid, XSection, ZPlane};

use crate::model::{BoolOp, Document, Matrix, ShapeKind};

/// cm → mm.
const CM: f64 = 10.0;

/// What building found that does not stop it.
#[derive(Clone, Debug, PartialEq)]
pub struct BuildNotice {
    pub message: String,
}

/// Local → mother matrix (cm) to the engine's mother → local transform (mm).
pub fn transform(m: &Option<Matrix>) -> Result<Affine, String> {
    let Some(m) = m else {
        return Ok(Affine::IDENTITY);
    };
    let r = m.r;
    Affine::from_local_to_parent(
        [[r[0], r[1], r[2]], [r[3], r[4], r[5]], [r[6], r[7], r[8]]],
        m.t.map(|x| x * CM),
    )
    .map_err(|e| e.to_string())
}

fn phi(start_deg: f64, delta_deg: f64) -> Phi {
    Phi {
        start: start_deg.to_radians(),
        delta: delta_deg.to_radians(),
    }
}

/// phi1 → phi2 in degrees, as TGeoTubeSeg and TGeoConeSeg keep them (phi2 > phi1).
fn seg(phi1: f64, phi2: f64) -> Phi {
    let mut d = phi2 - phi1;
    if d <= 0.0 {
        d += 360.0;
    }
    phi(phi1, d)
}

fn planes(z: &[f64], rmin: &[f64], rmax: &[f64]) -> Result<Vec<ZPlane>, String> {
    if z.len() != rmin.len() || z.len() != rmax.len() {
        return Err("z, rmin and rmax differ in length".into());
    }
    Ok((0..z.len())
        .map(|i| ZPlane {
            z: z[i] * CM,
            rmin: rmin[i] * CM,
            rmax: rmax[i] * CM,
        })
        .collect())
}

/// The engine solid of a shape whose operands are already engine solids `ids`.
fn convert(k: &ShapeKind, ids: &[u32]) -> Result<Solid, String> {
    let operand = |i: usize| -> Result<u32, String> {
        ids.get(i)
            .copied()
            .ok_or_else(|| format!("operand {i} is not an earlier shape"))
    };
    Ok(match *k {
        ShapeKind::Box { dx, dy, dz, .. } => Solid::Box {
            dx: dx * CM,
            dy: dy * CM,
            dz: dz * CM,
        },
        ShapeKind::Tube {
            rmin,
            rmax,
            dz,
            phi1,
            phi2,
        } => Solid::Tube {
            rmin: rmin * CM,
            rmax: rmax * CM,
            dz: dz * CM,
            phi: seg(phi1, phi2),
        },
        ShapeKind::Ctub {
            rmin,
            rmax,
            dz,
            phi1,
            phi2,
            nlow,
            nhigh,
        } => Solid::CutTube {
            rmin: rmin * CM,
            rmax: rmax * CM,
            dz: dz * CM,
            phi: seg(phi1, phi2),
            low: nlow,
            high: nhigh,
        },
        ShapeKind::Cone {
            dz,
            rmin1,
            rmax1,
            rmin2,
            rmax2,
            phi1,
            phi2,
        } => Solid::Cone {
            rmin1: rmin1 * CM,
            rmax1: rmax1 * CM,
            rmin2: rmin2 * CM,
            rmax2: rmax2 * CM,
            dz: dz * CM,
            phi: seg(phi1, phi2),
        },
        ShapeKind::Sphere {
            rmin,
            rmax,
            theta1,
            theta2,
            phi1,
            phi2,
        } => Solid::Sphere {
            rmin: rmin * CM,
            rmax: rmax * CM,
            phi: seg(phi1, phi2),
            theta_start: theta1.to_radians(),
            theta_delta: (theta2 - theta1).to_radians(),
        },
        ShapeKind::Torus {
            r,
            rmin,
            rmax,
            phi1,
            dphi,
        } => Solid::Torus {
            rmin: rmin * CM,
            rmax: rmax * CM,
            rtor: r * CM,
            phi: phi(phi1, dphi),
        },
        ShapeKind::Eltu { a, b, dz } => Solid::Eltube {
            dx: a * CM,
            dy: b * CM,
            dz: dz * CM,
        },
        ShapeKind::Para {
            x,
            y,
            z,
            alpha,
            theta,
            phi,
        } => Solid::para(
            x * CM,
            y * CM,
            z * CM,
            alpha.to_radians(),
            theta.to_radians(),
            phi.to_radians(),
        ),
        ShapeKind::Trd1 { dx1, dx2, dy, dz } => {
            Solid::trd(dx1 * CM, dx2 * CM, dy * CM, dy * CM, dz * CM)
        }
        ShapeKind::Trd2 {
            dx1,
            dx2,
            dy1,
            dy2,
            dz,
        } => Solid::trd(dx1 * CM, dx2 * CM, dy1 * CM, dy2 * CM, dz * CM),
        ShapeKind::Arb8 { dz, vertices } => Solid::Arb8 {
            vertices: vertices.map(|v| [v[0] * CM, v[1] * CM]),
            dz: dz * CM,
        },
        ShapeKind::Pcon {
            phi1,
            dphi,
            ref z,
            ref rmin,
            ref rmax,
        } => Solid::Polycone {
            phi: phi(phi1, dphi),
            planes: planes(z, rmin, rmax)?,
        },
        ShapeKind::Pgon {
            phi1,
            dphi,
            nedges,
            ref z,
            ref rmin,
            ref rmax,
        } => Solid::Polyhedra {
            phi: phi(phi1, dphi),
            sides: nedges,
            planes: planes(z, rmin, rmax)?,
        },
        ShapeKind::Xtru {
            ref x,
            ref y,
            ref z,
            ref x0,
            ref y0,
            ref scale,
        } => {
            if x.len() != y.len() {
                return Err("xtru x and y differ in length".into());
            }
            if z.len() != x0.len() || z.len() != y0.len() || z.len() != scale.len() {
                return Err("xtru sections differ in length".into());
            }
            Solid::Xtru {
                polygon: x.iter().zip(y).map(|(x, y)| [x * CM, y * CM]).collect(),
                sections: (0..z.len())
                    .map(|i| XSection {
                        z: z[i] * CM,
                        offset: [x0[i] * CM, y0[i] * CM],
                        scale: scale[i],
                    })
                    .collect(),
            }
        }
        ShapeKind::Paraboloid { rlo, rhi, dz } => Solid::Paraboloid {
            rlo: rlo * CM,
            rhi: rhi * CM,
            dz: dz * CM,
        },
        ShapeKind::Hype {
            rmin,
            rmax,
            stin,
            stout,
            dz,
        } => Solid::Hype {
            rmin: rmin * CM,
            rmax: rmax * CM,
            inst: stin.to_radians(),
            outst: stout.to_radians(),
            dz: dz * CM,
        },
        ShapeKind::Halfspace { point, normal } => Solid::HalfSpace {
            point: point.map(|x| x * CM),
            normal,
        },
        ShapeKind::Composite {
            op,
            left,
            right,
            ref left_matrix,
            ref right_matrix,
        } => Solid::Boolean {
            op: match op {
                BoolOp::Union => EOp::Union,
                BoolOp::Subtraction => EOp::Subtraction,
                BoolOp::Intersection => EOp::Intersection,
            },
            a: operand(left)?,
            b: operand(right)?,
            ta: transform(left_matrix)?,
            tb: transform(right_matrix)?,
        },
        ShapeKind::Scaled { shape, scale } => {
            if scale.iter().any(|&s| s == 0.0 || !s.is_finite()) {
                return Err(format!("scale {scale:?} has a zero"));
            }
            let lin = [
                [1.0 / scale[0], 0.0, 0.0],
                [0.0, 1.0 / scale[1], 0.0],
                [0.0, 0.0, 1.0 / scale[2]],
            ];
            Solid::Transformed {
                solid: operand(shape)?,
                transform: Affine::new(lin, [0.0; 3]).map_err(|e| e.to_string())?,
            }
        }
        ShapeKind::Unsupported { dx, dy, dz, origin } => {
            let o = origin.map(|x| x * CM);
            let h = [dx * CM, dy * CM, dz * CM];
            Solid::Unsupported {
                what: String::new(),
                bbox: talaia::Aabb {
                    lo: [o[0] - h[0], o[1] - h[1], o[2] - h[2]],
                    hi: [o[0] + h[0], o[1] + h[1], o[2] + h[2]],
                },
            }
        }
    })
}

/// Build the engine's geometry. Fails on references the exporter cannot write, an
/// unknown format version, or matrices that are not invertible.
pub fn build(doc: &Document) -> Result<(Geometry, Vec<BuildNotice>), String> {
    if doc.format != "talaia-root" {
        return Err(format!("format {:?} is not talaia-root", doc.format));
    }
    if doc.version != crate::model::VERSION {
        return Err(format!(
            "talaia-root version {} (this reader reads version {})",
            doc.version,
            crate::model::VERSION
        ));
    }
    if (doc.units.length.as_str(), doc.units.angle.as_str()) != ("cm", "deg") {
        return Err(format!("units {:?}, expected cm and deg", doc.units));
    }
    let mut b = Builder::new();
    let mut notices = Vec::new();
    let mut ids: Vec<u32> = Vec::with_capacity(doc.shapes.len());
    for (i, s) in doc.shapes.iter().enumerate() {
        let mut solid = convert(&s.kind, &ids).map_err(|e| format!("shape {}: {e}", s.name))?;
        if let Solid::Unsupported { what, .. } = &mut solid {
            *what = s.root_class.clone();
        }
        let mut id = b.add_solid(&s.name, &solid);
        if let ShapeKind::Box { origin, .. } = s.kind
            && origin != [0.0; 3]
        {
            // ROOT centres a TGeoBBox on its origin.
            id = b.add_solid(
                &s.name,
                &Solid::Transformed {
                    solid: id,
                    transform: Affine::new(
                        [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
                        origin.map(|x| -x * CM),
                    )
                    .map_err(|e| e.to_string())?,
                },
            );
        }
        let empty = match s.kind {
            ShapeKind::Torus { rmin, rmax, .. } => rmin >= rmax,
            ShapeKind::Tube { rmin, rmax, dz, .. } => rmin >= rmax || dz == 0.0,
            _ => false,
        };
        if empty && !s.runtime {
            notices.push(BuildNotice {
                message: format!(
                    "shape {} ({}): no room between its radii or no length: empty, as ROOT \
                     reads it (Geant4 refuses it)",
                    s.name, s.root_class
                ),
            });
        }
        if let Some(why) = &b.solid(id).unsupported {
            let runtime = if s.runtime {
                " (a run-time shape ROOT could not resolve from its mother)"
            } else {
                ""
            };
            notices.push(BuildNotice {
                message: format!("shape {} ({}): {why}{runtime}", s.name, s.root_class),
            });
        }
        debug_assert_eq!(ids.len(), i);
        ids.push(id);
    }
    let no_medium = b.add_material("(no medium)");
    let materials: Vec<u32> = doc
        .materials
        .iter()
        .map(|m| {
            let id = b.add_material(&m.name);
            b.set_density(id, Some(m.density));
            // A mixture by its elements' mass fractions, else its own Z (design.md,
            // section 4). Z 0 is ROOT's vacuum, and a fractional Z an average over
            // elements the file does not give: no composition.
            let whole = |z: f64| {
                let n = z.round();
                ((1.0..=118.0).contains(&n) && (z - n).abs() < 1e-3).then_some(n as u32)
            };
            if m.elements.is_empty() {
                if let Some(z) = whole(m.z) {
                    b.set_elements(id, [(z, 1.0)]);
                }
            } else if let Some(e) = m
                .elements
                .iter()
                .map(|e| whole(e.z).map(|z| (z, e.w)))
                .collect::<Option<Vec<_>>>()
            {
                b.set_elements(id, e);
            }
            id
        })
        .collect();
    for v in &doc.volumes {
        let kind = match v.shape {
            None => geometry::VolumeKind::Assembly,
            Some(s) => geometry::VolumeKind::Solid {
                solid: *ids
                    .get(s)
                    .ok_or_else(|| format!("volume {}: shape {s} does not exist", v.name))?,
                material: match v.material {
                    None => no_medium,
                    Some(m) => *materials
                        .get(m)
                        .ok_or_else(|| format!("volume {}: material {m} does not exist", v.name))?,
                },
            },
        };
        b.add_volume(geometry::Volume {
            name: v.name.clone(),
            kind,
            placements: 0..0,
        });
    }
    for (i, v) in doc.volumes.iter().enumerate() {
        let mut list = Vec::with_capacity(v.nodes.len());
        for n in &v.nodes {
            if n.volume >= doc.volumes.len() {
                return Err(format!(
                    "node {} in {}: no volume {}",
                    n.name, v.name, n.volume
                ));
            }
            list.push(geometry::Placement {
                name: n.name.clone(),
                copy_number: n.copy,
                volume: n.volume as u32,
                transform: transform(&n.matrix)
                    .map_err(|e| format!("node {} in {}: {e}", n.name, v.name))?,
                many: n.many,
            });
        }
        let r = b.add_placements(list);
        b.set_placements(i as u32, r);
    }
    let g = b.build(doc.top as u32)?;
    Ok((g, notices))
}
