//! From the exporter's [`Document`] to the engine's [`Geometry`] (design.md, section
//! 3.2): ROOT's values converted to mm and radians, each shape to a
//! [`talaia::solid::Solid`], each node matrix to an engine transform.
//!
//! Volumes keep the document's indices. A shape becomes one engine solid, or two for a
//! box with an origin offset (the box, then the box moved to its origin).

use std::collections::{HashMap, HashSet};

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
        ShapeKind::Trap {
            dz,
            theta,
            phi,
            h1,
            bl1,
            tl1,
            alpha1,
            h2,
            bl2,
            tl2,
            alpha2,
        } => Solid::trap(
            dz * CM,
            theta.to_radians(),
            phi.to_radians(),
            h1 * CM,
            bl1 * CM,
            tl1 * CM,
            alpha1.to_radians(),
            h2 * CM,
            bl2 * CM,
            tl2 * CM,
            alpha2.to_radians(),
        ),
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

/// Which ROOT object names a volume's material in talaia.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum MaterialSource {
    /// `TGeoMaterial::GetName()` (default).
    #[default]
    Material,
    /// `TGeoMedium::GetName()`, keeping the underlying `TGeoMaterial`'s density and
    /// element composition.
    Medium,
}

impl MaterialSource {
    pub fn parse(s: &str) -> Result<Self, String> {
        match s.to_ascii_lowercase().as_str() {
            "material" => Ok(Self::Material),
            "medium" => Ok(Self::Medium),
            _ => Err(format!(
                "unknown ROOT material source `{s}` (expected `material` or `medium`)"
            )),
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            Self::Material => "material",
            Self::Medium => "medium",
        }
    }
}

/// Summary of `TGeoMaterial` vs `TGeoMedium` names used by solid volumes in a document.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MaterialSummary {
    /// Distinct `TGeoMaterial` names used by solid volumes, in first-seen order.
    pub material_names: Vec<String>,
    /// Distinct `TGeoMedium` names used by solid volumes (falling back to the material
    /// name when a volume has no medium name), in first-seen order.
    pub medium_names: Vec<String>,
    /// `true` if at least one solid volume's medium name differs from its material name.
    pub differs: bool,
}

/// Inspect the `TGeoMaterial` and `TGeoMedium` names used by solid volumes in `doc`.
pub fn material_summary(doc: &Document) -> MaterialSummary {
    let mut material_names = Vec::new();
    let mut medium_names = Vec::new();
    let mut seen_mat = HashSet::new();
    let mut seen_med = HashSet::new();
    let mut differs = false;
    for v in &doc.volumes {
        if v.shape.is_none() {
            continue;
        }
        let mat_name = v
            .material
            .and_then(|i| doc.materials.get(i))
            .map(|m| m.name.as_str());
        let med_name = v.medium.as_deref().filter(|s| !s.is_empty());
        let effective_med = med_name.or(mat_name);
        if effective_med != mat_name {
            differs = true;
        }
        if let Some(name) = mat_name
            && seen_mat.insert(name)
        {
            material_names.push(name.to_owned());
        }
        if let Some(name) = effective_med
            && seen_med.insert(name)
        {
            medium_names.push(name.to_owned());
        }
    }
    MaterialSummary {
        material_names,
        medium_names,
        differs,
    }
}

fn add_root_material(b: &mut Builder, name: &str, m: &crate::model::Material) -> u32 {
    let id = b.add_material(name);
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
}

/// Build the engine's geometry using `TGeoMaterial` names. Fails on references the
/// exporter cannot write, an unknown format version, or matrices that are not invertible.
pub fn build(doc: &Document) -> Result<(Geometry, Vec<BuildNotice>), String> {
    build_with(doc, MaterialSource::Material)
}

/// Build the engine's geometry, naming materials from `source` (`TGeoMaterial` or
/// `TGeoMedium`).
pub fn build_with(
    doc: &Document,
    source: MaterialSource,
) -> Result<(Geometry, Vec<BuildNotice>), String> {
    build_with_against(doc, source, None)
}

/// Like [`build_with`], reusing unchanged search structures from `prev` when given
/// (byte-identical to [`build_with`], design.md §8.4).
pub fn build_with_against(
    doc: &Document,
    source: MaterialSource,
    prev: Option<&Geometry>,
) -> Result<(Geometry, Vec<BuildNotice>), String> {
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
        } else if let Solid::Xtru { ref polygon, .. } = b.solid(id).solid
            && talaia::solid::xtru_self_crossing(polygon)
        {
            notices.push(BuildNotice {
                message: format!(
                    "shape {} ({}): xtru polygon crosses itself; decomposed by even-odd rule",
                    s.name, s.root_class
                ),
            });
        }
        debug_assert_eq!(ids.len(), i);
        ids.push(id);
    }
    let no_medium = b.add_material("(no medium)");
    let materials: Vec<u32> = match source {
        MaterialSource::Material => doc
            .materials
            .iter()
            .map(|m| add_root_material(&mut b, &m.name, m))
            .collect(),
        MaterialSource::Medium => Vec::new(),
    };
    let mut medium_materials: HashMap<(String, Option<usize>), u32> = HashMap::new();
    for v in &doc.volumes {
        let kind = match v.shape {
            None => geometry::VolumeKind::Assembly,
            Some(s) => {
                let material = match source {
                    MaterialSource::Material => match v.material {
                        None => no_medium,
                        Some(m) => *materials.get(m).ok_or_else(|| {
                            format!("volume {}: material {m} does not exist", v.name)
                        })?,
                    },
                    MaterialSource::Medium => {
                        let med_name = v.medium.as_deref().filter(|s| !s.is_empty());
                        match v.material {
                            Some(m_idx) => {
                                let m = doc.materials.get(m_idx).ok_or_else(|| {
                                    format!("volume {}: material {m_idx} does not exist", v.name)
                                })?;
                                let name = med_name.unwrap_or(&m.name);
                                let key = (name.to_owned(), Some(m_idx));
                                if let Some(&id) = medium_materials.get(&key) {
                                    id
                                } else {
                                    let id = add_root_material(&mut b, name, m);
                                    medium_materials.insert(key, id);
                                    id
                                }
                            }
                            None => match med_name {
                                Some(name) => {
                                    let key = (name.to_owned(), None);
                                    if let Some(&id) = medium_materials.get(&key) {
                                        id
                                    } else {
                                        let id = b.add_material(name);
                                        medium_materials.insert(key, id);
                                        id
                                    }
                                }
                                None => no_medium,
                            },
                        }
                    }
                };
                geometry::VolumeKind::Solid {
                    solid: *ids
                        .get(s)
                        .ok_or_else(|| format!("volume {}: shape {s} does not exist", v.name))?,
                    material,
                }
            }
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
    let g = match prev {
        Some(p) => b.build_against(doc.top as u32, p)?.0,
        None => b.build(doc.top as u32)?,
    };
    Ok((g, notices))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::{Element, Material, Node, Shape, Units, Volume};

    fn sample_doc(volumes: Vec<Volume>, materials: Vec<Material>) -> Document {
        Document {
            format: "talaia-root".into(),
            version: crate::model::VERSION,
            root: "6.40/02".into(),
            source: "test.root".into(),
            units: Units {
                length: "cm".into(),
                angle: "deg".into(),
                density: "g/cm3".into(),
            },
            top: 0,
            shapes: vec![Shape {
                name: "B".into(),
                root_class: "TGeoBBox".into(),
                runtime: false,
                kind: ShapeKind::Box {
                    dx: 10.0,
                    dy: 10.0,
                    dz: 10.0,
                    origin: [0.0; 3],
                },
            }],
            materials,
            volumes,
        }
    }

    fn mat(name: &str, density: f64, z: f64) -> Material {
        Material {
            name: name.into(),
            density,
            a: z * 2.0,
            z,
            state: 1,
            temperature: 293.15,
            elements: vec![Element {
                name: name.into(),
                z,
                a: z * 2.0,
                w: 1.0,
            }],
        }
    }

    fn vol(name: &str, material: Option<usize>, medium: Option<&str>, nodes: Vec<Node>) -> Volume {
        Volume {
            name: name.into(),
            shape: Some(0),
            material,
            medium: medium.map(str::to_owned),
            nodes,
            division: None,
        }
    }

    #[test]
    fn summary_identical_when_medium_matches_material() {
        let doc = sample_doc(
            vec![
                vol("World", Some(0), Some("Air"), vec![]),
                vol("Inner", Some(1), Some("Iron"), vec![]),
                vol("Fallback", Some(1), None, vec![]),
            ],
            vec![mat("Air", 0.0012, 7.0), mat("Iron", 7.87, 26.0)],
        );
        let s = material_summary(&doc);
        assert!(!s.differs);
        assert_eq!(s.material_names, vec!["Air", "Iron"]);
        assert_eq!(s.medium_names, vec!["Air", "Iron"]);
    }

    #[test]
    fn medium_mode_uses_medium_names_and_keeps_material_properties() {
        let doc = sample_doc(
            vec![
                vol(
                    "World",
                    Some(0),
                    Some("WorldAir"),
                    vec![
                        Node {
                            name: "A_1".into(),
                            copy: 1,
                            volume: 1,
                            matrix: None,
                            many: false,
                        },
                        Node {
                            name: "B_1".into(),
                            copy: 1,
                            volume: 2,
                            matrix: None,
                            many: false,
                        },
                        Node {
                            name: "C_1".into(),
                            copy: 1,
                            volume: 3,
                            matrix: None,
                            many: false,
                        },
                        Node {
                            name: "D_1".into(),
                            copy: 1,
                            volume: 4,
                            matrix: None,
                            many: false,
                        },
                    ],
                ),
                // Two volumes sharing (medium="ActiveSi", material=1)
                vol("A", Some(1), Some("ActiveSi"), vec![]),
                vol("B", Some(1), Some("ActiveSi"), vec![]),
                // Same medium name "ActiveSi" but different underlying material (material=2)
                vol("C", Some(2), Some("ActiveSi"), vec![]),
                // Missing medium name falls back to material name
                vol("D", Some(1), Some(""), vec![]),
            ],
            vec![
                mat("Air", 0.0012, 7.0),
                mat("Silicon", 2.33, 14.0),
                mat("Copper", 8.96, 29.0),
            ],
        );

        let s = material_summary(&doc);
        assert!(s.differs);
        assert_eq!(s.material_names, vec!["Air", "Silicon", "Copper"]);
        assert_eq!(s.medium_names, vec!["WorldAir", "ActiveSi", "Silicon"]);

        let (g, _) = build_with(&doc, MaterialSource::Medium).unwrap();
        let mat_of = |vi: usize| {
            let geometry::VolumeKind::Solid { material, .. } = g.volumes[vi].kind else {
                panic!("expected solid");
            };
            (material, &g.materials[material as usize])
        };

        let (_, m_world) = mat_of(0);
        assert_eq!(m_world.name, "WorldAir");
        assert_eq!(m_world.density, Some(0.0012));

        let (id_a, m_a) = mat_of(1);
        let (id_b, _) = mat_of(2);
        let (id_c, m_c) = mat_of(3);
        let (_, m_d) = mat_of(4);

        assert_eq!(id_a, id_b);
        assert_eq!(m_a.name, "ActiveSi");
        assert_eq!(m_a.density, Some(2.33));
        assert_eq!(m_a.elements, vec![(14, 1.0)]);

        assert_ne!(id_a, id_c);
        assert_eq!(m_c.name, "ActiveSi");
        assert_eq!(m_c.density, Some(8.96));
        assert_eq!(m_c.elements, vec![(29, 1.0)]);

        assert_eq!(m_d.name, "Silicon");
        assert_eq!(m_d.density, Some(2.33));
    }
}
