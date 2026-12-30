//! From a [`Document`] to the engine's [`Geometry`]: each solid converted to a
//! [`talaia::solid::Solid`] and lowered, each placement given its engine transform, each
//! division expanded into its copies (design.md, sections 3.1 and 4).
//!
//! Solids and volumes keep the document's indices. A division cell is a copy of the
//! division's volume with the cell's solid; it is added after the document's volumes and
//! shares that volume's daughters.

use std::collections::HashMap;
use std::ops::Range;

use talaia::Affine;
use talaia::geometry::{self, Builder, Geometry};
use talaia::solid::{self as es, Phi, Solid as ESolid, XSection};

use crate::model::{BoolOp, Component, Composition, Document, ElementKind, Shape, VolumeKind};

/// What building found that does not stop it: solids that could not be lowered (each
/// decides points as unsupported where its box holds them).
#[derive(Clone, Debug, PartialEq)]
pub struct BuildNotice {
    pub message: String,
}

/// Build the engine's geometry. Fails only on references the document cannot have, or a
/// division the reader accepted but cannot expand.
pub fn build(doc: &Document) -> Result<(Geometry, Vec<BuildNotice>), String> {
    build_against(doc, None)
}

/// Build the engine's geometry, reusing unchanged search structures from `prev` when
/// given (byte-identical to [`build`], design.md §8.4).
pub fn build_against<'a>(
    doc: &'a Document,
    prev: Option<&Geometry>,
) -> Result<(Geometry, Vec<BuildNotice>), String> {
    let mut b = Builder::new();
    let mut notices = Vec::new();
    for s in &doc.solids {
        let id = b.add_solid(&s.name, &convert(&s.shape)?);
        if let Some(why) = &b.solid(id).unsupported {
            notices.push(BuildNotice {
                message: format!("solid {}: {why}", s.name),
            });
        } else if let ESolid::Xtru { ref polygon, .. } = b.solid(id).solid
            && talaia::solid::xtru_self_crossing(polygon)
        {
            notices.push(BuildNotice {
                message: format!(
                    "solid {}: xtru polygon crosses itself; decomposed by even-odd rule",
                    s.name
                ),
            });
        }
    }
    // Densities of the materials the file defines (a NIST name it only refers to has
    // none).
    let density: HashMap<&str, f64> = doc
        .materials
        .iter()
        .map(|m| (m.name.as_str(), m.density))
        .collect();
    let flat = flatten_materials(doc);
    let elements: HashMap<&str, &[(u32, f64)]> = doc
        .materials
        .iter()
        .zip(&flat)
        .map(|(m, e)| (m.name.as_str(), e.as_slice()))
        .collect();
    let mut materials: HashMap<&str, u32> = HashMap::new();
    let mut material = |b: &mut Builder, name: &'a str| -> u32 {
        *materials.entry(name).or_insert_with(|| {
            let m = b.add_material(name);
            b.set_density(m, density.get(name).copied());
            if let Some(e) = elements.get(name) {
                b.set_elements(m, e.iter().copied());
            }
            m
        })
    };
    for v in &doc.volumes {
        let kind = match &v.kind {
            VolumeKind::Volume { solid, material: m } => geometry::VolumeKind::Solid {
                solid: *solid as u32,
                material: material(&mut b, m),
            },
            VolumeKind::Assembly => geometry::VolumeKind::Assembly,
        };
        b.add_volume(geometry::Volume {
            name: v.name.clone(),
            kind,
            placements: 0..0,
        });
    }
    // Daughters placed by physvols.
    let n = doc.volumes.len();
    let mut ranges: Vec<Option<Range<u32>>> = vec![None; n];
    for (i, v) in doc.volumes.iter().enumerate() {
        if !v.divisions.is_empty() {
            continue;
        }
        let mut list = Vec::with_capacity(v.physvols.len());
        for pv in &v.physvols {
            let transform = pv
                .placement
                .physvol_transform()
                .map_err(|e| format!("physvol in {}: {e}", v.name))?;
            list.push(geometry::Placement {
                name: pv
                    .name
                    .clone()
                    .unwrap_or_else(|| doc.volumes[pv.volume].name.clone()),
                copy_number: pv.copy_number,
                volume: pv.volume as u32,
                transform,
                many: false,
            });
        }
        ranges[i] = Some(b.add_placements(list));
    }
    // Divisions: one cell volume per cell shape, copying the divided volume's material
    // and daughters (resolved below, as that volume may be divided itself).
    let mut clones: Vec<(u32, usize)> = Vec::new();
    for (i, v) in doc.volumes.iter().enumerate() {
        let Some(d) = v.divisions.first() else {
            continue;
        };
        let VolumeKind::Volume { solid, .. } = &v.kind else {
            return Err(format!("{}: an assembly cannot be divided", v.name));
        };
        let x = d
            .expand(&doc.solids[*solid].shape)
            .map_err(|e| format!("division of {}: {e}", v.name))?;
        let cell = &doc.volumes[d.volume];
        let VolumeKind::Volume { material: m, .. } = &cell.kind else {
            return Err(format!(
                "{}: an assembly cannot be a division cell",
                cell.name
            ));
        };
        let mat = material(&mut b, m);
        let mut cells = Vec::with_capacity(x.shapes.len());
        for (k, shape) in x.shapes.iter().enumerate() {
            let name = if x.shapes.len() == 1 {
                format!("{}_cell", cell.name)
            } else {
                format!("{}_cell{k}", cell.name)
            };
            let sid = b.add_solid(&name, &convert(shape)?);
            if let Some(why) = &b.solid(sid).unsupported {
                notices.push(BuildNotice {
                    message: format!("division cell {name}: {why}"),
                });
            }
            let vid = b.add_volume(geometry::Volume {
                name: cell.name.clone(),
                kind: geometry::VolumeKind::Solid {
                    solid: sid,
                    material: mat,
                },
                placements: 0..0,
            });
            clones.push((vid, d.volume));
            cells.push(vid);
        }
        let name = d.name.clone().unwrap_or_else(|| cell.name.clone());
        let list: Vec<_> = x
            .copies
            .iter()
            .map(|c| geometry::Placement {
                name: name.clone(),
                copy_number: c.number,
                volume: cells[c.shape],
                transform: c.transform,
                many: false,
            })
            .collect();
        ranges[i] = Some(b.add_placements(list));
    }
    for (i, r) in ranges.iter().enumerate() {
        b.set_placements(i as u32, r.clone().unwrap_or(0..0));
    }
    // A cell of a cell resolves once its source has.
    let mut resolved = vec![false; clones.len()];
    loop {
        let mut progress = false;
        for (k, &(vid, src)) in clones.iter().enumerate() {
            if resolved[k] {
                continue;
            }
            let src_clone = clones
                .iter()
                .position(|&(v, _)| v as usize == src)
                .is_some_and(|j| !resolved[j]);
            if !src_clone {
                b.set_placements(vid, ranges[src].clone().unwrap_or(0..0));
                resolved[k] = true;
                progress = true;
            }
        }
        if !progress {
            break;
        }
    }
    let g = match prev {
        Some(p) => b.build_against(doc.world as u32, p)?.0,
        None => b.build(doc.world as u32)?,
    };
    Ok((g, notices))
}

fn phi(start: f64, delta: f64) -> Phi {
    Phi { start, delta }
}

/// The engine's description of a shape. Index references (scaled, reflected, booleans)
/// keep the document's indices.
pub fn convert(s: &Shape) -> Result<ESolid, String> {
    Ok(match *s {
        Shape::Box { x, y, z } => ESolid::Box {
            dx: x / 2.0,
            dy: y / 2.0,
            dz: z / 2.0,
        },
        Shape::Tube {
            rmin,
            rmax,
            z,
            startphi,
            deltaphi,
        } => ESolid::Tube {
            rmin,
            rmax,
            dz: z / 2.0,
            phi: phi(startphi, deltaphi),
        },
        Shape::Cone {
            rmin1,
            rmax1,
            rmin2,
            rmax2,
            z,
            startphi,
            deltaphi,
        } => ESolid::Cone {
            rmin1,
            rmax1,
            rmin2,
            rmax2,
            dz: z / 2.0,
            phi: phi(startphi, deltaphi),
        },
        Shape::CutTube {
            rmin,
            rmax,
            z,
            startphi,
            deltaphi,
            low,
            high,
        } => ESolid::CutTube {
            rmin,
            rmax,
            dz: z / 2.0,
            phi: phi(startphi, deltaphi),
            low,
            high,
        },
        Shape::Sphere {
            rmin,
            rmax,
            startphi,
            deltaphi,
            starttheta,
            deltatheta,
        } => ESolid::Sphere {
            rmin,
            rmax,
            phi: phi(startphi, deltaphi),
            theta_start: starttheta,
            theta_delta: deltatheta,
        },
        Shape::Torus {
            rmin,
            rmax,
            rtor,
            startphi,
            deltaphi,
        } => ESolid::Torus {
            rmin,
            rmax,
            rtor,
            phi: phi(startphi, deltaphi),
        },
        Shape::Eltube { dx, dy, dz } => ESolid::Eltube { dx, dy, dz },
        Shape::Ellipsoid {
            ax,
            by,
            cz,
            zcut1,
            zcut2,
        } => {
            // An absent cut is no cut: the schema's defaults (∓1e6), which ROOT and a
            // validating Geant4 both use. Both written as 0 is no cut, as G4Ellipsoid
            // reads it (ROOT: empty; the reader notices it).
            let none = zcut1 == Some(0.0) && zcut2 == Some(0.0);
            ESolid::Ellipsoid {
                ax,
                by,
                cz,
                zlo: zcut1.filter(|_| !none),
                zhi: zcut2.filter(|_| !none),
            }
        }
        Shape::Trd { x1, x2, y1, y2, z } => {
            ESolid::trd(x1 / 2.0, x2 / 2.0, y1 / 2.0, y2 / 2.0, z / 2.0)
        }
        Shape::Para {
            x,
            y,
            z,
            alpha,
            theta,
            phi,
        } => ESolid::para(x / 2.0, y / 2.0, z / 2.0, alpha, theta, phi),
        Shape::Trap {
            z,
            theta,
            phi,
            y1,
            x1,
            x2,
            alpha1,
            y2,
            x3,
            x4,
            alpha2,
        } => ESolid::trap(
            z / 2.0,
            theta,
            phi,
            y1 / 2.0,
            x1 / 2.0,
            x2 / 2.0,
            alpha1,
            y2 / 2.0,
            x3 / 2.0,
            x4 / 2.0,
            alpha2,
        ),
        Shape::Arb8 { vertices, dz } => ESolid::Arb8 { vertices, dz },
        Shape::Polycone {
            startphi,
            deltaphi,
            ref planes,
        } => ESolid::Polycone {
            phi: phi(startphi, deltaphi),
            planes: zplanes(planes),
        },
        Shape::Polyhedra {
            startphi,
            deltaphi,
            numsides,
            ref planes,
        } => ESolid::Polyhedra {
            phi: phi(startphi, deltaphi),
            sides: numsides,
            planes: zplanes(planes),
        },
        Shape::Xtru {
            ref vertices,
            ref sections,
        } => ESolid::Xtru {
            polygon: vertices.iter().map(|v| [v.x, v.y]).collect(),
            sections: sections
                .iter()
                .map(|s| XSection {
                    z: s.z,
                    offset: s.offset,
                    scale: s.scale,
                })
                .collect(),
        },
        Shape::Orb { r } => ESolid::orb(r),
        Shape::Hype {
            rmin,
            rmax,
            inst,
            outst,
            z,
        } => ESolid::Hype {
            rmin,
            rmax,
            inst,
            outst,
            dz: z / 2.0,
        },
        Shape::Paraboloid { rlo, rhi, dz } => ESolid::Paraboloid { rlo, rhi, dz },
        Shape::Elcone { dx, dy, zmax, zcut } => ESolid::Elcone { dx, dy, zmax, zcut },
        Shape::GenericPolycone {
            startphi,
            deltaphi,
            ref points,
        } => ESolid::GenericPolycone {
            phi: phi(startphi, deltaphi),
            points: points.iter().map(|p| [p.r, p.z]).collect(),
        },
        Shape::Scaled { solid, scale, .. } => {
            let lin = [
                [1.0 / scale[0], 0.0, 0.0],
                [0.0, 1.0 / scale[1], 0.0],
                [0.0, 0.0, 1.0 / scale[2]],
            ];
            ESolid::Transformed {
                solid: solid as u32,
                transform: Affine::new(lin, [0.0; 3]).map_err(|e| e.to_string())?,
            }
        }
        Shape::Reflected {
            solid,
            ref placement,
        } => ESolid::Transformed {
            solid: solid as u32,
            transform: placement.reflected_transform().map_err(|e| e.to_string())?,
        },
        Shape::Boolean(ref bo) => ESolid::Boolean {
            op: match bo.op {
                BoolOp::Union => es::BoolOp::Union,
                BoolOp::Subtraction => es::BoolOp::Subtraction,
                BoolOp::Intersection => es::BoolOp::Intersection,
            },
            a: bo.first as u32,
            b: bo.second as u32,
            ta: bo
                .first_placement
                .operand_transform()
                .map_err(|e| e.to_string())?,
            tb: bo
                .second_placement
                .operand_transform()
                .map_err(|e| e.to_string())?,
        },
        Shape::MultiUnion(ref nodes) => {
            let mut out = Vec::with_capacity(nodes.len());
            for n in nodes {
                let t = n.placement.operand_transform().map_err(|e| e.to_string())?;
                out.push((n.solid as u32, t));
            }
            ESolid::MultiUnion(out)
        }
    })
}

fn zplanes(p: &[crate::model::ZPlane]) -> Vec<es::ZPlane> {
    p.iter()
        .map(|p| es::ZPlane {
            z: p.z,
            rmin: p.rmin,
            rmax: p.rmax,
        })
        .collect()
}

/// Each material's element mass fractions (design.md, section 4), in document order:
/// `<fraction>`s of elements and of earlier materials, `<composite>` atom counts by the
/// elements' molar masses, `Z` with `<atom>`. Empty when the composition is unknown, or
/// names an element or material whose own is.
pub fn flatten_materials(doc: &Document) -> Vec<Vec<(u32, f64)>> {
    let mut flat: Vec<Vec<(u32, f64)>> = Vec::with_capacity(doc.materials.len());
    for m in &doc.materials {
        let masses: Option<Vec<(u32, f64)>> = match &m.composition {
            Composition::Simple { z, .. } => atomic_number(*z).map(|z| vec![(z, 1.0)]),
            Composition::Fractions(parts) => {
                let mut v = Vec::new();
                let mut known = true;
                for &(c, w) in parts {
                    match c {
                        Component::Element(e) => match element_za(doc, e) {
                            Some((z, _)) => v.push((z, w)),
                            None => known = false,
                        },
                        Component::Material(k) => match flat.get(k) {
                            Some(sub) if !sub.is_empty() => {
                                v.extend(sub.iter().map(|&(z, f)| (z, w * f)))
                            }
                            _ => known = false,
                        },
                    }
                }
                known.then_some(v)
            }
            Composition::Atoms(atoms) => atoms
                .iter()
                .map(|&(e, n)| element_za(doc, e).map(|(z, a)| (z, f64::from(n) * a)))
                .collect(),
            Composition::Unknown => None,
        };
        flat.push(masses.map_or_else(Vec::new, geometry::element_fractions));
    }
    flat
}

/// The atomic number `z` names, if it is one: a whole number from 1 to 118. A fractional
/// Z is an average over a mixture whose elements the file does not give (ROOT writes
/// them, `AIR` with Z 7.3): its composition is unknown.
pub fn atomic_number(z: f64) -> Option<u32> {
    let n = z.round();
    ((1.0..=118.0).contains(&n) && (z - n).abs() < 1e-3).then_some(n as u32)
}

/// An element's atomic number and molar mass (g/mole): its own, or from its isotopes,
/// their abundances being atom fractions.
fn element_za(doc: &Document, e: usize) -> Option<(u32, f64)> {
    let el = doc.elements.get(e)?;
    match &el.kind {
        ElementKind::Simple { a } => Some((atomic_number(el.z?)?, *a)),
        ElementKind::Isotopes(list) => {
            let first = doc.isotopes.get(list.first()?.0)?;
            let z = atomic_number(el.z.unwrap_or(first.z))?;
            let (mut sum, mut mass) = (0.0, 0.0);
            for &(i, ab) in list {
                let iso = doc.isotopes.get(i)?;
                sum += ab;
                mass += ab * iso.a;
            }
            (sum > 0.0).then(|| (z, mass / sum))
        }
    }
}
