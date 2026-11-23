//! Boxes of placed solids and volumes, in the frame they are placed in: the world for
//! `talaia bbox`, a mother for the checker's proof by boxes (design.md, section 7).
//!
//! After llevant's `volume/placed.rs`, which bounds a cell's program again where each
//! instance is placed, within what holds it (the clip). llevant bounds in the cell's own
//! frame and carries the box's corners out, so a rotated placement still inflates it.
//! Here the solid's shapes are carried to the target frame first ([`Shape::to_parent`])
//! and the program is bounded there ([`Bounder`]): a tube placed at 45° gets its own box,
//! not the box of its rotated box. A torus under a scaling map is no torus in the target
//! frame; such a solid is bounded in its own frame, as llevant does.
//!
//! Most solids skip the bounding: one placed along the axes keeps its own box, and one
//! with a hull ([`crate::hull`]: corners, circles, balls) gets the box of the hull's
//! image, exact for boxes, arb8s and full tubes (ATLAS: 26 million of its 29 million
//! instances are rotated, and bounding each takes 6–9 µs).

use crate::bbox::{Aabb, Bounder};
use crate::expr::{MASK, NODE};
use crate::geometry::{Geometry, VolumeKind};
use crate::surface::Shape;
use crate::transform::Affine;

/// The box of one placed solid or volume, in the frame it is placed in.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PlacedBox {
    /// Conservative (padded outward); empty when nothing of it is inside the clip.
    pub global: Aabb,
    /// Whether the program was bounded again where it is placed. `false`: the solid's
    /// own box carried there (unsupported solids), for an assembly when one of its
    /// daughters is.
    pub exact: bool,
}

impl PlacedBox {
    pub const EMPTY: PlacedBox = PlacedBox {
        global: Aabb::EMPTY,
        exact: true,
    };
}

impl Geometry {
    /// The box of solid `s` placed with `to_local` (target frame → the solid's), within
    /// `clip` (in the target frame; [`Aabb::INFINITE`] for none).
    pub fn placed_solid_box(&self, s: u32, to_local: &Affine, clip: &Aabb) -> PlacedBox {
        let info = &self.solids[s as usize];
        let loose = info.bbox.transformed(&to_local.inverse());
        let outer = loose.intersect(clip);
        if outer.is_empty() {
            return PlacedBox::EMPTY;
        }
        // Carried along the axes (maybe swapped or mirrored), the solid's own box is
        // not inflated: most placements of detector geometries. Only a clip across a
        // curved solid could still shrink it.
        if info.unsupported.is_none() && along_axes(to_local) {
            return PlacedBox {
                global: outer,
                exact: true,
            };
        }
        if info.unsupported.is_some() {
            return PlacedBox {
                global: outer,
                exact: false,
            };
        }
        // The hull's box at this angle, where the solid has one.
        if let Some(b) = info.hull.as_ref().and_then(|h| h.bbox_in(to_local)) {
            return PlacedBox {
                global: b.intersect(&outer),
                exact: true,
            };
        }
        let code = &self.code[info.code.start as usize..info.code.end as usize];
        let global = match moved(&self.shapes, code, to_local) {
            Some((shapes, code)) => Bounder::new(&shapes).bound(&code, outer),
            None => {
                // In the solid's frame, inside the clip carried there (llevant's way).
                let local = clip.transformed(to_local).intersect(&info.bbox);
                let local = if local.is_empty() {
                    local
                } else {
                    Bounder::new(&self.shapes).bound(code, local)
                };
                if local.is_empty() {
                    local
                } else {
                    local.transformed(&to_local.inverse()).intersect(&outer)
                }
            }
        };
        PlacedBox {
            global,
            exact: true,
        }
    }

    /// The box of volume `v` placed with `to_local`, within `clip`: its solid's, or for
    /// an assembly the box around its daughters' (an assembly holds nothing itself, so it
    /// clips nothing: its daughters keep `clip`).
    pub fn placed_volume_box(&self, v: u32, to_local: &Affine, clip: &Aabb) -> PlacedBox {
        self.placed_volume_at(v, to_local, clip, 0)
    }

    fn placed_volume_at(&self, v: u32, to_local: &Affine, clip: &Aabb, depth: usize) -> PlacedBox {
        match self.volumes[v as usize].kind {
            VolumeKind::Solid { solid, .. } => self.placed_solid_box(solid, to_local, clip),
            VolumeKind::Assembly if depth > crate::reference::MAX_DEPTH => PlacedBox::EMPTY,
            VolumeKind::Assembly => {
                let mut out = PlacedBox::EMPTY;
                for p in self.placements_of(v) {
                    let t = p.transform.compose(to_local);
                    let b = self.placed_volume_at(p.volume, &t, clip, depth + 1);
                    out.global = out.global.union(&b.global);
                    out.exact &= b.exact;
                }
                out
            }
        }
    }
}

/// Whether `t`'s linear part maps each axis onto an axis: one entry per row above
/// rounding (a 90° rotation written in degrees leaves cos 90° = 6e-17). Only a shortcut:
/// the box is still carried with the whole map.
fn along_axes(t: &Affine) -> bool {
    t.lin().iter().all(|row| {
        let big = row.iter().fold(0.0f64, |m, x| m.max(x.abs()));
        row.iter().filter(|x| x.abs() > 1e-12 * big).count() == 1
    })
}

/// The shapes `code` uses, carried to the parent frame of `to_local`, and `code` with its
/// leaves numbered into them. `None` when a shape has no form there (a torus under a
/// scaling map).
fn moved(shapes: &[Shape], code: &[u32], to_local: &Affine) -> Option<(Vec<Shape>, Vec<u32>)> {
    let mut out = Vec::new();
    let mut old: Vec<u32> = Vec::new();
    let mut code = code.to_vec();
    let mut pos = 0;
    while pos < code.len() {
        let w = code[pos];
        if w & NODE != 0 {
            // A node's header, then its box word.
            pos += 2;
            continue;
        }
        let s = w & MASK;
        let k = match old.iter().position(|&o| o == s) {
            Some(k) => k,
            None => {
                out.push(shapes[s as usize].to_parent(to_local)?);
                old.push(s);
                old.len() - 1
            }
        };
        code[pos] = (w & !MASK) | k as u32;
        pos += 1;
    }
    Some((out, code))
}

#[cfg(test)]
mod tests;
