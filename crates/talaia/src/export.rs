//! A flat copy of a built geometry for other evaluators (the GPU renderer, `talaia-gpu`),
//! after llevant's `export.rs` (design.md, section 9 "GPU";
//! docs/superpowers/specs/2026-11-23-gpu-port-design.md).
//!
//! Everything is plain arrays of numbers and indices. GDML and ROOT semantics stay in
//! the readers and the engine: assemblies are opened into each level's entries, and the
//! chain of placements of each entry is composed (in f64) into one map from the level's
//! frame to the entry's solid. Values are f64 as built; boxes are conservative, so a
//! consumer that rounds them must round outward.
//!
//! Indices are absolute (not relative to a level), and [`NONE`] marks a missing one.
//!
//! Programs ([`Export::code`]) are `u32` words in prefix order with llevant's encoding
//! ([`crate::expr`]): leaf `CODE_POS | shape`, node `CODE_NODE | (CODE_OR) | words`,
//! then a box word, always [`CODE_NO_BOX`] here (Talaia builds no node boxes).
//!
//! The format is versioned by [`EXPORT_VERSION`]: a consumer checks it against the
//! version it was written for, so a change here cannot go unnoticed by it.

use crate::bbox::Aabb;
use crate::expr::{MASK, NODE};
use crate::geometry::{Geometry, VolumeKind};
use crate::octree::INNER;
use crate::reference::MAX_DEPTH;
use crate::surface::Shape;
use crate::transform::Affine;

/// Version of this format: raised whenever the layout or the meaning of anything
/// exported changes.
pub const EXPORT_VERSION: u32 = 1;

/// A missing index.
pub const NONE: u32 = u32::MAX;

/// Program word bits (see the module documentation).
pub const CODE_NODE: u32 = crate::expr::NODE;
pub const CODE_OR: u32 = crate::expr::OR;
pub const CODE_POS: u32 = crate::expr::POS;
pub const CODE_MASK: u32 = MASK;
pub const CODE_NO_BOX: u32 = crate::expr::NO_BOX;

/// `n·p - d`, data `[nx, ny, nz, d]` with unit `n`.
pub const SHAPE_PLANE: u32 = 0;
/// `(p-o)ᵀ A (p-o) + b·(p-o) + c`, data
/// `[ox, oy, oz, axx, ayy, azz, axy, ayz, azx, bx, by, bz, c]`.
pub const SHAPE_QUADRIC: u32 = 1;
/// A one-nappe cone: the quadric's 13 values, then the apex and the unit axis into the
/// selected nappe (19 values).
pub const SHAPE_CONE: u32 = 2;
/// A torus, data `[r00 … r22 (row-major), dx, dy, dz, axis, a, b, c]` (16 values):
/// `q = R p + d` maps into its frame, where the axis is coordinate `axis` and
/// `(w/b)² + ((ρ - a)/c)² - 1` is the surface function.
pub const SHAPE_TORUS: u32 = 3;

/// An octree node's `len` when it is an inner node.
pub const GRID_INNER: u32 = INNER;

/// A range `start .. start + len` of some array.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Span {
    pub start: u32,
    pub len: u32,
}

impl Span {
    pub fn range(&self) -> std::ops::Range<usize> {
        self.start as usize..(self.start + self.len) as usize
    }
}

#[derive(Clone, Copy, Debug)]
pub struct ExportSolid {
    /// Its program, `code[code.range()]`; empty when unsupported.
    pub code: Span,
    /// Conservative, in the solid's frame.
    pub bbox: Aabb,
    pub unsupported: bool,
}

#[derive(Clone, Copy, Debug)]
pub struct ExportVolume {
    /// Its solid, [`NONE`] for an assembly.
    pub solid: u32,
    /// Its material, [`NONE`] for an assembly.
    pub material: u32,
    /// Its level in [`Export::levels`]; [`NONE`] for an assembly that is not the world.
    pub level: u32,
}

/// A volume's daughters, assemblies opened, with their search structures.
#[derive(Clone, Copy, Debug)]
pub struct ExportLevel {
    /// Its entries in [`Export::entries`], in definition order.
    pub entries: Span,
    /// Root of its BVH in [`Export::bvh_nodes`], or [`NONE`].
    pub bvh_root: u32,
    /// Root of its octree in [`Export::grid_nodes`], or [`NONE`]. Inside `grid_box` the
    /// octree leaf replaces the BVH.
    pub grid_root: u32,
    pub grid_box: Aabb,
    /// Entries whose box is not finite, checked for every point, in [`Export::always`].
    pub always: Span,
}

/// A daughter of a level: a solid reached through a chain of placements (assemblies
/// opened).
#[derive(Clone, Copy, Debug)]
pub struct ExportEntry {
    pub solid: u32,
    /// The volume of the chain's last placement (whose solid this is).
    pub volume: u32,
    /// The chain holds a MANY placement.
    pub many: bool,
    /// The level's frame to the solid's (and its volume's) frame: the chain composed.
    pub transform: Affine,
    /// Its box in the level's frame (empty: it holds nothing).
    pub bbox: Aabb,
    /// Its placements in [`Export::chains`], from the level down.
    pub chain: Span,
}

/// A BVH node: a leaf when `count > 0` (items `bvh_items[start .. start + count]`),
/// otherwise an inner node whose children are `start` and `start + 1`.
#[derive(Clone, Copy, Debug)]
pub struct ExportBvhNode {
    pub bbox: Aabb,
    pub start: u32,
    pub count: u32,
}

/// An octree node: inner when `len == GRID_INNER`, with children `first .. first + 8`
/// (bit `a` of the child number set: upper half along axis `a`, split at the centre of
/// the box); otherwise a leaf with candidates `grid_items[first .. first + len]`, in
/// entry order.
#[derive(Clone, Copy, Debug)]
pub struct ExportGridNode {
    pub first: u32,
    pub len: u32,
}

/// See the module documentation.
pub struct Export {
    pub tolerance: f64,
    /// Per shape: one of the `SHAPE_*` kinds and where its data starts.
    pub shape_kind: Vec<u32>,
    pub shape_start: Vec<u32>,
    pub shape_data: Vec<f64>,
    pub code: Vec<u32>,
    pub solids: Vec<ExportSolid>,
    pub volumes: Vec<ExportVolume>,
    pub levels: Vec<ExportLevel>,
    pub entries: Vec<ExportEntry>,
    /// Placement indices ([`Geometry::placements`]) of the entries' chains.
    pub chains: Vec<u32>,
    pub always: Vec<u32>,
    pub bvh_nodes: Vec<ExportBvhNode>,
    /// Entry indices (absolute), in leaf order.
    pub bvh_items: Vec<u32>,
    /// Item boxes, parallel to `bvh_items`.
    pub bvh_boxes: Vec<Aabb>,
    pub grid_nodes: Vec<ExportGridNode>,
    /// Entry indices (absolute).
    pub grid_items: Vec<u32>,
    pub world: u32,
    /// The world's box (for an assembly world, the union of its entries' boxes; empty
    /// when it holds nothing, infinite when it cannot be bounded).
    pub world_box: Aabb,
    /// Largest nesting of program nodes, BVH depth and octree depth, for fixed-size
    /// stacks.
    pub max_code_depth: u32,
    pub max_bvh_depth: u32,
    pub max_grid_depth: u32,
    /// Levels a path goes through at most, the world's included: per-level state sized
    /// to the geometry. [`NONE`] when some path is deeper than [`MAX_DEPTH`] (a cycle).
    pub path_levels: u32,
    /// Placements a path holds at most (assemblies included), as [`crate::Label::path`]
    /// counts them; [`NONE`] as for `path_levels`.
    pub path_len: u32,
}

impl Geometry {
    /// A flat copy of the geometry (see [`crate::export`]).
    pub fn export(&self) -> Export {
        let mut e = Export {
            tolerance: self.tolerance,
            shape_kind: Vec::with_capacity(self.shapes.len()),
            shape_start: Vec::with_capacity(self.shapes.len()),
            shape_data: Vec::new(),
            code: self.code.clone(),
            solids: Vec::with_capacity(self.solids.len()),
            volumes: Vec::with_capacity(self.volumes.len()),
            levels: Vec::new(),
            entries: Vec::new(),
            chains: Vec::new(),
            always: Vec::new(),
            bvh_nodes: Vec::new(),
            bvh_items: Vec::new(),
            bvh_boxes: Vec::new(),
            grid_nodes: Vec::new(),
            grid_items: Vec::new(),
            world: self.world,
            world_box: Aabb::EMPTY,
            max_code_depth: 0,
            max_bvh_depth: 0,
            max_grid_depth: 0,
            path_levels: 0,
            path_len: 0,
        };
        for s in &self.shapes {
            e.shape_start.push(e.shape_data.len() as u32);
            let (kind, data) = shape_data(s);
            e.shape_data.extend_from_slice(&data);
            e.shape_kind.push(kind);
        }
        for s in &self.solids {
            let code = Span {
                start: s.code.start,
                len: s.code.end - s.code.start,
            };
            e.max_code_depth = e.max_code_depth.max(code_depth(&self.code[code.range()]));
            e.solids.push(ExportSolid {
                code,
                bbox: s.bbox,
                unsupported: s.unsupported.is_some(),
            });
        }
        let search = self.search();
        for (v, vol) in self.volumes.iter().enumerate() {
            let (solid, material) = match vol.kind {
                VolumeKind::Solid { solid, material } => (solid, material),
                VolumeKind::Assembly => (NONE, NONE),
            };
            e.volumes.push(ExportVolume {
                solid,
                material,
                level: search.level_index(v as u32).unwrap_or(NONE),
            });
        }
        for lvl in search.levels() {
            let base = e.entries.len() as u32;
            for (i, en) in lvl.entries.iter().enumerate() {
                let chain = lvl.chain(en);
                let mut t = Affine::IDENTITY;
                for &p in chain {
                    t = self.placements[p as usize].transform.compose(&t);
                }
                let last = *chain.last().expect("an entry has a placement");
                let start = e.chains.len() as u32;
                e.chains.extend_from_slice(chain);
                e.entries.push(ExportEntry {
                    solid: en.solid,
                    volume: self.placements[last as usize].volume,
                    many: en.many,
                    transform: t,
                    bbox: lvl.boxes[i],
                    chain: Span {
                        start,
                        len: chain.len() as u32,
                    },
                });
            }
            let always = Span {
                start: e.always.len() as u32,
                len: lvl.always.len() as u32,
            };
            e.always.extend(lvl.always.iter().map(|&i| base + i));
            let bvh_root = if lvl.bvh.nodes.is_empty() {
                NONE
            } else {
                let nodes = e.bvh_nodes.len() as u32;
                let items = e.bvh_items.len() as u32;
                e.bvh_nodes
                    .extend(lvl.bvh.nodes.iter().map(|n| ExportBvhNode {
                        bbox: n.bbox,
                        start: n.start + if n.count > 0 { items } else { nodes },
                        count: n.count,
                    }));
                e.bvh_items.extend(lvl.bvh.items.iter().map(|&i| base + i));
                e.bvh_boxes.extend_from_slice(&lvl.bvh.boxes);
                e.max_bvh_depth = e.max_bvh_depth.max(lvl.bvh.depth() as u32);
                nodes
            };
            let (grid_root, grid_box) = match &lvl.grid {
                None => (NONE, Aabb::EMPTY),
                Some(g) => {
                    let nodes = e.grid_nodes.len() as u32;
                    let items = e.grid_items.len() as u32;
                    e.grid_nodes.extend(g.nodes.iter().map(|n| ExportGridNode {
                        first: n.first + if n.len == INNER { nodes } else { items },
                        len: n.len,
                    }));
                    e.grid_items.extend(g.items.iter().map(|&i| base + i));
                    e.max_grid_depth = e.max_grid_depth.max(g.depth() as u32);
                    (nodes, g.root)
                }
            };
            e.levels.push(ExportLevel {
                entries: Span {
                    start: base,
                    len: lvl.entries.len() as u32,
                },
                bvh_root,
                grid_root,
                grid_box,
                always,
            });
        }
        e.world_box = match self.volumes[self.world as usize].kind {
            VolumeKind::Solid { solid, .. } => self.solids[solid as usize].bbox,
            VolumeKind::Assembly => match e.volumes[self.world as usize].level {
                NONE => Aabb::EMPTY,
                l => {
                    let lvl = &e.levels[l as usize];
                    if lvl.always.len > 0 {
                        Aabb::INFINITE
                    } else {
                        e.entries[lvl.entries.range()]
                            .iter()
                            .fold(Aabb::EMPTY, |a, en| a.union(&en.bbox))
                    }
                }
            },
        };
        (e.path_levels, e.path_len) = path_depths(&e);
        e
    }
}

/// Levels and placements a path goes through at most (see [`Export::path_levels`]).
fn path_depths(e: &Export) -> (u32, u32) {
    // Per level: (levels, placements) below it, the level itself counted; None while
    // being computed (a cycle).
    let mut memo: Vec<Option<Option<(u32, u32)>>> = vec![None; e.levels.len()];
    fn below(
        e: &Export,
        l: u32,
        memo: &mut [Option<Option<(u32, u32)>>],
        depth: usize,
    ) -> Option<(u32, u32)> {
        if depth > MAX_DEPTH {
            return None;
        }
        match memo[l as usize] {
            Some(r) => return r,
            None => memo[l as usize] = Some(None),
        }
        let lvl = e.levels[l as usize];
        let mut best = Some((1u32, 0u32));
        for en in &e.entries[lvl.entries.range()] {
            let sub = match e.volumes[en.volume as usize].level {
                NONE => Some((0, 0)),
                k => below(e, k, memo, depth + 1),
            };
            best = match (best, sub) {
                (Some((bl, bp)), Some((sl, sp))) => {
                    Some((bl.max(1 + sl), bp.max(en.chain.len + sp)))
                }
                _ => None,
            };
        }
        memo[l as usize] = Some(best);
        best
    }
    match e.volumes[e.world as usize].level {
        NONE => (1, 0),
        l => match below(e, l, &mut memo, 0) {
            Some((levels, len)) if len as usize <= MAX_DEPTH => (levels, len),
            _ => (NONE, NONE),
        },
    }
}

/// A shape's kind (`SHAPE_*`) and data as [`Export::shape_data`] holds them.
pub fn shape_data(s: &Shape) -> (u32, Vec<f64>) {
    let mut d = Vec::with_capacity(19);
    let quadric = |d: &mut Vec<f64>, q: &crate::surface::Quadric| {
        d.extend_from_slice(&q.origin);
        d.extend_from_slice(&q.a);
        d.extend_from_slice(&q.b);
        d.push(q.c);
    };
    let kind = match s {
        Shape::Plane { n, d: off } => {
            d.extend_from_slice(n);
            d.push(*off);
            SHAPE_PLANE
        }
        Shape::Quadric(q) => {
            quadric(&mut d, q);
            SHAPE_QUADRIC
        }
        Shape::Cone(k) => {
            quadric(&mut d, &k.q);
            d.extend_from_slice(&k.apex);
            d.extend_from_slice(&k.axis);
            SHAPE_CONE
        }
        Shape::Torus(t) => {
            for row in t.frame.lin() {
                d.extend_from_slice(row);
            }
            d.extend_from_slice(&t.frame.disp());
            d.extend_from_slice(&[t.axis as f64, t.a, t.b, t.c]);
            SHAPE_TORUS
        }
    };
    (kind, d)
}

/// Largest number of nested nodes in a program.
fn code_depth(code: &[u32]) -> u32 {
    let mut ends: Vec<usize> = Vec::new();
    let mut best = 0;
    let mut pos = 0;
    while pos < code.len() {
        while ends.last().is_some_and(|&end| pos >= end) {
            ends.pop();
        }
        let w = code[pos];
        if w & NODE == 0 {
            pos += 1;
            continue;
        }
        ends.push(pos + 1 + (w & MASK) as usize);
        best = best.max(ends.len() as u32);
        pos += 2;
    }
    best
}

#[cfg(test)]
mod tests;
