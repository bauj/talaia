//! Live editing drafts and "make unique along this path" (design.md §8.2, §8.3;
//! `docs/superpowers/specs/2026-12-26-placement-editing-design.md`).
//!
//! - [`PlacementDraft`] holds a mutable copy of a [`Geometry`] and moves or rotates one
//!   placement in place, refitting only the affected mothers' BVHs and disabling their
//!   octrees. Each step returns a cumulative [`DraftPatch`] that `talaia-gpu` writes
//!   directly into the uploaded pool buffers without re-uploading or recompiling shaders.
//! - [`Geometry::make_unique_along`] clones the minimal chain of shared mother volumes
//!   along a placement path so editing the target placement affects only that single
//!   physical instance.

use std::collections::{HashMap, HashSet};
use std::ops::Range;
use std::sync::OnceLock;

use crate::bbox::Aabb;
use crate::edges::{self, Segment};
use crate::expr::{self, Expr};
use crate::geometry::{Face, Geometry, Volume, VolumeKind};
use crate::hull::Hull;
use crate::locate::{GridMode, Level};
use crate::solid::{self, BoolOp, Solid};
use crate::surface::Shape;
use crate::transform::Affine;

const NONE: u32 = u32::MAX;

/// Updates to one [`Level`] in a [`DraftPatch`].
#[derive(Clone, Debug)]
pub struct LevelPatch {
    /// Index into `Geometry::search.levels` (and `Export::levels`).
    pub level: u32,
    /// `(local_entry_idx, new_bbox, new_composed_transform)` for every entry whose chain
    /// contains the moved placement.
    pub entries: Vec<(u32, Aabb, Affine)>,
    /// `(bvh_item_idx, new_bbox)` for every finite affected entry in the level's BVH.
    pub bvh_items: Vec<(u32, Aabb)>,
    /// `(bvh_node_idx, new_bbox)` for every BVH node in the level whose box changed.
    pub bvh_nodes: Vec<(u32, Aabb)>,
}

/// Cumulative GPU-ready patch emitted by [`PlacementDraft::set`] and
/// [`PlacementDraft::revert`].
#[derive(Clone, Debug)]
pub struct DraftPatch {
    pub levels: Vec<LevelPatch>,
    /// When true, restore each touched level's original GPU octree instead of disabling it.
    pub restore_grid: bool,
    /// Updated world box when the world is an assembly and level 0 was touched.
    pub world_box: Option<Aabb>,
}

struct AffectedEntry {
    level: u32,
    entry: u32,
    solid: u32,
    /// Index in `level.bvh.items` if this entry is in the BVH (finite & non-empty).
    bvh_item: Option<u32>,
}

/// Live-drag draft moving or rotating one placement in place.
pub struct PlacementDraft {
    geom: Geometry,
    placement: u32,
    original: Affine,
    affected: Vec<AffectedEntry>,
    /// Distinct touched level indices, sorted ascending.
    levels: Vec<u32>,
    assembly_world: bool,
}

impl PlacementDraft {
    /// Begin a live draft moving placement `placement` in `g`.
    pub fn begin(g: &Geometry, placement: u32) -> PlacementDraft {
        let mut geom = g.clone();
        // `Geometry::clone` preserves `ids`, which stays valid for placement moves.
        let original = geom.placements[placement as usize].transform;
        let mut affected = Vec::new();
        let mut levels = Vec::new();

        for (li, lvl) in geom.search.levels.iter().enumerate() {
            let mut touched = false;
            // Map local entry index -> index in `lvl.bvh.items` lazily if touched.
            let mut bvh_pos: Option<Vec<u32>> = None;
            for (ei, e) in lvl.entries.iter().enumerate() {
                if !lvl.chain(e).contains(&placement) {
                    continue;
                }
                touched = true;
                let pos = bvh_pos.get_or_insert_with(|| {
                    let mut m = vec![NONE; lvl.entries.len()];
                    for (bi, &item) in lvl.bvh.items.iter().enumerate() {
                        m[item as usize] = bi as u32;
                    }
                    m
                });
                let bvh_item = (pos[ei] != NONE).then_some(pos[ei]);
                affected.push(AffectedEntry {
                    level: li as u32,
                    entry: ei as u32,
                    solid: e.solid,
                    bvh_item,
                });
            }
            if touched {
                levels.push(li as u32);
            }
        }

        // Disable CPU octrees on every touched level so queries stay exact via BVH.
        for &li in &levels {
            geom.search.levels[li as usize].grid = None;
        }

        let assembly_world = matches!(geom.volumes[geom.world as usize].kind, VolumeKind::Assembly)
            && geom
                .search
                .level_index(geom.world)
                .is_some_and(|wl| levels.contains(&wl));

        PlacementDraft {
            geom,
            placement,
            original,
            affected,
            levels,
            assembly_world,
        }
    }

    pub fn placement(&self) -> u32 {
        self.placement
    }

    pub fn original(&self) -> Affine {
        self.original
    }

    pub fn geometry(&self) -> &Geometry {
        &self.geom
    }

    pub fn into_geometry(self) -> Geometry {
        self.geom
    }

    /// Move the placement to `transform`, refit affected BVHs, and emit a cumulative
    /// [`DraftPatch`].
    pub fn set(&mut self, transform: Affine) -> DraftPatch {
        self.geom.placements[self.placement as usize].transform = transform;

        let mut level_patches: Vec<LevelPatch> = self
            .levels
            .iter()
            .map(|&level| LevelPatch {
                level,
                entries: Vec::new(),
                bvh_items: Vec::new(),
                bvh_nodes: Vec::new(),
            })
            .collect();

        for a in &self.affected {
            let lp_idx = self
                .levels
                .binary_search(&a.level)
                .expect("affected level in levels");
            let lvl = &mut self.geom.search.levels[a.level as usize];
            let e = lvl.entries[a.entry as usize];
            let mut to_local = Affine::IDENTITY;
            for &p in lvl.chain(&e) {
                to_local = self.geom.placements[p as usize].transform.compose(&to_local);
            }
            let solid_box = self.geom.solids[a.solid as usize].bbox;
            let new_box = solid_box.transformed(&to_local.inverse());
            lvl.boxes[a.entry as usize] = new_box;
            level_patches[lp_idx]
                .entries
                .push((a.entry, new_box, to_local));
            if let Some(bi) = a.bvh_item {
                lvl.bvh.boxes[bi as usize] = new_box;
                level_patches[lp_idx].bvh_items.push((bi, new_box));
            }
        }

        for lp in &mut level_patches {
            let lvl = &mut self.geom.search.levels[lp.level as usize];
            if lvl.bvh.nodes.is_empty() {
                continue;
            }
            lvl.bvh.refit();
            lp.bvh_nodes.reserve(lvl.bvh.nodes.len());
            for (ni, node) in lvl.bvh.nodes.iter().enumerate() {
                lp.bvh_nodes.push((ni as u32, node.bbox));
            }
        }

        let world_box = if self.assembly_world {
            let wl = self.geom.search.level_index(self.geom.world).unwrap();
            let mut b = Aabb::EMPTY;
            for bx in &self.geom.search.levels[wl as usize].boxes {
                b = b.union(bx);
            }
            Some(b)
        } else {
            None
        };

        DraftPatch {
            levels: level_patches,
            restore_grid: false,
            world_box,
        }
    }

    /// Revert to the original transform and request GPU octree restoration.
    pub fn revert(&mut self) -> DraftPatch {
        let mut patch = self.set(self.original);
        patch.restore_grid = true;
        patch
    }
}

/// Updated solid record inside a [`SolidPatch`].
#[derive(Clone, Debug)]
pub struct SolidRecordPatch {
    pub solid: u32,
    pub bbox: Aabb,
    /// Range into [`SolidPatch::code`].
    pub code_rel: Range<u32>,
    pub unsupported: bool,
}

/// Cumulative GPU-ready patch emitted by [`SolidDraft::set`] and [`SolidDraft::revert`].
#[derive(Clone, Debug)]
pub struct SolidPatch {
    /// New shapes emitted for the re-lowered solid(s), in engine coordinates.
    pub shapes: Vec<Shape>,
    /// Program words with leaf shape indices relative to `0..shapes.len()`.
    pub code: Vec<u32>,
    /// Updated solid records (the edited solid plus any dependent Boolean/Transformed solids).
    pub solids: Vec<SolidRecordPatch>,
    /// Updated level entries and refitted BVH nodes for every level holding an affected solid.
    pub levels: Vec<LevelPatch>,
    /// When true, restore each touched level's original GPU octree instead of disabling it.
    pub restore_grid: bool,
    /// Updated world box when the world's own solid or world-assembly entries changed.
    pub world_box: Option<Aabb>,
}

/// Live-drag draft editing one solid's parameters in place (re-lowering the solid and any
/// dependent `Boolean`/`Transformed` solids, updating affected entry boxes, and refitting
/// affected mothers' BVHs).
pub struct SolidDraft {
    geom: Geometry,
    solid: u32,
    original: Solid,
    /// Affected solids (edited solid + transitive Boolean/Transformed dependents), sorted.
    affected_solids: Vec<u32>,
    /// Base lengths of `geom.shapes`/`geom.faces` and `geom.code` before this draft's edits.
    base_shapes: usize,
    base_code: usize,
    /// Original `SolidInfo` snapshots for `affected_solids` (for clean rollback on error).
    affected_entries: Vec<AffectedEntry>,
    /// Distinct touched level indices, sorted ascending.
    levels: Vec<u32>,
    world_affected: bool,
}

fn affine_key(t: &Affine) -> [u64; 12] {
    let mut k = [0u64; 12];
    for i in 0..3 {
        for j in 0..3 {
            k[3 * i + j] = t.lin()[i][j].to_bits();
        }
        k[9 + i] = t.disp()[i].to_bits();
    }
    k
}

fn collect_dependent_solids(g: &Geometry, root: u32) -> Vec<u32> {
    let mut affected = vec![false; g.solids.len()];
    if (root as usize) < affected.len() {
        affected[root as usize] = true;
    }
    for i in 0..g.solids.len() {
        if affected[i] {
            continue;
        }
        let dep = match g.solids[i].solid {
            Solid::Transformed { solid: s, .. } => affected[s as usize],
            Solid::Boolean { a, b, .. } => affected[a as usize] || affected[b as usize],
            Solid::MultiUnion(ref nodes) => nodes.iter().any(|&(s, _)| affected[s as usize]),
            _ => false,
        };
        if dep {
            affected[i] = true;
        }
    }
    affected
        .into_iter()
        .enumerate()
        .filter_map(|(i, a)| a.then_some(i as u32))
        .collect()
}

struct RelowerCtx<'a> {
    geom: &'a mut Geometry,
    exprs: HashMap<u32, Expr>,
    moved: HashMap<(u32, [u64; 12]), u32>,
}

impl RelowerCtx<'_> {
    fn move_expr(&mut self, e: &Expr, t: &Affine) -> Result<Expr, String> {
        if *t == Affine::IDENTITY {
            return Ok(e.clone());
        }
        let k = affine_key(t);
        self.move_with(e, t, &k)
    }

    fn move_with(&mut self, e: &Expr, t: &Affine, k: &[u64; 12]) -> Result<Expr, String> {
        Ok(match e {
            Expr::Leaf { shape, pos } => {
                let shape = match self.moved.get(&(*shape, *k)) {
                    Some(&s) => s,
                    None => {
                        let moved = self.geom.shapes[*shape as usize]
                            .to_parent(t)
                            .ok_or("a torus under a scaling transform")?;
                        let origin = self.geom.faces[*shape as usize];
                        let s = self.geom.shapes.len() as u32;
                        self.geom.shapes.push(moved);
                        self.geom.faces.push(origin);
                        self.moved.insert((*shape, *k), s);
                        s
                    }
                };
                Expr::Leaf { shape, pos: *pos }
            }
            Expr::Not(inner) => Expr::Not(Box::new(self.move_with(inner, t, k)?)),
            Expr::And(kids) => Expr::And(
                kids.iter()
                    .map(|c| self.move_with(c, t, k))
                    .collect::<Result<_, _>>()?,
            ),
            Expr::Or(kids) => Expr::Or(
                kids.iter()
                    .map(|c| self.move_with(c, t, k))
                    .collect::<Result<_, _>>()?,
            ),
        })
    }

    /// Lower solid `sid` into `self.geom.shapes` (caching in `self.exprs`).
    fn lower_solid(&mut self, sid: u32) -> Result<(Expr, Aabb), String> {
        let s = self.geom.solids[sid as usize].solid.clone();
        match s {
            Solid::Transformed { solid, transform } => {
                let e = self.ensure_expr(solid)?;
                let e = self.move_expr(&e, &transform)?;
                let b = self.geom.solids[solid as usize]
                    .bbox
                    .transformed(&transform.inverse());
                self.exprs.insert(sid, e.clone());
                Ok((e, b))
            }
            Solid::Boolean { op, a, b, ta, tb } => {
                let ea = self.ensure_expr(a)?;
                let eb = self.ensure_expr(b)?;
                let ea = self.move_expr(&ea, &ta)?;
                let eb = self.move_expr(&eb, &tb)?;
                let ba = self.geom.solids[a as usize].bbox.transformed(&ta.inverse());
                let bb = self.geom.solids[b as usize].bbox.transformed(&tb.inverse());
                let res = match op {
                    BoolOp::Union => (Expr::Or(vec![ea, eb]), ba.union(&bb)),
                    BoolOp::Intersection => (Expr::And(vec![ea, eb]), ba.intersect(&bb)),
                    BoolOp::Subtraction => (Expr::And(vec![ea, eb.not()]), ba),
                };
                self.exprs.insert(sid, res.0.clone());
                Ok(res)
            }
            Solid::MultiUnion(nodes) => {
                if nodes.is_empty() {
                    return Err("multiUnion has no nodes".into());
                }
                let mut kids = Vec::with_capacity(nodes.len());
                let mut bbox: Option<Aabb> = None;
                for (child, t) in nodes {
                    let e = self.ensure_expr(child)?;
                    let e = self.move_expr(&e, &t)?;
                    kids.push(e);
                    let b = self.geom.solids[child as usize]
                        .bbox
                        .transformed(&t.inverse());
                    bbox = Some(match bbox {
                        Some(acc) => acc.union(&b),
                        None => b,
                    });
                }
                let res = (Expr::Or(kids), bbox.unwrap());
                self.exprs.insert(sid, res.0.clone());
                Ok(res)
            }
            _ => {
                let first = self.geom.shapes.len() as u32;
                let e = solid::lower(&s, &mut self.geom.shapes)?;
                for i in first..self.geom.shapes.len() as u32 {
                    self.geom.faces.push(Face {
                        solid: sid,
                        face: i - first,
                    });
                }
                let b = solid::bbox(&s);
                self.exprs.insert(sid, e.clone());
                Ok((e, b))
            }
        }
    }

    fn ensure_expr(&mut self, sid: u32) -> Result<Expr, String> {
        if let Some(e) = self.exprs.get(&sid) {
            return Ok(e.clone());
        }
        let (e, _) = self.lower_solid(sid)?;
        Ok(e)
    }
}

fn solid_hull(g: &Geometry, s: &Solid) -> Option<Hull> {
    let of = |i: u32, t: &Affine| g.solids[i as usize].hull.as_ref()?.moved(t);
    match s {
        Solid::Transformed { solid, transform } => of(*solid, transform),
        Solid::Boolean { op, a, b, ta, tb } => match op {
            BoolOp::Union => Some(of(*a, ta)?.with(&of(*b, tb)?)),
            BoolOp::Subtraction => of(*a, ta),
            BoolOp::Intersection => of(*a, ta).or_else(|| of(*b, tb)),
        },
        Solid::MultiUnion(nodes) => {
            let mut iter = nodes.iter();
            let (first_s, first_t) = iter.next()?;
            let mut h = of(*first_s, first_t)?;
            for (s, t) in iter {
                h = h.with(&of(*s, t)?);
            }
            Some(h)
        }
        _ => Hull::of(s),
    }
}

fn solid_edges(g: &Geometry, s: &Solid) -> Vec<Segment> {
    let of = |i: u32, t: &Affine| edges::moved(&g.solids[i as usize].edges, t);
    match s {
        Solid::Transformed { solid, transform } => of(*solid, transform),
        Solid::Boolean { a, b, ta, tb, .. } => {
            let mut e = of(*a, ta);
            e.extend(of(*b, tb));
            e
        }
        Solid::MultiUnion(nodes) => {
            let mut e = Vec::new();
            for (s, t) in nodes {
                e.extend(of(*s, t));
            }
            e
        }
        _ => edges::of(s).unwrap_or_default(),
    }
}

impl SolidDraft {
    /// Begin a live draft editing solid `solid` in `g`.
    pub fn begin(g: &Geometry, solid: u32) -> SolidDraft {
        let mut geom = g.clone();
        let original = geom.solids[solid as usize].solid.clone();
        let affected_solids = collect_dependent_solids(&geom, solid);
        let base_shapes = geom.shapes.len();
        let base_code = geom.code.len();

        let mut affected_entries = Vec::new();
        let mut levels = Vec::new();
        for (li, lvl) in geom.search.levels.iter().enumerate() {
            let mut touched = false;
            let mut bvh_pos: Option<Vec<u32>> = None;
            for (ei, e) in lvl.entries.iter().enumerate() {
                if affected_solids.binary_search(&e.solid).is_err() {
                    continue;
                }
                touched = true;
                let pos = bvh_pos.get_or_insert_with(|| {
                    let mut m = vec![NONE; lvl.entries.len()];
                    for (bi, &item) in lvl.bvh.items.iter().enumerate() {
                        m[item as usize] = bi as u32;
                    }
                    m
                });
                let bvh_item = (pos[ei] != NONE).then_some(pos[ei]);
                affected_entries.push(AffectedEntry {
                    level: li as u32,
                    entry: ei as u32,
                    solid: e.solid,
                    bvh_item,
                });
            }
            if touched {
                levels.push(li as u32);
            }
        }

        for &li in &levels {
            geom.search.levels[li as usize].grid = None;
        }

        let world_affected = match geom.volumes[geom.world as usize].kind {
            VolumeKind::Solid { solid: ws, .. } => affected_solids.binary_search(&ws).is_ok(),
            VolumeKind::Assembly => geom
                .search
                .level_index(geom.world)
                .is_some_and(|wl| levels.contains(&wl)),
        };

        SolidDraft {
            geom,
            solid,
            original,
            affected_solids,
            base_shapes,
            base_code,
            affected_entries,
            levels,
            world_affected,
        }
    }

    pub fn solid(&self) -> u32 {
        self.solid
    }

    pub fn original(&self) -> &Solid {
        &self.original
    }

    pub fn geometry(&self) -> &Geometry {
        &self.geom
    }

    pub fn into_geometry(self) -> Geometry {
        self.geom
    }

    /// Update the solid to `value`, re-lower it and any dependent solids, refit affected
    /// BVHs, and emit a cumulative [`SolidPatch`].
    ///
    /// Returns `Err` without leaving partial state if `value` fails lowering.
    pub fn set(&mut self, value: Solid) -> Result<SolidPatch, String> {
        let prev_solid = self.geom.solids[self.solid as usize].solid.clone();
        let prev_shapes = self.geom.shapes.len();
        let prev_code = self.geom.code.len();
        let prev_infos: Vec<_> = self
            .affected_solids
            .iter()
            .map(|&s| self.geom.solids[s as usize].clone())
            .collect();

        // Truncate back to this draft's base so repeated drag steps don't grow arrays.
        self.geom.shapes.truncate(self.base_shapes);
        self.geom.faces.truncate(self.base_shapes);
        self.geom.code.truncate(self.base_code);
        self.geom.solids[self.solid as usize].solid = value;

        let res: Result<Vec<SolidRecordPatch>, String> = (|| {
            let mut ctx = RelowerCtx {
                geom: &mut self.geom,
                exprs: HashMap::new(),
                moved: HashMap::new(),
            };
            let mut solid_patches = Vec::with_capacity(self.affected_solids.len());
            for &sid in &self.affected_solids {
                let (expr, bbox) = ctx.lower_solid(sid)?;
                let code_start = ctx.geom.code.len() as u32;
                expr::lower(&expr, &mut ctx.geom.code)?;
                let code_end = ctx.geom.code.len() as u32;
                let s_clone = ctx.geom.solids[sid as usize].solid.clone();
                let hull = solid_hull(ctx.geom, &s_clone);
                let edges = solid_edges(ctx.geom, &s_clone);
                let info = &mut ctx.geom.solids[sid as usize];
                info.code = code_start..code_end;
                info.bbox = bbox;
                info.hull = hull;
                info.edges = edges;
                info.unsupported = None;
                solid_patches.push(SolidRecordPatch {
                    solid: sid,
                    bbox,
                    code_rel: (code_start - self.base_code as u32)
                        ..(code_end - self.base_code as u32),
                    unsupported: false,
                });
            }
            Ok(solid_patches)
        })();

        let solid_patches = match res {
            Ok(sp) => sp,
            Err(e) => {
                // Roll back geometry to previous valid state.
                self.geom.shapes.truncate(prev_shapes.min(self.base_shapes));
                self.geom.faces.truncate(prev_shapes.min(self.base_shapes));
                self.geom.code.truncate(prev_code.min(self.base_code));
                for (&sid, info) in self.affected_solids.iter().zip(prev_infos) {
                    self.geom.solids[sid as usize] = info;
                }
                self.geom.solids[self.solid as usize].solid = prev_solid;
                // Re-apply previous valid solid if shapes/code were truncated away.
                if prev_shapes > self.base_shapes || prev_code > self.base_code {
                    let _ = self.set(self.geom.solids[self.solid as usize].solid.clone());
                }
                return Err(e);
            }
        };

        let patch_shapes = self.geom.shapes[self.base_shapes..].to_vec();
        let mut patch_code = self.geom.code[self.base_code..].to_vec();
        expr::offset_shapes(&mut patch_code, -(self.base_shapes as i64))?;

        let mut level_patches: Vec<LevelPatch> = self
            .levels
            .iter()
            .map(|&level| LevelPatch {
                level,
                entries: Vec::new(),
                bvh_items: Vec::new(),
                bvh_nodes: Vec::new(),
            })
            .collect();

        for a in &self.affected_entries {
            let lp_idx = self
                .levels
                .binary_search(&a.level)
                .expect("affected level in levels");
            let lvl = &mut self.geom.search.levels[a.level as usize];
            let e = lvl.entries[a.entry as usize];
            let mut to_local = Affine::IDENTITY;
            for &p in lvl.chain(&e) {
                to_local = self.geom.placements[p as usize].transform.compose(&to_local);
            }
            let solid_box = self.geom.solids[a.solid as usize].bbox;
            let new_box = solid_box.transformed(&to_local.inverse());
            lvl.boxes[a.entry as usize] = new_box;
            level_patches[lp_idx]
                .entries
                .push((a.entry, new_box, to_local));
            if let Some(bi) = a.bvh_item {
                lvl.bvh.boxes[bi as usize] = new_box;
                level_patches[lp_idx].bvh_items.push((bi, new_box));
            }
        }

        for lp in &mut level_patches {
            let lvl = &mut self.geom.search.levels[lp.level as usize];
            if lvl.bvh.nodes.is_empty() {
                continue;
            }
            lvl.bvh.refit();
            lp.bvh_nodes.reserve(lvl.bvh.nodes.len());
            for (ni, node) in lvl.bvh.nodes.iter().enumerate() {
                lp.bvh_nodes.push((ni as u32, node.bbox));
            }
        }

        let world_box = if self.world_affected {
            Some(self.geom.bounds())
        } else {
            None
        };

        Ok(SolidPatch {
            shapes: patch_shapes,
            code: patch_code,
            solids: solid_patches,
            levels: level_patches,
            restore_grid: false,
            world_box,
        })
    }

    /// Revert to the original solid and request GPU octree restoration.
    pub fn revert(&mut self) -> Result<SolidPatch, String> {
        let mut patch = self.set(self.original.clone())?;
        patch.restore_grid = true;
        Ok(patch)
    }
}

/// Shift a placement transform (`mother → daughter`) by `local_shift` in the daughter's
/// local frame so that a point `q'` in the shifted daughter frame corresponds to
/// `q = q' + local_shift` in the original daughter frame (keeping the opposite face of a
/// resized solid pinned in the mother frame for any rotation, reflection, or scale).
pub fn placement_with_local_shift(tf: &Affine, local_shift: crate::vec3::Vec3) -> Affine {
    Affine::translation([-local_shift[0], -local_shift[1], -local_shift[2]]).compose(tf)
}

/// Combined live-drag draft updating one solid and (optionally) one placement transform
/// together in a single step, emitting one cumulative [`SolidPatch`] with zero visual
/// flicker between resize and compensating translation.
pub struct FaceDraft {
    geom: Geometry,
    solid: u32,
    placement: Option<u32>,
    original_solid: Solid,
    original_tf: Option<Affine>,
    affected_solids: Vec<u32>,
    base_shapes: usize,
    base_code: usize,
    affected_entries: Vec<AffectedEntry>,
    levels: Vec<u32>,
    world_affected: bool,
}

impl FaceDraft {
    /// Begin a live face-drag draft editing `solid` and optionally `placement` in `g`.
    pub fn begin(g: &Geometry, solid: u32, placement: Option<u32>) -> FaceDraft {
        let mut geom = g.clone();
        let original_solid = geom.solids[solid as usize].solid.clone();
        let original_tf = placement.map(|p| geom.placements[p as usize].transform);
        let affected_solids = collect_dependent_solids(&geom, solid);
        let base_shapes = geom.shapes.len();
        let base_code = geom.code.len();

        let mut affected_entries = Vec::new();
        let mut levels = Vec::new();
        for (li, lvl) in geom.search.levels.iter().enumerate() {
            let mut touched = false;
            let mut bvh_pos: Option<Vec<u32>> = None;
            for (ei, e) in lvl.entries.iter().enumerate() {
                let by_solid = affected_solids.binary_search(&e.solid).is_ok();
                let by_placement = placement.is_some_and(|p| lvl.chain(e).contains(&p));
                if !by_solid && !by_placement {
                    continue;
                }
                touched = true;
                let pos = bvh_pos.get_or_insert_with(|| {
                    let mut m = vec![NONE; lvl.entries.len()];
                    for (bi, &item) in lvl.bvh.items.iter().enumerate() {
                        m[item as usize] = bi as u32;
                    }
                    m
                });
                let bvh_item = (pos[ei] != NONE).then_some(pos[ei]);
                affected_entries.push(AffectedEntry {
                    level: li as u32,
                    entry: ei as u32,
                    solid: e.solid,
                    bvh_item,
                });
            }
            if touched {
                levels.push(li as u32);
            }
        }

        for &li in &levels {
            geom.search.levels[li as usize].grid = None;
        }

        let world_affected = match geom.volumes[geom.world as usize].kind {
            VolumeKind::Solid { solid: ws, .. } => affected_solids.binary_search(&ws).is_ok(),
            VolumeKind::Assembly => geom
                .search
                .level_index(geom.world)
                .is_some_and(|wl| levels.contains(&wl)),
        };

        FaceDraft {
            geom,
            solid,
            placement,
            original_solid,
            original_tf,
            affected_solids,
            base_shapes,
            base_code,
            affected_entries,
            levels,
            world_affected,
        }
    }

    pub fn solid(&self) -> u32 {
        self.solid
    }

    pub fn placement(&self) -> Option<u32> {
        self.placement
    }

    pub fn original_solid(&self) -> &Solid {
        &self.original_solid
    }

    pub fn original_tf(&self) -> Option<Affine> {
        self.original_tf
    }

    pub fn geometry(&self) -> &Geometry {
        &self.geom
    }

    pub fn into_geometry(self) -> Geometry {
        self.geom
    }

    /// Update `solid` (and optionally `placement` when `self.placement` is `Some`) in one
    /// atomic step, returning one cumulative [`SolidPatch`].
    pub fn set(
        &mut self,
        value: Solid,
        placement_tf: Option<Affine>,
    ) -> Result<SolidPatch, String> {
        let prev_solid = self.geom.solids[self.solid as usize].solid.clone();
        let prev_tf = self.placement.map(|p| self.geom.placements[p as usize].transform);
        let prev_shapes = self.geom.shapes.len();
        let prev_code = self.geom.code.len();
        let prev_infos: Vec<_> = self
            .affected_solids
            .iter()
            .map(|&s| self.geom.solids[s as usize].clone())
            .collect();

        if let (Some(p), Some(tf)) = (self.placement, placement_tf) {
            self.geom.placements[p as usize].transform = tf;
        }
        self.geom.shapes.truncate(self.base_shapes);
        self.geom.faces.truncate(self.base_shapes);
        self.geom.code.truncate(self.base_code);
        self.geom.solids[self.solid as usize].solid = value;

        let res: Result<Vec<SolidRecordPatch>, String> = (|| {
            let mut ctx = RelowerCtx {
                geom: &mut self.geom,
                exprs: HashMap::new(),
                moved: HashMap::new(),
            };
            let mut solid_patches = Vec::with_capacity(self.affected_solids.len());
            for &sid in &self.affected_solids {
                let (expr, bbox) = ctx.lower_solid(sid)?;
                let code_start = ctx.geom.code.len() as u32;
                expr::lower(&expr, &mut ctx.geom.code)?;
                let code_end = ctx.geom.code.len() as u32;
                let s_clone = ctx.geom.solids[sid as usize].solid.clone();
                let hull = solid_hull(ctx.geom, &s_clone);
                let edges = solid_edges(ctx.geom, &s_clone);
                let info = &mut ctx.geom.solids[sid as usize];
                info.code = code_start..code_end;
                info.bbox = bbox;
                info.hull = hull;
                info.edges = edges;
                info.unsupported = None;
                solid_patches.push(SolidRecordPatch {
                    solid: sid,
                    bbox,
                    code_rel: (code_start - self.base_code as u32)
                        ..(code_end - self.base_code as u32),
                    unsupported: false,
                });
            }
            Ok(solid_patches)
        })();

        let solid_patches = match res {
            Ok(sp) => sp,
            Err(e) => {
                if let (Some(p), Some(tf)) = (self.placement, prev_tf) {
                    self.geom.placements[p as usize].transform = tf;
                }
                self.geom.shapes.truncate(prev_shapes.min(self.base_shapes));
                self.geom.faces.truncate(prev_shapes.min(self.base_shapes));
                self.geom.code.truncate(prev_code.min(self.base_code));
                for (&sid, info) in self.affected_solids.iter().zip(prev_infos) {
                    self.geom.solids[sid as usize] = info;
                }
                self.geom.solids[self.solid as usize].solid = prev_solid;
                if prev_shapes > self.base_shapes || prev_code > self.base_code {
                    let _ = self.set(self.geom.solids[self.solid as usize].solid.clone(), prev_tf);
                }
                return Err(e);
            }
        };

        let patch_shapes = self.geom.shapes[self.base_shapes..].to_vec();
        let mut patch_code = self.geom.code[self.base_code..].to_vec();
        expr::offset_shapes(&mut patch_code, -(self.base_shapes as i64))?;

        let mut level_patches: Vec<LevelPatch> = self
            .levels
            .iter()
            .map(|&level| LevelPatch {
                level,
                entries: Vec::new(),
                bvh_items: Vec::new(),
                bvh_nodes: Vec::new(),
            })
            .collect();

        for a in &self.affected_entries {
            let lp_idx = self
                .levels
                .binary_search(&a.level)
                .expect("affected level in levels");
            let lvl = &mut self.geom.search.levels[a.level as usize];
            let e = lvl.entries[a.entry as usize];
            let mut to_local = Affine::IDENTITY;
            for &p in lvl.chain(&e) {
                to_local = self.geom.placements[p as usize].transform.compose(&to_local);
            }
            let solid_box = self.geom.solids[a.solid as usize].bbox;
            let new_box = solid_box.transformed(&to_local.inverse());
            lvl.boxes[a.entry as usize] = new_box;
            level_patches[lp_idx]
                .entries
                .push((a.entry, new_box, to_local));
            if let Some(bi) = a.bvh_item {
                lvl.bvh.boxes[bi as usize] = new_box;
                level_patches[lp_idx].bvh_items.push((bi, new_box));
            }
        }

        for lp in &mut level_patches {
            let lvl = &mut self.geom.search.levels[lp.level as usize];
            if lvl.bvh.nodes.is_empty() {
                continue;
            }
            lvl.bvh.refit();
            lp.bvh_nodes.reserve(lvl.bvh.nodes.len());
            for (ni, node) in lvl.bvh.nodes.iter().enumerate() {
                lp.bvh_nodes.push((ni as u32, node.bbox));
            }
        }

        let world_box = if self.world_affected {
            Some(self.geom.bounds())
        } else {
            None
        };

        Ok(SolidPatch {
            shapes: patch_shapes,
            code: patch_code,
            solids: solid_patches,
            levels: level_patches,
            restore_grid: false,
            world_box,
        })
    }

    /// Revert to the original solid and placement transform and request GPU octree
    /// restoration.
    pub fn revert(&mut self) -> Result<SolidPatch, String> {
        let mut patch = self.set(self.original_solid.clone(), self.original_tf)?;
        patch.restore_grid = true;
        Ok(patch)
    }
}

/// Result of [`Geometry::make_unique_along`] or [`Geometry::make_unique_solid_along`].
#[derive(Clone, Debug)]
pub struct MakeUnique {
    pub geometry: Geometry,
    /// Updated placement path pointing to the same physical instance, now unique.
    pub new_path: Vec<u32>,
    /// `(original_volume_name, cloned_volume_name)` for each cloned volume.
    pub cloned: Vec<(String, String)>,
    /// `(original_solid_name, cloned_solid_name)` when the target volume's solid was also
    /// cloned (set by [`Geometry::make_unique_solid_along`]).
    pub cloned_solid: Option<(String, String)>,
}

fn fresh_unique_name(used: &mut HashSet<String>, base: &str) -> String {
    let mut n = 1u32;
    loop {
        let candidate = format!("{base}_u{n}");
        if used.insert(candidate.clone()) {
            return candidate;
        }
        n += 1;
    }
}

impl Geometry {
    /// Clone the minimal chain of shared mother volumes along `path` so that the final
    /// placement `*path.last()` belongs to a mother placed once (and not sharing its
    /// placement range with another volume).
    ///
    /// Returns `Ok(None)` if editing the final placement already affects only 1 instance.
    pub fn make_unique_along(&self, path: &[u32]) -> Result<Option<MakeUnique>, String> {
        let Some(&target_p) = path.last() else {
            return Err("cannot make the world volume unique".into());
        };
        if self.placement_instance_count(target_p) <= 1 {
            return Ok(None);
        }

        // Validate path and collect mother chain:
        // `mothers[i]` is the mother volume containing `path[i]`.
        let mut mothers = Vec::with_capacity(path.len());
        let mut cur = self.world;
        for &p in path {
            let r = &self.volumes[cur as usize].placements;
            if !(r.start <= p && p < r.end) {
                return Err(format!("placement {p} is not a daughter of volume {cur}"));
            }
            mothers.push(cur);
            cur = self.placements[p as usize].volume;
        }

        // Check whether a volume shares its `placements` range with any other volume
        // (division cells).
        let shares_range = |g: &Geometry, v: u32| -> bool {
            let r = &g.volumes[v as usize].placements;
            if r.is_empty() {
                return false;
            }
            g.volumes
                .iter()
                .enumerate()
                .any(|(i, vol)| i as u32 != v && vol.placements == *r)
        };

        // Find the lowest index `top` in `1..path.len()` where `mothers[top]` needs to be
        // cloned (placed > 1 time), while `mothers[top - 1]` is placed once.
        // If `mothers.last()` itself is placed once (only shared via division-cell range),
        // `top = path.len()` and we only decouple its placement range.
        let mut top = path.len();
        for i in (1..path.len()).rev() {
            if self.instance_count(mothers[i]) > 1 {
                top = i;
            } else {
                break;
            }
        }

        let mut geom = self.clone();
        geom.ids = OnceLock::new();
        let mut used_names: HashSet<String> =
            geom.volumes.iter().map(|v| v.name.clone()).collect();
        let mut new_path = path.to_vec();
        let mut cloned = Vec::new();
        let mut new_volumes: Vec<u32> = Vec::new();

        // Anchor volume whose placement range is edited in place (always placed once).
        let anchor_idx = top - 1;
        let anchor_vol = mothers[anchor_idx];
        let mut decoupled_anchor = false;
        if shares_range(&geom, anchor_vol) {
            // Give `anchor_vol` its own independent copy of its placements so editing it
            // does not affect sibling division cells.
            let old_r = geom.volumes[anchor_vol as usize].placements.clone();
            let offset = new_path[anchor_idx] - old_r.start;
            let new_start = geom.placements.len() as u32;
            let copied: Vec<_> = geom.placements[old_r.start as usize..old_r.end as usize].to_vec();
            let new_end = new_start + copied.len() as u32;
            geom.placements.extend(copied);
            geom.volumes[anchor_vol as usize].placements = new_start..new_end;
            new_path[anchor_idx] = new_start + offset;
            decoupled_anchor = true;
        }

        // Clone `mothers[top .. path.len()]` top-down.
        for i in top..path.len() {
            let orig_v = mothers[i];
            let orig_name = geom.volumes[orig_v as usize].name.clone();
            let new_name = fresh_unique_name(&mut used_names, &orig_name);
            let old_r = geom.volumes[orig_v as usize].placements.clone();
            let offset = new_path[i] - old_r.start;
            let new_start = geom.placements.len() as u32;
            let copied: Vec<_> = geom.placements[old_r.start as usize..old_r.end as usize].to_vec();
            let new_end = new_start + copied.len() as u32;
            geom.placements.extend(copied);

            let new_v = geom.volumes.len() as u32;
            geom.volumes.push(Volume {
                name: new_name.clone(),
                kind: geom.volumes[orig_v as usize].kind.clone(),
                placements: new_start..new_end,
            });
            geom.search.of_volume.push(NONE);

            // Repoint the parent placement along `new_path` to the cloned volume.
            geom.placements[new_path[i - 1] as usize].volume = new_v;
            new_path[i] = new_start + offset;
            cloned.push((orig_name, new_name));
            new_volumes.push(new_v);
        }

        // Build `Level` for each newly cloned non-assembly volume.
        for &nv in &new_volumes {
            if !matches!(geom.volumes[nv as usize].kind, VolumeKind::Assembly) {
                let lvl = Level::build(&geom, nv, GridMode::Auto);
                let li = geom.search.levels.len() as u32;
                geom.search.levels.push(lvl);
                geom.search.of_volume[nv as usize] = li;
            }
        }

        // Rebuild the level of the nearest non-assembly ancestor at or above `anchor_vol`.
        let mut anc_idx = anchor_idx;
        while anc_idx > 0
            && matches!(
                geom.volumes[mothers[anc_idx] as usize].kind,
                VolumeKind::Assembly
            )
        {
            anc_idx -= 1;
        }
        let anc_v = mothers[anc_idx];
        let rebuilt = Level::build(&geom, anc_v, GridMode::Auto);
        if decoupled_anchor && anc_v == anchor_vol {
            // `anchor_vol` previously shared a level with other division cells; give it
            // its own level so the other cells keep theirs untouched.
            let li = geom.search.levels.len() as u32;
            geom.search.levels.push(rebuilt);
            geom.search.of_volume[anc_v as usize] = li;
        } else {
            let li = geom.search.of_volume[anc_v as usize];
            debug_assert_ne!(li, NONE);
            geom.search.levels[li as usize] = rebuilt;
        }

        Ok(Some(MakeUnique {
            geometry: geom,
            new_path,
            cloned,
            cloned_solid: None,
        }))
    }

    /// Clone the minimal chain of shared volumes along `path` (including the target volume
    /// itself if placed more than once) **and** clone its solid if another volume still
    /// references that solid.
    ///
    /// Returns `Ok(None)` if editing the target volume's solid already affects only this
    /// single instance.
    pub fn make_unique_solid_along(&self, path: &[u32]) -> Result<Option<MakeUnique>, String> {
        // Validate path and build full volume chain: `vols[0] = world`, `vols[i+1] = pl[path[i]].volume`.
        let mut vols = Vec::with_capacity(path.len() + 1);
        let mut cur = self.world;
        vols.push(cur);
        for &p in path {
            let r = &self.volumes[cur as usize].placements;
            if !(r.start <= p && p < r.end) {
                return Err(format!("placement {p} is not a daughter of volume {cur}"));
            }
            cur = self.placements[p as usize].volume;
            vols.push(cur);
        }

        let target_v = *vols.last().unwrap();
        let VolumeKind::Solid { solid, material } = self.volumes[target_v as usize].kind else {
            return Err("assemblies have no solid".into());
        };
        let (vol_count, inst_count) = self.solid_usage(solid);
        if vol_count <= 1 && inst_count <= 1 {
            return Ok(None);
        }

        let shares_range = |g: &Geometry, v: u32| -> bool {
            let r = &g.volumes[v as usize].placements;
            if r.is_empty() {
                return false;
            }
            g.volumes
                .iter()
                .enumerate()
                .any(|(i, vol)| i as u32 != v && vol.placements == *r)
        };

        // Find the lowest index `top` in `1..=path.len()` where `vols[top]` is placed > 1 time.
        let mut top = path.len() + 1;
        for i in (1..=path.len()).rev() {
            if self.instance_count(vols[i]) > 1 {
                top = i;
            } else {
                break;
            }
        }

        let mut geom = self.clone();
        geom.ids = OnceLock::new();
        let mut used_vol_names: HashSet<String> =
            geom.volumes.iter().map(|v| v.name.clone()).collect();
        let mut new_path = path.to_vec();
        let mut cloned = Vec::new();
        let mut new_volumes: Vec<u32> = Vec::new();
        let mut decoupled_anchor = false;
        let mut final_v = target_v;

        if top <= path.len() {
            let anchor_idx = top - 1;
            let anchor_vol = vols[anchor_idx];
            if shares_range(&geom, anchor_vol) {
                let old_r = geom.volumes[anchor_vol as usize].placements.clone();
                let offset = new_path[anchor_idx] - old_r.start;
                let new_start = geom.placements.len() as u32;
                let copied: Vec<_> =
                    geom.placements[old_r.start as usize..old_r.end as usize].to_vec();
                let new_end = new_start + copied.len() as u32;
                geom.placements.extend(copied);
                geom.volumes[anchor_vol as usize].placements = new_start..new_end;
                new_path[anchor_idx] = new_start + offset;
                decoupled_anchor = true;
            }

            for i in top..=path.len() {
                let orig_v = vols[i];
                let orig_name = geom.volumes[orig_v as usize].name.clone();
                let new_name = fresh_unique_name(&mut used_vol_names, &orig_name);
                let old_r = geom.volumes[orig_v as usize].placements.clone();
                let new_start = geom.placements.len() as u32;
                let copied: Vec<_> =
                    geom.placements[old_r.start as usize..old_r.end as usize].to_vec();
                let new_end = new_start + copied.len() as u32;
                geom.placements.extend(copied);

                let new_v = geom.volumes.len() as u32;
                geom.volumes.push(Volume {
                    name: new_name.clone(),
                    kind: geom.volumes[orig_v as usize].kind.clone(),
                    placements: new_start..new_end,
                });
                geom.search.of_volume.push(NONE);

                geom.placements[new_path[i - 1] as usize].volume = new_v;
                if i < path.len() {
                    let offset = new_path[i] - old_r.start;
                    new_path[i] = new_start + offset;
                }
                cloned.push((orig_name, new_name));
                new_volumes.push(new_v);
                final_v = new_v;
            }
        }

        // Now `final_v` is placed at most once. Clone the solid if any other volume (or any
        // dependent Boolean/Transformed solid) still references `solid`.
        let other_refs = geom.volumes.iter().enumerate().any(|(vi, vol)| {
            vi as u32 != final_v
                && matches!(vol.kind, VolumeKind::Solid { solid: s, .. } if s == solid)
        }) || geom.solids.iter().any(|si| match si.solid {
            Solid::Transformed { solid: s, .. } => s == solid,
            Solid::Boolean { a, b, .. } => a == solid || b == solid,
            Solid::MultiUnion(ref nodes) => nodes.iter().any(|&(s, _)| s == solid),
            _ => false,
        });

        let cloned_solid = if other_refs {
            let mut used_solid_names: HashSet<String> =
                geom.solids.iter().map(|s| s.name.clone()).collect();
            let orig_sname = geom.solids[solid as usize].name.clone();
            let new_sname = fresh_unique_name(&mut used_solid_names, &orig_sname);
            let mut info = geom.solids[solid as usize].clone();
            info.name = new_sname.clone();
            let new_sid = geom.solids.len() as u32;
            geom.solids.push(info);
            // Re-lower cloned primitive solids so their shapes carry `Face { solid: new_sid, .. }`
            // (required for Alt-drag face editing and surface attribution on the unique solid).
            if geom.solids[new_sid as usize].unsupported.is_none()
                && !matches!(
                    geom.solids[new_sid as usize].solid,
                    Solid::Boolean { .. } | Solid::Transformed { .. } | Solid::MultiUnion(_)
                )
            {
                let mut ctx = RelowerCtx {
                    geom: &mut geom,
                    exprs: HashMap::new(),
                    moved: HashMap::new(),
                };
                if let Ok((expr, _)) = ctx.lower_solid(new_sid) {
                    let code_start = ctx.geom.code.len() as u32;
                    if expr::lower(&expr, &mut ctx.geom.code).is_ok() {
                        let code_end = ctx.geom.code.len() as u32;
                        ctx.geom.solids[new_sid as usize].code = code_start..code_end;
                    }
                }
            }
            geom.volumes[final_v as usize].kind = VolumeKind::Solid {
                solid: new_sid,
                material,
            };
            Some((orig_sname, new_sname))
        } else {
            None
        };

        // Build `Level` for each newly cloned non-assembly volume.
        for &nv in &new_volumes {
            if !matches!(geom.volumes[nv as usize].kind, VolumeKind::Assembly) {
                let lvl = Level::build(&geom, nv, GridMode::Auto);
                let li = geom.search.levels.len() as u32;
                geom.search.levels.push(lvl);
                geom.search.of_volume[nv as usize] = li;
            }
        }

        // Rebuild the nearest non-assembly ancestor level that holds the repointed placement
        // or the volume whose solid id changed.
        if top <= path.len() {
            let anchor_idx = top - 1;
            let anchor_vol = vols[anchor_idx];
            let mut anc_idx = anchor_idx;
            while anc_idx > 0
                && matches!(
                    geom.volumes[vols[anc_idx] as usize].kind,
                    VolumeKind::Assembly
                )
            {
                anc_idx -= 1;
            }
            let anc_v = vols[anc_idx];
            let rebuilt = Level::build(&geom, anc_v, GridMode::Auto);
            if decoupled_anchor && anc_v == anchor_vol {
                let li = geom.search.levels.len() as u32;
                geom.search.levels.push(rebuilt);
                geom.search.of_volume[anc_v as usize] = li;
            } else {
                let li = geom.search.of_volume[anc_v as usize];
                debug_assert_ne!(li, NONE);
                geom.search.levels[li as usize] = rebuilt;
            }
        } else if cloned_solid.is_some() && !path.is_empty() {
            // No volume was cloned, only `final_v`'s solid id changed: rebuild `final_v`'s
            // nearest non-assembly ancestor level so its Entry::solid points to `new_sid`.
            let mut anc_idx = path.len() - 1;
            while anc_idx > 0
                && matches!(
                    geom.volumes[vols[anc_idx] as usize].kind,
                    VolumeKind::Assembly
                )
            {
                anc_idx -= 1;
            }
            let anc_v = vols[anc_idx];
            let li = geom.search.of_volume[anc_v as usize];
            if li != NONE {
                geom.search.levels[li as usize] = Level::build(&geom, anc_v, GridMode::Auto);
            }
        }

        Ok(Some(MakeUnique {
            geometry: geom,
            new_path,
            cloned,
            cloned_solid,
        }))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::geometry::{Builder, Placement};
    use crate::reference::{self, Depth};
    use crate::solid::Solid;
    use crate::testkit::{self, Rng};
    use crate::trace::Line;
    use crate::transform::euler_xyz_matrix;

    #[test]
    fn euler_round_trips_and_preserves_origin() {
        let cases = [
            [0.0, 0.0, 0.0],
            [30.0, -45.0, 60.0],
            [-120.0, 15.0, 170.0],
            [25.0, 90.0, 0.0],
            [-40.0, -90.0, 0.0],
        ];
        for deg in cases {
            let tf = Affine::IDENTITY
                .with_mother_translation([12.5, -34.0, 56.25])
                .with_xyz_euler_deg(deg);
            let orig = tf.local_to_parent_origin();
            assert!((orig[0] - 12.5).abs() < 1e-12);
            assert!((orig[1] + 34.0).abs() < 1e-12);
            assert!((orig[2] - 56.25).abs() < 1e-12);
            let got = tf.to_xyz_euler_deg();
            let m1 = euler_xyz_matrix(deg);
            let m2 = euler_xyz_matrix(got);
            for i in 0..3 {
                for j in 0..3 {
                    assert!(
                        (m1[i][j] - m2[i][j]).abs() < 1e-11,
                        "deg={deg:?} got={got:?}"
                    );
                }
            }
        }
    }

    #[test]
    fn draft_matches_fresh_build_and_reverts_on_random_scenes() {
        for seed in 0..15u64 {
            let mut g = testkit::scene(seed);
            g.set_grid_mode(GridMode::Always);
            if g.placements.is_empty() {
                continue;
            }
            let mut rng = Rng(seed.wrapping_mul(0x9e3779b97f4a7c15) ^ 0x12345);
            let p = rng.below(g.placements.len()) as u32;
            let orig_tf = g.placements[p as usize].transform;
            let orig_pos = orig_tf.local_to_parent_origin();
            let new_tf = orig_tf
                .with_mother_translation([
                    orig_pos[0] + rng.f(-15.0, 15.0),
                    orig_pos[1] + rng.f(-15.0, 15.0),
                    orig_pos[2] + rng.f(-15.0, 15.0),
                ])
                .rotate_around_axis([0.3, -0.7, 0.6], 0.45);

            // Sample points and lines in the world box.
            let wb = g.bounds();
            let pts = testkit::points(&g, seed + 100, 400);
            let lines: Vec<Line> = (0..60)
                .map(|_| {
                    let a = [
                        rng.f(wb.lo[0], wb.hi[0]),
                        rng.f(wb.lo[1], wb.hi[1]),
                        rng.f(wb.lo[2], wb.hi[2]),
                    ];
                    let b = [
                        rng.f(wb.lo[0], wb.hi[0]),
                        rng.f(wb.lo[1], wb.hi[1]),
                        rng.f(wb.lo[2], wb.hi[2]),
                    ];
                    Line::between(a, b)
                })
                .collect();

            // Fresh reference geometry with `new_tf`.
            let mut fresh = g.clone();
            fresh.placements[p as usize].transform = new_tf;
            fresh.set_grid_mode(GridMode::Auto);

            let mut draft = PlacementDraft::begin(&g, p);
            let patch = draft.set(new_tf);
            assert!(
                !patch.levels.is_empty() || g.placement_instance_count(p) == 0,
                "seed={seed} p={p}"
            );

            // Fast locate on draft == brute-force locate on fresh.
            let draft_loc = draft.geometry().locate(&pts);
            for (i, &pt) in pts.iter().enumerate() {
                let bf = reference::locate(&fresh, pt);
                assert_eq!(
                    draft_loc.label(i),
                    &bf,
                    "seed={seed} p={p} point {i} mismatch"
                );
            }

            // Fast trace on draft agrees with brute-force locate at segment midpoints.
            let draft_tr = draft.geometry().trace_to(&lines, Depth::All).unwrap();
            for (i, line) in lines.iter().enumerate() {
                for seg in draft_tr.line(i) {
                    let mid = line.at(0.5 * (seg.t0 + seg.t1));
                    let expected = reference::locate(&fresh, mid);
                    if expected.status != reference::Status::OnSurface {
                        assert_eq!(seg.label, expected, "seed={seed} line {i}");
                    }
                }
            }

            // Revert matches original brute force.
            let rev = draft.revert();
            assert!(rev.restore_grid);
            let rev_loc = draft.geometry().locate(&pts);
            for (i, &pt) in pts.iter().enumerate() {
                let bf = reference::locate(&g, pt);
                assert_eq!(rev_loc.label(i), &bf, "seed={seed} revert point {i}");
            }
        }
    }

    #[test]
    fn make_unique_clones_only_target_instance_and_moves_it_alone() {
        // World -> 2 copies of Module (at x = -50 and x = +50) -> 1 Crystal at x = 0.
        let mut b = Builder::new();
        let air = b.add_material("Air");
        let lead = b.add_material("Lead");
        let s_world = b.add_solid(
            "WorldBox",
            &Solid::Box {
                dx: 200.0,
                dy: 100.0,
                dz: 100.0,
            },
        );
        let s_mod = b.add_solid(
            "ModBox",
            &Solid::Box {
                dx: 40.0,
                dy: 40.0,
                dz: 40.0,
            },
        );
        let s_crys = b.add_solid(
            "CrysBox",
            &Solid::Box {
                dx: 10.0,
                dy: 10.0,
                dz: 10.0,
            },
        );

        let v_crys = b.add_volume(Volume {
            name: "Crystal".into(),
            kind: VolumeKind::Solid {
                solid: s_crys,
                material: lead,
            },
            placements: 0..0,
        });
        let r_mod = b.add_placements([Placement {
            name: "Crys_0".into(),
            copy_number: 0,
            volume: v_crys,
            transform: Affine::IDENTITY,
            many: false,
        }]);
        let p_crys = r_mod.start;
        let v_mod = b.add_volume(Volume {
            name: "Module".into(),
            kind: VolumeKind::Solid {
                solid: s_mod,
                material: air,
            },
            placements: r_mod,
        });
        let r_world = b.add_placements([
            Placement {
                name: "Mod_0".into(),
                copy_number: 0,
                volume: v_mod,
                transform: Affine::IDENTITY.with_mother_translation([-50.0, 0.0, 0.0]),
                many: false,
            },
            Placement {
                name: "Mod_1".into(),
                copy_number: 1,
                volume: v_mod,
                transform: Affine::IDENTITY.with_mother_translation([50.0, 0.0, 0.0]),
                many: false,
            },
        ]);
        let p_m0 = r_world.start;
        let p_m1 = r_world.start + 1;
        let v_world = b.add_volume(Volume {
            name: "World".into(),
            kind: VolumeKind::Solid {
                solid: s_world,
                material: air,
            },
            placements: r_world,
        });
        let g = b.build(v_world).unwrap();

        assert_eq!(g.placement_instance_count(p_crys), 2);
        assert_eq!(g.placement_instance_count(p_m0), 1);

        // Make Mod_1's Crystal unique.
        let mu = g.make_unique_along(&[p_m1, p_crys]).unwrap().unwrap();
        assert_eq!(mu.cloned, vec![("Module".into(), "Module_u1".into())]);
        let g2 = mu.geometry;
        let new_p_crys = *mu.new_path.last().unwrap();
        assert_eq!(g2.placement_instance_count(new_p_crys), 1);
        assert_eq!(g2.placement_instance_count(p_crys), 1);

        // Before moving, both crystals are still at x = -50 and x = +50.
        assert_eq!(reference::locate(&g2, [-50.0, 0.0, 0.0]).volume(&g2), Some(v_crys));
        assert_eq!(reference::locate(&g2, [50.0, 0.0, 0.0]).volume(&g2), Some(v_crys));

        // Move ONLY the cloned crystal by +20 mm in Y.
        let mut draft = PlacementDraft::begin(&g2, new_p_crys);
        draft.set(Affine::IDENTITY.with_mother_translation([0.0, 20.0, 0.0]));
        let g3 = draft.into_geometry();

        // Left crystal untouched at (-50, 0, 0); right crystal moved to (50, 20, 0).
        assert_eq!(reference::locate(&g3, [-50.0, 0.0, 0.0]).volume(&g3), Some(v_crys));
        assert_eq!(reference::locate(&g3, [-50.0, 20.0, 0.0]).volume(&g3), Some(v_mod));
        assert_ne!(reference::locate(&g3, [50.0, 0.0, 0.0]).volume(&g3), Some(v_crys));
        assert_eq!(reference::locate(&g3, [50.0, 20.0, 0.0]).volume(&g3), Some(v_crys));
    }

    #[test]
    fn solid_draft_structural_changes_boolean_and_revert() {
        use crate::solid::{BoolOp, Phi};
        use std::f64::consts::PI;

        let mut b = Builder::new();
        let air = b.add_material("Air");
        let steel = b.add_material("Steel");
        let s_world = b.add_solid(
            "World",
            &Solid::Box {
                dx: 200.0,
                dy: 200.0,
                dz: 200.0,
            },
        );
        let s_tube = b.add_solid(
            "Cyl",
            &Solid::Tube {
                rmin: 0.0,
                rmax: 40.0,
                dz: 50.0,
                phi: Phi::FULL,
            },
        );
        let s_hole = b.add_solid(
            "Hole",
            &Solid::Box {
                dx: 10.0,
                dy: 10.0,
                dz: 60.0,
            },
        );
        let s_sub = b.add_solid(
            "Sub",
            &Solid::Boolean {
                op: BoolOp::Subtraction,
                a: s_tube,
                b: s_hole,
                ta: Affine::IDENTITY,
                tb: Affine::IDENTITY.with_mother_translation([20.0, 0.0, 0.0]),
            },
        );
        let v_sub = b.add_volume(Volume {
            name: "Part".into(),
            kind: VolumeKind::Solid {
                solid: s_sub,
                material: steel,
            },
            placements: 0..0,
        });
        let r = b.add_placements([Placement {
            name: "Part_0".into(),
            copy_number: 0,
            volume: v_sub,
            transform: Affine::IDENTITY,
            many: false,
        }]);
        let v_world = b.add_volume(Volume {
            name: "World".into(),
            kind: VolumeKind::Solid {
                solid: s_world,
                material: air,
            },
            placements: r,
        });
        let g = b.build(v_world).unwrap();

        // Originally at (0, 0, 0): inside Cyl (rmin = 0), outside Hole (at x=20).
        assert_eq!(reference::locate(&g, [0.0, 0.0, 0.0]).volume(&g), Some(v_sub));
        // At (20, 0, 0): inside Hole, so in World.
        assert_eq!(reference::locate(&g, [20.0, 0.0, 0.0]).volume(&g), Some(v_world));
        // At (-25, 0, 0): inside Cyl.
        assert_eq!(reference::locate(&g, [-25.0, 0.0, 0.0]).volume(&g), Some(v_sub));

        // Edit the operand `s_tube` across structural boundaries: rmin 0 -> 12, deltaphi 360° -> 120°.
        let mut draft = SolidDraft::begin(&g, s_tube);
        let new_tube = Solid::Tube {
            rmin: 12.0,
            rmax: 45.0,
            dz: 50.0,
            phi: Phi {
                start: 0.0,
                delta: 2.0 * PI / 3.0,
            },
        };
        let patch = draft.set(new_tube).unwrap();
        assert_eq!(patch.solids.len(), 2); // s_tube and dependent s_sub
        assert!(!patch.shapes.is_empty());
        let g_ed = draft.geometry();

        // (0,0,0) is now inside the inner bore (rmin = 12) -> World.
        assert_eq!(g_ed.locate(&[[0.0, 0.0, 0.0]]).label(0).volume(g_ed), Some(v_world));
        // (-25,0,0) is at phi = 180°, outside [0°, 120°] -> World.
        assert_eq!(g_ed.locate(&[[-25.0, 0.0, 0.0]]).label(0).volume(g_ed), Some(v_world));
        // (0, 30, 0) is at phi = 90°, r = 30 in [12, 45] -> Part.
        assert_eq!(g_ed.locate(&[[0.0, 30.0, 0.0]]).label(0).volume(g_ed), Some(v_sub));
        // (20, 0, 0) still subtracted by Hole -> World.
        assert_eq!(g_ed.locate(&[[20.0, 0.0, 0.0]]).label(0).volume(g_ed), Some(v_world));

        // Invalid edit fails cleanly without corrupting draft.
        assert!(draft.set(Solid::Tube {
            rmin: 10.0,
            rmax: -5.0,
            dz: 50.0,
            phi: Phi::FULL,
        }).is_err());
        assert_eq!(
            draft.geometry().locate(&[[0.0, 30.0, 0.0]]).label(0).volume(draft.geometry()),
            Some(v_sub)
        );

        // Revert restores original geometry.
        let rev = draft.revert().unwrap();
        assert!(rev.restore_grid);
        let g_rev = draft.geometry();
        assert_eq!(g_rev.locate(&[[0.0, 0.0, 0.0]]).label(0).volume(g_rev), Some(v_sub));
        assert_eq!(g_rev.locate(&[[-25.0, 0.0, 0.0]]).label(0).volume(g_rev), Some(v_sub));
    }

    #[test]
    fn make_unique_solid_clones_volume_and_solid_and_detects_daughter_protrusion() {
        let mut b = Builder::new();
        let air = b.add_material("Air");
        let lead = b.add_material("Lead");
        let s_world = b.add_solid(
            "WorldBox",
            &Solid::Box { dx: 200.0, dy: 200.0, dz: 200.0 },
        );
        let s_mod = b.add_solid(
            "ModBox",
            &Solid::Box { dx: 40.0, dy: 40.0, dz: 40.0 },
        );
        let s_crys = b.add_solid(
            "CrysBox",
            &Solid::Box { dx: 20.0, dy: 20.0, dz: 20.0 },
        );
        let v_crys = b.add_volume(Volume {
            name: "Crystal".into(),
            kind: VolumeKind::Solid { solid: s_crys, material: lead },
            placements: 0..0,
        });
        let r_mod = b.add_placements([Placement {
            name: "Crys_0".into(),
            copy_number: 0,
            volume: v_crys,
            transform: Affine::IDENTITY,
            many: false,
        }]);
        let v_mod = b.add_volume(Volume {
            name: "Module".into(),
            kind: VolumeKind::Solid { solid: s_mod, material: air },
            placements: r_mod,
        });
        let r_world = b.add_placements([
            Placement {
                name: "Mod_0".into(),
                copy_number: 0,
                volume: v_mod,
                transform: Affine::IDENTITY.with_mother_translation([-60.0, 0.0, 0.0]),
                many: false,
            },
            Placement {
                name: "Mod_1".into(),
                copy_number: 1,
                volume: v_mod,
                transform: Affine::IDENTITY.with_mother_translation([60.0, 0.0, 0.0]),
                many: false,
            },
        ]);
        let p_m1 = r_world.start + 1;
        let v_world = b.add_volume(Volume {
            name: "World".into(),
            kind: VolumeKind::Solid { solid: s_world, material: air },
            placements: r_world,
        });
        let g = b.build(v_world).unwrap();

        assert_eq!(g.solid_usage(s_mod), (1, 2));
        let mu = g.make_unique_solid_along(&[p_m1]).unwrap().unwrap();
        assert_eq!(mu.cloned, vec![("Module".into(), "Module_u1".into())]);
        assert_eq!(mu.cloned_solid, Some(("ModBox".into(), "ModBox_u1".into())));

        let g2 = mu.geometry;
        let new_p_m1 = mu.new_path[0];
        let new_v = g2.placements[new_p_m1 as usize].volume;
        let VolumeKind::Solid { solid: new_s, .. } = g2.volumes[new_v as usize].kind else {
            panic!("expected solid");
        };
        assert_eq!(g2.solid_usage(new_s), (1, 1));
        assert_eq!(g2.solid_usage(s_mod), (1, 1));
        // Cloned solid's shapes must carry `Face { solid: new_s, .. }` so Alt-drag matches it.
        let new_code = &g2.code[g2.solids[new_s as usize].code.start as usize
            ..g2.solids[new_s as usize].code.end as usize];
        let mut saw_leaf = false;
        for (sh, _) in expr::leaves(new_code) {
            saw_leaf = true;
            assert_eq!(g2.faces[sh as usize].solid, new_s);
        }
        assert!(saw_leaf);

        // Shrink ModBox_u1 so Crystal (dx=20) protrudes out of it!
        let mut draft = SolidDraft::begin(&g2, new_s);
        draft
            .set(Solid::Box {
                dx: 10.0,
                dy: 40.0,
                dz: 40.0,
            })
            .unwrap();
        let g3 = draft.into_geometry();
        let chk = g3.check_placement_and_daughters(new_p_m1, Some(&mu.new_path), 1e-3);
        assert!(
            chk.problems.iter().any(|p| matches!(
                p.kind,
                crate::check::LocalProblemKind::DaughterProtrusion { .. }
            )),
            "expected daughter protrusion, got {:?}",
            chk.problems
        );
    }

    #[test]
    fn face_draft_updates_solid_and_placement_and_reverts() {
        use crate::geometry::{Builder, Placement, Volume};
        use crate::solid::apply_face_drag;

        let mut b = Builder::new();
        let air = b.add_material("G4_AIR");
        let iron = b.add_material("Iron");
        let s_world = b.add_solid("World", &Solid::Box { dx: 100.0, dy: 100.0, dz: 100.0 });
        let s_box = b.add_solid("Blk", &Solid::Box { dx: 10.0, dy: 10.0, dz: 10.0 });
        let v_box = b.add_volume(Volume {
            name: "BlkV".into(),
            kind: VolumeKind::Solid { solid: s_box, material: iron },
            placements: 0..0,
        });
        let r = b.add_placements([Placement {
            name: "Blk_0".into(),
            copy_number: 0,
            volume: v_box,
            transform: Affine::IDENTITY,
            many: false,
        }]);
        let p_box = r.start;
        let v_world = b.add_volume(Volume {
            name: "World".into(),
            kind: VolumeKind::Solid { solid: s_world, material: air },
            placements: r,
        });
        let g = b.build(v_world).unwrap();

        // Drag +X face (face 1) by +10 mm -> dx becomes 15, shift +5 -> X spans [-10, +20].
        let fe = apply_face_drag(
            &g.solids[s_box as usize].solid,
            1,
            [10.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            10.0,
        )
        .unwrap();
        let new_tf = placement_with_local_shift(&Affine::IDENTITY, fe.local_shift);

        let mut draft = FaceDraft::begin(&g, s_box, Some(p_box));
        draft.set(fe.solid, Some(new_tf)).unwrap();
        let g_after = draft.geometry();

        // Opposite face -X stays at -10, +X moved to +20.
        assert_eq!(g_after.locate_point([-10.5, 0.0, 0.0]).volume(g_after), Some(v_world));
        assert_eq!(g_after.locate_point([-9.5, 0.0, 0.0]).volume(g_after), Some(v_box));
        assert_eq!(g_after.locate_point([19.5, 0.0, 0.0]).volume(g_after), Some(v_box));
        assert_eq!(g_after.locate_point([20.5, 0.0, 0.0]).volume(g_after), Some(v_world));

        // Revert restores original [-10, +10].
        let patch = draft.revert().unwrap();
        assert!(patch.restore_grid);
        let g_rev = draft.into_geometry();
        assert_eq!(g_rev.locate_point([15.0, 0.0, 0.0]).volume(&g_rev), Some(v_world));
        assert_eq!(g_rev.locate_point([9.5, 0.0, 0.0]).volume(&g_rev), Some(v_box));
    }

    #[test]
    fn multi_union_locate_trace_edges_and_solid_draft() {
        let mut b = Builder::new();
        let air = b.add_material("Air");
        let fe = b.add_material("Iron");
        let s_world = b.add_solid("W", &Solid::Box { dx: 100.0, dy: 100.0, dz: 100.0 });
        let s_a = b.add_solid("A", &Solid::Box { dx: 10.0, dy: 10.0, dz: 10.0 });
        let s_b = b.add_solid("B", &Solid::Box { dx: 10.0, dy: 10.0, dz: 10.0 });
        let s_c = b.add_solid("C", &Solid::Box { dx: 5.0, dy: 5.0, dz: 5.0 });
        let s_mu = b.add_solid(
            "MU",
            &Solid::MultiUnion(vec![
                (s_a, Affine::IDENTITY),
                (s_b, Affine::IDENTITY.with_mother_translation([25.0, 0.0, 0.0])),
                (s_c, Affine::IDENTITY.with_mother_translation([0.0, 25.0, 0.0])),
            ]),
        );
        let v_mu = b.add_volume(Volume {
            name: "MUV".into(),
            kind: VolumeKind::Solid { solid: s_mu, material: fe },
            placements: 0..0,
        });
        let r = b.add_placements([Placement {
            name: "MU_0".into(),
            copy_number: 0,
            volume: v_mu,
            transform: Affine::IDENTITY,
            many: false,
        }]);
        let v_world = b.add_volume(Volume {
            name: "World".into(),
            kind: VolumeKind::Solid { solid: s_world, material: air },
            placements: r,
        });
        let g = b.build(v_world).unwrap();

        assert!(g.solids[s_mu as usize].unsupported.is_none());
        assert!(!g.solids[s_mu as usize].edges.is_empty());
        assert_eq!(g.locate_point([0.0, 0.0, 0.0]).volume(&g), Some(v_mu));
        assert_eq!(g.locate_point([25.0, 0.0, 0.0]).volume(&g), Some(v_mu));
        assert_eq!(g.locate_point([0.0, 25.0, 0.0]).volume(&g), Some(v_mu));
        assert_eq!(g.locate_point([12.5, 0.0, 0.0]).volume(&g), Some(v_world));
        assert_eq!(g.solid_usage(s_b), (1, 1));

        // Live SolidDraft: move node 1 from x = 25 to x = 50, then revert.
        let mut draft = SolidDraft::begin(&g, s_mu);
        let moved = Solid::MultiUnion(vec![
            (s_a, Affine::IDENTITY),
            (s_b, Affine::IDENTITY.with_mother_translation([50.0, 0.0, 0.0])),
            (s_c, Affine::IDENTITY.with_mother_translation([0.0, 25.0, 0.0])),
        ]);
        draft.set(moved).unwrap();
        let g1 = draft.geometry();
        assert_eq!(g1.locate_point([25.0, 0.0, 0.0]).volume(g1), Some(v_world));
        assert_eq!(g1.locate_point([50.0, 0.0, 0.0]).volume(g1), Some(v_mu));

        draft.revert().unwrap();
        let g_rev = draft.into_geometry();
        assert_eq!(g_rev.locate_point([25.0, 0.0, 0.0]).volume(&g_rev), Some(v_mu));
        assert_eq!(g_rev.locate_point([50.0, 0.0, 0.0]).volume(&g_rev), Some(v_world));
    }
}
