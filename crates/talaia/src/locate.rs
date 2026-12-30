//! Fast point location (design.md, sections 6 and 7): the labels of
//! [`crate::reference::locate`], exactly, found through one search structure per
//! logical volume.
//!
//! - **Levels.** Each volume that can hold a point (every volume with a solid, and the
//!   world) has a [`Level`]: its daughters with assemblies opened, in definition order
//!   (depth first, as brute force gathers them), each with the chain of placements
//!   from the volume down to it and its box in the volume's frame. A BVH over the
//!   finite boxes finds the candidates of a point; entries whose box is not finite are
//!   always candidates. Volumes sharing their placements (division cells) share their
//!   level.
//! - **Octrees.** Where the daughters' boxes overlap a lot, a level also has an octree
//!   ([`crate::octree`]) whose leaves keep only the daughters not false over them
//!   (`eval_box` on the leaf mapped into the daughter's frame). Points inside its root
//!   take their leaf's candidates, others the BVH's. [`GridMode`] says when one is
//!   built; `Auto` follows llevant: considered where a sampled point lies in at least
//!   8 boxes, kept where it at least halves the candidates.
//! - **Exactly brute force.** Candidates are taken in entry order and their points
//!   computed placement by placement, as brute force does, so the same solids see the
//!   same points and the MANY rules see the same order. A box only skips daughters
//!   whose own box (which brute force checks first) cannot hold the point: the mother
//!   box is the daughter's box mapped through the placements and widened for rounding.
//! - **Batches.** [`Geometry::locate`] splits points into chunks over rayon's pool;
//!   labels are interned per chunk and numbered by first occurrence in point order
//!   ([`crate::intern`]), so results are identical for any thread count.

use std::collections::HashMap;

use rayon::prelude::*;

use crate::bbox::Aabb;
use crate::bvh::Bvh;
use crate::expr::{self, Tri};
use crate::geometry::{Contains, Geometry, VolumeKind};
use crate::intern;
use crate::octree::{Octree, Params};
use crate::reference::{Depth, Label, MAX_DEPTH, Status, cut_len};
use crate::surface::{Quadric, Shape, Side};
use crate::transform::Affine;
use crate::vec3::Vec3;

const NONE: u32 = u32::MAX;
/// Points per chunk of a batch (llevant's value).
const CHUNK: usize = 2048;

/// When levels get an octree.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum GridMode {
    /// Where a sampled point lies in at least [`GRID_MIN_CANDIDATES`] daughter boxes,
    /// kept if it at least halves the candidates.
    #[default]
    Auto,
    /// Every level with daughters (tests).
    Always,
    Off,
}

/// llevant's values (`model.rs`, `build_grid`), to be measured again on detectors.
const GRID_MIN_CANDIDATES: f64 = 8.0;
const GRID_SAMPLES: usize = 2048;
/// Octree budget per daughter, in u32 words (llevant's knee).
const GRID_WORDS_PER_CELL: usize = 1024;
const GRID_MAX_WORDS: usize = 1 << 24;

/// A daughter of a level: a solid reached through a chain of placements.
#[derive(Clone, Copy, Debug, serde::Serialize, serde::Deserialize)]
pub(crate) struct Entry {
    /// Its chain in [`Level::chains`].
    start: u32,
    len: u32,
    pub(crate) solid: u32,
    /// The chain holds a MANY placement.
    pub(crate) many: bool,
}

/// The daughters of a volume, assemblies opened, and their search structure.
#[derive(Clone, Debug, Default, serde::Serialize, serde::Deserialize)]
pub struct Level {
    pub(crate) entries: Vec<Entry>,
    chains: Vec<u32>,
    pub(crate) bvh: Bvh,
    /// Entries whose box is not finite.
    pub(crate) always: Vec<u32>,
    /// Each entry's box in the volume's frame.
    pub(crate) boxes: Vec<Aabb>,
    /// Saved after the rest, in pieces ([`crate::saved`]).
    #[serde(skip)]
    pub(crate) grid: Option<Octree>,
    /// The longest chain of assemblies below the volume; more than [`MAX_DEPTH`] for a
    /// cycle of assemblies. Brute force gives up at the same depths.
    pub(crate) nest: u32,
}

impl Level {
    pub(crate) fn build(g: &Geometry, v: u32, mode: GridMode) -> Level {
        let mut l = Level::default();
        let mut boxes = Vec::new();
        let mut to_local = Vec::new();
        flatten(
            g,
            v,
            &Affine::IDENTITY,
            false,
            0,
            &mut Vec::new(),
            &mut l,
            &mut boxes,
            &mut to_local,
        );
        let mut finite = Vec::new();
        for (i, b) in boxes.iter().enumerate() {
            if b.is_empty() {
                // Its solid's box is empty too: brute force finds nothing there.
            } else if b.is_finite() {
                finite.push((i as u32, *b));
            } else {
                l.always.push(i as u32);
            }
        }
        l.bvh = Bvh::build(&finite);
        l.boxes = boxes;
        if mode != GridMode::Off && !finite.is_empty() {
            l.grid = l.build_grid(g, v, mode, &finite, &to_local);
        }
        l
    }

    /// Build `v`'s level, reusing `bvh` and `grid` from `prev` whenever the inputs that
    /// determine them are bit-for-bit identical. Returns `(level, bvh_reused,
    /// grid_reused, rebuilt)`.
    fn rebuild(
        g: &Geometry,
        v: u32,
        prev: &Geometry,
        prev_by_name: &HashMap<&str, Vec<(u32, u32)>>,
        mode: GridMode,
    ) -> (Level, bool, bool, bool) {
        let mut l = Level::default();
        let mut boxes = Vec::new();
        let mut to_local = Vec::new();
        flatten(
            g,
            v,
            &Affine::IDENTITY,
            false,
            0,
            &mut Vec::new(),
            &mut l,
            &mut boxes,
            &mut to_local,
        );
        let mut finite = Vec::new();
        for (i, b) in boxes.iter().enumerate() {
            if b.is_empty() {
                // Its solid's box is empty too: brute force finds nothing there.
            } else if b.is_finite() {
                finite.push((i as u32, *b));
            } else {
                l.always.push(i as u32);
            }
        }

        // Find a matching previous level: check the same volume index first (required for
        // octree RNG-seed identity), then fall back to same-named volumes for BVH reuse.
        let mut matched: Option<(u32, &Level)> = None;
        if let Some(old_li) = prev.search.level_index(v) {
            let old = &prev.search.levels[old_li as usize];
            if boxes_bits_eq(&boxes, &old.boxes) {
                matched = Some((v, old));
            }
        }
        if matched.is_none()
            && let Some(cands) = prev_by_name.get(g.volumes[v as usize].name.as_str())
        {
            for &(old_v, old_li) in cands {
                let old = &prev.search.levels[old_li as usize];
                if boxes_bits_eq(&boxes, &old.boxes) {
                    matched = Some((old_v, old));
                    break;
                }
            }
        }

        let bvh_reused;
        if let Some((_, old)) = matched {
            l.bvh = old.bvh.clone();
            bvh_reused = !finite.is_empty();
        } else {
            l.bvh = Bvh::build(&finite);
            bvh_reused = false;
        }
        l.boxes = boxes;

        let mut grid_reused = false;
        let mut grid_rebuilt = false;
        if mode != GridMode::Off && !finite.is_empty() {
            let can_reuse_grid = matched.is_some_and(|(old_v, old)| {
                old_v == v
                    && g.tolerance.to_bits() == prev.tolerance.to_bits()
                    && (mode == GridMode::Auto || old.grid.is_some())
                    && level_grid_inputs_bits_eq(g, &l, &to_local, prev, old)
            });
            if can_reuse_grid {
                l.grid = matched.unwrap().1.grid.clone();
                grid_reused = true;
            } else {
                l.grid = l.build_grid(g, v, mode, &finite, &to_local);
                grid_rebuilt = true;
            }
        }

        let bvh_rebuilt = !finite.is_empty() && !bvh_reused;
        (l, bvh_reused, grid_reused, bvh_rebuilt || grid_rebuilt)
    }

    /// llevant's `build_grid`, without residual programs.
    fn build_grid(
        &self,
        g: &Geometry,
        v: u32,
        mode: GridMode,
        finite: &[(u32, Aabb)],
        to_local: &[Affine],
    ) -> Option<Octree> {
        if mode == GridMode::Auto && (self.entries.len() as f64) < GRID_MIN_CANDIDATES {
            return None;
        }
        // Sample points the way queries land: inside daughter boxes, seeded by the
        // volume.
        let mut rng = 0x9e3779b97f4a7c15u64 ^ (v as u64).wrapping_mul(0xbf58476d1ce4e5b9);
        let mut next = || {
            rng ^= rng << 13;
            rng ^= rng >> 7;
            rng ^= rng << 17;
            (rng >> 11) as f64 / (1u64 << 53) as f64
        };
        let samples: Vec<Vec3> = (0..GRID_SAMPLES)
            .map(|_| {
                let b = finite[(next() * finite.len() as f64) as usize % finite.len()].1;
                [0, 1, 2].map(|i| b.lo[i] + next() * (b.hi[i] - b.lo[i]))
            })
            .collect();
        let mut bvh_cands = 0usize;
        for &p in &samples {
            self.bvh.query(p, |_| bvh_cands += 1);
        }
        let n = samples.len() as f64;
        if mode == GridMode::Auto && (bvh_cands as f64) < GRID_MIN_CANDIDATES * n {
            return None;
        }
        let root = finite.iter().fold(Aabb::EMPTY, |a, b| a.union(&b.1));
        let mut edges: Vec<f64> = finite
            .iter()
            .map(|(_, b)| {
                (0..3)
                    .map(|a| b.hi[a] - b.lo[a])
                    .fold(f64::INFINITY, f64::min)
            })
            .collect();
        edges.sort_by(f64::total_cmp);
        let params = Params {
            leaf_target: 2,
            min_edge: (edges[edges.len() / 2] / 4.0).max(1e-3),
            max_depth: 24,
            max_words: (GRID_WORDS_PER_CELL * self.entries.len()).clamp(1 << 20, GRID_MAX_WORDS),
            min_gain: if mode == GridMode::Always { 1.0 } else { 0.75 },
        };
        let tol = g.tolerance;
        // Whether daughter `i` may hold a point of box `b` (in the volume's frame):
        // false only where brute force would find it outside at every point of `b`.
        let keep = |i: u32, b: &Aabb| {
            let e = &self.entries[i as usize];
            let info = &g.solids[e.solid as usize];
            let lb = b.transformed(&to_local[i as usize]);
            if !info.bbox.overlaps(&lb) {
                return false;
            }
            if info.unsupported.is_some() {
                return true;
            }
            let code = &g.code[info.code.start as usize..info.code.end as usize];
            let v = expr::eval_box(code, &lb, &[], &mut |s, want_pos| match (
                g.shapes[s as usize].side_over(&lb, tol),
                want_pos,
            ) {
                (Side::On, _) => Tri::Unknown,
                (Side::Pos, true) | (Side::Neg, false) => Tri::True,
                _ => Tri::False,
            });
            v != Tri::False
        };
        // Every entry with a box: those with infinite ones are kept where they may
        // hold points too.
        let cands: Vec<u32> = (0..self.entries.len() as u32)
            .filter(|&i| !self.boxes[i as usize].is_empty())
            .collect();
        let tree = Octree::build(root, &cands, keep, &params);
        if mode == GridMode::Auto {
            let mut grid_cands = 0usize;
            for &p in &samples {
                match tree.leaf(p) {
                    Some(l) => {
                        grid_cands += l
                            .iter()
                            .filter(|&&i| self.boxes[i as usize].contains(p))
                            .count()
                    }
                    None => self.bvh.query(p, |_| grid_cands += 1),
                }
            }
            if grid_cands as f64 > 0.5 * bvh_cands as f64 {
                return None;
            }
        }
        Some(tree)
    }

    /// The level's octree, if it has one.
    pub fn octree(&self) -> Option<&Octree> {
        self.grid.as_ref()
    }

    pub(crate) fn chain(&self, e: &Entry) -> &[u32] {
        &self.chains[e.start as usize..(e.start + e.len) as usize]
    }

    /// Number of daughters, assemblies opened.
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }
}

/// Open assemblies below `v`, whose frame `t` maps the level's frame to.
#[allow(clippy::too_many_arguments)]
fn flatten(
    g: &Geometry,
    v: u32,
    t: &Affine,
    many: bool,
    depth: u32,
    chain: &mut Vec<u32>,
    l: &mut Level,
    boxes: &mut Vec<Aabb>,
    to_local: &mut Vec<Affine>,
) {
    if depth as usize > MAX_DEPTH {
        l.nest = MAX_DEPTH as u32 + 1;
        return;
    }
    l.nest = l.nest.max(depth);
    let first = g.first_placement(v);
    for (k, pl) in g.placements_of(v).iter().enumerate() {
        let t2 = pl.transform.compose(t);
        let m = many || pl.many;
        chain.push(first + k as u32);
        match g.volumes[pl.volume as usize].kind {
            VolumeKind::Assembly => {
                flatten(g, pl.volume, &t2, m, depth + 1, chain, l, boxes, to_local)
            }
            VolumeKind::Solid { solid, .. } => {
                l.entries.push(Entry {
                    start: l.chains.len() as u32,
                    len: chain.len() as u32,
                    solid,
                    many: m,
                });
                l.chains.extend_from_slice(chain);
                boxes.push(g.solids[solid as usize].bbox.transformed(&t2.inverse()));
                to_local.push(t2);
            }
        }
        chain.pop();
    }
}

/// The levels of a geometry.
#[derive(Clone, Debug, Default, serde::Serialize, serde::Deserialize)]
pub struct Search {
    pub(crate) levels: Vec<Level>,
    /// Index in `levels` per volume; [`NONE`] for assemblies other than the world.
    pub(crate) of_volume: Vec<u32>,
}

/// Counts of what [`Search::rebuild`] reused from a previous geometry vs rebuilt.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct RebuildStats {
    pub levels_total: usize,
    pub bvh_reused: usize,
    pub grid_reused: usize,
    pub levels_rebuilt: usize,
}

impl Search {
    /// Build the levels, in parallel.
    pub fn build(g: &Geometry, mode: GridMode) -> Search {
        let (of_volume, todo) = Self::plan_levels(g);
        // Largest first, so the long octree builds start early.
        let mut order: Vec<usize> = (0..todo.len()).collect();
        order.sort_by_key(|&i| std::cmp::Reverse(g.placements_of(todo[i]).len()));
        let built: Vec<(usize, Level)> = order
            .par_iter()
            .map(|&i| (i, Level::build(g, todo[i], mode)))
            .collect();
        let mut levels: Vec<Level> = (0..todo.len()).map(|_| Level::default()).collect();
        for (i, l) in built {
            levels[i] = l;
        }
        Search { levels, of_volume }
    }

    /// Rebuild the levels against `prev`, reusing unchanged BVHs and octrees while
    /// producing a [`Search`] byte-identical to [`Search::build`] (design.md §8.4).
    pub fn rebuild(g: &Geometry, prev: &Geometry, mode: GridMode) -> (Search, RebuildStats) {
        let (of_volume, todo) = Self::plan_levels(g);
        let mut prev_by_name: HashMap<&str, Vec<(u32, u32)>> = HashMap::new();
        for (pv, pvol) in prev.volumes.iter().enumerate() {
            if let Some(li) = prev.search.level_index(pv as u32) {
                prev_by_name
                    .entry(pvol.name.as_str())
                    .or_default()
                    .push((pv as u32, li));
            }
        }
        let mut order: Vec<usize> = (0..todo.len()).collect();
        order.sort_by_key(|&i| std::cmp::Reverse(g.placements_of(todo[i]).len()));
        let built: Vec<(usize, Level, bool, bool, bool)> = order
            .par_iter()
            .map(|&i| {
                let v = todo[i];
                let (lvl, bvh_reused, grid_reused, rebuilt) =
                    Level::rebuild(g, v, prev, &prev_by_name, mode);
                (i, lvl, bvh_reused, grid_reused, rebuilt)
            })
            .collect();
        let mut levels: Vec<Level> = (0..todo.len()).map(|_| Level::default()).collect();
        let mut stats = RebuildStats {
            levels_total: todo.len(),
            ..Default::default()
        };
        for (i, l, bvh_reused, grid_reused, rebuilt) in built {
            levels[i] = l;
            if bvh_reused {
                stats.bvh_reused += 1;
            }
            if grid_reused {
                stats.grid_reused += 1;
            }
            if rebuilt {
                stats.levels_rebuilt += 1;
            }
        }
        (Search { levels, of_volume }, stats)
    }

    fn plan_levels(g: &Geometry) -> (Vec<u32>, Vec<u32>) {
        let mut keys: HashMap<(u32, u32), u32> = HashMap::new();
        let mut of_volume = vec![NONE; g.volumes.len()];
        let mut todo = Vec::new();
        for (v, vol) in g.volumes.iter().enumerate() {
            if matches!(vol.kind, VolumeKind::Assembly) && v as u32 != g.world {
                continue;
            }
            let next = todo.len() as u32;
            of_volume[v] = *keys
                .entry((vol.placements.start, vol.placements.end))
                .or_insert_with(|| {
                    todo.push(v as u32);
                    next
                });
        }
        (of_volume, todo)
    }

    pub fn levels(&self) -> &[Level] {
        &self.levels
    }

    /// The index in [`Search::levels`] of volume `v`'s level; `None` for an assembly
    /// that is not the world.
    pub fn level_index(&self, v: u32) -> Option<u32> {
        self.of_volume
            .get(v as usize)
            .copied()
            .filter(|&i| i != NONE)
    }

    /// The level of volume `v`; `None` for an assembly that is not the world.
    pub fn level_of(&self, v: u32) -> Option<&Level> {
        match self.of_volume.get(v as usize) {
            Some(&i) if i != NONE => Some(&self.levels[i as usize]),
            _ => None,
        }
    }
}

/// Labels of a batch of points: one id per point, into `labels`.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Locations {
    pub ids: Vec<u32>,
    pub labels: Vec<Label>,
}

impl Locations {
    pub fn label(&self, i: usize) -> &Label {
        &self.labels[self.ids[i] as usize]
    }
}

/// What the daughters of one level say about a point.
#[derive(Default)]
struct Found {
    only: Vec<(u32, Vec3)>,
    many: Vec<(u32, Vec3)>,
    surface: Vec<u32>,
    unsupported: Vec<u32>,
}

impl Found {
    fn clear(&mut self) {
        self.only.clear();
        self.many.clear();
        self.surface.clear();
        self.unsupported.clear();
    }
}

/// Per-thread buffers.
#[derive(Default)]
struct Scratch {
    /// Per depth, grown as deep as points go.
    found: Vec<Found>,
    candidates: Vec<u32>,
    key: Vec<u32>,
}

impl Geometry {
    /// Locate points given in the world frame. Results are identical for any number of
    /// threads: label ids are numbered by first occurrence in point order.
    pub fn locate(&self, points: &[Vec3]) -> Locations {
        self.locate_to(points, Depth::All)
    }

    /// [`Geometry::locate`] down to `depth`: each label is the full one at that level
    /// ([`Label::at_level`]), levels below are not searched.
    pub fn locate_to(&self, points: &[Vec3], depth: Depth) -> Locations {
        let cut = depth.cut();
        let chunks: Vec<intern::Chunk> = points
            .par_chunks(CHUNK)
            .map_init(Scratch::default, |s, chunk| {
                let mut out = intern::Chunk::default();
                for &p in chunk {
                    let l = self.locate_with(p, s, cut);
                    encode(&l, &mut s.key);
                    out.push(&s.key);
                }
                out
            })
            .collect();
        let (ids, keys) = intern::merge(&chunks);
        let labels = keys.par_iter().map(|k| decode(k)).collect();
        Locations { ids, labels }
    }

    /// Locate one point, on the calling thread.
    pub fn locate_point(&self, p: Vec3) -> Label {
        self.locate_with(p, &mut Scratch::default(), usize::MAX)
    }

    fn locate_with(&self, p: Vec3, s: &mut Scratch, cut: usize) -> Label {
        let mut path = Vec::new();
        match self.volumes[self.world as usize].kind {
            VolumeKind::Solid { solid, .. } => match self.contains(solid, p) {
                Contains::Outside => label(Status::Outside, path, vec![]),
                Contains::Surface => label(Status::OnSurface, path, vec![]),
                Contains::Unsupported => label(Status::Unsupported, path, vec![]),
                Contains::Inside => self.descend(self.world, p, 0, &mut path, true, cut, s),
            },
            VolumeKind::Assembly => self.descend(self.world, p, 0, &mut path, false, cut, s),
        }
    }

    /// `q` is in volume `v` (in its frame) at the end of `path`, as in
    /// [`crate::reference`].
    #[allow(clippy::too_many_arguments)]
    fn descend(
        &self,
        v: u32,
        q: Vec3,
        depth: usize,
        path: &mut Vec<u32>,
        bounded: bool,
        cut: usize,
        s: &mut Scratch,
    ) -> Label {
        if depth > MAX_DEPTH {
            return label(Status::TooDeep, path.clone(), vec![]);
        }
        let lvl = self
            .search
            .level_of(v)
            .expect("a volume that holds points has a level");
        if depth + lvl.nest as usize > MAX_DEPTH {
            return label(Status::TooDeep, path.clone(), vec![]);
        }
        if s.found.len() <= depth {
            s.found.resize_with(depth + 1, Found::default);
        }
        let mut f = std::mem::take(&mut s.found[depth]);
        f.clear();
        s.candidates.clear();
        match lvl.grid.as_ref().and_then(|t| t.leaf(q)) {
            // In entry order already.
            Some(leaf) => s.candidates.extend(
                leaf.iter()
                    .copied()
                    .filter(|&i| lvl.boxes[i as usize].contains(q)),
            ),
            None => {
                lvl.bvh.query(q, |i| s.candidates.push(i));
                s.candidates.extend_from_slice(&lvl.always);
                s.candidates.sort_unstable();
            }
        }
        for &i in &s.candidates {
            let e = &lvl.entries[i as usize];
            let mut ql = q;
            for &p in lvl.chain(e) {
                ql = self.placements[p as usize].transform.apply(ql);
            }
            match self.contains(e.solid, ql) {
                Contains::Inside if e.many => f.many.push((i, ql)),
                Contains::Inside => f.only.push((i, ql)),
                Contains::Surface => f.surface.push(i),
                Contains::Unsupported => f.unsupported.push(i),
                Contains::Outside => {}
            }
        }
        let chains = |v: &[u32]| {
            v.iter()
                .map(|&i| lvl.chain(&lvl.entries[i as usize]).to_vec())
                .collect()
        };
        let out = if f.only.len() > 1 {
            let inv = f
                .only
                .iter()
                .map(|c| lvl.chain(&lvl.entries[c.0 as usize]).to_vec())
                .collect();
            label(Status::Overlap, path.clone(), inv)
        } else if let Some(&(i, ql)) = f.only.first() {
            self.enter(lvl.chain(&lvl.entries[i as usize]), ql, depth, path, cut, s)
        } else if !f.many.is_empty() {
            // The deepest full path wins, the first defined on a tie; then it is cut.
            let mut best: Option<Label> = None;
            for &(i, ql) in &f.many {
                let l = self.enter(
                    lvl.chain(&lvl.entries[i as usize]),
                    ql,
                    depth,
                    &mut path.clone(),
                    usize::MAX,
                    s,
                );
                if best.as_ref().is_none_or(|b| l.path.len() > b.path.len()) {
                    best = Some(l);
                }
            }
            let best = best.unwrap();
            match cut_len(self, &best.path, cut) {
                None => best,
                Some(k) => label(Status::Inside, best.path[..k].to_vec(), vec![]),
            }
        } else if !f.unsupported.is_empty() {
            label(Status::Unsupported, path.clone(), chains(&f.unsupported))
        } else if !f.surface.is_empty() {
            label(Status::OnSurface, path.clone(), chains(&f.surface))
        } else if bounded {
            label(Status::Inside, path.clone(), vec![])
        } else {
            label(Status::Outside, vec![], vec![])
        };
        s.found[depth] = f;
        out
    }

    fn enter(
        &self,
        chain: &[u32],
        q: Vec3,
        depth: usize,
        path: &mut Vec<u32>,
        cut: usize,
        s: &mut Scratch,
    ) -> Label {
        path.extend_from_slice(chain);
        if path.len() >= cut {
            return label(Status::Inside, path.clone(), vec![]);
        }
        let v = self.placements[*chain.last().unwrap() as usize].volume;
        self.descend(v, q, depth + chain.len(), path, true, cut, s)
    }
}

pub(crate) fn label(status: Status, path: Vec<u32>, mut involved: Vec<Vec<u32>>) -> Label {
    involved.sort_unstable();
    involved.dedup();
    Label {
        status,
        path,
        involved,
    }
}

pub(crate) const STATUSES: [Status; 6] = [
    Status::Inside,
    Status::Overlap,
    Status::OnSurface,
    Status::Outside,
    Status::Unsupported,
    Status::TooDeep,
];

/// `[status, path length, path…, chains, (length, chain…)*]`.
pub(crate) fn encode(l: &Label, key: &mut Vec<u32>) {
    key.clear();
    key.push(STATUSES.iter().position(|&s| s == l.status).unwrap() as u32);
    key.push(l.path.len() as u32);
    key.extend_from_slice(&l.path);
    key.push(l.involved.len() as u32);
    for c in &l.involved {
        key.push(c.len() as u32);
        key.extend_from_slice(c);
    }
}

pub(crate) fn decode(k: &[u32]) -> Label {
    let status = STATUSES[k[0] as usize];
    let n = k[1] as usize;
    let path = k[2..2 + n].to_vec();
    let mut i = 2 + n;
    let m = k[i] as usize;
    i += 1;
    let mut involved = Vec::with_capacity(m);
    for _ in 0..m {
        let len = k[i] as usize;
        involved.push(k[i + 1..i + 1 + len].to_vec());
        i += 1 + len;
    }
    Label {
        status,
        path,
        involved,
    }
}

#[inline]
fn vec3_bits_eq(a: Vec3, b: Vec3) -> bool {
    a[0].to_bits() == b[0].to_bits()
        && a[1].to_bits() == b[1].to_bits()
        && a[2].to_bits() == b[2].to_bits()
}

#[inline]
fn aabb_bits_eq(a: &Aabb, b: &Aabb) -> bool {
    vec3_bits_eq(a.lo, b.lo) && vec3_bits_eq(a.hi, b.hi)
}

fn boxes_bits_eq(a: &[Aabb], b: &[Aabb]) -> bool {
    a.len() == b.len() && a.iter().zip(b).all(|(x, y)| aabb_bits_eq(x, y))
}

fn affine_bits_eq(a: &Affine, b: &Affine) -> bool {
    if a.kind() != b.kind() || !vec3_bits_eq(a.disp(), b.disp()) {
        return false;
    }
    let (al, bl) = (a.lin(), b.lin());
    (0..3).all(|i| vec3_bits_eq(al[i], bl[i]))
}

fn quadric_bits_eq(a: &Quadric, b: &Quadric) -> bool {
    vec3_bits_eq(a.origin, b.origin)
        && vec3_bits_eq(a.b, b.b)
        && a.c.to_bits() == b.c.to_bits()
        && (0..6).all(|i| a.a[i].to_bits() == b.a[i].to_bits())
}

fn shape_bits_eq(a: &Shape, b: &Shape) -> bool {
    match (a, b) {
        (Shape::Plane { n: n1, d: d1 }, Shape::Plane { n: n2, d: d2 }) => {
            vec3_bits_eq(*n1, *n2) && d1.to_bits() == d2.to_bits()
        }
        (Shape::Quadric(q1), Shape::Quadric(q2)) => quadric_bits_eq(q1, q2),
        (Shape::Cone(c1), Shape::Cone(c2)) => {
            quadric_bits_eq(&c1.q, &c2.q)
                && vec3_bits_eq(c1.apex, c2.apex)
                && vec3_bits_eq(c1.axis, c2.axis)
        }
        (Shape::Torus(t1), Shape::Torus(t2)) => {
            t1.axis == t2.axis
                && t1.a.to_bits() == t2.a.to_bits()
                && t1.b.to_bits() == t2.b.to_bits()
                && t1.c.to_bits() == t2.c.to_bits()
                && affine_bits_eq(&t1.frame, &t2.frame)
        }
        _ => false,
    }
}

/// Whether solid `s1` in `g` and solid `s2` in `prev` have bit-identical bbox,
/// supportedness, program structure, and referenced shapes.
fn solid_program_bits_eq(g: &Geometry, s1: u32, prev: &Geometry, s2: u32) -> bool {
    let i1 = &g.solids[s1 as usize];
    let i2 = &prev.solids[s2 as usize];
    if !aabb_bits_eq(&i1.bbox, &i2.bbox) || i1.unsupported.is_some() != i2.unsupported.is_some() {
        return false;
    }
    if i1.unsupported.is_some() {
        return true;
    }
    let c1 = &g.code[i1.code.start as usize..i1.code.end as usize];
    let c2 = &prev.code[i2.code.start as usize..i2.code.end as usize];
    if c1.len() != c2.len() {
        return false;
    }
    let mut k = 0;
    while k < c1.len() {
        let (w1, w2) = (c1[k], c2[k]);
        if (w1 & expr::NODE) != 0 {
            if w1 != w2 || c1.get(k + 1) != c2.get(k + 1) {
                return false;
            }
            k += 2;
        } else {
            if (w2 & expr::NODE) != 0 || (w1 & expr::POS) != (w2 & expr::POS) {
                return false;
            }
            let sh1 = &g.shapes[(w1 & expr::MASK) as usize];
            let sh2 = &prev.shapes[(w2 & expr::MASK) as usize];
            if !shape_bits_eq(sh1, sh2) {
                return false;
            }
            k += 1;
        }
    }
    true
}

/// Whether every input to `Level::build_grid` (beyond `v`, `tolerance`, and `boxes`,
/// which the caller already checked) matches `prev`'s `old` level bit-for-bit.
fn level_grid_inputs_bits_eq(
    g: &Geometry,
    l: &Level,
    to_local: &[Affine],
    prev: &Geometry,
    old: &Level,
) -> bool {
    if l.entries.len() != old.entries.len() {
        return false;
    }
    let mut solid_cache: HashMap<(u32, u32), bool> = HashMap::new();
    for (i, (e, old_e)) in l.entries.iter().zip(&old.entries).enumerate() {
        let mut prev_t = Affine::IDENTITY;
        for &p in old.chain(old_e) {
            prev_t = prev.placements[p as usize].transform.compose(&prev_t);
        }
        if !affine_bits_eq(&to_local[i], &prev_t) {
            return false;
        }
        let same_solid = *solid_cache
            .entry((e.solid, old_e.solid))
            .or_insert_with(|| solid_program_bits_eq(g, e.solid, prev, old_e.solid));
        if !same_solid {
            return false;
        }
    }
    true
}

#[cfg(test)]
mod tests;
