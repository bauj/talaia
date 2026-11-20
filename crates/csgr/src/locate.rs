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
use crate::geometry::{Contains, Geometry, VolumeKind};
use crate::intern;
use crate::reference::{Label, MAX_DEPTH, Status};
use crate::transform::Affine;
use crate::vec3::Vec3;

const NONE: u32 = u32::MAX;
/// Points per chunk of a batch (llevant's value).
const CHUNK: usize = 2048;

/// A daughter of a level: a solid reached through a chain of placements.
#[derive(Clone, Copy, Debug)]
struct Entry {
    /// Its chain in [`Level::chains`].
    start: u32,
    len: u32,
    solid: u32,
    /// The chain holds a MANY placement.
    many: bool,
}

/// The daughters of a volume, assemblies opened, and their search structure.
#[derive(Clone, Debug, Default)]
pub struct Level {
    entries: Vec<Entry>,
    chains: Vec<u32>,
    bvh: Bvh,
    /// Entries whose box is not finite.
    always: Vec<u32>,
    /// The longest chain of assemblies below the volume; more than [`MAX_DEPTH`] for a
    /// cycle of assemblies. Brute force gives up at the same depths.
    nest: u32,
}

impl Level {
    fn build(g: &Geometry, v: u32) -> Level {
        let mut l = Level::default();
        let mut boxes = Vec::new();
        flatten(
            g,
            v,
            &Affine::IDENTITY,
            false,
            0,
            &mut Vec::new(),
            &mut l,
            &mut boxes,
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
        l
    }

    fn chain(&self, e: &Entry) -> &[u32] {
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
            VolumeKind::Assembly => flatten(g, pl.volume, &t2, m, depth + 1, chain, l, boxes),
            VolumeKind::Solid { solid, .. } => {
                l.entries.push(Entry {
                    start: l.chains.len() as u32,
                    len: chain.len() as u32,
                    solid,
                    many: m,
                });
                l.chains.extend_from_slice(chain);
                boxes.push(g.solids[solid as usize].bbox.transformed(&t2.inverse()));
            }
        }
        chain.pop();
    }
}

/// The levels of a geometry.
#[derive(Clone, Debug, Default)]
pub struct Search {
    levels: Vec<Level>,
    /// Index in `levels` per volume; [`NONE`] for assemblies other than the world.
    of_volume: Vec<u32>,
}

impl Search {
    /// Build the levels, in parallel.
    pub fn build(g: &Geometry) -> Search {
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
        let levels = todo.par_iter().map(|&v| Level::build(g, v)).collect();
        Search { levels, of_volume }
    }

    pub fn levels(&self) -> &[Level] {
        &self.levels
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
        let chunks: Vec<intern::Chunk> = points
            .par_chunks(CHUNK)
            .map_init(Scratch::default, |s, chunk| {
                let mut out = intern::Chunk::default();
                for &p in chunk {
                    let l = self.locate_with(p, s);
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
        self.locate_with(p, &mut Scratch::default())
    }

    fn locate_with(&self, p: Vec3, s: &mut Scratch) -> Label {
        let mut path = Vec::new();
        match self.volumes[self.world as usize].kind {
            VolumeKind::Solid { solid, .. } => match self.contains(solid, p) {
                Contains::Outside => label(Status::Outside, path, vec![]),
                Contains::Surface => label(Status::OnSurface, path, vec![]),
                Contains::Unsupported => label(Status::Unsupported, path, vec![]),
                Contains::Inside => self.descend(self.world, p, 0, &mut path, true, s),
            },
            VolumeKind::Assembly => self.descend(self.world, p, 0, &mut path, false, s),
        }
    }

    /// `q` is in volume `v` (in its frame) at the end of `path`, as in
    /// [`crate::reference`].
    fn descend(
        &self,
        v: u32,
        q: Vec3,
        depth: usize,
        path: &mut Vec<u32>,
        bounded: bool,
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
        lvl.bvh.query(q, |i| s.candidates.push(i));
        s.candidates.extend_from_slice(&lvl.always);
        s.candidates.sort_unstable();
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
            self.enter(lvl.chain(&lvl.entries[i as usize]), ql, depth, path, s)
        } else if !f.many.is_empty() {
            // The deepest path wins, the first defined on a tie.
            let mut best: Option<Label> = None;
            for &(i, ql) in &f.many {
                let l = self.enter(
                    lvl.chain(&lvl.entries[i as usize]),
                    ql,
                    depth,
                    &mut path.clone(),
                    s,
                );
                if best.as_ref().is_none_or(|b| l.path.len() > b.path.len()) {
                    best = Some(l);
                }
            }
            best.unwrap()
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
        s: &mut Scratch,
    ) -> Label {
        path.extend_from_slice(chain);
        let v = self.placements[*chain.last().unwrap() as usize].volume;
        self.descend(v, q, depth + chain.len(), path, true, s)
    }
}

fn label(status: Status, path: Vec<u32>, mut involved: Vec<Vec<u32>>) -> Label {
    involved.sort_unstable();
    involved.dedup();
    Label {
        status,
        path,
        involved,
    }
}

const STATUSES: [Status; 6] = [
    Status::Inside,
    Status::Overlap,
    Status::OnSurface,
    Status::Outside,
    Status::Unsupported,
    Status::TooDeep,
];

/// `[status, path length, path…, chains, (length, chain…)*]`.
fn encode(l: &Label, key: &mut Vec<u32>) {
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

fn decode(k: &[u32]) -> Label {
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

#[cfg(test)]
mod tests;
