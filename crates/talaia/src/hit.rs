//! First hits: where each ray first meets something visible, for 3D views (design.md,
//! section 7, and section 12, milestone 5). After llevant's `hit.rs`.
//!
//! A ray is traced in windows of doubling length, each with
//! [`Geometry::trace_to`]'s tracer at the visibility's level, until a window holds a
//! visible segment: the hit is where that segment starts. A window's trace stops after
//! its first visible segment (inside a MANY stretch, once the deepest part is chosen),
//! so the hit is the first visible segment `trace` gives (up to the tolerance where a
//! crossing falls next to a window's end, which windows overlapping by
//! [`WINDOW_OVERLAP`] keep away from the hit). The windows start where the ray enters
//! the world's box ([`Geometry::world_span`]), not at its start: an eye far away would
//! otherwise reach the geometry only in a long window, traced whole.

use std::collections::HashMap;

use rayon::prelude::*;

use crate::bbox::Aabb;
use crate::geometry::{Geometry, Material, VolumeKind};
use crate::locate::{STATUSES, decode};
use crate::reference::{Depth, Label, MAX_DEPTH, Status, path_transform};
use crate::surface::Side;
use crate::trace::{Line, NO_SURFACE, StopAt, Tracer, check_lines, chunk_len};
use crate::vec3::{Vec3, dot, norm, scale};
use crate::view::Camera;

/// The first window's length, mm (llevant's 16 cm).
pub const FIRST_WINDOW: f64 = 160.0;

/// How far each window starts before the previous one's end, mm, so that a surface at a
/// window's end is crossed inside the next window rather than at its start.
pub const WINDOW_OVERLAP: f64 = 1.0;

/// Label id of a ray that hits nothing.
pub const NO_HIT: u32 = u32::MAX;

/// Volume index of a [`Ghost`] when the ray crossed no ghost boundary.
pub const NO_VOLUME: u32 = u32::MAX;

/// The ghost boundaries a ray crossed before its hit (or all of them, when it hits
/// nothing): how many, and the first one. After llevant's `Ghost`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Ghost {
    /// Boundaries crossed; crossings within the tolerance of each other count once.
    pub count: u32,
    /// The ghost volume (index into [`Geometry::volumes`]) the ray enters or leaves at
    /// the first boundary, or [`NO_VOLUME`].
    pub volume: u32,
    /// Where along the ray the first boundary is (`INFINITY` without one).
    pub t: f64,
    /// Unit normal there in the world frame, facing the ray.
    pub normal: Vec3,
}

impl Default for Ghost {
    fn default() -> Ghost {
        Ghost {
            count: 0,
            volume: NO_VOLUME,
            t: f64::INFINITY,
            normal: [0.0; 3],
        }
    }
}

impl Ghost {
    /// This ray's ghosts followed by those of a later part of it (across cutaway parts).
    pub fn then(self, later: Ghost) -> Ghost {
        Ghost {
            count: self.count + later.count,
            ..if self.count > 0 { self } else { later }
        }
    }
}

/// Which instances a view draws, by path (placements from the world down; empty for the
/// world itself). Called for every segment a ray meets before its hit.
pub type InstanceFilter<'a> = dyn Fn(&[u32]) -> bool + Sync + 'a;

/// What a 3D view shows.
///
/// A segment inside a volume's own material is visible when that volume is drawn
/// (`drawn`, per volume) and `instances` draws its instance. Hiding a volume leaves its
/// daughters drawn; to hide them too, the filter hides the instances below it (a rule's
/// `in`). The world's own material is never drawn.
///
/// Overlaps, unsupported solids and too-deep nesting are visible with `problems`,
/// whatever is hidden, as in llevant: a ray stops there (design.md, section 6). With
/// `problems_of`, only those where it holds for a daughter involved (for too-deep
/// nesting, the instance its path ends at): the problems of what a view isolates, not
/// every one elsewhere. On-surface stretches never show.
///
/// With `level`, rays are traced down to that level only ([`Depth::Level`]): a volume
/// at the level is drawn solid whatever its material, and nothing below it is seen.
/// Volumes above it show as `drawn` says.
pub struct Visibility<'a> {
    /// By volume index ([`Geometry::volumes`]): whether its own material is drawn.
    pub drawn: Vec<bool>,
    /// Instances drawn; `None` for all.
    pub instances: Option<&'a InstanceFilter<'a>>,
    pub problems: bool,
    /// Instances whose problems show; `None` for all.
    pub problems_of: Option<&'a InstanceFilter<'a>>,
    pub level: Option<u32>,
    /// By volume index ([`Geometry::volumes`]), or empty for no ghosts: volumes drawn as
    /// semi-transparent shells over what lies behind them (rays pass through them).
    pub ghosts: Vec<bool>,
}

impl std::fmt::Debug for Visibility<'_> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Visibility")
            .field("drawn", &self.drawn)
            .field("instances", &self.instances.map(|_| "filter"))
            .field("problems", &self.problems)
            .field("problems_of", &self.problems_of.map(|_| "filter"))
            .field("level", &self.level)
            .field("ghosts", &self.ghosts)
            .finish()
    }
}

/// The NIST materials Geant4 tabulates as gases, which GDML files name without a
/// density.
const NIST_GASES: &[&str] = &[
    "G4_AIR",
    "G4_Galactic",
    "G4_H",
    "G4_He",
    "G4_N",
    "G4_O",
    "G4_F",
    "G4_Ne",
    "G4_Cl",
    "G4_Ar",
    "G4_Kr",
    "G4_Xe",
    "G4_Rn",
    "G4_CARBON_DIOXIDE",
    "G4_METHANE",
    "G4_PROPANE",
    "G4_BUTANE",
    "G4_ETHYLENE",
    "G4_ACETYLENE",
];

/// Densities below this (g/cm³) are air and vacuum, see-through by default.
pub const GAS_DENSITY: f64 = 0.01;

/// Whether `m` is air or vacuum (design.md, section 12, milestone 5): a known density
/// under [`GAS_DENSITY`], or without one a NIST gas's name.
pub fn is_gas(m: &Material) -> bool {
    match m.density {
        Some(d) => d < GAS_DENSITY,
        None => NIST_GASES.contains(&m.name.as_str()),
    }
}

impl<'a> Visibility<'a> {
    /// Every volume with its own material drawn but the world, problems shown.
    pub fn all(g: &Geometry) -> Visibility<'a> {
        let mut drawn: Vec<bool> = g
            .volumes
            .iter()
            .map(|v| matches!(v.kind, VolumeKind::Solid { .. }))
            .collect();
        drawn[g.world as usize] = false;
        Visibility {
            drawn,
            instances: None,
            problems: true,
            problems_of: None,
            level: None,
            ghosts: Vec::new(),
        }
    }

    /// [`Visibility::all`] with air and vacuum ([`is_gas`]) see-through: the default
    /// view.
    pub fn solid(g: &Geometry) -> Visibility<'a> {
        let mut vis = Visibility::all(g);
        for (i, v) in g.volumes.iter().enumerate() {
            if let VolumeKind::Solid { material, .. } = v.kind
                && is_gas(&g.materials[material as usize])
            {
                vis.drawn[i] = false;
            }
        }
        vis
    }

    fn depth(&self) -> Depth {
        self.level.map_or(Depth::All, Depth::Level)
    }

    fn draws(&self, path: &[u32]) -> bool {
        self.instances.is_none_or(|f| f(path))
    }

    fn problem_of(&self, path: &[u32]) -> bool {
        self.problems_of.is_none_or(|f| f(path))
    }

    /// Whether volume `v` (index into [`Geometry::volumes`]) is a ghost.
    #[inline]
    pub fn is_ghost(&self, v: u32) -> bool {
        self.ghosts.get(v as usize).copied().unwrap_or(false)
    }

    /// Whether any volume is a ghost.
    pub fn has_ghosts(&self) -> bool {
        self.ghosts.iter().any(|&g| g)
    }

    /// Innermost ghost volume on the encoded label `key`'s placement path, or [`NO_VOLUME`].
    fn innermost_ghost(&self, g: &Geometry, key: &[u32]) -> u32 {
        let status = STATUSES[key[0] as usize];
        if status == Status::Outside {
            return NO_VOLUME;
        }
        let n = key[1] as usize;
        let path = &key[2..2 + n];
        for &p in path.iter().rev() {
            let v = g.placements[p as usize].volume;
            if self.is_ghost(v) {
                return v;
            }
        }
        NO_VOLUME
    }

    /// Whether the segment of encoded label `key` is visible.
    fn shows(&self, g: &Geometry, key: &[u32], scratch: &mut Vec<u32>) -> bool {
        let status = STATUSES[key[0] as usize];
        let n = key[1] as usize;
        let path = &key[2..2 + n];
        match status {
            Status::OnSurface | Status::Outside => false,
            Status::Inside => {
                let v = path
                    .last()
                    .map_or(g.world, |&p| g.placements[p as usize].volume);
                if self.is_ghost(v) {
                    return false;
                }
                let at_level = self.level.is_some_and(|l| n == l as usize + 1);
                (at_level || self.drawn[v as usize]) && self.draws(path)
            }
            Status::TooDeep => self.problems && self.problem_of(path),
            Status::Overlap | Status::Unsupported => {
                if !self.problems {
                    return false;
                }
                if self.problems_of.is_none() {
                    return true;
                }
                // Any daughter involved drawn.
                let mut i = 2 + n;
                let m = key[i] as usize;
                i += 1;
                if m == 0 {
                    return self.problem_of(path);
                }
                for _ in 0..m {
                    let len = key[i] as usize;
                    scratch.clear();
                    scratch.extend_from_slice(path);
                    scratch.extend_from_slice(&key[i + 1..i + 1 + len]);
                    if self.problem_of(scratch) {
                        return true;
                    }
                    i += 1 + len;
                }
                false
            }
        }
    }

    fn check(&self, g: &Geometry) -> Result<(), String> {
        if self.drawn.len() != g.volumes.len() {
            return Err(format!(
                "visibility has {} volume flags for a geometry of {} volumes",
                self.drawn.len(),
                g.volumes.len()
            ));
        }
        if !self.ghosts.is_empty() && self.ghosts.len() != g.volumes.len() {
            return Err(format!(
                "visibility has {} ghost flags for a geometry of {} volumes",
                self.ghosts.len(),
                g.volumes.len()
            ));
        }
        Ok(())
    }
}

/// First hits of a batch of rays: per ray, the `t` where it enters its first visible
/// segment (`INFINITY` if none), that segment's label id into `labels` (or
/// [`NO_HIT`]), the surface it enters through ([`NO_SURFACE`] when the ray starts in
/// it), and that surface's unit normal in the world frame, facing the ray (zero without
/// a surface).
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Hits {
    pub t: Vec<f64>,
    pub ids: Vec<u32>,
    pub surface: Vec<u32>,
    pub normal: Vec<Vec3>,
    pub labels: Vec<Label>,
    /// Per ray, the ghost boundaries crossed before the hit; empty when the visibility
    /// has no ghosts.
    pub ghosts: Vec<Ghost>,
}

impl Hits {
    fn with_len(n: usize) -> Hits {
        Hits {
            t: vec![f64::INFINITY; n],
            ids: vec![NO_HIT; n],
            surface: vec![NO_SURFACE; n],
            normal: vec![[0.0; 3]; n],
            labels: Vec::new(),
            ghosts: Vec::new(),
        }
    }

    pub fn len(&self) -> usize {
        self.t.len()
    }

    pub fn is_empty(&self) -> bool {
        self.t.is_empty()
    }

    /// The label of ray `i`'s hit, if it hit.
    pub fn label(&self, i: usize) -> Option<&Label> {
        (self.ids[i] != NO_HIT).then(|| &self.labels[self.ids[i] as usize])
    }
}

/// One ray's hit: `t`, the encoded label, the surface and the normal.
struct Found {
    t: f64,
    key: Vec<u32>,
    surface: u32,
    normal: Vec3,
}

impl Geometry {
    /// First visible hit of each ray (lines in the world frame). Results are identical
    /// for any number of threads. Rays need what [`Geometry::trace`] needs of lines.
    pub fn first_hits(&self, rays: &[Line], vis: &Visibility<'_>) -> Result<Hits, String> {
        vis.check(self)?;
        check_lines(rays)?;
        let depth = vis.depth();
        let has_ghosts = vis.has_ghosts();
        let stop_at = |key: &[u32], scratch: &mut Vec<u32>| vis.shows(self, key, scratch);
        let stop: &StopAt<'_> = &stop_at;
        let parts: Vec<Vec<(Option<Found>, Ghost)>> = rays
            .par_chunks(chunk_len(rays.len()))
            .map_init(
                || {
                    let mut tr = Tracer::new(self, false, depth);
                    tr.stop = Some(stop);
                    (tr, Vec::new(), Vec::new())
                },
                |(tr, segs, scratch), chunk| {
                    chunk
                        .iter()
                        .map(|r| self.first_hit(tr, segs, scratch, r, vis, has_ghosts))
                        .collect()
                },
            )
            .collect();
        let mut out = Hits::with_len(rays.len());
        if has_ghosts {
            out.ghosts = vec![Ghost::default(); rays.len()];
        }
        let mut ids: HashMap<Vec<u32>, u32> = HashMap::new();
        for (i, (f, g)) in parts.into_iter().flatten().enumerate() {
            if has_ghosts {
                out.ghosts[i] = g;
            }
            let Some(f) = f else { continue };
            let next = ids.len() as u32;
            let id = *ids.entry(f.key).or_insert(next);
            out.t[i] = f.t;
            out.ids[i] = id;
            out.surface[i] = f.surface;
            out.normal[i] = f.normal;
        }
        let mut keys: Vec<(u32, Vec<u32>)> = ids.into_iter().map(|(k, i)| (i, k)).collect();
        keys.sort_unstable_by_key(|(i, _)| *i);
        // Ids are numbered by first occurrence along the rays.
        out.labels = keys.iter().map(|(_, k)| decode(k)).collect();
        Ok(out)
    }

    fn first_hit(
        &self,
        tr: &mut Tracer<'_>,
        segs: &mut Vec<crate::trace::Seg>,
        scratch: &mut Vec<u32>,
        r: &Line,
        vis: &Visibility<'_>,
        has_ghosts: bool,
    ) -> (Option<Found>, Ghost) {
        let Some((t_min, t_max)) = self.world_span(r) else {
            return (None, Ghost::default());
        };
        let mut start = t_min;
        let mut done = t_min;
        let mut w = FIRST_WINDOW;
        let mut ghost = Ghost::default();
        let mut ghost_in: Option<u32> = None;
        let mut last_ghost_t = f64::NEG_INFINITY;
        loop {
            let end = (done + w).min(t_max);
            let line = Line {
                t_min: start,
                t_max: end,
                ..*r
            };
            tr.line(&line, segs);
            // The overlap with the window before was seen there already, with the same
            // labels: nothing in it is visible.
            let mut prev: Option<(usize, usize)> = None;
            for s in segs.iter() {
                let key = &tr.keys()[s.key.0..s.key.1];
                if has_ghosts {
                    let status = STATUSES[key[0] as usize];
                    if status != Status::OnSurface && (done == t_min || s.t1 > done) {
                        let cur_g = vis.innermost_ghost(self, key);
                        match ghost_in {
                            None => ghost_in = Some(cur_g),
                            Some(prev_g) if prev_g != cur_g => {
                                if s.t0 > last_ghost_t + self.tolerance
                                    && (done == t_min || s.t0 > done - self.tolerance)
                                {
                                    if ghost.count == 0 {
                                        let vol = if cur_g != NO_VOLUME { cur_g } else { prev_g };
                                        let prev_key = prev.map(|k| &tr.keys()[k.0..k.1]);
                                        let normal = if s.s0 == NO_SURFACE {
                                            [0.0; 3]
                                        } else {
                                            self.hit_normal(r, s.t0, s.s0, key, prev_key)
                                        };
                                        ghost.volume = vol;
                                        ghost.t = s.t0;
                                        ghost.normal = normal;
                                    }
                                    ghost.count += 1;
                                    last_ghost_t = s.t0;
                                }
                                ghost_in = Some(cur_g);
                            }
                            _ => {}
                        }
                    }
                }
                if vis.shows(self, key, scratch) {
                    let prev_key = prev.map(|k| &tr.keys()[k.0..k.1]);
                    let normal = if s.s0 == NO_SURFACE {
                        [0.0; 3]
                    } else {
                        self.hit_normal(r, s.t0, s.s0, key, prev_key)
                    };
                    return (
                        Some(Found {
                            t: s.t0,
                            key: key.to_vec(),
                            surface: s.s0,
                            normal,
                        }),
                        ghost,
                    );
                }
                prev = Some(s.key);
            }
            if end >= t_max {
                return (None, ghost);
            }
            done = end;
            start = (end - WINDOW_OVERLAP).max(t_min);
            w *= 2.0;
        }
    }

    /// The part of `r` within the world's box (for an assembly world, the box of what it
    /// holds), widened by [`WINDOW_OVERLAP`]; `None` when the ray misses the box. Out of
    /// the box the ray is outside the world, which never shows. The whole ray when there
    /// is no finite box, or when an assembly world nests too deep (too-deep nesting
    /// shows all along the ray).
    pub(crate) fn world_span(&self, r: &Line) -> Option<(f64, f64)> {
        let whole = Some((r.t_min, r.t_max));
        let bbox = match self.volumes[self.world as usize].kind {
            VolumeKind::Solid { solid, .. } => self.solids[solid as usize].bbox,
            VolumeKind::Assembly => {
                // An assembly holding nothing shows nothing.
                let lvl = self.search.level_of(self.world)?;
                if !lvl.always.is_empty() || lvl.nest as usize > MAX_DEPTH {
                    return whole;
                }
                lvl.boxes.iter().fold(Aabb::EMPTY, |a, b| a.union(b))
            }
        };
        if bbox.is_empty() {
            return None;
        }
        if !bbox.is_finite() {
            return whole;
        }
        let bbox = Aabb {
            lo: bbox.lo.map(|x| x - WINDOW_OVERLAP),
            hi: bbox.hi.map(|x| x + WINDOW_OVERLAP),
        };
        bbox.ray_range(r.origin, r.dir, r.t_min, r.t_max)
    }

    /// The unit normal of shape `s` at `t` along `r`, in the world frame, facing the
    /// ray: the shape is in the frame of an instance on the path of the segment hit or
    /// of the one before it (or of a daughter involved), the deepest it lies on.
    fn hit_normal(&self, r: &Line, t: f64, s: u32, key: &[u32], prev: Option<&[u32]>) -> Vec3 {
        let p = r.at(t);
        let shape = &self.shapes[s as usize];
        let mut paths: Vec<Vec<u32>> = Vec::new();
        for k in std::iter::once(key).chain(prev) {
            let l = decode(k);
            for c in &l.involved {
                let mut q = l.path.clone();
                q.extend_from_slice(c);
                paths.push(q);
            }
            paths.push(l.path);
        }
        let mut best: Option<Vec3> = None;
        'paths: for path in &paths {
            for n in (0..=path.len()).rev() {
                let t = path_transform(self, &path[..n]);
                let q = t.apply(p);
                let k = norm(t.apply_dir(r.dir));
                if shape.side(q, 2.0 * self.tolerance * k.max(1.0)) == Side::On {
                    let g = t.apply_dir_t(shape.gradient(q));
                    let len = norm(g);
                    if len > 0.0 && len.is_finite() {
                        best = Some(scale(g, 1.0 / len));
                        break 'paths;
                    }
                }
            }
        }
        let n = best.unwrap_or([0.0; 3]);
        if dot(n, r.dir) > 0.0 {
            scale(n, -1.0)
        } else {
            n
        }
    }

    /// Unit surface normal of shape `s` at `p`, in the world frame, using the placement
    /// paths of labels `a` and `b` on either side of the crossing (`dir` is the line
    /// direction for tolerance scaling). Returns `None` if `s` is [`NO_SURFACE`] or no
    /// candidate path places `p` on `s`.
    pub fn crossing_normal(
        &self,
        p: Vec3,
        dir: Vec3,
        s: u32,
        a: &Label,
        b: &Label,
    ) -> Option<Vec3> {
        if s == NO_SURFACE {
            return None;
        }
        let shape = self.shapes.get(s as usize)?;
        let mut paths: Vec<Vec<u32>> = Vec::new();
        for l in [a, b] {
            for c in &l.involved {
                let mut q = l.path.clone();
                q.extend_from_slice(c);
                paths.push(q);
            }
            paths.push(l.path.clone());
        }
        for path in &paths {
            for n in (0..=path.len()).rev() {
                let t = path_transform(self, &path[..n]);
                let q = t.apply(p);
                let k = norm(t.apply_dir(dir));
                if shape.side(q, 2.0 * self.tolerance * k.max(1.0)) == Side::On {
                    let g = t.apply_dir_t(shape.gradient(q));
                    let len = norm(g);
                    if len > 0.0 && len.is_finite() {
                        return Some(scale(g, 1.0 / len));
                    }
                }
            }
        }
        None
    }

    /// First hits of the rays of `pixels` (column, row from the top) of `camera`, `t`
    /// along each ray from [`Camera::origin`]. Only what the camera's cut keeps is seen:
    /// each part of a ray in turn ([`Camera::segments`]) until one hits. A part that
    /// starts on a cut face inside something visible hits there, with the face's normal
    /// (and no surface). Pixels whose ray is cut away entirely hit nothing.
    pub fn pixel_hits(
        &self,
        camera: &Camera,
        pixels: &[(usize, usize)],
        vis: &Visibility<'_>,
    ) -> Result<Hits, String> {
        camera.check()?;
        let segments: Vec<Vec<(Line, Option<Vec3>)>> =
            pixels.iter().map(|&(i, j)| camera.segments(i, j)).collect();
        let n = pixels.len();
        let has_ghosts = vis.has_ghosts();
        let mut out = Hits::with_len(n);
        if has_ghosts {
            out.ghosts = vec![Ghost::default(); n];
        }
        let mut open: Vec<usize> = (0..n).filter(|&p| !segments[p].is_empty()).collect();
        let mut k = 0;
        let mut label_ids: HashMap<Label, u32> = HashMap::new();
        while !open.is_empty() {
            let rays: Vec<Line> = open.iter().map(|&p| segments[p][k].0).collect();
            let h = self.first_hits(&rays, vis)?;
            let mut next = Vec::new();
            for (q, &p) in open.iter().enumerate() {
                if has_ghosts {
                    out.ghosts[p] = out.ghosts[p].then(h.ghosts[q]);
                }
                let Some(label) = h.label(q) else {
                    if k + 1 < segments[p].len() {
                        next.push(p);
                    }
                    continue;
                };
                let id = *label_ids.entry(label.clone()).or_insert_with(|| {
                    out.labels.push(label.clone());
                    (out.labels.len() - 1) as u32
                });
                out.t[p] = h.t[q];
                out.ids[p] = id;
                out.surface[p] = h.surface[q];
                out.normal[p] = h.normal[q];
                let (line, cap) = &segments[p][k];
                if let Some(c) = cap
                    && h.surface[q] == NO_SURFACE
                    && h.t[q] <= line.t_min
                {
                    out.normal[p] = *c;
                }
            }
            open = next;
            k += 1;
        }
        Ok(out)
    }

    /// First hits of every pixel of `camera`, row by row from the top.
    pub fn render(&self, camera: &Camera, vis: &Visibility<'_>) -> Result<Hits, String> {
        let pixels: Vec<(usize, usize)> = (0..camera.height)
            .flat_map(|j| (0..camera.width).map(move |i| (i, j)))
            .collect();
        self.pixel_hits(camera, &pixels, vis)
    }
}

#[cfg(test)]
mod tests;
