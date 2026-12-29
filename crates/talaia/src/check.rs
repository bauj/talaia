//! Checks (design.md, section 7), pass 1: overlaps and protrusions, exact along lines.
//!
//! **Each logical volume is checked once, in its own frame.** Its daughters (assemblies
//! opened) and their transforms are the same in every instance of it, so what is found
//! there is found in every instance; the report says how many instances that is.
//! Volumes that share their daughters and their solid (division cells) are checked once
//! together.
//!
//! In a volume, lines of llevant's lattices ([`crate::lattice`]: probes of parallel
//! lines in random directions, `h` setting the spacing) are traced over the union of the
//! daughters' boxes alone, at that one level: the runs of each daughter's solid and of
//! the volume's own solid, as a trace makes them ([`crate::trace`], snapped together).
//! Along each line, a stretch is
//!
//! - an **overlap** of daughters `a` and `b` where both are inside and neither is placed
//!   MANY (an overlap with a MANY placement is legal: design section 6, rules 2–3);
//! - a **protrusion** of daughter `d` where it is inside (MANY or not) and the volume's
//!   own solid is outside: that part of `d` can never be reached. Protrusions of MANY
//!   daughters are kept apart ([`Check::many`]): TGeoChecker does not check MANY nodes
//!   for extrusion, and old GEANT3 geometries have many of them (22,386 of 27,095
//!   problems on atlas.root; user decision 2026-11-21: listed apart, still counted).
//!
//! Stretches where an unsupported solid decides are left undecided; the volume is listed
//! in [`Check::unsupported`]. Within the tolerance of a surface nothing is reported, so
//! daughters that touch make no problem.
//!
//! Each problem gets, after llevant's volume estimator, its volume (the lengths of its
//! segments times the area per line, per probe; the mean over the probes, and the
//! standard error as sigma), and two measures of how bad it is:
//!
//! - its **depth**: the thickness of the region, twice the radius of the largest ball
//!   found in it, the measure the report threshold applies to. Candidates are the
//!   middles of the problem's segments, measured by their distance to the region's
//!   boundary (the nearer of the two solids' surfaces). A middle's thickness is at most
//!   its segment's length: after the [`DEPTH_GUESSES`] likeliest (segments from one
//!   solid's surface to the other's, by their length along the normals), they are taken
//!   longest first and the search stops once no segment left is longer than the thickest
//!   found ([`DEPTH_CANDIDATES`] at most). A segment across a slab has its middle on the
//!   slab's mid-plane, so a slab's thickness comes out exact.
//! - its **reach**, as TGeoChecker measures overlaps: how far a point of one solid's
//!   surface lies inside the other (or, for a protrusion, the daughter's outside the
//!   volume's solid), measured from the segments' ends that lie on one solid's surface
//!   alone, to the other's surface. Bounds come from the segment (an end is at most its
//!   length from the other solid when the segment ends on it) and from the other's box
//!   (inside it, no farther from its surface than from the box's faces; outside, at
//!   least as far as from the box): the likeliest ends first, then by bound while one
//!   could still reach farther. A thin plate sticking far out has a small depth and a
//!   large reach.
//!
//! Distances to a surface are found by rays in [`DEPTH_RAYS`] directions, then along the
//! normal at the nearest hit while that is shorter: exact for planes, within a few per
//! cent on curves.
//!
//! Problems thinner than the report threshold are counted apart ([`Check::below`]),
//! never mixed with the navigation tolerance (design section 6, "Two thresholds").

use std::collections::HashMap;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicBool, Ordering};

use rayon::prelude::*;

use crate::bbox::Aabb;
use crate::expr;
use crate::geometry::{Contains, Geometry, VolumeKind};
use crate::lattice::{DEFAULT_PROBES, Lattice, VolumeGrid, union_pieces};
use crate::locate::Level;
use crate::reference::{Depth, path_transform};
use crate::trace::{Buf, NO_SURFACE, RunKind, Tracer, level_stretches};
use crate::transform::Affine;
use crate::vec3::{Vec3, add, dot, norm, scale};

/// Default report threshold, mm: problems shallower than this are counted but not
/// reported (user decision 2026-11-20).
pub const REPORT_DEPTH: f64 = 1e-3;

/// Segment middles (and as many segment ends) kept per problem for its depth and reach,
/// at most: the longest segments.
pub const DEPTH_CANDIDATES: usize = 64;

/// Ray directions from each point measured.
pub const DEPTH_RAYS: usize = 128;

/// Lattice lines per task, about.
const BAND_LINES: usize = 4096;

/// Tasks traced before their results are folded.
const WAVE: usize = 4096;

/// Lengths are added as integers in units of 2⁻⁴⁰ mm (exact in any order, so results do
/// not depend on the thread count; llevant adds 2⁻⁶⁴ cm in u128).
const FIXED: f64 = (1u64 << 40) as f64;

/// What a check does.
#[derive(Clone, Debug, PartialEq)]
pub struct CheckOptions {
    /// Line spacing, mm: as many lines as three axis-parallel families this far apart.
    pub h: f64,
    pub probes: usize,
    pub seed: u64,
    /// Report threshold, mm (depth).
    pub min_depth: f64,
    /// Every daughter a candidate on every line, the reference for tests.
    pub brute: bool,
    /// Passes 2 and 3: edges, then finer lines around what they find.
    pub edges: bool,
    /// With the edges: each seed's reach also measured from its stretches of edge
    /// ([`Problem::edge_reach`]), seeds no finer line meets reported as
    /// [`Pass::EdgesAlone`], and a problem reported when its depth **or** its reach is at
    /// least the threshold (task #40, an option until measured).
    pub edge_reach: bool,
}

impl CheckOptions {
    pub fn new(h: f64) -> CheckOptions {
        CheckOptions {
            h,
            probes: DEFAULT_PROBES,
            seed: 1,
            min_depth: REPORT_DEPTH,
            brute: false,
            edges: true,
            edge_reach: false,
        }
    }
}

/// What is wrong, by the daughters' entries in the volume's level (assemblies opened, in
/// definition order).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum ProblemKind {
    /// Daughters `a < b` overlap, both ONLY.
    Overlap { a: u32, b: u32 },
    /// Daughter `d` reaches out of the volume's solid.
    Protrusion { d: u32 },
}

/// The pass that found a problem.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Pass {
    /// The lattices over the daughters' boxes (pass 1).
    Lines,
    /// A solid's edge inside the other (or out of the mother), then finer lines around
    /// it (passes 2 and 3).
    Edges,
    /// A solid's edge inside the other (or out of the mother) that no finer line met
    /// ([`CheckOptions::edge_reach`]): its reach is measured from the edge, its depth and
    /// volume are not (0).
    EdgesAlone,
}

impl Pass {
    pub fn name(self) -> &'static str {
        match self {
            Pass::Lines => "lines",
            Pass::Edges => "edges",
            Pass::EdgesAlone => "edges-alone",
        }
    }
}

/// An edge found inside the other solid (or out of the mother) where no finer line met
/// the problem: smaller than its box can be told apart at ([`UNMET_LINES_ACROSS`]).
#[derive(Clone, Debug, PartialEq)]
pub struct Unmet {
    pub volume: u32,
    pub kind: ProblemKind,
    /// The placements from the volume to each daughter involved, as [`Problem::chains`].
    pub chains: Vec<Vec<u32>>,
    pub many: bool,
    /// The middle of the longest stretch of edge found, in the volume's frame.
    pub point: Vec3,
    /// The longest stretch of edge found, mm.
    pub length: f64,
}

/// One problem of one volume.
#[derive(Clone, Debug, PartialEq)]
pub struct Problem {
    /// The pass that found it.
    pub found_by: Pass,
    /// The volume checked (the first of [`Problem::volumes`]).
    pub volume: u32,
    /// Every volume checked as this one: they share their daughters and solid.
    pub volumes: Vec<u32>,
    pub kind: ProblemKind,
    /// The placements from the volume to each daughter involved (one chain for a
    /// protrusion, two for an overlap), through any assemblies.
    pub chains: Vec<Vec<u32>>,
    /// A protrusion of a daughter placed MANY (its chain holds a MANY placement).
    pub many: bool,
    /// The region's thickness, mm.
    pub depth: f64,
    /// How far one solid's surface reaches into the other (out of the volume's solid
    /// for a protrusion), mm; 0 when no segment end lay on one solid alone. With
    /// [`CheckOptions::edge_reach`], the larger of that and [`Problem::edge_reach`].
    pub reach: f64,
    /// With [`CheckOptions::edge_reach`], for a problem the edges found: the farthest a
    /// point of its stretches of edge lies inside the other solid (out of the mother),
    /// mm; 0 otherwise.
    pub edge_reach: f64,
    /// Whether the depth was measured by rays; `false` when an unsupported solid or no
    /// ray hit prevented it, and the depth is the largest segment length along the
    /// normals.
    pub measured: bool,
    /// Volume estimate, mm³, and its standard error.
    pub estimate: f64,
    pub sigma: f64,
    /// Estimate of each probe.
    pub by_probe: Vec<f64>,
    /// Segments found, over all probes.
    pub segments: u64,
    /// A point in it, in the volume's frame: the centre of the largest ball found.
    pub point: Vec3,
    /// The point in the world, through one instance of the volume, with that
    /// instance's path; `None` when nothing places the volume below the world.
    pub world: Option<(Vec<u32>, Vec3)>,
    /// Around its segments, in the volume's frame.
    pub bbox: Aabb,
    /// Instances of the volumes checked, where the problem repeats.
    pub instances: u64,
}

impl Problem {
    /// Bounding box of this problem in world coordinates, through its representative
    /// world instance (`self.world`). `None` when the volume is not placed below the world.
    pub fn world_bbox(&self, g: &Geometry) -> Option<Aabb> {
        let (path, wpt) = self.world.as_ref()?;
        if self.bbox.is_empty() {
            return Some(Aabb { lo: *wpt, hi: *wpt });
        }
        let t = path_transform(g, path);
        let mut out = Aabb::EMPTY;
        for k in 0..8 {
            let corner = [
                if k & 1 == 0 { self.bbox.lo[0] } else { self.bbox.hi[0] },
                if k & 2 == 0 { self.bbox.lo[1] } else { self.bbox.hi[1] },
                if k & 4 == 0 { self.bbox.lo[2] } else { self.bbox.hi[2] },
            ];
            out.grow_point(t.apply_inv(corner));
        }
        Some(out)
    }
}

/// The result of [`Geometry::check`].
#[derive(Clone, Debug, Default)]
pub struct Check {
    /// At least the threshold deep, deepest first (then by volume and kind); protrusions
    /// of MANY daughters are in [`Check::many`] instead.
    pub problems: Vec<Problem>,
    /// Protrusions of MANY daughters at least the threshold deep, in the same order.
    pub many: Vec<Problem>,
    /// Shallower than the threshold, in the same order.
    pub below: Vec<Problem>,
    /// Volumes checked (groups of volumes sharing daughters and solid count once).
    pub checked: usize,
    /// Lattice lines tried over the daughters' boxes, and pieces traced.
    pub lines: u64,
    pub pieces: u64,
    /// Volumes where an unsupported solid left stretches undecided.
    pub unsupported: Vec<u32>,
    /// Pass 2: segments of edges traced, and the problems they seeded (pairs pass 1
    /// found nothing for).
    pub edge_segments: u64,
    pub seeds: usize,
    /// Pass 3: lattice lines tried around the seeds.
    pub seed_lines: u64,
    /// Seeds no finer line met.
    pub unmet: Vec<Unmet>,
    /// Wall time of passes 1, 2 and 3, s.
    pub seconds: [f64; 3],
}

/// One volume (or group) to check.
struct Job<'g> {
    volumes: Vec<u32>,
    level: &'g Level,
    mother: Option<u32>,
    /// Each entry's map from the volume's frame to its solid's.
    to_local: Vec<Affine>,
    /// Each entry's box in the volume's frame (empty: left out).
    boxes: Vec<Aabb>,
    ids: Vec<u32>,
    grid: VolumeGrid,
}

/// Where lines go: the union of `boxes[ids]`, on `grid`'s lattices.
struct Region<'a> {
    boxes: &'a [Aabb],
    ids: &'a [u32],
    grid: &'a VolumeGrid,
}

impl Job<'_> {
    fn region(&self) -> Region<'_> {
        Region {
            boxes: &self.boxes,
            ids: &self.ids,
            grid: &self.grid,
        }
    }
}

/// A task: rows of one probe of one job.
struct Task {
    job: usize,
    probe: usize,
    rows: (i64, i64),
}

/// A segment's middle (where the region's thickness is measured) or one of its ends
/// on one solid alone (where the reach is), with what bounds the measure there.
#[derive(Clone, Copy, Debug)]
struct Cand {
    /// The measure there is at most this: a middle's thickness at most its segment's
    /// length; an end's distance to the other solid at most the segment's length when
    /// the segment ends on it, and at most its distance to the faces of the other's box
    /// when inside it (infinite: no bound).
    len: f64,
    /// For an end, a guess of the measure: a lower bound outside the other solid (its
    /// distance to the other's box), else `len`.
    guess: f64,
    at: Vec3,
    /// For an end: the other solid, 0 or 1 ([`solid_of`]).
    other: usize,
}

/// By guess, the largest first, at most [`DEPTH_GUESSES`].
fn keep_guess(list: &mut Vec<Cand>, c: Cand) {
    let i = list.partition_point(|x| x.guess >= c.guess);
    if i < DEPTH_GUESSES {
        list.insert(i, c);
        list.truncate(DEPTH_GUESSES);
    }
}

/// A middle ranked by a guess of its thickness: segments whose ends lie on the two
/// different solids (not both on faces they share, the sides of a slab overlap) first,
/// then by length along the normals at the ends.
#[derive(Clone, Copy, Debug)]
struct Guess {
    across: bool,
    along: f64,
    cand: Cand,
}

/// Middles measured first, by [`Guess`].
const DEPTH_GUESSES: usize = 32;

/// The longest first, at most `n`; the earlier first on a tie.
fn keep(list: &mut Vec<Cand>, c: Cand, n: usize) {
    let i = list.partition_point(|x| x.len >= c.len);
    if i < n {
        list.insert(i, c);
        list.truncate(n);
    }
}

#[derive(Clone)]
struct Acc {
    len: u128,
    segments: u64,
    bbox: Aabb,
    mids: Vec<Cand>,
    /// The middles most likely thickest, measured first.
    guesses: Vec<Guess>,
    /// Segment ends on one solid alone: by bound, and by guess (measured first).
    ends: Vec<Cand>,
    likely: Vec<Cand>,
}

impl Acc {
    fn new() -> Acc {
        Acc {
            len: 0,
            segments: 0,
            bbox: Aabb::EMPTY,
            mids: Vec::new(),
            guesses: Vec::new(),
            ends: Vec::new(),
            likely: Vec::new(),
        }
    }

    fn merge(&mut self, o: &Acc) {
        self.segments += o.segments;
        self.bbox = self.bbox.union(&o.bbox);
        for &m in &o.mids {
            keep(&mut self.mids, m, DEPTH_CANDIDATES);
        }
        for &g in &o.guesses {
            let i = self
                .guesses
                .partition_point(|x| (x.across, x.along) >= (g.across, g.along));
            if i < DEPTH_GUESSES {
                self.guesses.insert(i, g);
                self.guesses.truncate(DEPTH_GUESSES);
            }
        }
        for &m in &o.ends {
            keep(&mut self.ends, m, DEPTH_CANDIDATES);
        }
        for &m in &o.likely {
            keep_guess(&mut self.likely, m);
        }
    }
}

#[derive(Default)]
struct TaskOut {
    found: Vec<(ProblemKind, Acc)>,
    lines: u64,
    pieces: u64,
    unsupported: bool,
}

impl Geometry {
    /// Check `volumes` (all of them when `None`): overlaps and protrusions along lines.
    /// Results are identical for any number of threads.
    pub fn check(&self, volumes: Option<&[u32]>, opts: &CheckOptions) -> Result<Check, String> {
        let never = AtomicBool::new(false);
        self.check_with_progress(volumes, opts, &never, &mut |_| {})
            .map(|c| c.expect("never cancelled"))
    }

    /// Check `volumes` (all of them when `None`), reporting progress steps via `progress`
    /// and stopping early with `Ok(None)` when `cancelled` becomes true.
    /// Results when not cancelled are identical to [`Geometry::check`].
    pub fn check_with_progress(
        &self,
        volumes: Option<&[u32]>,
        opts: &CheckOptions,
        cancelled: &AtomicBool,
        progress: &mut dyn FnMut(&str),
    ) -> Result<Option<Check>, String> {
        if !(opts.h > 0.0 && opts.h.is_finite()) {
            return Err(format!("the line spacing must be positive, not {}", opts.h));
        }
        if opts.probes < 2 {
            return Err(format!(
                "a check needs at least 2 probes, not {}",
                opts.probes
            ));
        }
        if !(opts.min_depth >= 0.0) {
            return Err(format!(
                "the report threshold must be 0 or more, not {}",
                opts.min_depth
            ));
        }
        let is_cancelled = || cancelled.load(Ordering::Relaxed);
        if is_cancelled() {
            return Ok(None);
        }
        let passes = if opts.edges { 3 } else { 1 };
        progress(&format!("pass 1/{passes}: preparing"));
        let t1 = std::time::Instant::now();
        let jobs = self.check_jobs(volumes, opts);
        if is_cancelled() {
            return Ok(None);
        }
        // Tasks: bands of rows of each probe of each job.
        let mut tasks = Vec::new();
        for (j, job) in jobs.iter().enumerate() {
            for p in 0..opts.probes {
                let l = job.grid.lattice(p);
                let cols = (l.kb.1 - l.kb.0).max(1) as usize;
                let width = BAND_LINES.div_ceil(cols).max(1) as i64;
                let mut r = l.ka.0;
                while r < l.ka.1 {
                    tasks.push(Task {
                        job: j,
                        probe: p,
                        rows: (r, (r + width).min(l.ka.1)),
                    });
                    r += width;
                }
            }
        }
        // Fold in task order, a wave of tasks at a time (so memory follows the wave, not
        // every task): the same result for any thread count.
        let mut sums: HashMap<(usize, ProblemKind), (Vec<u128>, Acc)> = HashMap::new();
        let mut order: Vec<(usize, ProblemKind)> = Vec::new();
        let mut check = Check {
            checked: jobs.len(),
            ..Check::default()
        };
        let mut unsupported = vec![false; jobs.len()];
        let total_tasks = tasks.len().max(1);
        for (wi, wave) in tasks.chunks(WAVE).enumerate() {
            if is_cancelled() {
                return Ok(None);
            }
            let pct = (wi * WAVE * 100) / total_tasks;
            progress(&format!("pass 1/{passes}: lines ({pct}%)"));
            let outs: Vec<TaskOut> = wave
                .par_iter()
                .map_init(
                    || (Tracer::new(self, opts.brute, Depth::All), Buf::default()),
                    |(tr, b), t| {
                        if is_cancelled() {
                            return TaskOut::default();
                        }
                        let job = &jobs[t.job];
                        run_task(self, tr, b, job, &job.region(), t.probe, t.rows)
                    },
                )
                .collect();
            if is_cancelled() {
                return Ok(None);
            }
            for (t, out) in wave.iter().zip(&outs) {
                check.lines += out.lines;
                check.pieces += out.pieces;
                unsupported[t.job] |= out.unsupported;
                for (kind, a) in &out.found {
                    let key = (t.job, *kind);
                    let e = sums.entry(key).or_insert_with(|| {
                        order.push(key);
                        (vec![0; opts.probes], Acc::new())
                    });
                    e.0[t.probe] += a.len;
                    e.1.merge(a);
                }
            }
        }
        if is_cancelled() {
            return Ok(None);
        }
        progress(&format!("pass 1/{passes}: measuring"));
        let ids = self.instance_ids();
        let up = placed_from(self);
        let mut problems: Vec<Problem> = order
            .par_iter()
            .map(|key| {
                let (lens, acc) = &sums[key];
                let job = &jobs[key.0];
                let s = job.grid.spacing();
                let by_probe = lens.iter().map(|&l| l as f64 / FIXED * s * s).collect();
                self.measure(job, key.1, by_probe, acc, Pass::Lines, ids, &up)
            })
            .collect();
        check.seconds[0] = t1.elapsed().as_secs_f64();
        if opts.edges {
            if is_cancelled() {
                return Ok(None);
            }
            // With `edge_reach`, the pairs pass 1 measured below the threshold both ways go
            // through the edges too: pass 1 may have met a thin layer of them, or a few
            // lines, and missed where they reach farthest.
            let reported = |p: &Problem| p.depth >= opts.min_depth || p.reach >= opts.min_depth;
            let found: std::collections::HashSet<(usize, ProblemKind)> = order
                .iter()
                .zip(&problems)
                .filter(|(_, p)| !opts.edge_reach || reported(p))
                .map(|(k, _)| *k)
                .collect();
            let first = problems.len();
            if !self.check_edges(
                &jobs,
                &found,
                opts,
                &mut check,
                &mut problems,
                ids,
                &up,
                cancelled,
                progress,
            ) {
                return Ok(None);
            }
            if opts.edge_reach {
                problems = merge_passes(problems, first);
            }
        }
        for p in problems {
            if p.depth >= opts.min_depth || (opts.edge_reach && p.reach >= opts.min_depth) {
                if p.many {
                    check.many.push(p);
                } else {
                    check.problems.push(p);
                }
            } else {
                check.below.push(p);
            }
        }
        let rank = |a: &Problem, b: &Problem| {
            b.depth
                .total_cmp(&a.depth)
                .then(a.volume.cmp(&b.volume))
                .then(a.kind.cmp(&b.kind))
        };
        check.problems.sort_by(rank);
        check.many.sort_by(rank);
        check.below.sort_by(rank);
        check.unsupported = jobs
            .iter()
            .zip(&unsupported)
            .filter(|(_, u)| **u)
            .map(|(j, _)| j.volumes[0])
            .collect();
        Ok(Some(check))
    }

    /// A problem's measures from its volume per probe and what its segments kept.
    #[allow(clippy::too_many_arguments)]
    fn measure(
        &self,
        job: &Job<'_>,
        kind: ProblemKind,
        by_probe: Vec<f64>,
        acc: &Acc,
        found_by: Pass,
        ids: &crate::instance::Instances,
        up: &(impl Fn(u32) -> Option<Vec<u32>> + Sync),
    ) -> Problem {
        let n = by_probe.len() as f64;
        let mean = by_probe.iter().sum::<f64>() / n;
        let ss: f64 = by_probe.iter().map(|v| (v - mean) * (v - mean)).sum();
        let dist = |w: usize, at: Vec3| {
            let (solid, t) = solid_of(job, kind, w);
            self.distance_to_surface(solid, t, at)
        };
        // The depth: twice the largest distance to the boundary; the best guesses,
        // then the longest segments first, while one could still be thicker.
        let mut best: Option<(f64, Vec3)> = None;
        let guesses = acc.guesses.iter().map(|g| (g.cand, false));
        for (m, prune) in guesses.chain(acc.mids.iter().map(|&m| (m, true))) {
            if prune && best.is_some_and(|b| b.0 >= m.len) {
                break;
            }
            if let (Some(d0), Some(d1)) = (dist(0, m.at), dist(1, m.at)) {
                let d = (2.0 * d0.min(d1)).min(m.len);
                if best.is_none_or(|b| d > b.0) {
                    best = Some((d, m.at));
                }
            }
        }
        let measured = best.is_some();
        let top = acc.mids.first().expect("a problem has a segment");
        let (depth, point) = best.unwrap_or((top.len, top.at));
        // The reach: the likeliest ends, then by bound while one could still
        // reach farther.
        let mut reach: f64 = 0.0;
        let likely = acc.likely.iter().map(|&e| (e, false));
        for (e, prune) in likely.chain(acc.ends.iter().map(|&e| (e, true))) {
            if prune && reach >= e.len {
                break;
            }
            if let Some(d) = dist(e.other, e.at) {
                reach = reach.max(d.min(e.len));
            }
        }
        Problem {
            depth,
            reach,
            measured,
            estimate: mean,
            sigma: (ss / (n - 1.0) / n).sqrt(),
            by_probe,
            segments: acc.segments,
            bbox: acc.bbox,
            ..self.problem_at(job, kind, found_by, point, ids, up)
        }
    }

    /// A problem of `kind` in `job` at `point`, with nothing measured yet: its volumes,
    /// chains, instances and world point.
    fn problem_at(
        &self,
        job: &Job<'_>,
        kind: ProblemKind,
        found_by: Pass,
        point: Vec3,
        ids: &crate::instance::Instances,
        up: &(impl Fn(u32) -> Option<Vec<u32>> + Sync),
    ) -> Problem {
        let instances = job
            .volumes
            .iter()
            .map(|&v| ids.of_volume(v).map_or(0, |r| r.end - r.start))
            .sum();
        let world = up(job.volumes[0]).map(|path| {
            let t = path_transform(self, &path);
            let w = t.apply_inv(point);
            (path, w)
        });
        Problem {
            found_by,
            volume: job.volumes[0],
            volumes: job.volumes.clone(),
            kind,
            many: many_of(job, kind),
            chains: chains_of(job, kind),
            depth: 0.0,
            reach: 0.0,
            edge_reach: 0.0,
            measured: false,
            estimate: 0.0,
            sigma: 0.0,
            by_probe: Vec::new(),
            segments: 0,
            point,
            world,
            bbox: Aabb::EMPTY,
            instances,
        }
    }

    /// The volumes to check, grouped by (solid, daughters), each with its grid.
    fn check_jobs(&self, volumes: Option<&[u32]>, opts: &CheckOptions) -> Vec<Job<'_>> {
        let all: Vec<u32>;
        let volumes = match volumes {
            Some(v) => v,
            None => {
                all = (0..self.volumes.len() as u32).collect();
                &all
            }
        };
        let mut groups: Vec<(Option<u32>, Vec<u32>)> = Vec::new();
        let mut index: HashMap<(Option<u32>, (u32, u32)), usize> = HashMap::new();
        let mut seen = vec![false; self.volumes.len()];
        for &v in volumes {
            if std::mem::replace(&mut seen[v as usize], true) {
                continue;
            }
            let vol = &self.volumes[v as usize];
            let mother = match vol.kind {
                VolumeKind::Solid { solid, .. } => Some(solid),
                // An assembly's daughters are checked in the volume holding it; the world
                // assembly's against each other.
                VolumeKind::Assembly if v == self.world => None,
                VolumeKind::Assembly => continue,
            };
            let key = (mother, (vol.placements.start, vol.placements.end));
            match index.get(&key) {
                Some(&i) => groups[i].1.push(v),
                None => {
                    index.insert(key, groups.len());
                    groups.push((mother, vec![v]));
                }
            }
        }
        groups
            .into_par_iter()
            .filter_map(|(mother, volumes)| {
                let level = self.search.level_of(volumes[0])?;
                let n = level.entries.len();
                if n == 0 || (mother.is_none() && n < 2) {
                    return None;
                }
                let to_local: Vec<Affine> = (0..n)
                    .map(|e| path_transform(self, level.chain(&level.entries[e])))
                    .collect();
                let mut boxes: Vec<Aabb> = (0..n)
                    .map(|e| {
                        self.placed_solid_box(level.entries[e].solid, &to_local[e], &Aabb::INFINITE)
                            .global
                    })
                    .collect();
                // Unbounded daughters: within the others and the mother's box.
                let mut around = boxes
                    .iter()
                    .filter(|b| b.is_finite())
                    .fold(Aabb::EMPTY, |a, b| a.union(b));
                if let Some(m) = mother {
                    around = around.union(&self.solids[m as usize].bbox);
                }
                for b in &mut boxes {
                    if !b.is_finite() {
                        *b = b.intersect(&around);
                        if !b.is_finite() {
                            *b = Aabb::EMPTY;
                        }
                    }
                }
                let ids: Vec<u32> = (0..n as u32)
                    .filter(|&e| !boxes[e as usize].is_empty())
                    .collect();
                let region = ids
                    .iter()
                    .fold(Aabb::EMPTY, |a, &e| a.union(&boxes[e as usize]));
                if ids.is_empty() || region.is_empty() {
                    return None;
                }
                let grid = VolumeGrid {
                    region,
                    h: opts.h,
                    seed: opts.seed,
                    probes: opts.probes,
                };
                Some(Job {
                    volumes,
                    level,
                    mother,
                    to_local,
                    boxes,
                    ids,
                    grid,
                })
            })
            .collect()
    }

    /// From `p` (in the volume's frame) to the surface of solid `s`, which `to_local`
    /// maps the volume's frame to: rays in [`DEPTH_RAYS`] directions, then along the
    /// normal at the nearest hit while that is shorter. `None` for an unsupported solid
    /// or when no ray reaches it.
    fn distance_to_surface(&self, s: u32, to_local: &Affine, p: Vec3) -> Option<f64> {
        let mut best: Option<(f64, Vec3, u32)> = None;
        let try_dir = |d: Vec3, best: &mut Option<(f64, Vec3, u32)>| {
            if let Some((t, shape)) = self.reach(s, to_local, p, d)
                && best.is_none_or(|b| t < b.0)
            {
                *best = Some((t, d, shape));
            }
        };
        for &d in directions() {
            try_dir(d, &mut best);
        }
        for _ in 0..8 {
            let Some((t, d, shape)) = best else { break };
            if shape == NO_SURFACE || t == 0.0 {
                break;
            }
            let q = add(p, scale(d, t));
            let n = to_local.apply_dir_t(self.shapes[shape as usize].gradient(to_local.apply(q)));
            let nn = norm(n);
            if !(nn > 0.0 && nn.is_finite()) {
                break;
            }
            let before = t;
            for sign in [1.0, -1.0] {
                try_dir(scale(n, sign / nn), &mut best);
            }
            if best.is_some_and(|b| b.0 >= before) {
                break;
            }
        }
        best.map(|b| b.0)
    }

    /// Along the ray from `p` in unit direction `d` (the volume's frame), the distance
    /// to where solid `s` stops saying what it says at `p` (inside or outside), and the
    /// surface there ([`NO_SURFACE`] at its box). 0 on its surface.
    fn reach(&self, s: u32, to_local: &Affine, p: Vec3, d: Vec3) -> Option<(f64, u32)> {
        let info = &self.solids[s as usize];
        if info.unsupported.is_some() {
            return None;
        }
        let o = to_local.apply(p);
        let dl = to_local.apply_dir(d);
        let k = norm(dl);
        let dl = scale(dl, 1.0 / k);
        let start = match self.contains(s, o) {
            Contains::Surface => return Some((0.0, NO_SURFACE)),
            Contains::Unsupported => return None,
            c => c,
        };
        let mut bb = info.bbox;
        for i in 0..3 {
            bb.lo[i] -= 1e-6 + 1e-11 * bb.lo[i].abs();
            bb.hi[i] += 1e-6 + 1e-11 * bb.hi[i].abs();
        }
        let (_, end) = bb.ray_range(o, dl, 0.0, f64::INFINITY)?;
        let code = &self.code[info.code.start as usize..info.code.end as usize];
        let mut shapes: Vec<u32> = expr::leaves(code).map(|(s, _)| s).collect();
        shapes.sort_unstable();
        shapes.dedup();
        let mut cross: Vec<(f64, u32)> = Vec::new();
        let mut roots = Vec::new();
        for &sh in &shapes {
            roots.clear();
            self.shapes[sh as usize].crossings(o, dl, 0.0, end, &mut roots);
            cross.extend(
                roots
                    .iter()
                    .filter(|&&u| u > 0.0 && u < end)
                    .map(|&u| (u, sh)),
            );
        }
        cross.sort_by(|x, y| x.0.total_cmp(&y.0).then(x.1.cmp(&y.1)));
        cross.push((end, NO_SURFACE));
        let (mut prev, mut sprev) = (0.0, NO_SURFACE);
        for &(u, sh) in &cross {
            if u > prev {
                let m = add(o, scale(dl, 0.5 * (prev + u)));
                match self.contains(s, m) {
                    Contains::Surface => {}
                    c if c != start => return Some((prev / k, sprev)),
                    _ => {}
                }
            }
            prev = u;
            sprev = sh;
        }
        // Inside up to its box: out there.
        (start == Contains::Inside).then_some((end / k, NO_SURFACE))
    }
}

/// Directions spread over the sphere (a Fibonacci lattice).
fn directions() -> &'static [Vec3] {
    static D: OnceLock<Vec<Vec3>> = OnceLock::new();
    D.get_or_init(|| {
        let n = DEPTH_RAYS;
        let golden = std::f64::consts::PI * (3.0 - 5f64.sqrt());
        (0..n)
            .map(|i| {
                let z = 1.0 - (2.0 * i as f64 + 1.0) / n as f64;
                let r = (1.0 - z * z).sqrt();
                let a = golden * i as f64;
                [r * a.cos(), r * a.sin(), z]
            })
            .collect()
    })
}

/// Solid `which` (0 or 1) of a problem and the map to its frame: an overlap's `a` and
/// `b`; a protrusion's daughter and the volume's own solid.
fn solid_of<'j>(job: &'j Job<'_>, kind: ProblemKind, which: usize) -> (u32, &'j Affine) {
    static IDENTITY: Affine = Affine::IDENTITY;
    let entry = |e: u32| {
        (
            job.level.entries[e as usize].solid,
            &job.to_local[e as usize],
        )
    };
    match (kind, which) {
        (ProblemKind::Overlap { a, .. }, 0) => entry(a),
        (ProblemKind::Overlap { b, .. }, _) => entry(b),
        (ProblemKind::Protrusion { d }, 0) => entry(d),
        (ProblemKind::Protrusion { .. }, _) => (job.mother.expect("a mother"), &IDENTITY),
    }
}

/// Problems `first..` (passes 2–3) merged into `..first` (pass 1) where both are of one
/// pair: the deeper one's depth, volume and point (pass 1's on a tie), the larger reach.
fn merge_passes(mut problems: Vec<Problem>, first: usize) -> Vec<Problem> {
    let later = problems.split_off(first);
    let at: HashMap<(u32, ProblemKind), usize> = problems
        .iter()
        .enumerate()
        .map(|(i, p)| ((p.volume, p.kind), i))
        .collect();
    for q in later {
        let Some(&i) = at.get(&(q.volume, q.kind)) else {
            problems.push(q);
            continue;
        };
        let p = &mut problems[i];
        let (reach, edge_reach) = (p.reach.max(q.reach), p.edge_reach.max(q.edge_reach));
        if q.depth > p.depth {
            *p = q;
        }
        p.reach = reach;
        p.edge_reach = edge_reach;
    }
    problems
}

/// The placements from the volume to each daughter of a problem, as
/// [`Problem::chains`].
fn chains_of(job: &Job<'_>, kind: ProblemKind) -> Vec<Vec<u32>> {
    let lvl = job.level;
    let chain = |e: u32| lvl.chain(&lvl.entries[e as usize]).to_vec();
    match kind {
        ProblemKind::Overlap { a, b } => vec![chain(a), chain(b)],
        ProblemKind::Protrusion { d } => vec![chain(d)],
    }
}

/// A protrusion of a daughter placed MANY.
fn many_of(job: &Job<'_>, kind: ProblemKind) -> bool {
    match kind {
        ProblemKind::Protrusion { d } => job.level.entries[d as usize].many,
        ProblemKind::Overlap { .. } => false,
    }
}

/// A segment being found along one piece of line.
struct Open {
    kind: ProblemKind,
    t0: f64,
    t1: f64,
}

fn run_task(
    g: &Geometry,
    tr: &mut Tracer<'_>,
    b: &mut Buf,
    job: &Job<'_>,
    region: &Region<'_>,
    probe: usize,
    rows: (i64, i64),
) -> TaskOut {
    let mut out = TaskOut::default();
    let l: Lattice = region.grid.lattice(probe);
    let mut lines = Vec::new();
    union_pieces(region.grid, &l, region.boxes, region.ids, rows, &mut lines);
    out.lines = (rows.1 - rows.0).max(0) as u64 * (l.kb.1 - l.kb.0).max(0) as u64;
    out.pieces = lines.len() as u64;
    let lvl = job.level;
    let mut found: HashMap<ProblemKind, usize> = HashMap::new();
    let mut open: Vec<Open> = Vec::new();
    let mut only = Vec::new();
    let mut inside = Vec::new();
    for line in &lines {
        tr.level_runs(lvl, job.mother, line.origin, line.dir, 0.0, line.t_max, b);
        let mother = job.mother.map(|_| b.cands.len() as u32 - 1);
        let reps = level_stretches(b);
        let mut active: Vec<usize> = Vec::new();
        let mut next = 0;
        open.clear();
        for w in reps.windows(2) {
            let (x, y) = (w[0].0, w[1].0);
            if !(y > x) {
                continue;
            }
            active.retain(|&r| b.runs[r].t1 > x);
            while next < b.runs.len() && b.runs[next].t0 <= x {
                if b.runs[next].t1 > x {
                    active.push(next);
                }
                next += 1;
            }
            only.clear();
            inside.clear();
            let mut mother_kind = None;
            let mut undecided = false;
            for &r in &active {
                let run = &b.runs[r];
                if Some(run.cand) == mother {
                    mother_kind = Some(run.kind);
                    continue;
                }
                let e = b.cands[run.cand as usize].entry;
                match run.kind {
                    RunKind::Inside => {
                        inside.push(e);
                        if !lvl.entries[e as usize].many {
                            only.push(e);
                        }
                    }
                    RunKind::Unsupported => undecided = true,
                    RunKind::Surface => {}
                }
            }
            if mother_kind == Some(RunKind::Unsupported) {
                undecided = true;
            }
            out.unsupported |= undecided;
            only.sort_unstable();
            inside.sort_unstable();
            let mut here =
                |kind: ProblemKind| match open.iter_mut().find(|o| o.kind == kind && o.t1 == x) {
                    Some(o) => o.t1 = y,
                    None => open.push(Open { kind, t0: x, t1: y }),
                };
            for i in 0..only.len() {
                for j in i + 1..only.len() {
                    here(ProblemKind::Overlap {
                        a: only[i],
                        b: only[j],
                    });
                }
            }
            if mother.is_some() && mother_kind.is_none() {
                for &d in &inside {
                    here(ProblemKind::Protrusion { d });
                }
            }
        }
        for o in &open {
            let ends = segment_ends(g, b, mother, o);
            let len = o.t1 - o.t0;
            let mid = line.at(0.5 * (o.t0 + o.t1));
            let i = *found.entry(o.kind).or_insert_with(|| {
                out.found.push((o.kind, Acc::new()));
                out.found.len() - 1
            });
            let a = &mut out.found[i].1;
            a.len += (len * FIXED).round() as u128;
            a.segments += 1;
            a.bbox.grow_point(line.at(o.t0));
            a.bbox.grow_point(line.at(o.t1));
            let m = Cand {
                len,
                guess: len,
                at: mid,
                other: 0,
            };
            keep(&mut a.mids, m, DEPTH_CANDIDATES);
            // The guess: across the two solids first, then the length along the normals
            // (a slab's thickness for a segment across it).
            let (e0, e1) = (ends[0].0, ends[1].0);
            let across = (e0 | e1) == 3 && !(e0 == 3 && e1 == 3);
            let cos = |k: usize| ends[k].1;
            let along = match (cos(0).is_nan(), cos(1).is_nan()) {
                (false, false) => cos(0).min(cos(1)),
                (false, true) => cos(0),
                (true, false) => cos(1),
                (true, true) => 1.0,
            };
            let gs = Guess {
                across,
                along: len * along,
                cand: m,
            };
            let i = a
                .guesses
                .partition_point(|x| (x.across, x.along) >= (gs.across, gs.along));
            if i < DEPTH_GUESSES {
                a.guesses.insert(i, gs);
                a.guesses.truncate(DEPTH_GUESSES);
            }
            for k in 0..2 {
                // On one solid's surface alone: the other is the one to measure to.
                let me = match ends[k].0 {
                    1 => 0,
                    2 => 1,
                    _ => continue,
                };
                let other = 1 - me;
                let at = line.at(if k == 0 { o.t0 } else { o.t1 });
                let mut bound = if ends[1 - k].0 & (1 << other) != 0 {
                    len
                } else {
                    f64::INFINITY
                };
                let mut guess = bound;
                // The other's box, where distances are those of the volume's frame.
                let (solid, t) = solid_of(job, o.kind, other);
                if t.kind() != crate::transform::Kind::General {
                    let q = t.apply(at);
                    let bb = &g.solids[solid as usize].bbox;
                    let inside = (0..3).all(|i| q[i] >= bb.lo[i] && q[i] <= bb.hi[i]);
                    if inside {
                        let d = (0..3)
                            .map(|i| (q[i] - bb.lo[i]).min(bb.hi[i] - q[i]))
                            .fold(f64::INFINITY, f64::min);
                        bound = bound.min(d);
                        guess = bound;
                    } else {
                        let d2: f64 = (0..3)
                            .map(|i| {
                                let e = (bb.lo[i] - q[i]).max(q[i] - bb.hi[i]).max(0.0);
                                e * e
                            })
                            .sum();
                        guess = d2.sqrt().min(bound);
                    }
                }
                let c = Cand {
                    len: bound,
                    guess,
                    at,
                    other,
                };
                keep(&mut a.ends, c, DEPTH_CANDIDATES);
                keep_guess(&mut a.likely, c);
            }
        }
    }
    out
}

/// At each end of segment `o`: which of the problem's two solids (bits 0 and 1, as
/// [`solid_of`] numbers them) have a run beginning or ending there, and the largest
/// `|cos θ|` between the line and their surfaces' normals there (NaN if none is named).
fn segment_ends(g: &Geometry, b: &Buf, mother: Option<u32>, o: &Open) -> [(u8, f64); 2] {
    let side = |cand: u32| -> Option<usize> {
        if Some(cand) == mother {
            return matches!(o.kind, ProblemKind::Protrusion { .. }).then_some(1);
        }
        let e = b.cands[cand as usize].entry;
        match o.kind {
            ProblemKind::Overlap { a, b } => [a, b].iter().position(|&x| x == e),
            ProblemKind::Protrusion { d } => (e == d).then_some(0),
        }
    };
    let mut ends = [(0u8, f64::NAN); 2];
    for (k, &t) in [o.t0, o.t1].iter().enumerate() {
        let (mut owners, mut cos) = (0u8, f64::NAN);
        for r in &b.runs {
            let Some(who) = side(r.cand) else { continue };
            let s = if r.t0 == t {
                r.s0
            } else if r.t1 == t {
                r.s1
            } else {
                continue;
            };
            owners |= 1 << who;
            if s == NO_SURFACE {
                continue;
            }
            let fr = &b.cands[r.cand as usize].fr;
            let n = g.shapes[s as usize].gradient(fr.at(t));
            let nn = norm(n);
            if nn > 0.0 && nn.is_finite() {
                let c = dot(scale(n, 1.0 / nn), fr.d).abs();
                cos = if cos.is_nan() { c } else { cos.max(c) };
            }
        }
        ends[k] = (owners, cos);
    }
    ends
}

/// For each volume, the placements of one of its instances from the world (the first
/// found walking down in definition order), as a function; `None` for a volume nothing
/// places below the world.
fn placed_from(g: &Geometry) -> impl Fn(u32) -> Option<Vec<u32>> + Sync + '_ {
    // The mother of each placement (the first volume whose range holds it: division
    // cells share ranges).
    let mut mother = vec![u32::MAX; g.placements.len()];
    for (v, vol) in g.volumes.iter().enumerate() {
        for p in vol.placements.clone() {
            if mother[p as usize] == u32::MAX {
                mother[p as usize] = v as u32;
            }
        }
    }
    let mut up: Vec<Option<u32>> = vec![None; g.volumes.len()];
    let mut seen = vec![false; g.volumes.len()];
    seen[g.world as usize] = true;
    let mut queue = std::collections::VecDeque::from([g.world]);
    while let Some(v) = queue.pop_front() {
        let first = g.first_placement(v);
        for (k, pl) in g.placements_of(v).iter().enumerate() {
            let d = pl.volume as usize;
            if !seen[d] {
                seen[d] = true;
                up[d] = Some(first + k as u32);
                queue.push_back(pl.volume);
            }
        }
    }
    move |v: u32| {
        if !seen[v as usize] {
            return None;
        }
        let mut path = Vec::new();
        let mut at = v;
        while let Some(p) = up[at as usize] {
            path.push(p);
            at = mother[p as usize];
        }
        path.reverse();
        Some(path)
    }
}

mod edges;
pub use edges::{START_LINES_ACROSS, UNMET_LINES_ACROSS};
pub mod local;
pub use local::{
    FixSuggestion, LocalCheck, LocalProblem, LocalProblemKind, SolidFixSuggestion,
};

#[cfg(test)]
mod tests;
