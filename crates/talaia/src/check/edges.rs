//! Passes 2 and 3 of the check (design.md, section 7, "Edges, then finer lines around
//! what they find"), for the pairs pass 1 found nothing for.
//!
//! - **Pass 2, edges.** Each solid's segments ([`crate::edges`], clipped to the solid's
//!   closure) are traced exactly against the other solid of a pair: a stretch strictly
//!   inside the other is an overlap seed (a's closure inside b's interior, so a's interior
//!   next to it is inside b too); a daughter's stretch strictly outside the mother, or the
//!   mother's strictly inside a daughter (the mother's segments clipped to its surface: one
//!   between two of its sections runs inside it), a protrusion seed.
//! - **Pass 3, finer lines.** Around each seed, the lattices of pass 1 over a box padded
//!   by the seed's longest stretch and clipped to where the pair's boxes meet, at the
//!   spacing that puts [`START_LINES_ACROSS`] lines across it (llevant's rule for small
//!   instances), halved while no line meets the problem, until [`UNMET_LINES_ACROSS`]
//!   (llevant's stop for groups no line meets). While the problem's segments reach a side
//!   of the box that is not the clip's, that side is pushed out by the box's size and the
//!   lines traced again, so the region is enclosed and its measures are those of pass 1.

use std::collections::HashSet;
use std::sync::OnceLock;

use super::*;
use crate::edges::Segment;

/// Lines across a seed's box at the first spacing tried.
pub const START_LINES_ACROSS: f64 = 8.0;

/// Lines across a seed's box at the finest spacing tried; seeds no line meets by then are
/// [`Unmet`].
pub const UNMET_LINES_ACROSS: f64 = 32.0;

/// Lattice lines one seed may use while its box grows.
const SEED_LINE_BUDGET: u64 = 1 << 22;

/// Stretches of edge shorter than this (mm) are not seeds: noise at a surface.
const MIN_STRETCH: f64 = 1e-6;

/// How far (in tolerances) [`Geometry::on_boundary`] looks for the outside.
const NUDGE: f64 = 100.0;

/// Parts a surface stretch of a mother's segment is cut into, each tested for the
/// boundary.
const BOUNDARY_PARTS: usize = 8;

/// Stretches a seed keeps for its reach from the edges ([`CheckOptions::edge_reach`]):
/// those that could reach farthest.
pub const EDGE_REACH_STRETCHES: usize = 64;

/// Points tried evenly along a stretch, then steps of a golden-section search around
/// the farthest.
const STRETCH_SAMPLES: usize = 7;
const STRETCH_STEPS: usize = 12;

/// A stretch of edge inside the other solid (out of the mother), kept for the reach.
#[derive(Clone, Copy, Debug)]
struct Stretch {
    p0: Vec3,
    p1: Vec3,
    /// The solid it is inside (out of): 0 or 1, as [`solid_of`] numbers them.
    other: usize,
    /// Whether each end is on the other's surface (else it is the end of the segment,
    /// a corner, inside the other).
    on: [bool; 2],
    /// No point of it lies farther inside than this: the distance along it to an end on
    /// the other's surface (infinite when neither end is).
    bound: f64,
}

impl Stretch {
    fn len(&self) -> f64 {
        norm(sub(self.p1, self.p0))
    }

    /// The bound at `t` (0 to 1) from the ends on the other's surface.
    fn bound_at(&self, t: f64) -> f64 {
        let l = self.len();
        let a = if self.on[0] { t * l } else { f64::INFINITY };
        let b = if self.on[1] {
            (1.0 - t) * l
        } else {
            f64::INFINITY
        };
        a.min(b)
    }

    fn at(&self, t: f64) -> Vec3 {
        add(self.p0, scale(sub(self.p1, self.p0), t))
    }
}

/// A problem pass 2 found and pass 3 is to measure.
struct Seed {
    job: usize,
    kind: ProblemKind,
    /// Around the stretches found, in the volume's frame.
    bbox: Aabb,
    /// The longest stretch and its middle.
    longest: f64,
    point: Vec3,
    /// The stretches that could reach farthest, by bound, at most
    /// [`EDGE_REACH_STRETCHES`].
    stretches: Vec<Stretch>,
}

impl Seed {
    fn grow(&mut self, st: Stretch) {
        self.bbox.grow_point(st.p0);
        self.bbox.grow_point(st.p1);
        let len = st.len();
        if len > self.longest {
            self.longest = len;
            self.point = scale(add(st.p0, st.p1), 0.5);
        }
        let i = self.stretches.partition_point(|x| x.bound >= st.bound);
        if i < EDGE_REACH_STRETCHES {
            self.stretches.insert(i, st);
            self.stretches.truncate(EDGE_REACH_STRETCHES);
        }
    }
}

/// Each solid's shapes, found on first use.
struct Leaves(Vec<OnceLock<Vec<u32>>>);

impl Leaves {
    fn get<'a>(&'a self, g: &Geometry, s: u32) -> &'a [u32] {
        self.0[s as usize].get_or_init(|| {
            let info = &g.solids[s as usize];
            let code = &g.code[info.code.start as usize..info.code.end as usize];
            let mut v: Vec<u32> = expr::leaves(code).map(|(s, _)| s).collect();
            v.sort_unstable();
            v.dedup();
            v
        })
    }
}

fn sub(a: Vec3, b: Vec3) -> Vec3 {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

fn seg_box(s: &Segment) -> Aabb {
    let mut b = Aabb::EMPTY;
    b.grow_point(s[0]);
    b.grow_point(s[1]);
    b
}

fn expand(b: &Aabb, d: f64) -> Aabb {
    Aabb {
        lo: [b.lo[0] - d, b.lo[1] - d, b.lo[2] - d],
        hi: [b.hi[0] + d, b.hi[1] + d, b.hi[2] + d],
    }
}

impl Geometry {
    /// Along the segment `p0 → p1` (the volume's frame), what solid `s` says, which
    /// `to_local` maps the volume's frame to: stretches `(t0, t1, what)` with `t` from 0
    /// to 1, consecutive ones saying different things.
    fn classify(
        &self,
        leaves: &Leaves,
        s: u32,
        to_local: &Affine,
        p0: Vec3,
        p1: Vec3,
        out: &mut Vec<(f64, f64, Contains)>,
    ) {
        out.clear();
        let info = &self.solids[s as usize];
        if info.unsupported.is_some() {
            out.push((0.0, 1.0, Contains::Unsupported));
            return;
        }
        let o = to_local.apply(p0);
        let e = to_local.apply(p1);
        let d = sub(e, o);
        let len = norm(d);
        if !(len > 0.0) {
            return;
        }
        let u = scale(d, 1.0 / len);
        let mut bb = info.bbox;
        for i in 0..3 {
            bb.lo[i] -= 1e-6 + 1e-11 * bb.lo[i].abs();
            bb.hi[i] += 1e-6 + 1e-11 * bb.hi[i].abs();
        }
        let Some((lo, hi)) = bb.ray_range(o, u, 0.0, len) else {
            out.push((0.0, 1.0, Contains::Outside));
            return;
        };
        let mut cuts = vec![0.0, lo, hi, len];
        let mut roots = Vec::new();
        for &sh in leaves.get(self, s) {
            roots.clear();
            self.shapes[sh as usize].crossings(o, u, lo, hi, &mut roots);
            cuts.extend(roots.iter().copied().filter(|&t| t > lo && t < hi));
        }
        cuts.sort_by(f64::total_cmp);
        cuts.dedup();
        for w in cuts.windows(2) {
            let (a, b) = (w[0], w[1]);
            if !(b > a) {
                continue;
            }
            let what = self.contains(s, add(o, scale(u, 0.5 * (a + b))));
            let (ta, tb) = (a / len, b / len);
            match out.last_mut() {
                Some(last) if last.2 == what => last.1 = tb,
                _ => out.push((ta, tb, what)),
            }
        }
    }

    /// Whether `q` (in solid `s`'s frame), which `contains` puts on its surface, is on its
    /// boundary: some point [`NUDGE`] tolerances away along an axis is outside. A face
    /// two pieces of a union share (a polycone's section plane) reads as surface too,
    /// with the solid on both sides.
    fn on_boundary(&self, s: u32, q: Vec3) -> bool {
        let e = NUDGE * self.tolerance;
        (0..3).any(|i| {
            [e, -e].iter().any(|&d| {
                let mut p = q;
                p[i] += d;
                self.contains(s, p) == Contains::Outside
            })
        })
    }

    /// Whether the inside of solid `s` is within [`NUDGE`] tolerances of `p` (the volume's
    /// frame, `to_local` mapping it to the solid's), in one of [`DEPTH_RAYS`] directions.
    /// A point `contains` puts on the surface can have nothing of the solid next to it: a
    /// box's edge along which a subtracted solid's surface runs, the box's material cut
    /// away on both sides.
    fn next_to_inside(&self, s: u32, to_local: &Affine, p: Vec3) -> bool {
        let e = NUDGE * self.tolerance;
        let q = to_local.apply(p);
        super::directions()
            .iter()
            .any(|d| self.contains(s, add(q, scale(*d, e))) == Contains::Inside)
    }

    /// A solid's segments in the volume's frame (`to_local` maps it to the solid's),
    /// clipped to the solid's closure, or to its boundary alone (`surface`): a segment
    /// between two sections of a polycone, or of a union's operands, can run inside it
    /// (tested at the middles of [`BOUNDARY_PARTS`] parts of each stretch on a surface).
    fn clipped_edges(
        &self,
        leaves: &Leaves,
        s: u32,
        to_local: &Affine,
        surface: bool,
    ) -> Vec<Segment> {
        let info = &self.solids[s as usize];
        if info.unsupported.is_some() {
            return Vec::new();
        }
        let mut out = Vec::new();
        let mut st = Vec::new();
        for seg in &info.edges {
            let (p0, p1) = (to_local.apply_inv(seg[0]), to_local.apply_inv(seg[1]));
            self.classify(leaves, s, to_local, p0, p1, &mut st);
            let at = |t: f64| add(p0, scale(sub(p1, p0), t));
            if surface {
                // Surface stretches cut in parts, each kept where on the boundary.
                let mut parts = Vec::new();
                for &(a, b, what) in &st {
                    if what != Contains::Surface {
                        parts.push((a, b, what));
                        continue;
                    }
                    for k in 0..BOUNDARY_PARTS {
                        let n = BOUNDARY_PARTS as f64;
                        let (u, v) = (a + (b - a) * k as f64 / n, a + (b - a) * (k + 1) as f64 / n);
                        let q = to_local.apply(at(0.5 * (u + v)));
                        let w = if self.on_boundary(s, q) {
                            Contains::Surface
                        } else {
                            Contains::Inside
                        };
                        parts.push((u, v, w));
                    }
                }
                st = parts;
            }
            let mut open: Option<(f64, f64)> = None;
            for &(a, b, what) in &st {
                let keep = match what {
                    Contains::Surface => true,
                    Contains::Inside => !surface,
                    _ => false,
                };
                match (&mut open, keep) {
                    (Some(o), true) if o.1 == a => o.1 = b,
                    (_, true) => {
                        if let Some(o) = open.take() {
                            out.push([at(o.0), at(o.1)]);
                        }
                        open = Some((a, b));
                    }
                    (_, false) => {
                        if let Some(o) = open.take() {
                            out.push([at(o.0), at(o.1)]);
                        }
                    }
                }
            }
            if let Some(o) = open {
                out.push([at(o.0), at(o.1)]);
            }
        }
        out
    }

    /// The stretches of `segs` (those whose box meets `within`) where solid `s` (the
    /// problem's solid `other`) says `want`, beyond the tolerance, into `seed`; returns
    /// the segments traced.
    #[allow(clippy::too_many_arguments)]
    fn seed_from(
        &self,
        leaves: &Leaves,
        segs: &[Segment],
        within: &Aabb,
        (s, other): (u32, usize),
        to_local: &Affine,
        want: Contains,
        seed: &mut Option<Seed>,
        make: impl Fn() -> Seed,
    ) -> u64 {
        let mut st = Vec::new();
        let mut traced = 0;
        for seg in segs {
            if !seg_box(seg).overlaps(within) {
                continue;
            }
            traced += 1;
            self.classify(leaves, s, to_local, seg[0], seg[1], &mut st);
            let full = norm(sub(seg[1], seg[0]));
            for &(a, b, what) in &st {
                if what != want || (b - a) * full < MIN_STRETCH {
                    continue;
                }
                let at = |t: f64| add(seg[0], scale(sub(seg[1], seg[0]), t));
                let on = [a > 0.0, b < 1.0];
                let len = (b - a) * full;
                let bound = match on {
                    [true, true] => 0.5 * len,
                    [true, false] | [false, true] => len,
                    [false, false] => f64::INFINITY,
                };
                seed.get_or_insert_with(&make).grow(Stretch {
                    p0: at(a),
                    p1: at(b),
                    other,
                    on,
                    bound,
                });
            }
        }
        traced
    }

    /// Pass 2 over one volume: its seeds, and the segments traced.
    fn edge_seeds(
        &self,
        j: usize,
        job: &Job<'_>,
        found: &HashSet<(usize, ProblemKind)>,
        leaves: &Leaves,
    ) -> (u64, Vec<Seed>) {
        let lvl = job.level;
        let n = lvl.entries.len();
        let mut segs: Vec<Option<Vec<Segment>>> = vec![None; n];
        let get = |e: u32, segs: &mut Vec<Option<Vec<Segment>>>| {
            if segs[e as usize].is_none() {
                let s = lvl.entries[e as usize].solid;
                segs[e as usize] =
                    Some(self.clipped_edges(leaves, s, &job.to_local[e as usize], false));
            }
        };
        let blank = |kind| {
            move || Seed {
                job: j,
                kind,
                bbox: Aabb::EMPTY,
                longest: 0.0,
                point: [0.0; 3],
                stretches: Vec::new(),
            }
        };
        let mut seeds = Vec::new();
        let mut traced = 0;
        // Overlaps: pairs whose boxes meet, by a sweep along x.
        let mut ids = job.ids.clone();
        ids.sort_by(|&a, &b| {
            job.boxes[a as usize].lo[0]
                .total_cmp(&job.boxes[b as usize].lo[0])
                .then(a.cmp(&b))
        });
        let mut pairs = Vec::new();
        for (i, &a) in ids.iter().enumerate() {
            let ba = &job.boxes[a as usize];
            for &b in &ids[i + 1..] {
                let bb = &job.boxes[b as usize];
                if bb.lo[0] > ba.hi[0] {
                    break;
                }
                if ba.overlaps(bb) {
                    pairs.push((a.min(b), a.max(b)));
                }
            }
        }
        pairs.sort_unstable();
        for (a, b) in pairs {
            if lvl.entries[a as usize].many || lvl.entries[b as usize].many {
                continue;
            }
            let kind = ProblemKind::Overlap { a, b };
            if found.contains(&(j, kind)) {
                continue;
            }
            get(a, &mut segs);
            get(b, &mut segs);
            let within = job.boxes[a as usize].intersect(&job.boxes[b as usize]);
            let mut seed = None;
            for (x, y, other) in [(a, b, 1), (b, a, 0)] {
                let sy = lvl.entries[y as usize].solid;
                traced += self.seed_from(
                    leaves,
                    segs[x as usize].as_deref().expect("made"),
                    &within,
                    (sy, other),
                    &job.to_local[y as usize],
                    Contains::Inside,
                    &mut seed,
                    blank(kind),
                );
            }
            seeds.extend(seed);
        }
        // Protrusions: each daughter's segments out of the mother, the mother's inside it.
        // The mother's only where they lie on its surface: a daughter around a segment
        // inside the mother (between two of its sections) can be wholly inside it.
        if let Some(m) = job.mother {
            let mother_segs = self.clipped_edges(leaves, m, &Affine::IDENTITY, true);
            let mbox = self.solids[m as usize].bbox;
            for &d in &job.ids {
                let kind = ProblemKind::Protrusion { d };
                if found.contains(&(j, kind)) {
                    continue;
                }
                get(d, &mut segs);
                let dbox = job.boxes[d as usize];
                let mut seed = None;
                traced += self.seed_from(
                    leaves,
                    segs[d as usize].as_deref().expect("made"),
                    &Aabb::INFINITE,
                    (m, 1),
                    &Affine::IDENTITY,
                    Contains::Outside,
                    &mut seed,
                    blank(kind),
                );
                if dbox.overlaps(&mbox) {
                    traced += self.seed_from(
                        leaves,
                        &mother_segs,
                        &dbox,
                        (lvl.entries[d as usize].solid, 0),
                        &job.to_local[d as usize],
                        Contains::Inside,
                        &mut seed,
                        blank(kind),
                    );
                }
                seeds.extend(seed);
            }
        }
        (traced, seeds)
    }

    /// Pass 3 for one seed: lines tried, and the problem or why none was measured.
    #[allow(clippy::too_many_arguments)]
    fn refine_seed(
        &self,
        tr: &mut Tracer<'_>,
        buf: &mut Buf,
        job: &Job<'_>,
        sd: &Seed,
        opts: &CheckOptions,
        ids: &crate::instance::Instances,
        up: &(impl Fn(u32) -> Option<Vec<u32>> + Sync),
    ) -> (u64, Result<Problem, Unmet>) {
        let clip = match sd.kind {
            ProblemKind::Overlap { a, b } => {
                job.boxes[a as usize].intersect(&job.boxes[b as usize])
            }
            ProblemKind::Protrusion { d } => job.boxes[d as usize],
        };
        let padded = expand(&sd.bbox, sd.longest.max(1e-3));
        let mut bx = padded.intersect(&clip);
        if bx.is_empty() {
            bx = padded;
        }
        let side = |b: &Aabb| (0..3).map(|i| b.hi[i] - b.lo[i]).fold(0.0, f64::max);
        let sq = (opts.probes as f64 / 3.0).sqrt();
        let l0 = side(&bx);
        let mut h = (l0 / START_LINES_ACROSS / sq).min(opts.h / 2.0);
        let finest = l0 / UNMET_LINES_ACROSS / sq;
        let mut lines = 0u64;
        let trace = |bx: &Aabb, h: f64, tr: &mut Tracer<'_>, buf: &mut Buf, lines: &mut u64| {
            let grid = VolumeGrid {
                region: *bx,
                h,
                seed: opts.seed,
                probes: opts.probes,
            };
            let boxes = [*bx];
            let region = Region {
                boxes: &boxes,
                ids: &[0],
                grid: &grid,
            };
            let mut lens = vec![0u128; opts.probes];
            let mut acc = Acc::new();
            for (p, len) in lens.iter_mut().enumerate() {
                let l = grid.lattice(p);
                let out = run_task(self, tr, buf, job, &region, p, l.ka);
                *lines += out.lines;
                for (k, a) in &out.found {
                    if *k == sd.kind {
                        *len += a.len;
                        acc.merge(a);
                    }
                }
            }
            (lens, acc, grid.spacing())
        };
        let (mut lens, mut acc, mut s) = trace(&bx, h, tr, buf, &mut lines);
        while acc.segments == 0 && h > finest * (1.0 + 1e-9) {
            h = (h / 2.0).max(finest);
            (lens, acc, s) = trace(&bx, h, tr, buf, &mut lines);
        }
        if acc.segments == 0 {
            // A seed whose stretches reach nowhere (a boolean seam: no inside of its own
            // solid next to them) stays unmet.
            let (reach, point) = if opts.edge_reach {
                self.edge_reach(job, sd)
            } else {
                (0.0, sd.point)
            };
            if reach > 0.0 {
                let p = Problem {
                    reach,
                    edge_reach: reach,
                    bbox: sd.bbox,
                    by_probe: vec![0.0; opts.probes],
                    ..self.problem_at(job, sd.kind, Pass::EdgesAlone, point, ids, up)
                };
                return (lines, Ok(p));
            }
            return (
                lines,
                Err(Unmet {
                    volume: job.volumes[0],
                    kind: sd.kind,
                    chains: chains_of(job, sd.kind),
                    many: many_of(job, sd.kind),
                    point: sd.point,
                    length: sd.longest,
                }),
            );
        }
        // Push out the sides the problem reaches, until it is enclosed.
        loop {
            let eps = 1e-9 * (1.0 + side(&bx));
            let mut grown = bx;
            for i in 0..3 {
                let w = bx.hi[i] - bx.lo[i];
                if acc.bbox.lo[i] <= bx.lo[i] + eps && bx.lo[i] > clip.lo[i] + eps {
                    grown.lo[i] = (bx.lo[i] - w).max(clip.lo[i]);
                }
                if acc.bbox.hi[i] >= bx.hi[i] - eps && bx.hi[i] < clip.hi[i] - eps {
                    grown.hi[i] = (bx.hi[i] + w).min(clip.hi[i]);
                }
            }
            if grown == bx || lines >= SEED_LINE_BUDGET {
                break;
            }
            bx = grown;
            let r = trace(&bx, h, tr, buf, &mut lines);
            if r.1.segments == 0 {
                break;
            }
            (lens, acc, s) = r;
        }
        let by_probe = lens.iter().map(|&l| l as f64 / FIXED * s * s).collect();
        let mut p = self.measure(job, sd.kind, by_probe, &acc, Pass::Edges, ids, up);
        // Only where it decides the report: what the lines measured is below the
        // threshold both ways.
        if opts.edge_reach && p.depth < opts.min_depth && p.reach < opts.min_depth {
            let (reach, _) = self.edge_reach(job, sd);
            p.edge_reach = reach;
            p.reach = p.reach.max(reach);
        }
        (lines, Ok(p))
    }

    /// The farthest a point of a seed's stretches lies inside the other solid (out of the
    /// mother), and that point: stretches by bound while one could reach farther; along
    /// each, evenly spread points, then a golden-section search around the farthest.
    fn edge_reach(&self, job: &Job<'_>, sd: &Seed) -> (f64, Vec3) {
        let mut best = (0.0, sd.point);
        for st in &sd.stretches {
            if best.0 >= st.bound {
                break;
            }
            let (solid, t) = solid_of(job, sd.kind, st.other);
            // A point of a's edge counts only with a's inside next to it (so that inside is
            // in b, or out of the mother). A mother's edge is on its boundary already
            // (clipped so), and what is next to it outside the mother is in the daughter.
            let own = 1 - st.other;
            let mother_edge = matches!(sd.kind, ProblemKind::Protrusion { .. }) && own == 1;
            let (own_solid, own_t) = solid_of(job, sd.kind, own);
            let f = |u: f64| {
                let p = st.at(u);
                if !mother_edge && !self.next_to_inside(own_solid, own_t, p) {
                    return 0.0;
                }
                self.distance_to_surface(solid, t, p)
                    .map_or(0.0, |d| d.min(st.bound_at(u)))
            };
            let mut tried: Vec<(f64, f64)> = Vec::new();
            for (k, on) in st.on.iter().enumerate() {
                // An end inside the other (a corner) can be the farthest.
                if !on {
                    tried.push((k as f64, f(k as f64)));
                }
            }
            let n = STRETCH_SAMPLES as f64 + 1.0;
            for k in 1..=STRETCH_SAMPLES {
                let u = k as f64 / n;
                tried.push((u, f(u)));
            }
            let &(u0, d0) = tried
                .iter()
                .max_by(|x, y| x.1.total_cmp(&y.1).then(y.0.total_cmp(&x.0)))
                .expect("points tried");
            let (mut bu, mut bd) = (u0, d0);
            // Golden-section search over the samples' neighbours.
            let (mut lo, mut hi) = ((u0 - 1.0 / n).max(0.0), (u0 + 1.0 / n).min(1.0));
            let r = 0.5 * (5f64.sqrt() - 1.0);
            let (mut x1, mut x2) = (hi - r * (hi - lo), lo + r * (hi - lo));
            let (mut f1, mut f2) = (f(x1), f(x2));
            for _ in 0..STRETCH_STEPS {
                for (x, fx) in [(x1, f1), (x2, f2)] {
                    if fx > bd {
                        (bu, bd) = (x, fx);
                    }
                }
                if f1 >= f2 {
                    hi = x2;
                    (x2, f2) = (x1, f1);
                    x1 = hi - r * (hi - lo);
                    f1 = f(x1);
                } else {
                    lo = x1;
                    (x1, f1) = (x2, f2);
                    x2 = lo + r * (hi - lo);
                    f2 = f(x2);
                }
            }
            for (x, fx) in [(x1, f1), (x2, f2)] {
                if fx > bd {
                    (bu, bd) = (x, fx);
                }
            }
            if bd > best.0 {
                best = (bd, st.at(bu));
            }
        }
        best
    }

    /// Passes 2 and 3 over every job, for the pairs pass 1 found nothing for.
    /// Returns `false` if cancelled.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn check_edges(
        &self,
        jobs: &[Job<'_>],
        found: &HashSet<(usize, ProblemKind)>,
        opts: &CheckOptions,
        check: &mut Check,
        problems: &mut Vec<Problem>,
        ids: &crate::instance::Instances,
        up: &(impl Fn(u32) -> Option<Vec<u32>> + Sync),
        cancelled: &AtomicBool,
        progress: &mut dyn FnMut(&str),
    ) -> bool {
        let is_cancelled = || cancelled.load(Ordering::Relaxed);
        if is_cancelled() {
            return false;
        }
        progress("pass 2/3: edges");
        let t2 = std::time::Instant::now();
        let leaves = Leaves((0..self.solids.len()).map(|_| OnceLock::new()).collect());
        let per_job: Vec<(u64, Vec<Seed>)> = jobs
            .par_iter()
            .enumerate()
            .map(|(j, job)| {
                if is_cancelled() {
                    return (0, Vec::new());
                }
                self.edge_seeds(j, job, found, &leaves)
            })
            .collect();
        if is_cancelled() {
            return false;
        }
        let mut seeds = Vec::new();
        for (t, s) in per_job {
            check.edge_segments += t;
            seeds.extend(s);
        }
        check.seeds = seeds.len();
        check.seconds[1] = t2.elapsed().as_secs_f64();
        let t3 = std::time::Instant::now();
        const SEED_WAVE: usize = 64;
        let total = seeds.len();
        for (wi, wave) in seeds.chunks(SEED_WAVE).enumerate() {
            if is_cancelled() {
                return false;
            }
            let done = wi * SEED_WAVE;
            progress(&format!("pass 3/3: refining seeds ({done}/{total})"));
            let outs: Vec<Option<(u64, Result<Problem, Unmet>)>> = wave
                .par_iter()
                .map_init(
                    || (Tracer::new(self, opts.brute, Depth::All), Buf::default()),
                    |(tr, b), sd| {
                        if is_cancelled() {
                            return None;
                        }
                        Some(self.refine_seed(tr, b, &jobs[sd.job], sd, opts, ids, up))
                    },
                )
                .collect();
            if is_cancelled() {
                return false;
            }
            for item in outs.into_iter().flatten() {
                let (lines, r) = item;
                check.seed_lines += lines;
                match r {
                    Ok(p) => problems.push(p),
                    Err(u) => check.unmet.push(u),
                }
            }
        }
        check.seconds[2] = t3.elapsed().as_secs_f64();
        true
    }
}
