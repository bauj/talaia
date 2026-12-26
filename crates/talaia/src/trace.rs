//! Line tracing (design.md, section 6), after llevant's `trace.rs`: segments covering
//! each line, with the labels points get.
//!
//! For one line in one volume (a level):
//!
//! 1. **Candidates**: the daughters (assemblies opened, as for points) whose box the line
//!    crosses, each with the range of `t` over which it may hold the line (BVH, octree
//!    leaves, or every daughter for brute force), clipped to the daughter's own solid
//!    box (part of what [`Geometry::contains`] says).
//! 2. **Runs**: each candidate's surfaces are intersected with the line in its own frame,
//!    and the solid is evaluated with [`Geometry::contains`], as for points, at the
//!    midpoint between consecutive crossings, never by sign changes.
//! 3. **Pieces**: run ends closer than the tolerance are snapped together, so coincident
//!    surfaces leave no slivers; a sweep gives each stretch what section 6 gives a point
//!    there: two ONLY daughters an overlap, one entered, else the MANY ones, else an
//!    unsupported daughter, else on-surface, else the mother's own material.
//! 4. **Below**: a piece in one daughter is traced again in its volume. On a piece held
//!    by MANY daughters only, each is traced, and piece by piece the deepest path wins,
//!    the first defined on a tie: MANY rule 4, as it decides each point.
//!
//! The same tracer with every daughter a candidate is the brute-force reference
//! ([`crate::reference::trace`]); the two agree as [`traces_agree`] says.
//!
//! Lines keep one parameter `t` at every level. A scaling placement (a ROOT matrix
//! with a scale) gives the daughter's frame a direction of another length: it is
//! normalised there and its parameter is `k·t`.

use std::mem;

use rayon::prelude::*;

use crate::expr;
use crate::geometry::{Contains, Geometry, VolumeKind};
use crate::intern;
use crate::locate::{Level, STATUSES, decode};
use crate::reference::{Depth, Label, MAX_DEPTH, Status, cut_len};
use crate::surface::Side;
use crate::transform::{Affine, Kind};
use crate::vec3::{Vec3, add, norm, scale, sub};

/// A line `origin + t·dir` for `t` in `[t_min, t_max]`, in the world frame. `dir` must be
/// a unit vector and the range finite.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Line {
    pub origin: Vec3,
    pub dir: Vec3,
    pub t_min: f64,
    pub t_max: f64,
}

impl Line {
    /// The line `origin + t·dir`, `t` in `[t_min, t_max]`; `dir` is normalised (so `t`
    /// is in mm).
    pub fn new(origin: Vec3, dir: Vec3, t_min: f64, t_max: f64) -> Line {
        let n = norm(dir);
        Line {
            origin,
            dir: scale(dir, 1.0 / n),
            t_min,
            t_max,
        }
    }

    /// The segment from `a` to `b` (`t` from 0 to their distance).
    pub fn between(a: Vec3, b: Vec3) -> Line {
        let d = sub(b, a);
        Line::new(a, d, 0.0, norm(d))
    }

    pub fn at(&self, t: f64) -> Vec3 {
        add(self.origin, scale(self.dir, t))
    }
}

/// `surface_in` / `surface_out` of a segment end that is not on a surface.
pub const NO_SURFACE: u32 = u32::MAX;

/// Segments of a batch of lines, ragged: line `i` has segments `offsets[i] ..
/// offsets[i + 1]`, in order, covering `[t_min, t_max]` without gaps.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Tracing {
    pub offsets: Vec<usize>,
    pub t0: Vec<f64>,
    pub t1: Vec<f64>,
    /// Label id of each segment, into `labels`, numbered by first occurrence.
    pub ids: Vec<u32>,
    /// The shape (index in [`Geometry::shapes`]) at each end, or [`NO_SURFACE`].
    pub surface_in: Vec<u32>,
    pub surface_out: Vec<u32>,
    pub labels: Vec<Label>,
}

/// One segment, for [`Geometry::trace_line`].
#[derive(Clone, Debug, PartialEq)]
pub struct Segment {
    pub t0: f64,
    pub t1: f64,
    pub label: Label,
    pub surface_in: Option<u32>,
    pub surface_out: Option<u32>,
}

impl Tracing {
    pub fn line_count(&self) -> usize {
        self.offsets.len().saturating_sub(1)
    }

    /// Segment indices of line `i`.
    pub fn segments(&self, i: usize) -> std::ops::Range<usize> {
        self.offsets[i]..self.offsets[i + 1]
    }

    pub fn segment(&self, k: usize) -> Segment {
        let s = |x: u32| (x != NO_SURFACE).then_some(x);
        Segment {
            t0: self.t0[k],
            t1: self.t1[k],
            label: self.labels[self.ids[k] as usize].clone(),
            surface_in: s(self.surface_in[k]),
            surface_out: s(self.surface_out[k]),
        }
    }

    /// The segments of line `i`.
    pub fn line(&self, i: usize) -> Vec<Segment> {
        self.segments(i).map(|k| self.segment(k)).collect()
    }
}

/// Lines per parallel task, at most (llevant's value).
const LINE_CHUNK: usize = 64;

/// Lines per task for a batch of `n`: small batches (an image's rows) still give every
/// thread several tasks. Results do not depend on it.
pub(crate) fn chunk_len(n: usize) -> usize {
    (n / (8 * rayon::current_num_threads())).clamp(1, LINE_CHUNK)
}

/// On-surface segments up to this long (mm) are slivers [`traces_agree`] passes over
/// (llevant's 1e-6 cm).
pub const SLIVER: f64 = 1e-5;

/// The line in a level's frame: the point at `t` is `o + (k·t)·d`, `d` a unit vector.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Frame {
    pub(crate) o: Vec3,
    pub(crate) d: Vec3,
    pub(crate) k: f64,
}

impl Frame {
    #[inline]
    pub(crate) fn at(&self, t: f64) -> Vec3 {
        add(self.o, scale(self.d, self.k * t))
    }

    /// The line in the frame `t` (mother → daughter) maps to.
    fn through(&self, t: &Affine) -> Frame {
        let o = t.apply(self.o);
        let d = t.apply_dir(self.d);
        if t.kind() == Kind::General {
            let n = norm(d);
            Frame {
                o,
                d: scale(d, 1.0 / n),
                k: self.k * n,
            }
        } else {
            Frame { o, d, k: self.k }
        }
    }
}

/// A candidate of a level: entry `entry` over `[lo, hi]`, the line in its solid's frame.
#[derive(Clone, Copy)]
pub(crate) struct Cand {
    pub(crate) entry: u32,
    lo: f64,
    hi: f64,
    pub(crate) fr: Frame,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum RunKind {
    Inside,
    Surface,
    Unsupported,
}

/// A stretch where one candidate's solid says one thing.
#[derive(Clone, Copy)]
pub(crate) struct Run {
    pub(crate) t0: f64,
    pub(crate) t1: f64,
    pub(crate) s0: u32,
    pub(crate) s1: u32,
    /// Index in the level's candidates.
    pub(crate) cand: u32,
    pub(crate) kind: RunKind,
}

/// Run ends closer than the tolerance, snapped to `rep`.
#[derive(Clone, Copy)]
struct Cluster {
    first: f64,
    rep: f64,
    surface: u32,
}

/// What a stretch of a level is, as section 6 decides a point.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum What {
    /// In one ONLY daughter.
    Enter,
    /// In MANY daughters only.
    Many,
    Overlap,
    Unsupported,
    Surface,
    /// In none: the mother's material (or outside an assembly world).
    Mother,
}

/// A stretch with one decision; `set` indexes `Buf::sets` (candidates, in entry order).
#[derive(Clone, Copy)]
struct Piece {
    t0: f64,
    t1: f64,
    s0: u32,
    s1: u32,
    what: What,
    set: (usize, usize),
}

/// Buffers for one depth of the descent.
#[derive(Default)]
pub(crate) struct Buf {
    pub(crate) cands: Vec<Cand>,
    hits: Vec<(u32, f64, f64)>,
    shapes: Vec<u32>,
    roots: Vec<f64>,
    cross: Vec<(f64, u32)>,
    pub(crate) runs: Vec<Run>,
    ends: Vec<(f64, u32, bool)>,
    clusters: Vec<Cluster>,
    active: Vec<usize>,
    pieces: Vec<Piece>,
    sets: Vec<u32>,
    /// The snapped ends in order, each once, with their surfaces (from [`snap`]).
    reps: Vec<(f64, u32)>,
    /// [`sweep`]'s candidates of one stretch.
    set: Vec<u32>,
}

/// A segment of the current line; its label is `Tracer::keys[key.0..key.1]`.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Seg {
    pub(crate) t0: f64,
    pub(crate) t1: f64,
    pub(crate) s0: u32,
    pub(crate) s1: u32,
    pub(crate) key: (usize, usize),
}

pub(crate) struct Tracer<'g> {
    g: &'g Geometry,
    brute: bool,
    /// The path length at which tracing stops ([`Depth::cut`]).
    cut: usize,
    /// One buffer per depth, boxed so that taking one out and back moves a pointer.
    bufs: Vec<Option<Box<Buf>>>,
    /// [`Tracer::top`]'s pieces.
    top_pieces: Vec<(f64, f64, u32, u32, Option<RunKind>)>,
    /// Buffers for MANY stretches: lists of parts, parts, and [`Tracer::deepest`]'s own.
    part_lists: Vec<Vec<Vec<Seg>>>,
    parts: Vec<Vec<Seg>>,
    cuts: Vec<(f64, u32)>,
    at: Vec<usize>,
    key: Vec<u32>,
    /// Placements of the current path.
    path: Vec<u32>,
    keys: Vec<u32>,
    chains: Vec<&'g [u32]>,
    /// With it, tracing stops after the first segment whose encoded label it holds for
    /// (first hits): the segments before it and that one are those of a whole trace.
    pub(crate) stop: Option<&'g StopAt<'g>>,
    /// Whether `stop` is heeded: not inside the parts of a MANY stretch, where the
    /// deepest part decides.
    stopping: bool,
    /// Whether `stop` held for a segment of the current line.
    pub(crate) stopped: bool,
    stop_scratch: Vec<u32>,
}

/// A test on encoded labels, with a scratch buffer.
pub(crate) type StopAt<'a> = dyn Fn(&[u32], &mut Vec<u32>) -> bool + Sync + 'a;

#[inline]
fn mid(a: f64, b: f64) -> f64 {
    a + 0.5 * (b - a)
}

impl<'g> Tracer<'g> {
    pub(crate) fn new(g: &'g Geometry, brute: bool, depth: Depth) -> Self {
        Tracer {
            g,
            brute,
            cut: depth.cut(),
            bufs: Vec::new(),
            top_pieces: Vec::new(),
            part_lists: Vec::new(),
            parts: Vec::new(),
            cuts: Vec::new(),
            at: Vec::new(),
            key: Vec::new(),
            path: Vec::new(),
            keys: Vec::new(),
            chains: Vec::new(),
            stop: None,
            stopping: true,
            stopped: false,
            stop_scratch: Vec::new(),
        }
    }

    /// Trace `l` into `out`; each segment's label is in [`Tracer::keys`].
    pub(crate) fn line(&mut self, l: &Line, out: &mut Vec<Seg>) {
        self.keys.clear();
        self.path.clear();
        self.stopped = false;
        self.stopping = true;
        out.clear();
        let g = self.g;
        let fr = Frame {
            o: l.origin,
            d: l.dir,
            k: 1.0,
        };
        match g.volumes[g.world as usize].kind {
            VolumeKind::Solid { solid, .. } => self.top(solid, fr, l.t_min, l.t_max, out),
            VolumeKind::Assembly => self.volume(
                g.world, fr, l.t_min, l.t_max, NO_SURFACE, NO_SURFACE, 0, false, out,
            ),
        }
    }

    /// The encoded labels of the segments of the last [`Tracer::line`].
    pub(crate) fn keys(&self) -> &[u32] {
        &self.keys
    }

    /// Depth `depth`'s buffers, until given back with [`Tracer::give`].
    fn buf(&mut self, depth: usize) -> Box<Buf> {
        if self.bufs.len() <= depth {
            self.bufs.resize_with(depth + 1, || None);
        }
        self.bufs[depth].take().unwrap_or_default()
    }

    fn give(&mut self, depth: usize, b: Box<Buf>) {
        self.bufs[depth] = Some(b);
    }

    /// The world solid over the line: outside, on its surface, unsupported, or inside
    /// (then the world volume's level).
    fn top(&mut self, solid: u32, fr: Frame, ta: f64, tb: f64, out: &mut Vec<Seg>) {
        let g = self.g;
        let mut b = self.buf(0);
        b.runs.clear();
        if let Some((lo, hi)) = clip(&g.solids[solid as usize].bbox, &fr, ta, tb, true) {
            let c = Cand {
                entry: 0,
                lo,
                hi,
                fr,
            };
            self.solid_runs(solid, &c, 0, &mut b);
        }
        snap(&mut b, ta, tb, NO_SURFACE, NO_SURFACE, g.tolerance);
        // One candidate: runs never overlap.
        let mut pieces = mem::take(&mut self.top_pieces);
        pieces.clear();
        b.runs.sort_by(|x, y| x.t0.total_cmp(&y.t0));
        let mut next = 0;
        for w in b.reps.windows(2) {
            let ((x, sx), (y, sy)) = (w[0], w[1]);
            if !(y > x) {
                continue;
            }
            while next < b.runs.len() && b.runs[next].t1 <= x {
                next += 1;
            }
            let kind = b
                .runs
                .get(next)
                .filter(|r| r.t0 <= x && r.t1 > x)
                .map(|r| r.kind);
            match pieces.last_mut() {
                Some(p) if p.1 == x && p.4 == kind => {
                    p.1 = y;
                    p.3 = sy;
                }
                _ => pieces.push((x, y, sx, sy, kind)),
            }
        }
        self.give(0, b);
        for &(t0, t1, s0, s1, kind) in &pieces {
            if self.stopped {
                break;
            }
            match kind {
                Some(RunKind::Inside) => self.volume(g.world, fr, t0, t1, s0, s1, 0, true, out),
                Some(RunKind::Surface) => self.emit(out, t0, t1, s0, s1, Status::OnSurface, false),
                Some(RunKind::Unsupported) => {
                    self.emit(out, t0, t1, s0, s1, Status::Unsupported, false)
                }
                None => self.emit(out, t0, t1, s0, s1, Status::Outside, false),
            }
        }
        self.top_pieces = pieces;
    }

    /// Trace `[ta, tb]` of the line, inside volume `v` (in its frame `fr`) at the end of
    /// `self.path`; `sa`, `sb` are the surfaces at the ends. `bounded` is false for an
    /// assembly world, which holds nothing of its own.
    #[allow(clippy::too_many_arguments)]
    fn volume(
        &mut self,
        v: u32,
        fr: Frame,
        ta: f64,
        tb: f64,
        sa: u32,
        sb: u32,
        depth: usize,
        bounded: bool,
        out: &mut Vec<Seg>,
    ) {
        let g = self.g;
        let lvl: &'g Level = g
            .search
            .level_of(v)
            .expect("a volume that holds points has a level");
        if depth > MAX_DEPTH || depth + lvl.nest as usize > MAX_DEPTH {
            self.emit(out, ta, tb, sa, sb, Status::TooDeep, false);
            return;
        }
        let mut b = self.buf(depth);
        self.candidates(lvl, &fr, ta, tb, &mut b);
        b.runs.clear();
        for ci in 0..b.cands.len() {
            let c = b.cands[ci];
            let solid = lvl.entries[c.entry as usize].solid;
            self.solid_runs(solid, &c, ci as u32, &mut b);
        }
        snap(&mut b, ta, tb, sa, sb, g.tolerance);
        sweep(&mut b, lvl);
        // Deeper levels use deeper buffers: `b` stays out while they are traced.
        let (pieces, sets, cands) = (&b.pieces, &b.sets, &b.cands);
        for p in pieces {
            if self.stopped {
                break;
            }
            let set = &sets[p.set.0..p.set.1];
            let chain = |ci: u32| lvl.chain(&lvl.entries[cands[ci as usize].entry as usize]);
            match p.what {
                What::Enter => {
                    let c = cands[set[0] as usize];
                    self.enter(chain(set[0]), &c, p, depth, out);
                }
                What::Many => {
                    // Full depth, so the deepest full path wins; cut after.
                    let cut = mem::replace(&mut self.cut, usize::MAX);
                    let stopping = mem::replace(&mut self.stopping, false);
                    let mut parts = self.part_lists.pop().unwrap_or_default();
                    for &ci in set {
                        let mut part = self.parts.pop().unwrap_or_default();
                        part.clear();
                        self.enter(chain(ci), &cands[ci as usize], p, depth, &mut part);
                        parts.push(part);
                    }
                    self.cut = cut;
                    self.stopping = stopping;
                    self.deepest(&parts, out);
                    self.parts.append(&mut parts);
                    self.part_lists.push(parts);
                }
                What::Mother if bounded => {
                    self.emit(out, p.t0, p.t1, p.s0, p.s1, Status::Inside, false)
                }
                What::Mother => {
                    let path = mem::take(&mut self.path);
                    self.emit(out, p.t0, p.t1, p.s0, p.s1, Status::Outside, false);
                    self.path = path;
                }
                What::Overlap | What::Unsupported | What::Surface => {
                    self.chains.clear();
                    self.chains.extend(set.iter().map(|&ci| chain(ci)));
                    let status = match p.what {
                        What::Overlap => Status::Overlap,
                        What::Unsupported => Status::Unsupported,
                        _ => Status::OnSurface,
                    };
                    self.emit(out, p.t0, p.t1, p.s0, p.s1, status, true);
                }
            }
        }
        self.give(depth, b);
    }

    /// Trace piece `p` inside candidate `c` reached through `chain`.
    fn enter(&mut self, chain: &[u32], c: &Cand, p: &Piece, depth: usize, out: &mut Vec<Seg>) {
        let g = self.g;
        let n = self.path.len();
        self.path.extend_from_slice(chain);
        if self.path.len() >= self.cut {
            self.emit(out, p.t0, p.t1, p.s0, p.s1, Status::Inside, false);
            self.path.truncate(n);
            return;
        }
        let v = g.placements[*chain.last().unwrap() as usize].volume;
        self.volume(
            v,
            c.fr,
            p.t0,
            p.t1,
            p.s0,
            p.s1,
            depth + chain.len(),
            true,
            out,
        );
        self.path.truncate(n);
    }

    /// MANY rule 4 along the line: of `parts` (each covering the same range, in
    /// definition order), where several hold the line the deepest path wins, the first
    /// on a tie.
    fn deepest(&mut self, parts: &[Vec<Seg>], out: &mut Vec<Seg>) {
        let (mut cuts, mut at, mut key) = (
            mem::take(&mut self.cuts),
            mem::take(&mut self.at),
            mem::take(&mut self.key),
        );
        cuts.clear();
        for s in parts.iter().flatten() {
            cuts.push((s.t0, s.s0));
            cuts.push((s.t1, s.s1));
        }
        cuts.sort_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
        cuts.dedup_by(|b, a| a.0 == b.0);
        at.clear();
        at.resize(parts.len(), 0);
        for w in cuts.windows(2) {
            let ((x, sx), (y, sy)) = (w[0], w[1]);
            let mut best: Option<Seg> = None;
            for (i, part) in parts.iter().enumerate() {
                while at[i] < part.len() && part[at[i]].t1 <= x {
                    at[i] += 1;
                }
                let Some(s) = part.get(at[i]).filter(|s| s.t0 <= x) else {
                    continue;
                };
                let len = |s: &Seg| self.keys[s.key.0 + 1];
                if best.is_none_or(|b| len(s) > len(&b)) {
                    best = Some(*s);
                }
            }
            let s = best.expect("MANY parts cover their piece");
            key.clear();
            key.extend_from_slice(&self.keys[s.key.0..s.key.1]);
            // The key: status, path length, path, involved.
            let path = &key[2..2 + key[1] as usize];
            if let Some(k) = cut_len(self.g, path, self.cut) {
                let inside = STATUSES.iter().position(|&s| s == Status::Inside).unwrap();
                // The cut path, then the cut key in its place.
                key.truncate(2 + k);
                key[0] = inside as u32;
                key[1] = k as u32;
                key.push(0);
            }
            self.push(out, x, y, sx, sy, &key);
            if self.stopped {
                break;
            }
        }
        (self.cuts, self.at, self.key) = (cuts, at, key);
    }

    /// Append a segment with status `status` on `self.path` (and `self.chains` as the
    /// daughters involved when `involved`), merged into the previous one when it has
    /// the same label.
    #[allow(clippy::too_many_arguments)]
    fn emit(
        &mut self,
        out: &mut Vec<Seg>,
        t0: f64,
        t1: f64,
        s0: u32,
        s1: u32,
        status: Status,
        involved: bool,
    ) {
        let start = self.keys.len();
        self.keys
            .push(STATUSES.iter().position(|&s| s == status).unwrap() as u32);
        self.keys.push(self.path.len() as u32);
        self.keys.extend_from_slice(&self.path);
        if involved {
            self.chains.sort_unstable();
            self.chains.dedup();
            self.keys.push(self.chains.len() as u32);
            for c in &self.chains {
                self.keys.push(c.len() as u32);
                self.keys.extend_from_slice(c);
            }
        } else {
            self.keys.push(0);
        }
        self.join(out, t0, t1, s0, s1, start);
    }

    /// [`Tracer::emit`] with a label already encoded.
    fn push(&mut self, out: &mut Vec<Seg>, t0: f64, t1: f64, s0: u32, s1: u32, key: &[u32]) {
        let start = self.keys.len();
        self.keys.extend_from_slice(key);
        self.join(out, t0, t1, s0, s1, start);
    }

    fn join(&mut self, out: &mut Vec<Seg>, t0: f64, t1: f64, s0: u32, s1: u32, start: usize) {
        if let Some(prev) = out.last_mut()
            && prev.t1 == t0
            && self.keys[prev.key.0..prev.key.1] == self.keys[start..]
        {
            prev.t1 = t1;
            prev.s1 = s1;
            self.keys.truncate(start);
            return;
        }
        if self.stopping
            && let Some(stop) = self.stop
            && stop(&self.keys[start..], &mut self.stop_scratch)
        {
            self.stopped = true;
        }
        out.push(Seg {
            t0,
            t1,
            s0,
            s1,
            key: (start, self.keys.len()),
        });
    }

    /// The candidates of `lvl` along `[ta, tb]`, one per entry, in entry order, each with
    /// its range clipped to its solid's box and the line in its frame.
    fn candidates(&self, lvl: &Level, fr: &Frame, ta: f64, tb: f64, b: &mut Buf) {
        let g = self.g;
        let hits = &mut b.hits;
        hits.clear();
        let k = fr.k;
        let (ua, ub) = (k * ta, k * tb);
        if self.brute {
            hits.extend((0..lvl.entries.len() as u32).map(|i| (i, ta, tb)));
        } else {
            let bvh = |a: f64, z: f64, hits: &mut Vec<(u32, f64, f64)>| {
                lvl.bvh
                    .query_ray(fr.o, fr.d, a, z, |i, x, y| hits.push((i, x / k, y / k)));
            };
            match lvl
                .grid
                .as_ref()
                .and_then(|t| t.root.ray_range(fr.o, fr.d, ua, ub).map(|r| (t, r)))
            {
                Some((t, (ga, gb))) => {
                    if ga > ua {
                        bvh(ua, ga, hits);
                    }
                    if gb < ub {
                        bvh(gb, ub, hits);
                    }
                    t.walk(fr.o, fr.d, ga, gb, |leaf, a, z| {
                        for &i in leaf {
                            if let Some((x, y)) = lvl.boxes[i as usize].ray_range(fr.o, fr.d, a, z)
                            {
                                hits.push((i, x / k, y / k));
                            }
                        }
                    });
                }
                None => bvh(ua, ub, hits),
            }
            hits.extend(lvl.always.iter().map(|&i| (i, ta, tb)));
        }
        hull_per_entry(hits);
        // The BVH and octree only choose the candidates. Each takes the range brute
        // force gives it, so that no box of theirs (padded by about the tolerance) ends a
        // run inside a surface's band: the daughters left out are outside along the line
        // (their boxes miss it, or the octree proved them false over its leaves), so the
        // runs are those of brute force.
        for h in hits.iter_mut() {
            (h.1, h.2) = (ta, tb);
        }
        b.cands.clear();
        for &(i, lo, hi) in hits.iter() {
            let e = &lvl.entries[i as usize];
            let mut f = *fr;
            for &p in lvl.chain(e) {
                f = f.through(&g.placements[p as usize].transform);
            }
            if let Some((lo, hi)) = clip(&g.solids[e.solid as usize].bbox, &f, lo, hi, true) {
                b.cands.push(Cand {
                    entry: i,
                    lo,
                    hi,
                    fr: f,
                });
            }
        }
    }

    /// Push to `b.runs` the runs of `solid` over candidate `c`'s range: between the
    /// crossings of its surfaces, what [`Geometry::contains`] says at the midpoint.
    fn solid_runs(&self, solid: u32, c: &Cand, ci: u32, b: &mut Buf) {
        let g = self.g;
        let info = &g.solids[solid as usize];
        if info.unsupported.is_some() {
            // Unsupported where its box holds the point, exactly.
            let Some((lo, hi)) = clip(&info.bbox, &c.fr, c.lo, c.hi, false) else {
                return;
            };
            b.runs.push(Run {
                t0: lo,
                t1: hi,
                s0: NO_SURFACE,
                s1: NO_SURFACE,
                cand: ci,
                kind: RunKind::Unsupported,
            });
            return;
        }
        let code = &g.code[info.code.start as usize..info.code.end as usize];
        b.shapes.clear();
        b.shapes.extend(expr::leaves(code).map(|(s, _)| s));
        b.shapes.sort_unstable();
        b.shapes.dedup();
        b.cross.clear();
        let k = c.fr.k;
        for &s in &b.shapes {
            b.roots.clear();
            g.shapes[s as usize].crossings(c.fr.o, c.fr.d, k * c.lo, k * c.hi, &mut b.roots);
            for &u in &b.roots {
                let t = u / k;
                if t > c.lo && t < c.hi {
                    b.cross.push((t, s));
                }
            }
        }
        // Coincident crossings: the lowest shape.
        b.cross
            .sort_by(|x, y| x.0.total_cmp(&y.0).then(x.1.cmp(&y.1)));
        b.cross.push((c.hi, NO_SURFACE));
        let (mut prev, mut sprev) = (c.lo, NO_SURFACE);
        let mut open: Option<Run> = None;
        for &(t, s) in &b.cross {
            if t > prev {
                let kind = match g.contains(solid, c.fr.at(mid(prev, t))) {
                    Contains::Inside => Some(RunKind::Inside),
                    Contains::Surface => Some(RunKind::Surface),
                    Contains::Unsupported => Some(RunKind::Unsupported),
                    Contains::Outside => None,
                };
                match (&mut open, kind) {
                    (Some(r), Some(k)) if r.kind == k => {
                        r.t1 = t;
                        r.s1 = s;
                    }
                    (_, kind) => {
                        if let Some(r) = open.take() {
                            b.runs.push(r);
                        }
                        open = kind.map(|kind| Run {
                            t0: prev,
                            t1: t,
                            s0: sprev,
                            s1: s,
                            cand: ci,
                            kind,
                        });
                    }
                }
            }
            prev = t;
            sprev = s;
        }
        if let Some(r) = open {
            b.runs.push(r);
        }
    }
}

impl Tracer<'_> {
    /// For a check ([`crate::check`]): into `b`, the runs of every daughter of `lvl`
    /// whose box the stretch `[ta, tb]` of the line `o + t·d` (unit `d`, in the level's
    /// frame) crosses, and of `mother` (the level's own solid, if any) as one more
    /// candidate after them, entry [`u32::MAX`], snapped together as a trace snaps them.
    /// [`level_stretches`] gives the stretches between the snapped ends.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn level_runs(
        &self,
        lvl: &Level,
        mother: Option<u32>,
        o: Vec3,
        d: Vec3,
        ta: f64,
        tb: f64,
        b: &mut Buf,
    ) {
        let g = self.g;
        let fr = Frame { o, d, k: 1.0 };
        self.candidates(lvl, &fr, ta, tb, b);
        b.runs.clear();
        for ci in 0..b.cands.len() {
            let c = b.cands[ci];
            let solid = lvl.entries[c.entry as usize].solid;
            self.solid_runs(solid, &c, ci as u32, b);
        }
        if let Some(m) = mother {
            let c = Cand {
                entry: u32::MAX,
                lo: ta,
                hi: tb,
                fr,
            };
            b.cands.push(c);
            let ci = b.cands.len() as u32 - 1;
            if let Some((lo, hi)) = clip(&g.solids[m as usize].bbox, &fr, ta, tb, true) {
                self.solid_runs(m, &Cand { lo, hi, ..c }, ci, b);
            }
        }
        snap(b, ta, tb, NO_SURFACE, NO_SURFACE, g.tolerance);
        b.runs
            .sort_by(|x, y| x.t0.total_cmp(&y.t0).then(x.cand.cmp(&y.cand)));
    }

    /// Trace two specific solids (`cand = 0` and `cand = 1`) along `o + t·d` for `t ∈ [ta, tb]`
    /// in the mother frame, snapped together. Used by local placement checks (`check::local`).
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn pair_runs(
        &self,
        solid_a: u32,
        to_local_a: &Affine,
        solid_b: u32,
        to_local_b: &Affine,
        o: Vec3,
        d: Vec3,
        ta: f64,
        tb: f64,
        b: &mut Buf,
    ) {
        let g = self.g;
        let fr = Frame { o, d, k: 1.0 };
        b.cands.clear();
        b.runs.clear();
        for (ci, (solid, tf)) in [(solid_a, to_local_a), (solid_b, to_local_b)]
            .into_iter()
            .enumerate()
        {
            let lfr = fr.through(tf);
            if let Some((lo, hi)) = clip(&g.solids[solid as usize].bbox, &lfr, ta, tb, true) {
                let c = Cand {
                    entry: ci as u32,
                    lo,
                    hi,
                    fr: lfr,
                };
                b.cands.push(c);
                let idx = b.cands.len() as u32 - 1;
                self.solid_runs(solid, &c, idx, b);
            }
        }
        snap(b, ta, tb, NO_SURFACE, NO_SURFACE, g.tolerance);
        b.runs
            .sort_by(|x, y| x.t0.total_cmp(&y.t0).then(x.cand.cmp(&y.cand)));
    }
}

/// The snapped ends of [`Tracer::level_runs`] in order, each once, with the surface
/// named there.
pub(crate) fn level_stretches(b: &Buf) -> Vec<(f64, u32)> {
    b.reps.clone()
}

/// How far beyond a solid's box candidates' ranges reach (mm, plus a relative part):
/// well beyond the tolerance, so that a box's end, padded by about the tolerance, is never
/// a break of its own. Breaks are at crossings only, as in llevant; beyond the box
/// [`Geometry::contains`] says outside anyway.
const CLIP_PAD: f64 = 1e-6;

/// `[lo, hi]` of the line clipped to box `bb` in frame `f`, `bb` widened by [`CLIP_PAD`]
/// when `pad`.
fn clip(bb: &crate::bbox::Aabb, f: &Frame, lo: f64, hi: f64, pad: bool) -> Option<(f64, f64)> {
    let mut bb = *bb;
    if pad {
        for i in 0..3 {
            bb.lo[i] -= CLIP_PAD + 1e-11 * bb.lo[i].abs();
            bb.hi[i] += CLIP_PAD + 1e-11 * bb.hi[i].abs();
        }
    }
    let (a, z) = bb.ray_range(f.o, f.d, f.k * lo, f.k * hi)?;
    let (a, z) = (a / f.k, z / f.k);
    (a < z).then_some((a.max(lo), z.min(hi)))
}

/// One entry per daughter: the hull of its ranges, in entry order.
fn hull_per_entry(hits: &mut Vec<(u32, f64, f64)>) {
    hits.sort_unstable_by(|a, b| a.0.cmp(&b.0).then(a.1.total_cmp(&b.1)));
    let mut w = 0;
    for r in 0..hits.len() {
        let e = hits[r];
        if w > 0 && hits[w - 1].0 == e.0 {
            hits[w - 1].1 = hits[w - 1].1.min(e.1);
            hits[w - 1].2 = hits[w - 1].2.max(e.2);
        } else {
            hits[w] = e;
            w += 1;
        }
    }
    hits.truncate(w);
}

/// Snap run ends closer than `tol` together (onto `ta` or `tb` when near them), so
/// coincident surfaces of neighbouring daughters leave no slivers (llevant's `snap`).
fn snap(b: &mut Buf, ta: f64, tb: f64, sa: u32, sb: u32, tol: f64) {
    b.ends.clear();
    b.ends.push((ta, sa, true));
    b.ends.push((tb, sb, true));
    for r in &b.runs {
        b.ends.push((r.t0, r.s0, false));
        b.ends.push((r.t1, r.s1, false));
    }
    b.ends
        .sort_by(|x, y| x.0.total_cmp(&y.0).then(y.2.cmp(&x.2)));
    b.clusters.clear();
    let snapping = tb - ta > tol;
    let mut i = 0;
    while i < b.ends.len() {
        let first = b.ends[i].0;
        let mut j = i;
        let (mut rep, mut surface, mut anchored, mut fixed) = (first, NO_SURFACE, false, false);
        while j < b.ends.len() && (b.ends[j].0 == first || (snapping && b.ends[j].0 - first <= tol))
        {
            // The anchor's position, and its surface if it has one (a range end from the
            // level above); else the members' lowest, so the choice is canonical.
            let (t, s, anchor) = b.ends[j];
            if anchor && !anchored {
                (rep, anchored) = (t, true);
                if s != NO_SURFACE {
                    (surface, fixed) = (s, true);
                }
            } else if !fixed && s != NO_SURFACE && (surface == NO_SURFACE || s < surface) {
                surface = s;
            }
            j += 1;
        }
        b.clusters.push(Cluster {
            first,
            rep,
            surface,
        });
        i = j;
    }
    let clusters = &b.clusters;
    let find = |t: f64| clusters[clusters.partition_point(|c| c.first <= t) - 1];
    for r in &mut b.runs {
        r.t0 = find(r.t0).rep;
        r.t1 = find(r.t1).rep;
    }
    b.runs.retain(|r| r.t0 < r.t1);
    b.reps.clear();
    b.reps.extend(b.clusters.iter().map(|c| (c.rep, c.surface)));
    b.reps.dedup_by(|b, a| a.0 == b.0);
}

/// Turn runs into pieces, deciding each stretch as section 6 decides a point.
fn sweep(b: &mut Buf, lvl: &Level) {
    b.pieces.clear();
    b.sets.clear();
    b.runs
        .sort_by(|x, y| x.t0.total_cmp(&y.t0).then(x.cand.cmp(&y.cand)));
    b.active.clear();
    let mut next = 0;
    let mut set = mem::take(&mut b.set);
    for w in b.reps.windows(2) {
        let ((x, sx), (y, sy)) = (w[0], w[1]);
        if !(y > x) {
            continue;
        }
        let runs = &b.runs;
        b.active.retain(|&r| runs[r].t1 > x);
        while next < runs.len() && runs[next].t0 <= x {
            if runs[next].t1 > x {
                b.active.push(next);
            }
            next += 1;
        }
        let pick = |set: &mut Vec<u32>, f: &dyn Fn(&Run) -> bool| {
            set.clear();
            set.extend(
                b.active
                    .iter()
                    .map(|&r| &runs[r])
                    .filter(|r| f(r))
                    .map(|r| r.cand),
            );
            set.sort_unstable();
            set.dedup();
        };
        let many = |r: &Run| lvl.entries[b.cands[r.cand as usize].entry as usize].many;
        pick(&mut set, &|r| r.kind == RunKind::Inside && !many(r));
        let what = match set.len() {
            1 => What::Enter,
            n if n > 1 => What::Overlap,
            _ => {
                pick(&mut set, &|r| r.kind == RunKind::Inside);
                if !set.is_empty() {
                    What::Many
                } else {
                    pick(&mut set, &|r| r.kind == RunKind::Unsupported);
                    if !set.is_empty() {
                        What::Unsupported
                    } else {
                        pick(&mut set, &|r| r.kind == RunKind::Surface);
                        if set.is_empty() {
                            What::Mother
                        } else {
                            What::Surface
                        }
                    }
                }
            }
        };
        if let Some(p) = b.pieces.last_mut()
            && p.t1 == x
            && p.what == what
            && b.sets[p.set.0..p.set.1] == set[..]
        {
            p.t1 = y;
            p.s1 = sy;
            continue;
        }
        let start = b.sets.len();
        b.sets.extend_from_slice(&set);
        b.pieces.push(Piece {
            t0: x,
            t1: y,
            s0: sx,
            s1: sy,
            what,
            set: (start, b.sets.len()),
        });
    }
    b.set = set;
}

/// The segments of one chunk of lines.
#[derive(Default)]
struct Part {
    chunk: intern::Chunk,
    counts: Vec<u32>,
    t0: Vec<f64>,
    t1: Vec<f64>,
    surface_in: Vec<u32>,
    surface_out: Vec<u32>,
}

/// Every line has a finite, ordered range and a unit direction.
pub(crate) fn check_lines(lines: &[Line]) -> Result<(), String> {
    let ok = |l: &Line| {
        l.t_min.is_finite()
            && l.t_max.is_finite()
            && l.t_min <= l.t_max
            && l.origin.iter().all(|x| x.is_finite())
            && (norm(l.dir) - 1.0).abs() < 1e-6
    };
    match lines.iter().position(|l| !ok(l)) {
        None => Ok(()),
        Some(i) => Err(format!(
            "line {i}: needs a finite, ordered range and a unit direction: {:?}",
            lines[i]
        )),
    }
}

/// Trace valid lines, by brute force when `brute`.
pub(crate) fn trace_lines(g: &Geometry, lines: &[Line], brute: bool, depth: Depth) -> Tracing {
    let parts: Vec<Part> = lines
        .par_chunks(chunk_len(lines.len()))
        .map_init(
            || (Tracer::new(g, brute, depth), Vec::new()),
            |(tr, segs), chunk| {
                let mut part = Part::default();
                for l in chunk {
                    tr.line(l, segs);
                    part.counts.push(segs.len() as u32);
                    for s in segs.iter() {
                        part.chunk.push(&tr.keys[s.key.0..s.key.1]);
                        part.t0.push(s.t0);
                        part.t1.push(s.t1);
                        part.surface_in.push(s.s0);
                        part.surface_out.push(s.s1);
                    }
                }
                part
            },
        )
        .collect();
    let mut offsets = Vec::with_capacity(lines.len() + 1);
    offsets.push(0);
    for p in &parts {
        for &n in &p.counts {
            offsets.push(offsets.last().unwrap() + n as usize);
        }
    }
    let cat =
        |f: &dyn Fn(&Part) -> &Vec<f64>| parts.iter().flat_map(|p| f(p).iter().copied()).collect();
    let cat_u =
        |f: &dyn Fn(&Part) -> &Vec<u32>| parts.iter().flat_map(|p| f(p).iter().copied()).collect();
    let t0 = cat(&|p| &p.t0);
    let t1 = cat(&|p| &p.t1);
    let surface_in = cat_u(&|p| &p.surface_in);
    let surface_out = cat_u(&|p| &p.surface_out);
    let chunks: Vec<intern::Chunk> = parts.into_iter().map(|p| p.chunk).collect();
    let (ids, keys) = intern::merge(&chunks);
    let labels = keys.par_iter().map(|k| decode(k)).collect();
    Tracing {
        offsets,
        t0,
        t1,
        ids,
        surface_in,
        surface_out,
        labels,
    }
}

impl Geometry {
    /// Trace lines given in the world frame. Results are identical for any number of
    /// threads. Each line needs a finite, ordered range and a unit direction.
    pub fn trace(&self, lines: &[Line]) -> Result<Tracing, String> {
        self.trace_to(lines, Depth::All)
    }

    /// [`Geometry::trace`] down to `depth`: each segment's label is the full one at that
    /// level ([`Label::at_level`]), adjacent segments with the same label merged; levels
    /// below are not traced.
    pub fn trace_to(&self, lines: &[Line], depth: Depth) -> Result<Tracing, String> {
        check_lines(lines)?;
        Ok(trace_lines(self, lines, false, depth))
    }

    /// Trace one line (for tests and picks).
    pub fn trace_line(&self, line: &Line) -> Result<Vec<Segment>, String> {
        Ok(self.trace(std::slice::from_ref(line))?.line(0))
    }
}

/// Brute force, for [`crate::reference::trace`].
pub(crate) fn trace_brute(g: &Geometry, lines: &[Line], depth: Depth) -> Result<Tracing, String> {
    check_lines(lines)?;
    Ok(trace_lines(g, lines, true, depth))
}

/// The point `p` (world frame) in the frame of each level of `label`'s path, then of each
/// daughter involved.
fn frames(g: &Geometry, label: &Label, p: Vec3) -> Vec<Vec3> {
    let mut out = vec![p];
    let mut q = p;
    for &pl in &label.path {
        q = g.placements[pl as usize].transform.apply(q);
        out.push(q);
    }
    for c in &label.involved {
        let mut r = q;
        for &pl in c {
            r = g.placements[pl as usize].transform.apply(r);
            out.push(r);
        }
    }
    out
}

/// `segs` with on-surface slivers up to [`SLIVER`] dropped: each with the slack at its
/// ends, the length of a sliver dropped next to it. Neighbours with the same label that
/// a sliver separated are joined.
fn without_slivers(segs: &[Segment]) -> Vec<(Segment, [f64; 2])> {
    let mut out: Vec<(Segment, [f64; 2])> = Vec::new();
    let mut pending = 0.0;
    for s in segs {
        let len = s.t1 - s.t0;
        if s.label.status == Status::OnSurface && len <= SLIVER {
            pending += len;
            if let Some(last) = out.last_mut() {
                last.1[1] = last.1[1].max(pending);
            }
            continue;
        }
        if pending > 0.0
            && let Some(last) = out.last_mut()
            && last.0.label == s.label
        {
            last.0.t1 = s.t1;
            last.0.surface_out = s.surface_out;
            last.1[1] = 0.0;
            pending = 0.0;
            continue;
        }
        out.push((s.clone(), [pending, 0.0]));
        pending = 0.0;
    }
    out
}

/// Whether two tracings of `line` (fast and brute force, say) agree: once on-surface
/// slivers up to [`SLIVER`] are passed over in both, segment by segment the same label,
/// ends within twice the tolerance (plus the slivers dropped there), and at each end the
/// same surface, an identical one, or two that both pass within that distance of the
/// end, in the frame of the segment, of a daughter involved, or of the segment next to
/// it on either side of the end (llevant's rule; a daughter's surfaces are in its
/// frame, not its mother's).
pub fn traces_agree(g: &Geometry, line: &Line, a: &[Segment], b: &[Segment]) -> bool {
    let (a, b) = (without_slivers(a), without_slivers(b));
    a.len() == b.len()
        && (0..a.len()).all(|i| {
            let s = [a[i].1[0].max(b[i].1[0]), a[i].1[1].max(b[i].1[1])];
            segment_agrees(g, line, &a, &b, i, s)
        })
}

fn segment_agrees(
    g: &Geometry,
    line: &Line,
    a: &[(Segment, [f64; 2])],
    b: &[(Segment, [f64; 2])],
    i: usize,
    slack: [f64; 2],
) -> bool {
    let (x, y) = (&a[i].0, &b[i].0);
    let tol = 2.0 * g.tolerance;
    let close = |u: f64, v: f64, s: f64| (u - v).abs() <= tol + s;
    let same = |u: Option<u32>, v: Option<u32>, t: f64, s: f64, next: Option<usize>| match (u, v) {
        (Some(u), Some(v)) => {
            let mut labels = vec![&x.label, &y.label];
            if let Some(j) = next {
                labels.extend(a.get(j).map(|e| &e.0.label));
                labels.extend(b.get(j).map(|e| &e.0.label));
            }
            let p = line.at(t);
            let qs: Vec<Vec3> = labels.iter().flat_map(|l| frames(g, l, p)).collect();
            let near = |k: u32| {
                qs.iter()
                    .any(|&q| g.shapes[k as usize].side(q, 2.0 * tol + s) == Side::On)
            };
            u == v || g.shapes[u as usize] == g.shapes[v as usize] || (near(u) && near(v))
        }
        (u, v) => u == v,
    };
    x.label == y.label
        && close(x.t0, y.t0, slack[0])
        && close(x.t1, y.t1, slack[1])
        && same(x.surface_in, y.surface_in, x.t0, slack[0], i.checked_sub(1))
        && same(x.surface_out, y.surface_out, x.t1, slack[1], Some(i + 1))
}

#[cfg(test)]
mod tests;
