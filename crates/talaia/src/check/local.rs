//! Fast local placement check and overlap-breaking translation suggestions
//! (`docs/design.md` §8.5; `docs/superpowers/specs/2026-12-26-local-check-and-suggestions-design.md`).
//!
//! Unlike [`Geometry::check`] (which checks whole logical volumes), [`Geometry::check_placement`]
//! checks only one placement against siblings whose bounding boxes intersect it and against
//! its mother's own solid. Tracing a focused 2-probe lattice plus solid edges strictly inside
//! each pair's intersection box runs in milliseconds, making it suitable for live feedback
//! during interactive placement drags and for pre-verifying candidate translation fixes.

use super::*;
use crate::draft::PlacementDraft;
use crate::edges::Segment;
use crate::vec3::sub;

/// Lattice probes per pair for local checks.
const LOCAL_PROBES: usize = 2;
/// Target lines across the pair intersection box.
const LOCAL_LINES_ACROSS: f64 = 10.0;
/// Maximum suggestions returned by [`Geometry::suggest_placement_fixes`].
const MAX_SUGGESTIONS: usize = 4;
/// Binary-search steps when tightening a clearing translation.
const BISECT_STEPS: usize = 6;
/// Maximum doublings when bracketing a clearing translation.
const BRACKET_DOUBLINGS: usize = 6;

/// Kind of problem found on a placement by [`Geometry::check_placement`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LocalProblemKind {
    /// Overlap with a sibling placement in the same mother level.
    Overlap {
        other_volume: u32,
        other_placement: u32,
    },
    /// Protrusion outside the mother volume's own solid.
    Protrusion,
    /// A daughter of the checked volume protrudes outside the volume's own solid
    /// (e.g. after shrinking the volume's solid).
    DaughterProtrusion {
        daughter_volume: u32,
        daughter_placement: u32,
    },
}

/// One overlap or protrusion found on the checked placement.
#[derive(Clone, Debug)]
pub struct LocalProblem {
    pub kind: LocalProblemKind,
    /// Non-assembly mother volume whose level holds the problem.
    pub mother: u32,
    /// Thickness of the overlap or protrusion region (mm).
    pub depth: f64,
    /// Representative point inside the region (mother frame).
    pub point: Vec3,
    /// Same point in world coordinates (if a placement path was provided).
    pub world_point: Option<Vec3>,
    /// Suggested unit separation direction in the mother frame (pointing away from the
    /// obstacle / back into the mother).
    pub normal: Option<Vec3>,
    /// Bounding box of the problem region (mother frame).
    pub bbox: Aabb,
    /// Bounding box of the problem region (world frame, if a placement path was provided).
    pub world_bbox: Option<Aabb>,
}

/// Result of [`Geometry::check_placement`].
#[derive(Clone, Debug)]
pub struct LocalCheck {
    pub placement: u32,
    pub mother: u32,
    pub problems: Vec<LocalProblem>,
    pub seconds: f64,
}

/// A pre-verified translation that clears the deepest local problem on a placement.
#[derive(Clone, Debug)]
pub struct FixSuggestion {
    /// Human-readable direction label (e.g. `"normal"`, `"+X"`, `"-Y"`).
    pub label: String,
    /// Translation vector in the placement's direct mother frame (mm).
    pub delta_mother: Vec3,
    /// Resulting placement transform (direct mother → daughter).
    pub transform: Affine,
    /// Magnitude `|delta_mother|` in mm.
    pub distance_mm: f64,
    /// Total number of local problems remaining after applying this translation (0 = clean).
    pub remaining_problems: usize,
}

struct PairHit {
    depth: f64,
    point: Vec3,
    normal: Option<Vec3>,
    bbox: Aabb,
}

impl Geometry {
    /// Check placement `placement` against its intersecting siblings and its mother's own
    /// solid.
    ///
    /// If `path` (from the world down to `placement`) is provided, each returned
    /// [`LocalProblem`] also carries `world_point` and `world_bbox`.
    pub fn check_placement(
        &self,
        placement: u32,
        path: Option<&[u32]>,
        min_depth: f64,
    ) -> LocalCheck {
        let t0 = std::time::Instant::now();
        let Some((mother_v, lvl_idx, affected)) = self.find_placement_level(placement) else {
            return LocalCheck {
                placement,
                mother: self.world,
                problems: Vec::new(),
                seconds: t0.elapsed().as_secs_f64(),
            };
        };

        let lvl = &self.search.levels[lvl_idx];
        let mother_solid = match self.volumes[mother_v as usize].kind {
            VolumeKind::Solid { solid, .. } => Some(solid),
            VolumeKind::Assembly => None,
        };
        let mother_world_tf = path.and_then(|p| self.mother_path_transform(p, mother_v));

        let mut tr = Tracer::new(self, false, Depth::All);
        let mut buf = Buf::default();
        let mut problems = Vec::new();

        for &ei in &affected {
            let ea = &lvl.entries[ei];
            let box_a = lvl.boxes[ei];
            if box_a.is_empty() || !box_a.is_finite() {
                continue;
            }
            let tf_a = self.entry_to_local(lvl, ea);

            // 1. Sibling overlaps (only ONLY-vs-ONLY pairs with intersecting boxes).
            if !ea.many {
                for (oj, eb) in lvl.entries.iter().enumerate() {
                    if oj == ei || eb.many || affected.contains(&oj) {
                        continue;
                    }
                    let box_b = lvl.boxes[oj];
                    let inter = box_a.intersect(&box_b);
                    if inter.is_empty() || !inter.is_finite() {
                        continue;
                    }
                    let tf_b = self.entry_to_local(lvl, eb);
                    if let Some(hit) = self.check_pair_local(
                        ea.solid,
                        &tf_a,
                        eb.solid,
                        &tf_b,
                        inter,
                        false,
                        min_depth,
                        &mut tr,
                        &mut buf,
                    ) {
                        let other_p = *lvl.chain(eb).last().unwrap_or(&0);
                        let other_volume = self.placements[other_p as usize].volume;
                        let (world_point, world_bbox) =
                            to_world(mother_world_tf.as_ref(), hit.point, hit.bbox);
                        problems.push(LocalProblem {
                            kind: LocalProblemKind::Overlap {
                                other_volume,
                                other_placement: other_p,
                            },
                            mother: mother_v,
                            depth: hit.depth,
                            point: hit.point,
                            world_point,
                            normal: hit.normal,
                            bbox: hit.bbox,
                            world_bbox,
                        });
                    }
                }
            }

            // 2. Protrusion outside the mother's own solid (ONLY placements).
            if !ea.many
                && let Some(ms) = mother_solid
                && let Some(hit) = self.check_pair_local(
                    ea.solid,
                    &tf_a,
                    ms,
                    &Affine::IDENTITY,
                    box_a,
                    true,
                    min_depth,
                    &mut tr,
                    &mut buf,
                )
            {
                let (world_point, world_bbox) =
                    to_world(mother_world_tf.as_ref(), hit.point, hit.bbox);
                problems.push(LocalProblem {
                    kind: LocalProblemKind::Protrusion,
                    mother: mother_v,
                    depth: hit.depth,
                    point: hit.point,
                    world_point,
                    normal: hit.normal,
                    bbox: hit.bbox,
                    world_bbox,
                });
            }
        }

        problems.sort_by(|a, b| b.depth.total_cmp(&a.depth));
        LocalCheck {
            placement,
            mother: mother_v,
            problems,
            seconds: t0.elapsed().as_secs_f64(),
        }
    }

    /// Check placement `placement` against its siblings and mother (as
    /// [`Geometry::check_placement`]) **and** check whether any daughter of `placement`'s
    /// volume protrudes outside that volume's own solid (used during live solid editing).
    pub fn check_placement_and_daughters(
        &self,
        placement: u32,
        path: Option<&[u32]>,
        min_depth: f64,
    ) -> LocalCheck {
        let t0 = std::time::Instant::now();
        let mut chk = self.check_placement(placement, path, min_depth);
        if (placement as usize) < self.placements.len() {
            let vol = self.placements[placement as usize].volume;
            let daughter_probs = self.check_volume_daughters(vol, path, min_depth);
            chk.problems.extend(daughter_probs);
            chk.problems.sort_by(|a, b| b.depth.total_cmp(&a.depth));
        }
        chk.seconds = t0.elapsed().as_secs_f64();
        chk
    }

    /// Check whether any ONLY daughter of `volume` protrudes outside `volume`'s own solid.
    pub fn check_volume_daughters(
        &self,
        volume: u32,
        path: Option<&[u32]>,
        min_depth: f64,
    ) -> Vec<LocalProblem> {
        let VolumeKind::Solid { solid: mother_solid, .. } = self.volumes[volume as usize].kind else {
            return Vec::new();
        };
        let Some(lvl_idx) = self.search.level_index(volume) else {
            return Vec::new();
        };
        let lvl = &self.search.levels[lvl_idx as usize];
        if lvl.entries.is_empty() {
            return Vec::new();
        }
        // World → volume transform from `path` (when `path` ends at `volume`).
        let vol_world_tf = path.map(|p| {
            let mut tf = Affine::IDENTITY;
            for &pl in p {
                tf = self.placements[pl as usize].transform.compose(&tf);
            }
            tf.inverse()
        });

        let mut tr = Tracer::new(self, false, Depth::All);
        let mut buf = Buf::default();
        let mut problems = Vec::new();

        for (ei, ed) in lvl.entries.iter().enumerate() {
            if ed.many {
                continue;
            }
            let box_d = lvl.boxes[ei];
            if box_d.is_empty() || !box_d.is_finite() {
                continue;
            }
            let tf_d = self.entry_to_local(lvl, ed);
            if let Some(hit) = self.check_pair_local(
                ed.solid,
                &tf_d,
                mother_solid,
                &Affine::IDENTITY,
                box_d,
                true,
                min_depth,
                &mut tr,
                &mut buf,
            ) {
                let d_p = *lvl.chain(ed).last().unwrap_or(&0);
                let d_v = self.placements[d_p as usize].volume;
                let (world_point, world_bbox) =
                    to_world(vol_world_tf.as_ref(), hit.point, hit.bbox);
                problems.push(LocalProblem {
                    kind: LocalProblemKind::DaughterProtrusion {
                        daughter_volume: d_v,
                        daughter_placement: d_p,
                    },
                    mother: volume,
                    depth: hit.depth,
                    point: hit.point,
                    world_point,
                    normal: hit.normal,
                    bbox: hit.bbox,
                    world_bbox,
                });
            }
        }
        problems
    }

    /// Compute up to [`MAX_SUGGESTIONS`] pre-verified translations in the placement's direct
    /// mother frame that clear the deepest problem in `local`.
    pub fn suggest_placement_fixes(
        &self,
        placement: u32,
        local: &LocalCheck,
        min_depth: f64,
    ) -> Vec<FixSuggestion> {
        let Some(target) = local.problems.first() else {
            return Vec::new();
        };
        if (placement as usize) >= self.placements.len() {
            return Vec::new();
        }

        // Convert directions from `local.mother` frame to `placement`'s direct mother frame
        // (identity when there is no intermediate assembly).
        let level_to_direct = self.level_to_direct_mother(local.mother, placement);

        let mut dirs: Vec<(String, Vec3)> = Vec::new();
        let push_dir = |dirs: &mut Vec<(String, Vec3)>, label: &str, d_level: Vec3| {
            let d = level_to_direct.apply_dir(d_level);
            let n = norm(d);
            if !(n > 1e-9 && n.is_finite()) {
                return;
            }
            let u = scale(d, 1.0 / n);
            if dirs.iter().any(|(_, e)| dot(*e, u) > 0.985) {
                return;
            }
            dirs.push((label.to_string(), u));
        };

        if let Some(n) = target.normal {
            push_dir(&mut dirs, "normal", n);
            push_dir(&mut dirs, "-normal", scale(n, -1.0));
        }
        for (lbl, axis) in [
            ("+X", [1.0, 0.0, 0.0]),
            ("-X", [-1.0, 0.0, 0.0]),
            ("+Y", [0.0, 1.0, 0.0]),
            ("-Y", [0.0, -1.0, 0.0]),
            ("+Z", [0.0, 0.0, 1.0]),
            ("-Z", [0.0, 0.0, -1.0]),
        ] {
            push_dir(&mut dirs, lbl, axis);
        }

        let orig_tf = self.placements[placement as usize].transform;
        let orig_pos = orig_tf.local_to_parent_origin();
        let margin = min_depth.max(1e-3);
        let max_dist = (32.0 * target.depth).max(100.0);
        let mut draft = PlacementDraft::begin(self, placement);
        let mut suggestions = Vec::new();

        for (label, dir) in dirs {
            let test_dist = |draft: &mut PlacementDraft, dist: f64| -> LocalCheck {
                let new_pos = add(orig_pos, scale(dir, dist));
                let tf = orig_tf.with_mother_translation(new_pos);
                draft.set(tf);
                draft.geometry().check_placement(placement, None, min_depth)
            };
            let clears_target = |chk: &LocalCheck| -> bool {
                !chk.problems.iter().any(|p| p.kind == target.kind)
            };

            let mut lo = 0.0;
            let mut hi = (target.depth + 2.0 * margin).min(max_dist);
            let mut hi_chk = test_dist(&mut draft, hi);
            let mut cleared = clears_target(&hi_chk);
            for _ in 0..BRACKET_DOUBLINGS {
                if cleared || hi >= max_dist {
                    break;
                }
                lo = hi;
                hi = (hi * 2.0).min(max_dist);
                hi_chk = test_dist(&mut draft, hi);
                cleared = clears_target(&hi_chk);
            }
            if !cleared {
                continue;
            }

            // Tighten [lo, hi] with binary search.
            for _ in 0..BISECT_STEPS {
                let mid = 0.5 * (lo + hi);
                let chk = test_dist(&mut draft, mid);
                if clears_target(&chk) {
                    hi = mid;
                } else {
                    lo = mid;
                }
            }
            let dist = hi + margin;
            let final_chk = test_dist(&mut draft, dist);
            if !clears_target(&final_chk) {
                continue;
            }
            let delta_mother = scale(dir, dist);
            let transform = orig_tf.with_mother_translation(add(orig_pos, delta_mother));
            suggestions.push(FixSuggestion {
                label,
                delta_mother,
                transform,
                distance_mm: dist,
                remaining_problems: final_chk.problems.len(),
            });
        }

        suggestions.sort_by(|a, b| {
            a.remaining_problems
                .cmp(&b.remaining_problems)
                .then_with(|| a.distance_mm.total_cmp(&b.distance_mm))
        });
        suggestions.truncate(MAX_SUGGESTIONS);
        suggestions
    }

    /// Find the non-assembly mother volume, level index, and affected entry indices for
    /// `placement`.
    fn find_placement_level(&self, placement: u32) -> Option<(u32, usize, Vec<usize>)> {
        for (vi, &li) in self.search.of_volume.iter().enumerate() {
            if li == u32::MAX {
                continue;
            }
            let lvl = &self.search.levels[li as usize];
            let affected: Vec<usize> = lvl
                .entries
                .iter()
                .enumerate()
                .filter_map(|(ei, e)| lvl.chain(e).contains(&placement).then_some(ei))
                .collect();
            if !affected.is_empty() {
                return Some((vi as u32, li as usize, affected));
            }
        }
        None
    }

    /// Compose the transform from `lvl`'s frame into `entry`'s solid frame.
    fn entry_to_local(&self, lvl: &Level, entry: &crate::locate::Entry) -> Affine {
        let mut tf = Affine::IDENTITY;
        for &p in lvl.chain(entry) {
            tf = self.placements[p as usize].transform.compose(&tf);
        }
        tf
    }

    /// Transform from `mother_v`'s frame into `placement`'s direct mother frame (identity
    /// unless `placement` sits inside an assembly).
    fn level_to_direct_mother(&self, mother_v: u32, placement: u32) -> Affine {
        let li = self.search.of_volume[mother_v as usize];
        if li == u32::MAX {
            return Affine::IDENTITY;
        }
        let lvl = &self.search.levels[li as usize];
        for e in &lvl.entries {
            let chain = lvl.chain(e);
            if let Some(pos) = chain.iter().position(|&p| p == placement) {
                let mut tf = Affine::IDENTITY;
                for &p in &chain[..pos] {
                    tf = self.placements[p as usize].transform.compose(&tf);
                }
                return tf;
            }
        }
        Affine::IDENTITY
    }

    /// World → `mother_v` transform along `path`.
    fn mother_path_transform(&self, path: &[u32], mother_v: u32) -> Option<Affine> {
        if self.world == mother_v {
            return Some(Affine::IDENTITY);
        }
        let mut tf = Affine::IDENTITY;
        for &p in path {
            tf = self.placements[p as usize].transform.compose(&tf);
            if self.placements[p as usize].volume == mother_v {
                return Some(tf);
            }
        }
        None
    }

    /// Check one pair of solids `(solid_a, tf_a)` vs `(solid_b, tf_b)` inside `region`.
    /// When `protrusion` is false, looks for `a == Inside && b == Inside`.
    /// When `protrusion` is true, looks for `a == Inside && b == Outside`.
    #[allow(clippy::too_many_arguments)]
    fn check_pair_local(
        &self,
        solid_a: u32,
        tf_a: &Affine,
        solid_b: u32,
        tf_b: &Affine,
        region: Aabb,
        protrusion: bool,
        min_depth: f64,
        tr: &mut Tracer<'_>,
        buf: &mut Buf,
    ) -> Option<PairHit> {
        if self.solids[solid_a as usize].unsupported.is_some()
            || self.solids[solid_b as usize].unsupported.is_some()
        {
            return None;
        }

        let extent = [0, 1, 2]
            .map(|k| region.hi[k] - region.lo[k])
            .into_iter()
            .fold(0.0_f64, f64::max);
        if !(extent > 0.0 && extent.is_finite()) {
            return None;
        }
        let h = (extent / LOCAL_LINES_ACROSS).max(min_depth * 0.5).max(1e-4);

        let mut samples: Vec<(bool, f64, Vec3, Option<Vec3>)> = Vec::new();
        let mut bbox = Aabb::EMPTY;

        // Pass A: focused 2-probe lattice over `region`.
        let grid = VolumeGrid {
            region,
            h,
            seed: 1,
            probes: LOCAL_PROBES,
        };
        let spacing = grid.spacing();
        for p in 0..LOCAL_PROBES {
            let lat = grid.lattice(p);
            for ia in lat.ka.0..lat.ka.1 {
                for ib in lat.kb.0..lat.kb.1 {
                    let o = add(
                        scale(lat.a, lat.offset[0] + ia as f64 * spacing),
                        scale(lat.b, lat.offset[1] + ib as f64 * spacing),
                    );
                    let d = lat.dir;
                    let Some((ta, tb)) = region.ray_range(o, d, f64::NEG_INFINITY, f64::INFINITY)
                    else {
                        continue;
                    };
                    if tb <= ta {
                        continue;
                    }
                    self.collect_pair_line(
                        solid_a,
                        tf_a,
                        solid_b,
                        tf_b,
                        protrusion,
                        o,
                        d,
                        ta,
                        tb,
                        tr,
                        buf,
                        &mut samples,
                        &mut bbox,
                    );
                }
            }
        }

        // Pass B: if lattice missed (thin corner/sliver), trace solid edges of A against B.
        if samples.is_empty() {
            let segs = &self.solids[solid_a as usize].edges;
            for seg in segs {
                let p0 = tf_a.apply_inv(seg[0]);
                let p1 = tf_a.apply_inv(seg[1]);
                let delta = sub(p1, p0);
                let len = norm(delta);
                if len < 1e-7 {
                    continue;
                }
                let d = scale(delta, 1.0 / len);
                let Some((ta, tb)) = region.ray_range(p0, d, 0.0, len) else {
                    continue;
                };
                if tb <= ta {
                    continue;
                }
                self.collect_pair_line(
                    solid_a,
                    tf_a,
                    solid_b,
                    tf_b,
                    protrusion,
                    p0,
                    d,
                    ta,
                    tb,
                    tr,
                    buf,
                    &mut samples,
                    &mut bbox,
                );
            }
            // For sibling overlaps, also check B's edges against A.
            if !protrusion {
                let segs_b: &[Segment] = &self.solids[solid_b as usize].edges;
                for seg in segs_b {
                    let p0 = tf_b.apply_inv(seg[0]);
                    let p1 = tf_b.apply_inv(seg[1]);
                    let delta = sub(p1, p0);
                    let len = norm(delta);
                    if len < 1e-7 {
                        continue;
                    }
                    let d = scale(delta, 1.0 / len);
                    let Some((ta, tb)) = region.ray_range(p0, d, 0.0, len) else {
                        continue;
                    };
                    if tb <= ta {
                        continue;
                    }
                    self.collect_pair_line(
                        solid_a,
                        tf_a,
                        solid_b,
                        tf_b,
                        protrusion,
                        p0,
                        d,
                        ta,
                        tb,
                        tr,
                        buf,
                        &mut samples,
                        &mut bbox,
                    );
                }
            }
        }

        if samples.is_empty() {
            return None;
        }

        // Measure thickness (2 * min distance to both solids' surfaces) at the problem
        // bbox center first (dead center of a slab), then across the top segment midpoints.
        let mut best_depth = 0.0_f64;
        let mut best_point = samples[0].2;
        let mut best_normal = samples[0].3;

        if !bbox.is_empty() {
            let c = bbox.center();
            let ca = self.contains(solid_a, tf_a.apply(c));
            let cb = self.contains(solid_b, tf_b.apply(c));
            let ok = ca == Contains::Inside
                && if protrusion {
                    cb == Contains::Outside
                } else {
                    cb == Contains::Inside
                };
            if ok {
                let da = self.distance_to_surface(solid_a, tf_a, c).unwrap_or(0.0);
                let db = self.distance_to_surface(solid_b, tf_b, c).unwrap_or(0.0);
                let depth = 2.0 * da.min(db);
                if depth > best_depth {
                    best_depth = depth;
                    best_point = c;
                }
            }
        }

        samples.sort_by(|x, y| y.1.total_cmp(&x.1));
        for &(_, seg_len, mid, sep_n) in samples.iter().take(24) {
            if seg_len <= best_depth {
                break;
            }
            let da = self.distance_to_surface(solid_a, tf_a, mid).unwrap_or(0.0);
            let db = self.distance_to_surface(solid_b, tf_b, mid).unwrap_or(0.0);
            let depth = 2.0 * da.min(db);
            if depth > best_depth {
                best_depth = depth;
                best_point = mid;
                if sep_n.is_some() {
                    best_normal = sep_n;
                }
            }
        }

        // Fall back to longest segment length if ray depth was 0 (e.g. edge-only sliver).
        if best_depth == 0.0 {
            best_depth = samples.iter().map(|s| s.1).fold(0.0_f64, f64::max);
        }
        if best_depth < min_depth {
            return None;
        }

        // Refine separation normal if we didn't get one from a surface hit:
        // for overlap, point from B's center toward A's center; for protrusion, point
        // from the protruding point toward mother's center.
        if best_normal.is_none() {
            let dir = if protrusion {
                let mc = self.solids[solid_b as usize].bbox.center();
                sub(mc, best_point)
            } else {
                let ca = self.solids[solid_a as usize].bbox.transformed(&tf_a.inverse()).center();
                let cb = self.solids[solid_b as usize].bbox.transformed(&tf_b.inverse()).center();
                sub(ca, cb)
            };
            let n = norm(dir);
            if n > 1e-9 && n.is_finite() {
                best_normal = Some(scale(dir, 1.0 / n));
            }
        }

        Some(PairHit {
            depth: best_depth,
            point: best_point,
            normal: best_normal,
            bbox,
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn collect_pair_line(
        &self,
        solid_a: u32,
        tf_a: &Affine,
        solid_b: u32,
        tf_b: &Affine,
        protrusion: bool,
        o: Vec3,
        d: Vec3,
        ta: f64,
        tb: f64,
        tr: &mut Tracer<'_>,
        buf: &mut Buf,
        samples: &mut Vec<(bool, f64, Vec3, Option<Vec3>)>,
        bbox: &mut Aabb,
    ) {
        tr.pair_runs(solid_a, tf_a, solid_b, tf_b, o, d, ta, tb, buf);
        let reps = level_stretches(buf);
        if reps.len() < 2 {
            return;
        }
        for w in reps.windows(2) {
            let (t0, s0) = w[0];
            let (t1, s1) = w[1];
            let len = t1 - t0;
            if len <= 1e-7 {
                continue;
            }
            let mid = add(o, scale(d, 0.5 * (t0 + t1)));
            let ca = self.contains(solid_a, tf_a.apply(mid));
            if ca != Contains::Inside {
                continue;
            }
            let cb = self.contains(solid_b, tf_b.apply(mid));
            let is_hit = if protrusion {
                cb == Contains::Outside
            } else {
                cb == Contains::Inside
            };
            if !is_hit {
                continue;
            }
            let p0 = add(o, scale(d, t0));
            let p1 = add(o, scale(d, t1));
            bbox.grow_point(p0);
            bbox.grow_point(p1);

            let n0 = self.sep_normal_at(solid_b, tf_b, p0, s0, protrusion);
            let n1 = self.sep_normal_at(solid_b, tf_b, p1, s1, protrusion);
            // Cross-surface segment: one endpoint on B's surface, the other not on B's surface.
            let cross = n0.is_some() != n1.is_some();
            let sep_n = n0.or(n1);
            samples.push((cross, len, mid, sep_n));
        }
    }

    fn sep_normal_at(
        &self,
        solid_b: u32,
        tf_b: &Affine,
        pt: Vec3,
        shape: u32,
        protrusion: bool,
    ) -> Option<Vec3> {
        if shape == NO_SURFACE {
            return None;
        }
        // Only use shapes belonging to solid_b.
        let info = &self.solids[solid_b as usize];
        let code = &self.code[info.code.start as usize..info.code.end as usize];
        if !expr::leaves(code).any(|(s, _)| s == shape) {
            return None;
        }
        let g = self.shapes[shape as usize].gradient(tf_b.apply(pt));
        let n = tf_b.apply_dir_t(g);
        let nn = norm(n);
        if !(nn > 1e-9 && nn.is_finite()) {
            return None;
        }
        // Outward normal of B separates A from B for overlap; inward normal of mother
        // pulls A back inside mother for protrusion.
        let sign = if protrusion { -1.0 } else { 1.0 };
        Some(scale(n, sign / nn))
    }
}

fn to_world(tf: Option<&Affine>, pt: Vec3, bbox: Aabb) -> (Option<Vec3>, Option<Aabb>) {
    let Some(t) = tf else {
        return (None, None);
    };
    let wpt = t.apply_inv(pt);
    let wbox = if bbox.is_empty() {
        Aabb { lo: wpt, hi: wpt }
    } else {
        let mut out = Aabb::EMPTY;
        for k in 0..8 {
            let corner = [
                if k & 1 == 0 { bbox.lo[0] } else { bbox.hi[0] },
                if k & 2 == 0 { bbox.lo[1] } else { bbox.hi[1] },
                if k & 4 == 0 { bbox.lo[2] } else { bbox.hi[2] },
            ];
            out.grow_point(t.apply_inv(corner));
        }
        out
    };
    (Some(wpt), Some(wbox))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::geometry::{Builder, Placement, Volume};
    use crate::solid::Solid;

    fn make_boxes_scene(boxes: &[(&str, [f64; 3], [f64; 3])]) -> (Geometry, Vec<u32>) {
        let mut b = Builder::new();
        let air = b.add_material("Air");
        let lead = b.add_material("Lead");
        let s_world = b.add_solid(
            "WorldBox",
            &Solid::Box {
                dx: 100.0,
                dy: 100.0,
                dz: 100.0,
            },
        );
        let mut pls = Vec::new();
        for (i, &(name, half, pos)) in boxes.iter().enumerate() {
            let s = b.add_solid(
                name,
                &Solid::Box {
                    dx: half[0],
                    dy: half[1],
                    dz: half[2],
                },
            );
            let v = b.add_volume(Volume {
                name: name.into(),
                kind: VolumeKind::Solid {
                    solid: s,
                    material: lead,
                },
                placements: 0..0,
            });
            pls.push(Placement {
                name: format!("{name}_{i}"),
                copy_number: i as i64,
                volume: v,
                transform: Affine::IDENTITY.with_mother_translation(pos),
                many: false,
            });
        }
        let r = b.add_placements(pls);
        let ids: Vec<u32> = r.clone().collect();
        let vw = b.add_volume(Volume {
            name: "World".into(),
            kind: VolumeKind::Solid {
                solid: s_world,
                material: air,
            },
            placements: r,
        });
        (b.build(vw).unwrap(), ids)
    }

    #[test]
    fn sibling_overlap_detected_and_fixed_by_suggestion() {
        // Two 20x20x20 boxes (half 10): A at x=0, B at x=15 -> 5 mm overlap along X.
        let (g, ids) = make_boxes_scene(&[
            ("BoxA", [10.0, 10.0, 10.0], [0.0, 0.0, 0.0]),
            ("BoxB", [10.0, 10.0, 10.0], [15.0, 0.0, 0.0]),
        ]);
        let p_b = ids[1];
        let chk = g.check_placement(p_b, Some(&[p_b]), REPORT_DEPTH);
        assert_eq!(chk.problems.len(), 1);
        assert!(matches!(
            chk.problems[0].kind,
            LocalProblemKind::Overlap { .. }
        ));
        assert!(
            (chk.problems[0].depth - 5.0).abs() < 0.25,
            "depth={}",
            chk.problems[0].depth
        );

        let fixes = g.suggest_placement_fixes(p_b, &chk, REPORT_DEPTH);
        assert!(!fixes.is_empty(), "expected at least one fix suggestion");
        let best = &fixes[0];
        assert_eq!(best.remaining_problems, 0);
        assert!(
            best.distance_mm >= 5.0 && best.distance_mm < 6.0,
            "best={best:?}"
        );

        let mut draft = PlacementDraft::begin(&g, p_b);
        draft.set(best.transform);
        let after = draft.geometry().check_placement(p_b, None, REPORT_DEPTH);
        assert!(after.problems.is_empty(), "after={after:?}");
    }

    #[test]
    fn protrusion_detected_and_fixed_by_suggestion() {
        // World half=100; BoxA half=10 placed at x=96 -> protrudes 6 mm past +X wall.
        let (g, ids) = make_boxes_scene(&[("BoxA", [10.0, 10.0, 10.0], [96.0, 0.0, 0.0])]);
        let p_a = ids[0];
        let chk = g.check_placement(p_a, Some(&[p_a]), REPORT_DEPTH);
        assert_eq!(chk.problems.len(), 1);
        assert_eq!(chk.problems[0].kind, LocalProblemKind::Protrusion);
        assert!(
            (chk.problems[0].depth - 6.0).abs() < 0.25,
            "depth={}",
            chk.problems[0].depth
        );

        let fixes = g.suggest_placement_fixes(p_a, &chk, REPORT_DEPTH);
        assert!(!fixes.is_empty());
        let best = &fixes[0];
        assert_eq!(best.remaining_problems, 0);
        assert!(
            best.distance_mm >= 6.0 && best.distance_mm < 7.0,
            "best={best:?}"
        );
    }

    #[test]
    fn sandwiched_box_ranks_clean_move_ahead_of_colliding_move() {
        // A at x=0 (half 10), B at x=16 (half 10, overlaps A by 4 mm), C at x=36 (half 10).
        // Moving B by +4 mm hits C; moving B along Y (or Z) clears cleanly with 0 remaining.
        let (g, ids) = make_boxes_scene(&[
            ("BoxA", [10.0, 10.0, 10.0], [0.0, 0.0, 0.0]),
            ("BoxB", [10.0, 10.0, 10.0], [16.0, 0.0, 0.0]),
            ("BoxC", [10.0, 10.0, 10.0], [36.0, 0.0, 0.0]),
        ]);
        let p_b = ids[1];
        let chk = g.check_placement(p_b, Some(&[p_b]), REPORT_DEPTH);
        assert_eq!(chk.problems.len(), 1);

        let fixes = g.suggest_placement_fixes(p_b, &chk, REPORT_DEPTH);
        assert!(!fixes.is_empty());
        // Best suggestion must leave 0 problems (not the +X move that collides with BoxC).
        assert_eq!(fixes[0].remaining_problems, 0, "fixes={fixes:?}");
    }
}
