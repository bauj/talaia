//! Lattices of parallel lines in random directions, after llevant's `volume/grid.rs`
//! (ported as is, without `spacing_within`): the lines of [`crate::check`].
//!
//! A grid is a number of probes: lattices of parallel lines, each with its own random
//! direction, rotation about it and offset, all drawn from a seed. Lines are identified
//! by integers (probe, row, column), so the same seed gives the same lines. Random
//! directions keep flat faces off the lines: llevant measured that lines parallel to a
//! face make errors of order `h` that do not average out.

use crate::bbox::Aabb;
use crate::trace::Line;
use crate::vec3::{Vec3, add, dot, scale};

/// Probes of [`VolumeGrid::new`] and [`VolumeGrid::seeded`].
pub const DEFAULT_PROBES: usize = 12;

/// Lines over a region, in `probes` independent lattices of parallel lines. `h` sets the
/// cost: as many lines as three families parallel to x, y and z with spacing `h`, so
/// each probe's lines are [`spacing`](VolumeGrid::spacing) `= h·√(probes / 3)` apart.
#[derive(Clone, Debug, PartialEq)]
pub struct VolumeGrid {
    pub region: Aabb,
    pub h: f64,
    /// Draws every probe's direction, rotation and offset: the same seed gives the same
    /// lines.
    pub seed: u64,
    /// Number of independent lattices, at least 2.
    pub probes: usize,
}

/// One probe: lines along `dir` through `offset + k·spacing` along `a` and `b` (integer
/// `k`), a lattice anchored at the origin.
#[derive(Clone, Copy, Debug)]
pub struct Lattice {
    pub dir: Vec3,
    pub a: Vec3,
    pub b: Vec3,
    pub offset: [f64; 2],
    /// Integer ranges `[k0, k1)` along `a` and `b` that cover the region.
    pub ka: (i64, i64),
    pub kb: (i64, i64),
}

impl Lattice {
    pub fn count(&self) -> usize {
        ((self.ka.1 - self.ka.0).max(0) * (self.kb.1 - self.kb.0).max(0)) as usize
    }
}

/// splitmix64, as uniform numbers in `[0, 1)`.
struct Rng(u64);

impl Rng {
    fn next(&mut self) -> f64 {
        self.0 = self.0.wrapping_add(0x9e3779b97f4a7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d049bb133111eb);
        ((z ^ (z >> 31)) >> 11) as f64 / (1u64 << 53) as f64
    }
}

impl VolumeGrid {
    /// A grid of [`DEFAULT_PROBES`] probes drawn from seed 1.
    pub fn new(region: Aabb, h: f64) -> VolumeGrid {
        VolumeGrid::seeded(region, h, 1)
    }

    /// A grid of [`DEFAULT_PROBES`] probes drawn from `seed`.
    pub fn seeded(region: Aabb, h: f64, seed: u64) -> VolumeGrid {
        VolumeGrid {
            region,
            h,
            seed,
            probes: DEFAULT_PROBES,
        }
    }

    /// Distance between neighbouring lines of one probe.
    pub fn spacing(&self) -> f64 {
        self.h * (self.probes as f64 / 3.0).sqrt()
    }

    /// Probe `p`: a uniformly random rotation (Shoemake) and offset.
    pub fn lattice(&self, p: usize) -> Lattice {
        self.lattice_in(p, &self.region)
    }

    /// Probe `p`, its ranges covering `region` (the lines themselves do not depend on
    /// it: every region gets the same lattice).
    pub fn lattice_in(&self, p: usize, region: &Aabb) -> Lattice {
        let mut rng = Rng(self.seed ^ (p as u64 + 1).wrapping_mul(0xd1b54a32d192ed03));
        let (u1, u2, u3) = (rng.next(), rng.next(), rng.next());
        let tau = std::f64::consts::TAU;
        let (r1, r2) = ((1.0 - u1).sqrt(), u1.sqrt());
        let (x, y, z, w) = (
            r1 * (tau * u2).sin(),
            r1 * (tau * u2).cos(),
            r2 * (tau * u3).sin(),
            r2 * (tau * u3).cos(),
        );
        // Columns of the rotation matrix of the quaternion.
        let a = [
            1.0 - 2.0 * (y * y + z * z),
            2.0 * (x * y + z * w),
            2.0 * (x * z - y * w),
        ];
        let b = [
            2.0 * (x * y - z * w),
            1.0 - 2.0 * (x * x + z * z),
            2.0 * (y * z + x * w),
        ];
        let dir = [
            2.0 * (x * z + y * w),
            2.0 * (y * z - x * w),
            1.0 - 2.0 * (x * x + y * y),
        ];
        let s = self.spacing();
        let offset = [rng.next() * s, rng.next() * s];
        let l = Lattice {
            dir,
            a,
            b,
            offset,
            ka: (0, 0),
            kb: (0, 0),
        };
        self.lattice_over(&l, region)
    }

    /// Lattice `l` (any of its probe's), its ranges covering `region`: cheap, so that
    /// only boxes need keeping, not a lattice per box.
    pub fn lattice_over(&self, l: &Lattice, region: &Aabb) -> Lattice {
        let s = self.spacing();
        let c = region.center();
        let half = [0, 1, 2].map(|i| 0.5 * (region.hi[i] - region.lo[i]));
        let range = |e: Vec3, o: f64| {
            let mid = dot(c, e);
            let r: f64 = (0..3).map(|i| e[i].abs() * half[i]).sum();
            let k = |x: f64| ((x - o) / s).ceil() as i64;
            (k(mid - r), k(mid + r))
        };
        Lattice {
            ka: range(l.a, l.offset[0]),
            kb: range(l.b, l.offset[1]),
            ..*l
        }
    }

    /// Number of lines of all probes; those that only touch a corner of the region
    /// outside it are counted but not traced.
    pub fn line_count(&self) -> usize {
        (0..self.probes).map(|p| self.lattice(p).count()).sum()
    }
}

/// The stretches of the union of boxes `ids` (of `boxes`) along the lines of rows `rows`
/// of lattice `l`, each traced once: on each line, the ranges of the boxes it crosses,
/// sorted by entry, merged while one starts before (or where) the stretch so far ends.
/// Overlapping boxes count once and abutting ones make one piece, so the union is sampled
/// exactly as one region would be, with no more pieces than it needs. Lines in row, then
/// column order.
pub fn union_pieces(
    grid: &VolumeGrid,
    l: &Lattice,
    boxes: &[Aabb],
    ids: &[u32],
    rows: (i64, i64),
    out: &mut Vec<Line>,
) {
    let s = grid.spacing();
    let point = |ka: i64, kb: i64| {
        add(
            scale(l.a, l.offset[0] + ka as f64 * s),
            scale(l.b, l.offset[1] + kb as f64 * s),
        )
    };
    // (row, column, entry, exit) of each line over each box.
    let mut spans: Vec<(i64, i64, f64, f64)> = Vec::new();
    for &i in ids {
        let b = &boxes[i as usize];
        let o = grid.lattice_over(l, b);
        for ka in o.ka.0.max(rows.0)..o.ka.1.min(rows.1) {
            for kb in o.kb.0..o.kb.1 {
                let range = b.ray_range(point(ka, kb), l.dir, f64::NEG_INFINITY, f64::INFINITY);
                if let Some((t0, t1)) = range.filter(|(t0, t1)| t1 > t0) {
                    spans.push((ka, kb, t0, t1));
                }
            }
        }
    }
    spans.sort_unstable_by(|x, y| (x.0, x.1).cmp(&(y.0, y.1)).then(x.2.total_cmp(&y.2)));
    let mut k = 0;
    while k < spans.len() {
        let (ka, kb, start, mut end) = spans[k];
        k += 1;
        while k < spans.len() && (spans[k].0, spans[k].1) == (ka, kb) && spans[k].2 <= end {
            end = end.max(spans[k].3);
            k += 1;
        }
        let q = point(ka, kb);
        out.push(Line::new(
            add(q, scale(l.dir, start)),
            l.dir,
            0.0,
            end - start,
        ));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The pieces over a union of boxes cover every point of the union a lattice line
    /// crosses exactly once, whatever the bands: overlapping, abutting, nested and
    /// disjoint boxes, for several probes (llevant's test, with brute force over the
    /// boxes standing for its old `Patches`).
    #[test]
    fn union_pieces_cover_the_union_once() {
        let mut r = 0x2545f4914f6cdd1du64;
        let mut f = move || {
            r ^= r << 13;
            r ^= r >> 7;
            r ^= r << 17;
            (r >> 11) as f64 / (1u64 << 53) as f64
        };
        let region = Aabb {
            lo: [-10.0; 3],
            hi: [10.0; 3],
        };
        let grid = VolumeGrid::seeded(region, 0.4, 11);
        let mut boxes: Vec<Aabb> = (0..40)
            .map(|_| {
                let lo = [0, 1, 2].map(|_| -9.0 + 14.0 * f());
                let hi = [0, 1, 2].map(|k| lo[k] + 0.2 + 4.0 * f());
                Aabb { lo, hi }
            })
            .collect();
        boxes.push(Aabb {
            lo: [1.0, 1.0, 1.0],
            hi: [3.0, 3.0, 3.0],
        });
        boxes.push(Aabb {
            lo: [3.0, 1.0, 1.0],
            hi: [5.0, 3.0, 3.0],
        });
        boxes.push(Aabb {
            lo: [1.5, 1.5, 1.5],
            hi: [2.0, 2.0, 2.0],
        });
        let ids: Vec<u32> = (0..boxes.len() as u32).collect();
        for p in 0..4 {
            let l = grid.lattice(p);
            // Per line (by its point at t = 0 on the plane through the origin), the
            // union's ranges by brute force.
            let mut want: Vec<(i64, i64, f64)> = Vec::new();
            let s = grid.spacing();
            for ka in -200..200 {
                for kb in -200..200 {
                    let q = add(
                        scale(l.a, l.offset[0] + ka as f64 * s),
                        scale(l.b, l.offset[1] + kb as f64 * s),
                    );
                    let mut r: Vec<(f64, f64)> = boxes
                        .iter()
                        .filter_map(|b| b.ray_range(q, l.dir, f64::NEG_INFINITY, f64::INFINITY))
                        .filter(|(a, b)| b > a)
                        .collect();
                    r.sort_by(|x, y| x.0.total_cmp(&y.0));
                    let mut total = 0.0;
                    let mut cur: Option<(f64, f64)> = None;
                    for (a, b) in r {
                        match &mut cur {
                            Some(c) if a <= c.1 => c.1 = c.1.max(b),
                            _ => {
                                if let Some(c) = cur {
                                    total += c.1 - c.0;
                                }
                                cur = Some((a, b));
                            }
                        }
                    }
                    if let Some(c) = cur {
                        total += c.1 - c.0;
                    }
                    if total > 0.0 {
                        want.push((ka, kb, total));
                    }
                }
            }
            let want_len: f64 = want.iter().map(|w| w.2).sum();
            for width in [1, 3, 1000] {
                let mut got = Vec::new();
                let mut r0 = -1000;
                while r0 < 1000 {
                    union_pieces(&grid, &l, &boxes, &ids, (r0, r0 + width), &mut got);
                    r0 += width;
                }
                let got_len: f64 = got.iter().map(|l| l.t_max - l.t_min).sum();
                assert!(
                    (got_len - want_len).abs() < 1e-9 * want_len,
                    "probe {p}, bands of {width}: {got_len} vs {want_len}"
                );
                // No two pieces of one line overlap.
                let mut by_line: Vec<(Vec<u64>, f64, f64)> = got
                    .iter()
                    .map(|x| {
                        let t = dot(x.origin, l.dir);
                        let foot = sub3(x.origin, scale(l.dir, t));
                        (
                            foot.map(|c| (c * 1e6).round() as i64 as u64).to_vec(),
                            t,
                            t + x.t_max,
                        )
                    })
                    .collect();
                by_line.sort_by(|a, b| a.0.cmp(&b.0).then(a.1.total_cmp(&b.1)));
                for w in by_line.windows(2) {
                    if w[0].0 == w[1].0 {
                        assert!(w[0].2 < w[1].1, "probe {p}: pieces overlap");
                    }
                }
            }
        }
    }

    fn sub3(a: Vec3, b: Vec3) -> Vec3 {
        [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
    }

    /// Lattice directions are unit and orthogonal to their axes.
    #[test]
    fn lattices_are_orthonormal() {
        let grid = VolumeGrid::seeded(
            Aabb {
                lo: [-1.0; 3],
                hi: [1.0; 3],
            },
            0.1,
            3,
        );
        for p in 0..20 {
            let l = grid.lattice(p);
            for (u, v) in [(l.a, l.b), (l.a, l.dir), (l.b, l.dir)] {
                assert!(dot(u, v).abs() < 1e-12);
            }
            for u in [l.a, l.b, l.dir] {
                assert!((dot(u, u) - 1.0).abs() < 1e-12);
            }
        }
    }
}
