//! Axis-aligned bounding boxes.
//!
//! Only the box type is ported from llevant's `bbox.rs`; its interval
//! contraction and LP bounds of programs are kept as an option for later
//! (design.md, sections 5 and 9).

use crate::transform::Affine;
use crate::vec3::Vec3;

#[derive(Clone, Copy, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct Aabb {
    pub lo: Vec3,
    pub hi: Vec3,
}

impl Aabb {
    pub const INFINITE: Aabb = Aabb {
        lo: [f64::NEG_INFINITY; 3],
        hi: [f64::INFINITY; 3],
    };
    pub const EMPTY: Aabb = Aabb {
        lo: [f64::INFINITY; 3],
        hi: [f64::NEG_INFINITY; 3],
    };

    #[inline]
    pub fn is_empty(&self) -> bool {
        (0..3).any(|i| !(self.lo[i] <= self.hi[i]))
    }

    #[inline]
    pub fn is_finite(&self) -> bool {
        !self.is_empty() && (0..3).all(|i| self.lo[i].is_finite() && self.hi[i].is_finite())
    }

    #[inline]
    pub fn contains(&self, p: Vec3) -> bool {
        (p[0] >= self.lo[0])
            & (p[0] <= self.hi[0])
            & (p[1] >= self.lo[1])
            & (p[1] <= self.hi[1])
            & (p[2] >= self.lo[2])
            & (p[2] <= self.hi[2])
    }

    /// Whether the closed boxes share a point.
    #[inline]
    pub fn overlaps(&self, o: &Aabb) -> bool {
        (0..3).all(|i| self.lo[i] <= o.hi[i] && o.lo[i] <= self.hi[i])
    }

    pub fn intersect(&self, o: &Aabb) -> Aabb {
        let mut r = *self;
        for i in 0..3 {
            r.lo[i] = r.lo[i].max(o.lo[i]);
            r.hi[i] = r.hi[i].min(o.hi[i]);
        }
        r
    }

    pub fn union(&self, o: &Aabb) -> Aabb {
        if self.is_empty() {
            return *o;
        }
        if o.is_empty() {
            return *self;
        }
        let mut r = *self;
        for i in 0..3 {
            r.lo[i] = r.lo[i].min(o.lo[i]);
            r.hi[i] = r.hi[i].max(o.hi[i]);
        }
        r
    }

    pub fn grow_point(&mut self, p: Vec3) {
        for i in 0..3 {
            self.lo[i] = self.lo[i].min(p[i]);
            self.hi[i] = self.hi[i].max(p[i]);
        }
    }

    pub fn center(&self) -> Vec3 {
        [
            0.5 * (self.lo[0] + self.hi[0]),
            0.5 * (self.lo[1] + self.hi[1]),
            0.5 * (self.lo[2] + self.hi[2]),
        ]
    }

    pub fn surface_area(&self) -> f64 {
        let d = [
            self.hi[0] - self.lo[0],
            self.hi[1] - self.lo[1],
            self.hi[2] - self.lo[2],
        ];
        2.0 * (d[0] * d[1] + d[1] * d[2] + d[2] * d[0])
    }

    pub fn volume(&self) -> f64 {
        (0..3).map(|i| self.hi[i] - self.lo[i]).product()
    }

    /// The box of this box's image under `t` (through its 8 corners), widened
    /// for rounding. Infinite boxes stay infinite unless `t` keeps the axes.
    pub fn transformed(&self, t: &Affine) -> Aabb {
        if self.is_empty() {
            return *self;
        }
        if !self.is_finite() {
            return self.transformed_infinite(t);
        }
        let mut out = Aabb::EMPTY;
        for k in 0..8 {
            let c = [
                if k & 1 == 0 { self.lo[0] } else { self.hi[0] },
                if k & 2 == 0 { self.lo[1] } else { self.hi[1] },
                if k & 4 == 0 { self.lo[2] } else { self.hi[2] },
            ];
            out.grow_point(t.apply(c));
        }
        out.widen()
    }

    /// Interval-arithmetic image: exact for infinite extents along axes the
    /// rotation does not mix.
    fn transformed_infinite(&self, t: &Affine) -> Aabb {
        let mut out = Aabb::INFINITE;
        for i in 0..3 {
            let mut iv = Iv::point(t.disp()[i]);
            for j in 0..3 {
                iv = iv.add(
                    Iv {
                        lo: self.lo[j],
                        hi: self.hi[j],
                    }
                    .scale(t.lin()[i][j]),
                );
            }
            out.lo[i] = iv.lo;
            out.hi[i] = iv.hi;
        }
        out.widen()
    }

    /// Range of `t` in `[lo, hi]` over which `o + t·d` is in the box, if any.
    #[inline]
    pub fn ray_range(&self, o: Vec3, d: Vec3, lo: f64, hi: f64) -> Option<(f64, f64)> {
        let (mut a, mut b) = (lo, hi);
        for i in 0..3 {
            if d[i] == 0.0 {
                if !(o[i] >= self.lo[i] && o[i] <= self.hi[i]) {
                    return None;
                }
                continue;
            }
            let inv = 1.0 / d[i];
            let (t1, t2) = ((self.lo[i] - o[i]) * inv, (self.hi[i] - o[i]) * inv);
            let (t1, t2) = if inv < 0.0 { (t2, t1) } else { (t1, t2) };
            a = a.max(t1);
            b = b.min(t2);
        }
        (a <= b).then_some((a, b))
    }

    pub fn widen(&self) -> Aabb {
        let mut r = *self;
        for i in 0..3 {
            r.lo[i] = down(r.lo[i]);
            r.hi[i] = up(r.hi[i]);
        }
        r
    }
}

const ABS_PAD: f64 = 1e-7;
const REL_PAD: f64 = 1e-12;

#[inline]
fn down(x: f64) -> f64 {
    x - ABS_PAD - REL_PAD * x.abs()
}

#[inline]
fn up(x: f64) -> f64 {
    x + ABS_PAD + REL_PAD * x.abs()
}

/// A closed interval; endpoints may be infinite.
#[derive(Clone, Copy, Debug, PartialEq)]
struct Iv {
    lo: f64,
    hi: f64,
}

impl Iv {
    fn point(x: f64) -> Iv {
        Iv { lo: x, hi: x }
    }
    fn add(self, o: Iv) -> Iv {
        Iv {
            lo: self.lo + o.lo,
            hi: self.hi + o.hi,
        }
    }
    fn scale(self, k: f64) -> Iv {
        if k == 0.0 {
            Iv::point(0.0)
        } else if k > 0.0 {
            Iv {
                lo: self.lo * k,
                hi: self.hi * k,
            }
        } else {
            Iv {
                lo: self.hi * k,
                hi: self.lo * k,
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::transform::rotation;

    #[test]
    fn transformed_box_holds_every_image() {
        let b = Aabb {
            lo: [-1.0, 0.5, 2.0],
            hi: [3.0, 1.5, 7.0],
        };
        let general = [[2.0, 0.3, 0.0], [0.1, 0.5, -0.2], [0.0, 0.4, 3.0]];
        for lin in [rotation([1.0, 1.0, 0.2], 33.0), general] {
            let t = Affine::new(lin, [4.0, -2.0, 0.5]).unwrap();
            let out = b.transformed(&t);
            for k in 0..1000 {
                let f = |s: f64| ((k as f64) * s).sin() * 0.5 + 0.5;
                let p = [0, 1, 2].map(|i| b.lo[i] + f(0.37 + i as f64) * (b.hi[i] - b.lo[i]));
                assert!(out.contains(t.apply(p)));
            }
        }
    }

    #[test]
    fn infinite_extents_stay_on_unmixed_axes() {
        let slab = Aabb {
            lo: [-1.0, -1.0, f64::NEG_INFINITY],
            hi: [1.0, 1.0, f64::INFINITY],
        };
        let t = Affine::new(rotation([0.0, 0.0, 1.0], 45.0), [0.0; 3]).unwrap();
        let out = slab.transformed(&t);
        assert!(out.hi[0] < 1.5 && out.lo[1] > -1.5 && out.hi[2] == f64::INFINITY);
    }

    #[test]
    fn ray_range_of_a_box() {
        let b = Aabb {
            lo: [0.0; 3],
            hi: [1.0; 3],
        };
        let r = b.ray_range([-1.0, 0.5, 0.5], [1.0, 0.0, 0.0], -10.0, 10.0);
        assert_eq!(r, Some((1.0, 2.0)));
        assert_eq!(
            b.ray_range([-1.0, 2.0, 0.5], [1.0, 0.0, 0.0], -10.0, 10.0),
            None
        );
    }
}
