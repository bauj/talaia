//! Surfaces: planes, quadrics, one-nappe cones and tori, with their sides,
//! line crossings and sides over boxes. Shapes are written in the frame of
//! their solid; [`Shape::to_parent`] moves them through a transform.

use crate::bbox::Aabb;
use crate::transform::{Affine, Kind};
use crate::vec3::{Vec3, dot, norm, normalize, scale, sub};

/// Which side of a surface a point is on, with an undecided band of width
/// `tol` around the surface.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Side {
    Neg,
    On,
    Pos,
}

/// `f(p) = (p-o)ᵀ A (p-o) + b·(p-o) + c` with symmetric `A` stored as
/// `[xx, yy, zz, xy, yz, zx]`. Keeping a local origin `o` (the centre or apex
/// of the surface as written) avoids cancellation far from the global origin.
#[derive(Clone, Copy, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct Quadric {
    pub origin: Vec3,
    pub a: [f64; 6],
    pub b: Vec3,
    pub c: f64,
}

impl Quadric {
    #[inline]
    pub fn matrix(&self) -> [Vec3; 3] {
        let a = &self.a;
        [[a[0], a[3], a[5]], [a[3], a[1], a[4]], [a[5], a[4], a[2]]]
    }

    /// Value and gradient length at `p`.
    #[inline]
    pub fn eval(&self, p: Vec3) -> (f64, f64) {
        let d = sub(p, self.origin);
        let a = &self.a;
        let ad = [
            a[0] * d[0] + a[3] * d[1] + a[5] * d[2],
            a[3] * d[0] + a[1] * d[1] + a[4] * d[2],
            a[5] * d[0] + a[4] * d[1] + a[2] * d[2],
        ];
        let f = dot(d, ad) + dot(self.b, d) + self.c;
        let g = [
            2.0 * ad[0] + self.b[0],
            2.0 * ad[1] + self.b[1],
            2.0 * ad[2] + self.b[2],
        ];
        (f, norm(g))
    }

    /// The same quadric written in the parent frame, given `t: parent → local`
    /// (any invertible map: quadrics are closed under all of them). With
    /// `local = L p + t`, `A' = Lᵀ A L`, `b' = Lᵀ b` and the origin is mapped
    /// back.
    pub fn to_parent(self, t: &Affine) -> Quadric {
        let r = t.lin();
        let m = self.matrix();
        // A' = Lᵀ A L
        let mut ar = [[0.0; 3]; 3];
        for i in 0..3 {
            for j in 0..3 {
                ar[i][j] = (0..3).map(|k| m[i][k] * r[k][j]).sum();
            }
        }
        let mut out = [[0.0; 3]; 3];
        for i in 0..3 {
            for j in 0..3 {
                out[i][j] = (0..3).map(|k| r[k][i] * ar[k][j]).sum();
            }
        }
        Quadric {
            origin: t.apply_inv(self.origin),
            a: [
                out[0][0],
                out[1][1],
                out[2][2],
                0.5 * (out[0][1] + out[1][0]),
                0.5 * (out[1][2] + out[2][1]),
                0.5 * (out[2][0] + out[0][2]),
            ],
            b: t.apply_dir_t(self.b),
            c: self.c,
        }
    }

    /// Sphere of radius `r`, negative inside.
    pub fn sphere(center: Vec3, r: f64) -> Quadric {
        Quadric {
            origin: center,
            a: [1.0, 1.0, 1.0, 0.0, 0.0, 0.0],
            b: [0.0; 3],
            c: -r * r,
        }
    }

    /// Infinite cylinder of radius `r` about the line through `origin` along
    /// `axis` (any length), negative inside.
    pub fn cylinder(origin: Vec3, axis: Vec3, r: f64) -> Quadric {
        Quadric::general_axial(origin, normalize(axis), r * r, 0.0)
    }

    /// Both nappes of the cone with apex `apex` about `axis` (any length),
    /// whose radius grows by `slope` per unit length along the axis;
    /// negative inside.
    pub fn double_cone(apex: Vec3, axis: Vec3, slope: f64) -> Quadric {
        Quadric::general_axial(apex, normalize(axis), 0.0, slope * slope)
    }

    /// Cylinder or double cone about a general unit axis `u` through `origin`:
    /// `|d|² - (1 + t2)(d·u)² - r2`.
    fn general_axial(origin: Vec3, u: Vec3, r2: f64, t2: f64) -> Quadric {
        let k = 1.0 + t2;
        Quadric {
            origin,
            a: [
                1.0 - k * u[0] * u[0],
                1.0 - k * u[1] * u[1],
                1.0 - k * u[2] * u[2],
                -k * u[0] * u[1],
                -k * u[1] * u[2],
                -k * u[2] * u[0],
            ],
            b: [0.0; 3],
            c: -r2,
        }
    }
}

/// A one-sheet cone: the quadric's negative side, restricted to the nappe on
/// the `axis` side of `apex`.
#[derive(Clone, Copy, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct Cone {
    pub q: Quadric,
    pub apex: Vec3,
    /// Unit vector pointing into the selected nappe.
    pub axis: Vec3,
}

/// `(w/b)² + ((ρ - a)/c)² - 1` in a local frame where the torus axis is
/// coordinate `axis` and its centre is the origin.
#[derive(Clone, Copy, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct Torus {
    pub frame: Affine,
    pub axis: u8,
    pub a: f64,
    pub b: f64,
    pub c: f64,
}

impl Torus {
    #[inline]
    fn eval(&self, p: Vec3) -> (f64, f64) {
        let q = self.frame.apply(p);
        let ax = self.axis as usize;
        let w = q[ax];
        let (u, v) = (q[(ax + 1) % 3], q[(ax + 2) % 3]);
        let rho = (u * u + v * v).sqrt();
        let dw = w / self.b;
        let dr = (rho - self.a) / self.c;
        let f = dw * dw + dr * dr - 1.0;
        let g = ((2.0 * dw / self.b).powi(2) + (2.0 * dr / self.c).powi(2)).sqrt();
        (f, g)
    }
}

#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
pub enum Shape {
    /// `n·p - d` with unit `n`.
    Plane {
        n: Vec3,
        d: f64,
    },
    Quadric(Quadric),
    Cone(Box<Cone>),
    Torus(Box<Torus>),
}

impl Shape {
    /// The plane `n·p = d` (any non-zero `n`), negative on the side `n`
    /// points away from.
    pub fn plane(n: Vec3, d: f64) -> Shape {
        let l = norm(n);
        Shape::Plane {
            n: scale(n, 1.0 / l),
            d: d / l,
        }
    }

    /// A one-nappe cone: apex `apex`, the nappe on the side `axis` (any
    /// length) points to, radius growing by `slope` per unit length along
    /// the axis. Negative inside that nappe.
    pub fn cone(apex: Vec3, axis: Vec3, slope: f64) -> Shape {
        let axis = normalize(axis);
        Shape::Cone(Box::new(Cone {
            q: Quadric::general_axial(apex, axis, 0.0, slope * slope),
            apex,
            axis,
        }))
    }

    /// A torus centred at `center` about the coordinate axis `axis` (0, 1,
    /// 2 for x, y, z): major radius `a`, tube semi-axes `b` along the axis
    /// and `c` across it (a circular tube when `b == c`). Negative inside.
    pub fn torus(center: Vec3, axis: usize, a: f64, b: f64, c: f64) -> Result<Shape, String> {
        Shape::torus_in(&Affine::translation(scale(center, -1.0)), axis, a, b, c)
    }

    /// A torus as [`Shape::torus`], centred at the origin of the local frame
    /// of `frame` (parent → local), which must be rigid or a reflection.
    pub fn torus_in(frame: &Affine, axis: usize, a: f64, b: f64, c: f64) -> Result<Shape, String> {
        if axis > 2 {
            return Err(format!("torus axis {axis} is not 0, 1 or 2"));
        }
        if !(a >= 0.0 && b > 0.0 && c > 0.0) {
            return Err("torus with negative or zero radii".into());
        }
        if !frame.is_isometry() {
            return Err("torus under a scaling transform".into());
        }
        Ok(Shape::Torus(Box::new(Torus {
            frame: *frame,
            axis: axis as u8,
            a,
            b,
            c,
        })))
    }

    #[inline]
    pub fn side(&self, p: Vec3, tol: f64) -> Side {
        let (f, g) = match self {
            Shape::Plane { n, d } => (dot(*n, p) - d, 1.0),
            Shape::Quadric(q) => q.eval(p),
            Shape::Torus(t) => t.eval(p),
            Shape::Cone(c) => {
                let (f, g) = c.q.eval(p);
                let s = dot(c.axis, sub(p, c.apex));
                let inside = side_of(f, g, tol);
                // Negative region = inside the double cone AND on the nappe side.
                let nappe = if s > tol {
                    Side::Neg
                } else if s < -tol {
                    Side::Pos
                } else {
                    Side::On
                };
                return match (inside, nappe) {
                    (Side::Pos, _) | (_, Side::Pos) => Side::Pos,
                    (Side::Neg, Side::Neg) => Side::Neg,
                    _ => Side::On,
                };
            }
        };
        side_of(f, g, tol)
    }

    /// The shape as seen from the parent frame, given `t: parent → local`.
    /// `None` for a torus under a general (scaling) map, which is no longer
    /// a torus; every other shape is closed under every invertible map.
    pub fn to_parent(&self, t: &Affine) -> Option<Shape> {
        let general = t.kind() == Kind::General;
        Some(match self {
            Shape::Plane { n, d } => {
                // n·(L p + t) - d
                let nn = t.apply_dir_t(*n);
                let dd = d - dot(*n, t.disp());
                if general {
                    Shape::plane(nn, dd)
                } else {
                    Shape::Plane { n: nn, d: dd }
                }
            }
            Shape::Quadric(q) => Shape::Quadric(q.to_parent(t)),
            Shape::Cone(c) => {
                // The nappe half-space `axis·(L p + t - apex) > 0`.
                let axis = t.apply_dir_t(c.axis);
                Shape::Cone(Box::new(Cone {
                    q: c.q.to_parent(t),
                    apex: t.apply_inv(c.apex),
                    axis: if general { normalize(axis) } else { axis },
                }))
            }
            Shape::Torus(tor) => {
                if general {
                    return None;
                }
                Shape::Torus(Box::new(Torus {
                    frame: tor.frame.compose(t),
                    ..**tor
                }))
            }
        })
    }
}

impl Shape {
    /// The side of the whole box `b`: `Pos` or `Neg` only if [`Shape::side`]
    /// gives that answer at every point of `b`, rounding included; `On` when
    /// undecided. Tori are always undecided.
    pub fn side_over(&self, b: &Aabb, tol: f64) -> Side {
        if !b.is_finite() {
            return Side::On;
        }
        let (c, h) = center_half(b);
        match self {
            Shape::Plane { n, d } => {
                let f = dot(*n, c) - d;
                let r: f64 = (0..3).map(|i| n[i].abs() * h[i]).sum();
                let mag: f64 = (0..3)
                    .map(|i| n[i].abs() * (c[i].abs() + h[i]))
                    .sum::<f64>()
                    + d.abs();
                decide(f - r, f + r, tol, mag)
            }
            Shape::Quadric(q) => q.side_over(c, h, tol),
            Shape::Cone(k) => {
                let inside = k.q.side_over(c, h, tol);
                // Same combination as `side`: s > tol is the nappe (Neg).
                let s = dot(k.axis, sub(c, k.apex));
                let r: f64 = (0..3).map(|i| k.axis[i].abs() * h[i]).sum();
                let mag: f64 = (0..3)
                    .map(|i| k.axis[i].abs() * (c[i].abs() + k.apex[i].abs() + h[i]))
                    .sum();
                let nappe = match decide(s - r, s + r, tol, mag) {
                    Side::Pos => Side::Neg,
                    Side::Neg => Side::Pos,
                    Side::On => Side::On,
                };
                match (inside, nappe) {
                    (Side::Pos, _) | (_, Side::Pos) => Side::Pos,
                    (Side::Neg, Side::Neg) => Side::Neg,
                    _ => Side::On,
                }
            }
            Shape::Torus(_) => Side::On,
        }
    }
}

impl Shape {
    /// Gradient of the surface function at `p` (not normalised; may be zero
    /// at singular points such as a cone's apex). For a one-sheet cone, that
    /// of its quadric.
    pub fn gradient(&self, p: Vec3) -> Vec3 {
        let quadric = |q: &Quadric| {
            let d = sub(p, q.origin);
            let m = q.matrix();
            [0, 1, 2].map(|i| 2.0 * dot(m[i], d) + q.b[i])
        };
        match self {
            Shape::Plane { n, .. } => *n,
            Shape::Quadric(q) => quadric(q),
            Shape::Cone(k) => quadric(&k.q),
            Shape::Torus(t) => {
                let q = t.frame.apply(p);
                let ax = t.axis as usize;
                let (iu, iv) = ((ax + 1) % 3, (ax + 2) % 3);
                let rho = (q[iu] * q[iu] + q[iv] * q[iv]).sqrt();
                let mut g = [0.0; 3];
                g[ax] = 2.0 * q[ax] / (t.b * t.b);
                if rho > 0.0 {
                    let k = 2.0 * (rho - t.a) / (t.c * t.c * rho);
                    g[iu] = k * q[iu];
                    g[iv] = k * q[iv];
                }
                t.frame.apply_dir_t(g)
            }
        }
    }

    /// Parameters `t` in `[lo, hi]` where the line `o + t·d` (unit `d`) may
    /// change side, appended to `out` unsorted. Every sign change of the
    /// surface function along the line is reported; a few extra values
    /// (tangent touches, a cone's apex plane away from the cone, the mirror
    /// sheet of a squared torus equation) are harmless, since callers decide
    /// sides between consecutive values.
    pub fn crossings(&self, o: Vec3, d: Vec3, lo: f64, hi: f64, out: &mut Vec<f64>) {
        let mut push = |t: f64| {
            if t >= lo && t <= hi {
                out.push(t);
            }
        };
        match self {
            Shape::Plane { n, d: off } => {
                if let Some(t) = plane_crossing(*n, *off, o, d) {
                    push(t);
                }
            }
            Shape::Quadric(q) => q.crossings(o, d, &mut push),
            Shape::Cone(k) => {
                k.q.crossings(o, d, &mut push);
                // The nappe side flips on the plane through the apex.
                if let Some(t) = plane_crossing(k.axis, dot(k.axis, k.apex), o, d) {
                    push(t);
                }
            }
            Shape::Torus(t) => t.crossings(o, d, lo, hi, &mut push),
        }
    }
}

#[inline]
fn plane_crossing(n: Vec3, off: f64, o: Vec3, d: Vec3) -> Option<f64> {
    let nd = dot(n, d);
    (nd != 0.0).then(|| (off - dot(n, o)) / nd)
}

impl Quadric {
    /// Roots of the quadric along `o + t·d`, written about the point of the
    /// line closest to the quadric's origin so that coefficients stay small.
    fn crossings(&self, o: Vec3, d: Vec3, push: &mut impl FnMut(f64)) {
        let w = sub(o, self.origin);
        let tc = -dot(w, d);
        let e = [0, 1, 2].map(|i| w[i] + tc * d[i]);
        let m = self.matrix();
        let ad = [dot(m[0], d), dot(m[1], d), dot(m[2], d)];
        let a = dot(d, ad);
        let b = 2.0 * dot(e, ad) + dot(self.b, d);
        let ae = [dot(m[0], e), dot(m[1], e), dot(m[2], e)];
        let c = dot(e, ae) + dot(self.b, e) + self.c;
        quadratic_roots(a, b, c, &mut |s| push(tc + s));
    }
}

/// Real roots of `a s² + b s + c` without cancellation; a tiny `a` gives one
/// root near `-c/b` and one far away.
fn quadratic_roots(a: f64, b: f64, c: f64, push: &mut impl FnMut(f64)) {
    if a == 0.0 {
        if b != 0.0 {
            push(-c / b);
        }
        return;
    }
    let disc = b * b - 4.0 * a * c;
    if disc < 0.0 {
        return;
    }
    let q = -0.5 * (b + b.signum() * disc.sqrt());
    if q == 0.0 {
        push(0.0);
        return;
    }
    push(q / a);
    push(c / q);
}

impl Torus {
    /// Roots along `o + t·d` within `[lo, hi]`, from the quartic
    /// `((ρ-a)² - K)((ρ+a)² - K)` with `K = c²(1 - w²/b²)`: its first factor
    /// has the sign of the torus function, the second only adds roots.
    fn crossings(&self, o: Vec3, d: Vec3, lo: f64, hi: f64, push: &mut impl FnMut(f64)) {
        let q0 = self.frame.apply(o);
        let dq = self.frame.apply_dir(d);
        // Work about the point closest to the centre, within the bounding
        // sphere.
        let tc = -dot(q0, dq);
        let p = [0, 1, 2].map(|i| q0[i] + tc * dq[i]);
        let rb = ((self.a + self.c).powi(2) + self.b * self.b).sqrt() * (1.0 + 1e-9) + 1e-9;
        let h2 = dot(p, p);
        if h2 > rb * rb {
            return;
        }
        let half = (rb * rb - h2).sqrt();
        let (slo, shi) = ((lo - tc).max(-half), (hi - tc).min(half));
        if !(slo <= shi) {
            return;
        }
        let ax = self.axis as usize;
        let (iu, iv) = ((ax + 1) % 3, (ax + 2) % 3);
        let r = [
            p[iu] * p[iu] + p[iv] * p[iv],
            2.0 * (p[iu] * dq[iu] + p[iv] * dq[iv]),
            dq[iu] * dq[iu] + dq[iv] * dq[iv],
        ];
        let w = [p[ax] * p[ax], 2.0 * p[ax] * dq[ax], dq[ax] * dq[ax]];
        let k = (self.c / self.b).powi(2);
        let a2 = self.a * self.a;
        // G = ρ² + a² - K = R + k·W + a² - c².
        let g = [
            r[0] + k * w[0] + a2 - self.c * self.c,
            r[1] + k * w[1],
            r[2] + k * w[2],
        ];
        let mut roots = Vec::new();
        if self.a == 0.0 {
            // ρ² = K: the quartic would be G², without sign changes.
            poly_roots(&g, slo, shi, &mut roots);
        } else {
            let quartic = [
                g[0] * g[0] - 4.0 * a2 * r[0],
                2.0 * g[1] * g[0] - 4.0 * a2 * r[1],
                g[1] * g[1] + 2.0 * g[2] * g[0] - 4.0 * a2 * r[2],
                2.0 * g[2] * g[1],
                g[2] * g[2],
            ];
            poly_roots(&quartic, slo, shi, &mut roots);
        }
        for s in roots {
            push(tc + s);
        }
    }
}

fn poly_eval(c: &[f64], x: f64) -> f64 {
    c.iter().rev().fold(0.0, |acc, &k| acc * x + k)
}

/// Sign changes of the polynomial `Σ c[i] xⁱ` on `[lo, hi]`: the roots of
/// its derivative split the range into monotone pieces, each holding at most
/// one root, found by bisection.
fn poly_roots(c: &[f64], lo: f64, hi: f64, out: &mut Vec<f64>) {
    let mut n = c.len();
    while n > 0 && c[n - 1] == 0.0 {
        n -= 1;
    }
    let c = &c[..n];
    if n <= 1 {
        return;
    }
    let mut cuts = vec![lo];
    if n > 2 {
        let dc: Vec<f64> = (1..n).map(|i| i as f64 * c[i]).collect();
        let mut crit = Vec::new();
        poly_roots(&dc, lo, hi, &mut crit);
        crit.sort_by(f64::total_cmp);
        cuts.extend(crit);
    }
    cuts.push(hi);
    for win in cuts.windows(2) {
        let (mut a, mut b) = (win[0], win[1]);
        let (fa, fb) = (poly_eval(c, a), poly_eval(c, b));
        if fa == 0.0 {
            out.push(a);
            continue;
        }
        if fa.signum() == fb.signum() || fb == 0.0 {
            continue;
        }
        // f(a) and f(b) have opposite signs.
        for _ in 0..200 {
            let m = 0.5 * (a + b);
            if m <= a || m >= b {
                break;
            }
            let fm = poly_eval(c, m);
            if fm == 0.0 {
                a = m;
                b = m;
                break;
            }
            if fm.signum() == fa.signum() {
                a = m;
            } else {
                b = m;
            }
        }
        out.push(0.5 * (a + b));
    }
    if poly_eval(c, hi) == 0.0 {
        out.push(hi);
    }
}

impl Quadric {
    /// Side over the box with centre `c` and half-sizes `h` (centred form:
    /// `f(c + e) = f(c) + ∇f(c)·e + eᵀAe`).
    fn side_over(&self, c: Vec3, h: Vec3, tol: f64) -> Side {
        let d = sub(c, self.origin);
        // Cover the rounding of `c - origin`.
        let h: Vec3 =
            [0, 1, 2].map(|i| h[i] + 4.0 * f64::EPSILON * (c[i].abs() + self.origin[i].abs()));
        let m = self.matrix();
        let ad = [dot(m[0], d), dot(m[1], d), dot(m[2], d)];
        let f = dot(d, ad) + dot(self.b, d) + self.c;
        let g = [0, 1, 2].map(|i| 2.0 * ad[i] + self.b[i]);
        // f(c + u) = f(c) + Σ gᵢuᵢ + Σ mᵢᵢuᵢ² + 2 Σ mᵢⱼuᵢuⱼ over |uᵢ| ≤ hᵢ.
        let (lo, hi) = if m[0][1] == 0.0 && m[1][2] == 0.0 && m[0][2] == 0.0 {
            // No cross terms (spheres, axis-aligned cylinders, ellipsoids,
            // SQ): a sum of parabolas in one variable each, whose exact
            // range is the sum of theirs. The centred form below misses
            // the curvature: a box well away from a sphere stayed undecided,
            // so the outside cell of sparse.i kept hundreds of spheres in
            // its residual programs over the large octree leaves around them.
            let (mut lo, mut hi) = (0.0, 0.0);
            for i in 0..3 {
                let (a, gi, hi_) = (m[i][i], g[i], h[i]);
                let at = |u: f64| gi * u + a * u * u;
                let (e0, e1) = (at(-hi_), at(hi_));
                let (mut l, mut u) = (e0.min(e1), e0.max(e1));
                if a != 0.0 {
                    let v = -gi / (2.0 * a);
                    if v.abs() < hi_ {
                        let fv = at(v);
                        l = l.min(fv);
                        u = u.max(fv);
                    }
                }
                lo += l;
                hi += u;
            }
            (lo, hi)
        } else {
            let lin: f64 = (0..3).map(|i| g[i].abs() * h[i]).sum();
            let (mut qlo, mut qhi) = (0.0, 0.0);
            for i in 0..3 {
                let t = m[i][i] * h[i] * h[i];
                if t < 0.0 {
                    qlo += t;
                } else {
                    qhi += t;
                }
            }
            let off = 2.0
                * (m[0][1].abs() * h[0] * h[1]
                    + m[1][2].abs() * h[1] * h[2]
                    + m[0][2].abs() * h[0] * h[2]);
            (-lin + qlo - off, lin + qhi + off)
        };
        // Largest gradient length over the box, for the `tol · |∇f|` band.
        let gmax = norm(
            [0, 1, 2].map(|i| g[i].abs() + 2.0 * (0..3).map(|j| m[i][j].abs() * h[j]).sum::<f64>()),
        );
        let r = [0, 1, 2].map(|i| d[i].abs() + h[i]);
        let mag = (0..3)
            .map(|i| {
                (0..3).map(|j| m[i][j].abs() * r[i] * r[j]).sum::<f64>() + self.b[i].abs() * r[i]
            })
            .sum::<f64>()
            + self.c.abs();
        decide(f + lo, f + hi, tol * gmax, mag)
    }
}

/// Centre and half-sizes of a finite box, the half-sizes rounded up so that
/// `[c - h, c + h]` covers it.
fn center_half(b: &Aabb) -> (Vec3, Vec3) {
    let c = b.center();
    let h = [0, 1, 2].map(|i| {
        (b.hi[i] - c[i]).max(c[i] - b.lo[i]) + 4.0 * f64::EPSILON * (b.lo[i].abs() + b.hi[i].abs())
    });
    (c, h)
}

/// `Pos`/`Neg` when `[fmin, fmax]` clears the band `±tolg` with a margin for
/// the rounding of values of size `mag`.
fn decide(fmin: f64, fmax: f64, tolg: f64, mag: f64) -> Side {
    let band = tolg * (1.0 + 1e-6) + 1e-12 * mag;
    if fmin > band {
        Side::Pos
    } else if fmax < -band {
        Side::Neg
    } else {
        Side::On
    }
}

#[inline]
fn side_of(f: f64, g: f64, tol: f64) -> Side {
    if f > tol * g {
        Side::Pos
    } else if f < -tol * g {
        Side::Neg
    } else {
        Side::On
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::transform::rotation;

    const X: Vec3 = [1.0, 0.0, 0.0];
    const Y: Vec3 = [0.0, 1.0, 0.0];
    const Z: Vec3 = [0.0, 0.0, 1.0];

    fn rng(seed: u64) -> impl FnMut() -> f64 {
        let mut r = seed;
        move || {
            r ^= r << 13;
            r ^= r >> 7;
            r ^= r << 17;
            (r >> 11) as f64 / (1u64 << 53) as f64
        }
    }

    fn quad(q: Quadric) -> Shape {
        Shape::Quadric(q)
    }

    /// A general quadric (llevant's GQ case).
    fn gq() -> Quadric {
        Quadric {
            origin: [0.0; 3],
            a: [1.0, 0.8, 0.3, 0.1, -0.05, 0.025],
            b: [-2.0, 1.0, 0.5],
            c: -4.0,
        }
    }

    fn maps() -> [Affine; 3] {
        let rot = rotation([1.0, -2.0, 0.5], 37.0);
        let mirror = [[-rot[0][0], -rot[0][1], -rot[0][2]], rot[1], rot[2]];
        let general = [[1.5, 0.3, 0.0], [0.1, 0.6, -0.2], [0.0, 0.4, 2.0]];
        [
            Affine::new(rot, [3.0, -1.0, 2.0]).unwrap(),
            Affine::new(mirror, [0.5, 4.0, -1.0]).unwrap(),
            Affine::new(general, [-1.0, 0.5, 0.25]).unwrap(),
        ]
    }

    fn side(s: &Shape, p: Vec3) -> Side {
        s.side(p, 1e-9)
    }

    #[test]
    fn side_over_agrees_with_every_point() {
        let mut f = rng(0x2545f4914f6cdd1d);
        let mut shapes = vec![
            Shape::plane([0.3, -0.5, 0.8], 1.2),
            Shape::plane(Z, 2.0),
            quad(Quadric::sphere([1.0, 2.0, -1.0], 3.0)),
            quad(Quadric::cylinder([5.0, 0.0, 3.0], Y, 1.5)),
            quad(gq()),
            Shape::cone([1.0, -1.0, 0.5], Z, 0.7f64.sqrt()),
            Shape::cone([0.0; 3], [-1.0, 0.0, 0.0], 0.3f64.sqrt()),
            quad(Quadric::double_cone([0.0; 3], Z, 2f64.sqrt())),
            // Separable, mixed signs: the parabola vertex inside boxes.
            quad(Quadric {
                origin: [0.5, -0.5, 1.0],
                a: [1.0, -0.5, 2.0, 0.0, 0.0, 0.0],
                b: [0.6, -0.4, 0.2],
                c: -1.0,
            }),
            quad(Quadric::cylinder([-1.0, 2.0, 0.0], Z, 0.7)),
        ];
        // The same under a general map: cross terms everywhere.
        let g = maps()[2];
        let moved: Vec<Shape> = shapes.iter().map(|s| s.to_parent(&g).unwrap()).collect();
        shapes.extend(moved);
        let tol = 1e-8;
        let mut decided = 0;
        for shape in &shapes {
            for _ in 0..4000 {
                let size = 10f64.powf(-6.0 + 7.0 * f());
                let lo = [0, 1, 2].map(|_| -6.0 + 12.0 * f());
                let b = Aabb {
                    lo,
                    hi: [0, 1, 2].map(|i| lo[i] + size * (0.2 + f())),
                };
                let s = shape.side_over(&b, tol);
                if s == Side::On {
                    continue;
                }
                decided += 1;
                for k in 0..40 {
                    let p: Vec3 = if k < 8 {
                        [0, 1, 2].map(|i| if k >> i & 1 == 0 { b.lo[i] } else { b.hi[i] })
                    } else {
                        [0, 1, 2].map(|i| b.lo[i] + f() * (b.hi[i] - b.lo[i]))
                    };
                    assert_eq!(shape.side(p, tol), s, "{shape:?} {b:?} {p:?}");
                }
            }
        }
        assert!(decided > shapes.len() * 2000, "{decided}");
    }

    /// A box clear of a sphere is decided whatever its size next to the
    /// distance.
    #[test]
    fn side_over_decides_boxes_clear_of_a_sphere() {
        let s = quad(Quadric::sphere([0.0; 3], 1.0));
        for (lo, hi) in [
            ([1.5, -40.0, -40.0], [80.0, 40.0, 40.0]),
            ([0.8, 0.8, 0.8], [3.0, 3.0, 3.0]),
            ([-0.5, -0.5, -0.5], [0.5, 0.5, 0.5]),
        ] {
            let b = Aabb { lo, hi };
            let want = if lo[0] > 0.0 { Side::Pos } else { Side::Neg };
            assert_eq!(s.side_over(&b, 1e-8), want, "{b:?}");
        }
    }

    /// Between consecutive crossings the side never changes: checked at
    /// many points of random lines through every kind of surface.
    #[test]
    fn crossings_bound_every_side_change() {
        let mut f = rng(0x9e3779b97f4a7c15);
        let mut shapes = vec![
            Shape::plane([0.3, -0.5, 0.8], 1.2),
            quad(Quadric::sphere([1.0, 2.0, -1.0], 3.0)),
            quad(Quadric::cylinder([1.0, 0.0, 0.5], Y, 1.5)),
            quad(gq()),
            Shape::cone([1.0, -1.0, 0.5], Z, 0.7f64.sqrt()),
            quad(Quadric::double_cone([0.5, 0.0, 0.0], X, 0.3f64.sqrt())),
            Shape::torus([0.5, -0.3, 0.2], 2, 3.0, 1.0, 0.7).unwrap(),
            Shape::torus([0.0; 3], 0, 2.0, 0.5, 1.5).unwrap(),
            Shape::torus([0.0; 3], 1, 0.0, 1.0, 2.0).unwrap(),
            Shape::torus([0.0; 3], 2, 1.0, 2.0, 1.5).unwrap(),
        ];
        let [rigid, mirror, general] = maps();
        shapes.push(shapes[6].to_parent(&rigid).unwrap());
        shapes.push(shapes[7].to_parent(&mirror).unwrap());
        shapes.push(shapes[4].to_parent(&general).unwrap());
        shapes.push(shapes[3].to_parent(&general).unwrap());
        let tol = 1e-12;
        for shape in &shapes {
            let mut found = 0;
            for _ in 0..3000 {
                let o = [0, 1, 2].map(|_| -6.0 + 12.0 * f());
                let d = normalize([0, 1, 2].map(|_| f() - 0.5));
                let mut ts = Vec::new();
                shape.crossings(o, d, -10.0, 10.0, &mut ts);
                ts.sort_by(f64::total_cmp);
                found += ts.len();
                ts.insert(0, -10.0);
                ts.push(10.0);
                for w in ts.windows(2) {
                    let (a, b) = (w[0], w[1]);
                    if b - a < 1e-6 {
                        continue;
                    }
                    let side_at = |t: f64| shape.side(crate::vec3::add(o, scale(d, t)), tol);
                    let want = side_at(0.5 * (a + b));
                    for k in 1..20 {
                        let t = a + (b - a) * (k as f64 / 20.0);
                        let s = side_at(t);
                        assert!(
                            s == want || s == Side::On || (t - a).min(b - t) < 1e-6,
                            "{shape:?} o={o:?} d={d:?} [{a}, {b}] t={t}"
                        );
                    }
                }
            }
            assert!(found > 100, "{shape:?}: {found}");
        }
    }

    #[test]
    fn crossings_of_simple_shapes() {
        let mut ts = Vec::new();
        quad(Quadric::sphere([0.0; 3], 2.0)).crossings([-5.0, 0.0, 0.0], X, -100.0, 100.0, &mut ts);
        ts.sort_by(f64::total_cmp);
        assert!(
            (ts[0] - 3.0).abs() < 1e-14 && (ts[1] - 7.0).abs() < 1e-14,
            "{ts:?}"
        );
        // Along a torus axis plane: four roots at ρ = a ± c.
        ts.clear();
        Shape::torus([0.0; 3], 2, 5.0, 1.0, 1.0).unwrap().crossings(
            [-10.0, 0.0, 0.0],
            X,
            -100.0,
            100.0,
            &mut ts,
        );
        ts.sort_by(f64::total_cmp);
        let want = [4.0, 6.0, 14.0, 16.0];
        assert_eq!(ts.len(), 4, "{ts:?}");
        for (a, b) in ts.iter().zip(want) {
            assert!((a - b).abs() < 1e-9, "{ts:?}");
        }
        // Parallel to a cylinder axis: no roots.
        ts.clear();
        quad(Quadric::cylinder([0.0; 3], Z, 1.0)).crossings([0.5, 0.0, 0.0], Z, -1e9, 1e9, &mut ts);
        assert!(ts.is_empty());
    }

    #[test]
    fn basic_senses() {
        let torus = Shape::torus([0.0; 3], 2, 5.0, 1.0, 1.0).unwrap();
        assert_eq!(side(&Shape::plane(X, 1.0), [0.0; 3]), Side::Neg);
        assert_eq!(
            side(&quad(Quadric::sphere([0.0; 3], 1.0)), [0.0; 3]),
            Side::Neg
        );
        assert_eq!(
            side(&quad(Quadric::sphere([5.0, 0.0, 0.0], 1.0)), [0.0; 3]),
            Side::Pos
        );
        let cy = quad(Quadric::cylinder([5.0, 0.0, 3.0], Y, 1.0));
        assert_eq!(side(&cy, [5.0, 100.0, 3.5]), Side::Neg);
        assert_eq!(side(&cy, [3.5, 0.0, 5.0]), Side::Pos);
        let cz = quad(Quadric::cylinder([0.0; 3], Z, 2.0));
        assert_eq!(side(&cz, [1.0, 1.0, -50.0]), Side::Neg);
        assert_eq!(side(&torus, [5.0, 0.0, 0.5]), Side::Neg);
        assert_eq!(side(&torus, [0.0; 3]), Side::Pos);
        assert_eq!(side(&Shape::plane(Z, 0.0), [1.0, 1.0, 0.0]), Side::On);
    }

    #[test]
    fn one_sheet_cone() {
        // Cone along +z from the origin, slope 1.
        let up = Shape::cone([0.0; 3], Z, 1.0);
        assert_eq!(side(&up, [0.0, 0.0, 1.0]), Side::Neg);
        assert_eq!(side(&up, [0.0, 0.0, -1.0]), Side::Pos);
        let both = quad(Quadric::double_cone([0.0; 3], Z, 1.0));
        assert_eq!(side(&both, [0.0, 0.0, -1.0]), Side::Neg);
        let down = Shape::cone([0.0; 3], [0.0, 0.0, -3.0], 1.0);
        assert_eq!(side(&down, [0.0, 0.0, -1.0]), Side::Neg);
    }

    #[test]
    fn bad_tori_are_refused() {
        assert!(Shape::torus([0.0; 3], 3, 1.0, 1.0, 1.0).is_err());
        assert!(Shape::torus([0.0; 3], 2, -1.0, 1.0, 1.0).is_err());
        assert!(Shape::torus([0.0; 3], 2, 1.0, 0.0, 1.0).is_err());
        assert!(Shape::torus_in(&maps()[2], 2, 1.0, 1.0, 1.0).is_err());
    }

    /// A shape moved to the parent frame has, at every point, the side the
    /// local shape has at the mapped point: for rigid maps, reflections and
    /// (except tori) general maps.
    #[test]
    fn transformed_shape_matches_point_transform() {
        let shapes = [
            quad(Quadric::cylinder([1.0, 2.0, 0.0], Z, 0.7)),
            Shape::cone([1.0, 2.0, 3.0], X, 0.3f64.sqrt()),
            Shape::torus([1.0, 0.0, 0.0], 1, 3.0, 0.5, 0.8).unwrap(),
            Shape::plane([1.0, 2.0, 3.0], 4.0),
            quad(gq()),
        ];
        let mut compared = [0usize; 3];
        for (m, t) in maps().iter().enumerate() {
            for local in &shapes {
                let Some(parent) = local.to_parent(t) else {
                    assert!(matches!(local, Shape::Torus(_)) && m == 2);
                    continue;
                };
                for i in 0..2000 {
                    let x = i as f64;
                    let p = [
                        (x * 0.37).sin() * 5.0,
                        (x * 0.11).cos() * 5.0,
                        (x * 0.23).sin() * 5.0,
                    ];
                    let want = side(local, t.apply(p));
                    let got = side(&parent, p);
                    assert_eq!(got, want, "{local:?} map {m} at {p:?}");
                    compared[m] += (got != Side::On) as usize;
                }
            }
        }
        assert!(compared.iter().all(|&n| n > 7000), "{compared:?}");
    }

    /// Gradients pulled back to the parent frame are the parent-frame
    /// gradients (checked by finite differences), so tolerance bands are in
    /// parent lengths.
    #[test]
    fn parent_gradients_by_finite_differences() {
        let local = [
            quad(gq()),
            Shape::cone([1.0, 2.0, 3.0], X, 0.5),
            Shape::torus([1.0, 0.0, 0.0], 1, 3.0, 0.5, 0.8).unwrap(),
        ];
        for t in maps() {
            for s in &local {
                let Some(ps) = s.to_parent(&t) else { continue };
                let p = [0.7, -1.3, 2.1];
                let f = |q: Vec3| match &ps {
                    Shape::Quadric(q0) => q0.eval(q).0,
                    Shape::Cone(c) => c.q.eval(q).0,
                    Shape::Torus(tor) => tor.eval(q).0,
                    Shape::Plane { .. } => unreachable!(),
                };
                let g = ps.gradient(p);
                let h = 1e-6;
                for i in 0..3 {
                    let mut a = p;
                    let mut b = p;
                    a[i] -= h;
                    b[i] += h;
                    let fd = (f(b) - f(a)) / (2.0 * h);
                    assert!(
                        (fd - g[i]).abs() < 1e-5 * (1.0 + g[i].abs()),
                        "{s:?} {i}: {fd} {}",
                        g[i]
                    );
                }
            }
        }
    }
}
