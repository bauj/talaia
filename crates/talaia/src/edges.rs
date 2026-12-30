//! Segments on a solid's edges and surfaces, for the check's second pass (design.md,
//! section 7, "Edges, then finer lines around what they find").
//!
//! Each solid gets straight segments in its frame: the edges of flat-faced solids, chords
//! of the circles and ellipses where curved solids end or change section
//! ([`TURN_CHORDS`] per full turn, as TGeoChecker's `SetNsegments(60)`), and lines along
//! curved surfaces at the chords' corners (as TGeoChecker's mesh has). They may stray
//! outside the solid (a chord of an inner radius crosses the hole, a meridian chord of a
//! hyperboloid bulges out, a boolean's operand edges): the check clips every segment to
//! the solid's closure (the solid with its surface) before using it, so only points of
//! the solid are kept.

use std::f64::consts::{PI, TAU};

use crate::solid::{Phi, Solid};
use crate::transform::Affine;
use crate::vec3::Vec3;

/// Chords per full turn of a circle.
pub const TURN_CHORDS: usize = 60;

/// Chords of a meridian over a half turn (spheres, ellipsoids, hyperboloids, paraboloids).
pub const MERIDIAN_CHORDS: usize = 30;

/// A segment, its two ends.
pub type Segment = [Vec3; 2];

/// Angles over `phi`: the chords' corners, both ends included (the first repeated at the
/// end for a full turn).
fn angles(phi: &Phi) -> Vec<f64> {
    let (start, delta) = if phi.is_full() {
        (0.0, TAU)
    } else {
        (phi.start, phi.delta)
    };
    let k = ((TURN_CHORDS as f64 * delta / TAU).ceil() as usize).max(1);
    (0..=k)
        .map(|i| start + delta * i as f64 / k as f64)
        .collect()
}

/// A polyline through `pts`: its segments.
fn polyline(out: &mut Vec<Segment>, pts: &[Vec3]) {
    for w in pts.windows(2) {
        if w[0] != w[1] {
            out.push([w[0], w[1]]);
        }
    }
}

/// Rings of radius `r(z)` at heights `z` over angles `a` (circle chords), and the lines
/// between consecutive rings at each angle; `radial` joins rings of the same z (inner to
/// outer) at the φ ends.
struct Rings<'a> {
    a: &'a [f64],
    full: bool,
}

impl Rings<'_> {
    fn ring(&self, r: f64, z: f64) -> Vec<Vec3> {
        self.a
            .iter()
            .map(|&t| [r * t.cos(), r * t.sin(), z])
            .collect()
    }

    /// Chords of each ring, and the lines joining ring `i` to ring `i + 1` (a section).
    fn stack(&self, out: &mut Vec<Segment>, rings: &[(f64, f64)]) {
        let pts: Vec<Vec<Vec3>> = rings
            .iter()
            .map(|&(r, z)| self.ring(r.max(0.0), z))
            .collect();
        for (i, p) in pts.iter().enumerate() {
            if rings[i].0 > 0.0 {
                polyline(out, p);
            }
            if let Some(q) = pts.get(i + 1) {
                for (x, y) in p.iter().zip(q) {
                    if x != y {
                        out.push([*x, *y]);
                    }
                }
            }
        }
    }

    /// At each φ end (not for a full turn), the line from radius `r0` to `r1` at `z`.
    fn radial(&self, out: &mut Vec<Segment>, r0: f64, r1: f64, z: f64) {
        if self.full || r1 <= r0 {
            return;
        }
        for &t in [self.a[0], *self.a.last().expect("angles")].iter() {
            let (c, s) = (t.cos(), t.sin());
            out.push([[r0 * c, r0 * s, z], [r1 * c, r1 * s, z]]);
        }
    }
}

/// A tube's or cone's (or a section's) segments between `z0` and `z1`, radii at each.
#[allow(clippy::too_many_arguments)]
fn frustum(
    out: &mut Vec<Segment>,
    rg: &Rings<'_>,
    rmin0: f64,
    rmax0: f64,
    z0: f64,
    rmin1: f64,
    rmax1: f64,
    z1: f64,
) {
    rg.stack(out, &[(rmax0, z0), (rmax1, z1)]);
    if rmin0 > 0.0 || rmin1 > 0.0 {
        rg.stack(out, &[(rmin0, z0), (rmin1, z1)]);
    }
    rg.radial(out, rmin0, rmax0, z0);
    rg.radial(out, rmin1, rmax1, z1);
    // The φ cut faces' edges along z, inner and outer, are the rings' end lines above.
}

/// Points of a meridian `f(θ) → (r, z)` over `[t0, t1]`, at every angle of `a`: the lines
/// along it (chords), and the rings at its two ends.
fn meridians(out: &mut Vec<Segment>, a: &[f64], t0: f64, t1: f64, f: impl Fn(f64) -> (f64, f64)) {
    let k = ((MERIDIAN_CHORDS as f64 * (t1 - t0).abs() / PI).ceil() as usize).max(1);
    let ts: Vec<f64> = (0..=k)
        .map(|i| t0 + (t1 - t0) * i as f64 / k as f64)
        .collect();
    for &phi in a {
        let (c, s) = (phi.cos(), phi.sin());
        let pts: Vec<Vec3> = ts
            .iter()
            .map(|&t| {
                let (r, z) = f(t);
                [r * c, r * s, z]
            })
            .collect();
        polyline(out, &pts);
    }
    for &t in &[t0, t1] {
        let (r, z) = f(t);
        if r > 0.0 {
            let pts: Vec<Vec3> = a.iter().map(|&p| [r * p.cos(), r * p.sin(), z]).collect();
            polyline(out, &pts);
        }
    }
}

/// The segments of a solid given by its parameters; `None` for booleans and moved
/// solids (the builder carries their operands' segments over, [`moved`]).
pub fn of(s: &Solid) -> Option<Vec<Segment>> {
    let mut out = Vec::new();
    match s {
        Solid::Box { dx, dy, dz } => {
            let c = |k: usize| {
                let f = |bit: usize, h: f64| if k & bit == 0 { -h } else { h };
                [f(1, *dx), f(2, *dy), f(4, *dz)]
            };
            for k in 0..8 {
                for bit in [1, 2, 4] {
                    if k & bit == 0 {
                        out.push([c(k), c(k | bit)]);
                    }
                }
            }
        }
        Solid::Arb8 { .. } | Solid::Trd { .. } | Solid::Para { .. } | Solid::Trap { .. } => {
            let (vertices, dz) = s.arb8_vertices().expect("arb8-like");
            let v = |k: usize| {
                [
                    vertices[k][0],
                    vertices[k][1],
                    if k < 4 { -dz } else { dz },
                ]
            };
            for i in 0..4 {
                let j = (i + 1) % 4;
                for (p, q) in [(v(i), v(j)), (v(i + 4), v(j + 4)), (v(i), v(i + 4))] {
                    if p != q {
                        out.push([p, q]);
                    }
                }
            }
        }
        Solid::Tube {
            rmin,
            rmax,
            dz,
            phi,
        } => {
            let a = angles(phi);
            let rg = Rings {
                a: &a,
                full: phi.is_full(),
            };
            frustum(&mut out, &rg, *rmin, *rmax, -dz, *rmin, *rmax, *dz);
        }
        Solid::Cone {
            rmin1,
            rmax1,
            rmin2,
            rmax2,
            dz,
            phi,
        } => {
            let a = angles(phi);
            let rg = Rings {
                a: &a,
                full: phi.is_full(),
            };
            frustum(&mut out, &rg, *rmin1, *rmax1, -dz, *rmin2, *rmax2, *dz);
        }
        Solid::CutTube {
            rmin,
            rmax,
            dz,
            phi,
            low,
            high,
        } => {
            // Points of the cut planes above each ring point: z from the plane through
            // (0, 0, z0) with normal n.
            let a = angles(phi);
            let on = |r: f64, t: f64, z0: f64, n: &Vec3| {
                let (x, y) = (r * t.cos(), r * t.sin());
                let z = if n[2].abs() > 1e-12 {
                    z0 - (n[0] * x + n[1] * y) / n[2]
                } else {
                    z0
                };
                [x, y, z]
            };
            for &r in &[*rmax, *rmin] {
                if r <= 0.0 {
                    continue;
                }
                let lo: Vec<Vec3> = a.iter().map(|&t| on(r, t, -dz, low)).collect();
                let hi: Vec<Vec3> = a.iter().map(|&t| on(r, t, *dz, high)).collect();
                polyline(&mut out, &lo);
                polyline(&mut out, &hi);
                out.extend(lo.iter().zip(&hi).map(|(p, q)| [*p, *q]));
            }
            if !phi.is_full() {
                for &t in &[a[0], *a.last().expect("angles")] {
                    out.push([on(*rmin, t, -dz, low), on(*rmax, t, -dz, low)]);
                    out.push([on(*rmin, t, *dz, high), on(*rmax, t, *dz, high)]);
                }
            }
        }
        Solid::Sphere {
            rmin,
            rmax,
            phi,
            theta_start,
            theta_delta,
        } => {
            let a = angles(phi);
            let (t0, t1) = (*theta_start, (theta_start + theta_delta).min(PI));
            for &r in &[*rmax, *rmin] {
                if r > 0.0 {
                    meridians(&mut out, &a, t0, t1, |t| (r * t.sin(), r * t.cos()));
                }
            }
            // The cut edges: radial lines where θ and φ cuts meet, and at θ cuts.
            let cut_t: Vec<f64> = [t0, t1]
                .into_iter()
                .filter(|&t| t > 1e-12 && t < PI - 1e-12)
                .collect();
            let cut_p: Vec<f64> = if phi.is_full() {
                Vec::new()
            } else {
                vec![a[0], *a.last().expect("angles")]
            };
            let pt = |r: f64, t: f64, p: f64| {
                [r * t.sin() * p.cos(), r * t.sin() * p.sin(), r * t.cos()]
            };
            for &t in &cut_t {
                for &p in &a {
                    out.push([pt(*rmin, t, p), pt(*rmax, t, p)]);
                }
            }
            for &p in &cut_p {
                for &t in &[t0, t1] {
                    out.push([pt(*rmin, t, p), pt(*rmax, t, p)]);
                }
            }
        }
        Solid::Torus {
            rmin,
            rmax,
            rtor,
            phi,
        } => {
            let a = angles(phi);
            let rg = Rings {
                a: &a,
                full: phi.is_full(),
            };
            // Rings along φ at angles α of the tube's section; circles of the section at
            // each φ corner.
            let k = TURN_CHORDS / 4;
            for &r in &[*rmax, *rmin] {
                if r <= 0.0 {
                    continue;
                }
                let al: Vec<f64> = (0..=k).map(|i| TAU * i as f64 / k as f64).collect();
                for &alpha in &al[..k] {
                    let rr = rtor + r * alpha.cos();
                    if rr > 0.0 {
                        polyline(&mut out, &rg.ring(rr, r * alpha.sin()));
                    }
                }
                for &p in &a {
                    let pts: Vec<Vec3> = al
                        .iter()
                        .map(|&alpha| {
                            let rr = rtor + r * alpha.cos();
                            [rr * p.cos(), rr * p.sin(), r * alpha.sin()]
                        })
                        .collect();
                    polyline(&mut out, &pts);
                }
            }
        }
        Solid::Eltube { dx, dy, dz } => {
            let a = angles(&Phi::FULL);
            let e = |t: f64, z: f64| [dx * t.cos(), dy * t.sin(), z];
            let lo: Vec<Vec3> = a.iter().map(|&t| e(t, -dz)).collect();
            let hi: Vec<Vec3> = a.iter().map(|&t| e(t, *dz)).collect();
            polyline(&mut out, &lo);
            polyline(&mut out, &hi);
            out.extend(lo.iter().zip(&hi).map(|(p, q)| [*p, *q]));
        }
        Solid::Ellipsoid {
            ax,
            by,
            cz,
            zlo,
            zhi,
        } => {
            // Meridians of the unit sphere scaled; θ limited by the cuts.
            let cz = *cz;
            let tz =
                |z: Option<f64>, dflt: f64| z.map_or(dflt, |z| (z / cz).clamp(-1.0, 1.0).acos());
            let (t0, t1) = (tz(*zhi, 0.0), tz(*zlo, PI));
            let a = angles(&Phi::FULL);
            let k = ((MERIDIAN_CHORDS as f64 * (t1 - t0).abs() / PI).ceil() as usize).max(1);
            let pt =
                |t: f64, p: f64| [ax * t.sin() * p.cos(), by * t.sin() * p.sin(), cz * t.cos()];
            for &p in &a {
                let pts: Vec<Vec3> = (0..=k)
                    .map(|i| pt(t0 + (t1 - t0) * i as f64 / k as f64, p))
                    .collect();
                polyline(&mut out, &pts);
            }
            for &t in &[t0, t1] {
                if t > 1e-12 && t < PI - 1e-12 {
                    let pts: Vec<Vec3> = a.iter().map(|&p| pt(t, p)).collect();
                    polyline(&mut out, &pts);
                }
            }
        }
        Solid::Polycone { phi, planes } => {
            let a = angles(phi);
            let rg = Rings {
                a: &a,
                full: phi.is_full(),
            };
            for w in planes.windows(2) {
                let (p, q) = (w[0], w[1]);
                frustum(&mut out, &rg, p.rmin, p.rmax, p.z, q.rmin, q.rmax, q.z);
            }
        }
        Solid::Polyhedra { phi, sides, planes } => {
            let n = (*sides).max(1) as usize;
            let (start, delta) = if phi.is_full() {
                (phi.start, TAU)
            } else {
                (phi.start, phi.delta)
            };
            let c = (delta / n as f64 / 2.0).cos();
            if c <= 1e-6 {
                return None;
            }
            let a: Vec<f64> = (0..=n)
                .map(|i| start + delta * i as f64 / n as f64)
                .collect();
            let rg = Rings {
                a: &a,
                full: phi.is_full(),
            };
            // Radii are apothems: the corners are at r / cos(half a side).
            for w in planes.windows(2) {
                let (p, q) = (w[0], w[1]);
                frustum(
                    &mut out,
                    &rg,
                    p.rmin / c,
                    p.rmax / c,
                    p.z,
                    q.rmin / c,
                    q.rmax / c,
                    q.z,
                );
            }
        }
        Solid::GenericPolycone { phi, points } => {
            let a = angles(phi);
            let rg = Rings {
                a: &a,
                full: phi.is_full(),
            };
            let n = points.len();
            for i in 0..n {
                let (p, q) = (points[i], points[(i + 1) % n]);
                rg.stack(&mut out, &[(p[0], p[1]), (q[0], q[1])]);
            }
            if !phi.is_full() {
                // The outline itself at both φ ends.
                for &t in &[a[0], *a.last().expect("angles")] {
                    let (c, s) = (t.cos(), t.sin());
                    for i in 0..n {
                        let (p, q) = (points[i], points[(i + 1) % n]);
                        out.push([[p[0] * c, p[0] * s, p[1]], [q[0] * c, q[0] * s, q[1]]]);
                    }
                }
            }
        }
        Solid::Xtru { polygon, sections } => {
            let at = |x: &crate::solid::XSection, v: &[f64; 2]| {
                [
                    x.offset[0] + x.scale * v[0],
                    x.offset[1] + x.scale * v[1],
                    x.z,
                ]
            };
            let n = polygon.len();
            for (k, x) in sections.iter().enumerate() {
                for i in 0..n {
                    out.push([at(x, &polygon[i]), at(x, &polygon[(i + 1) % n])]);
                    if let Some(y) = sections.get(k + 1) {
                        out.push([at(x, &polygon[i]), at(y, &polygon[i])]);
                    }
                }
            }
        }
        Solid::Hype {
            rmin,
            rmax,
            inst,
            outst,
            dz,
        } => {
            let a = angles(&Phi::FULL);
            for &(r0, st) in &[(*rmax, *outst), (*rmin, *inst)] {
                if r0 <= 0.0 && st == 0.0 {
                    continue;
                }
                let r = |z: f64| (r0 * r0 + (z * st.tan()).powi(2)).sqrt();
                meridians(&mut out, &a, -dz, *dz, |z| (r(z), z));
            }
        }
        Solid::Paraboloid { rlo, rhi, dz } => {
            // r² = k·z + c through (rlo, −dz) and (rhi, dz).
            let k = (rhi * rhi - rlo * rlo) / (2.0 * dz);
            let c = (rhi * rhi + rlo * rlo) / 2.0;
            let a = angles(&Phi::FULL);
            meridians(&mut out, &a, -dz, *dz, |z| ((k * z + c).max(0.0).sqrt(), z));
        }
        Solid::Elcone { dx, dy, zmax, zcut } => {
            let zc = zcut.min(*zmax);
            let a = angles(&Phi::FULL);
            let e = |t: f64, z: f64| [dx * (zmax - z) * t.cos(), dy * (zmax - z) * t.sin(), z];
            let lo: Vec<Vec3> = a.iter().map(|&t| e(t, -zc)).collect();
            let hi: Vec<Vec3> = a.iter().map(|&t| e(t, zc)).collect();
            polyline(&mut out, &lo);
            polyline(&mut out, &hi);
            out.extend(lo.iter().zip(&hi).map(|(p, q)| [*p, *q]));
        }
        Solid::HalfSpace { .. } | Solid::SurfaceRegion { .. } | Solid::Unsupported { .. } => {}
        Solid::Transformed { .. } | Solid::Boolean { .. } | Solid::MultiUnion(_) => return None,
    }
    Some(out)
}

/// Segments written in the frame `t` maps from (`t`: that frame → this one).
pub fn moved(segs: &[Segment], t: &Affine) -> Vec<Segment> {
    segs.iter()
        .map(|s| [t.apply_inv(s[0]), t.apply_inv(s[1])])
        .collect()
}

#[cfg(test)]
mod tests;
