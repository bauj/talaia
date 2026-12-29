//! Affine maps between frames: rigid, reflections and general (scaled or
//! sheared) maps (design.md, section 4).
//!
//! **Direction (design.md, section 4):** inside the engine a transform
//! attached to a placement, a boolean operand or a shape maps the parent
//! (mother) frame into the local (daughter) one, as in llevant:
//! `local = lin · p + disp`. GDML and ROOT give the other direction; readers
//! build engine transforms with [`Affine::from_local_to_parent`].

use std::fmt;

use crate::vec3::{Vec3, cross, dot, norm, scale};

/// What a map does to lengths and handedness.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, serde::Serialize, serde::Deserialize)]
pub enum Kind {
    /// Orthonormal, determinant +1: lengths and handedness kept.
    Rigid,
    /// Orthonormal, determinant −1: lengths kept, handedness flipped.
    Reflection,
    /// Anything else invertible: lengths change (scaled shapes).
    General,
}

/// Why a matrix is not a transform.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TransformError {
    NotFinite,
    Singular,
}

impl fmt::Display for TransformError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            TransformError::NotFinite => "transform with a non-finite entry",
            TransformError::Singular => "singular transform matrix",
        })
    }
}

impl std::error::Error for TransformError {}

/// A matrix this close to orthonormal (largest entry of `M Mᵀ − I`) is
/// taken as rigid or a reflection, and cleaned to exactly orthonormal rows.
pub const ORTHO_TOL: f64 = 1e-6;

/// The affine map `y = lin · x + disp`.
///
/// The inverse of `lin` is kept beside it. For rigid maps and reflections it
/// is the transpose, so inverting and mapping back stay exact as in llevant;
/// for general maps it is computed once.
#[derive(Clone, Copy, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct Affine {
    /// Rows: the local axes in parent coordinates (for rigid maps).
    lin: [Vec3; 3],
    disp: Vec3,
    /// `lin⁻¹`.
    inv: [Vec3; 3],
    kind: Kind,
}

const I3: [Vec3; 3] = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];

impl Affine {
    pub const IDENTITY: Affine = Affine {
        lin: I3,
        disp: [0.0; 3],
        inv: I3,
        kind: Kind::Rigid,
    };

    pub fn translation(t: Vec3) -> Affine {
        Affine {
            disp: t,
            ..Affine::IDENTITY
        }
    }

    /// The map `lin · x + disp`, classified by [`Kind`]. A matrix within
    /// [`ORTHO_TOL`] of orthonormal is cleaned to exactly orthonormal rows
    /// (Gram–Schmidt, keeping its handedness).
    pub fn new(lin: [Vec3; 3], disp: Vec3) -> Result<Affine, TransformError> {
        if lin.iter().flatten().chain(&disp).any(|v| !v.is_finite()) {
            return Err(TransformError::NotFinite);
        }
        let d = det(&lin);
        let size = norm(lin[0]) * norm(lin[1]) * norm(lin[2]);
        if !(d.abs() > 1e-12 * size) {
            return Err(TransformError::Singular);
        }
        let mut off = 0.0f64;
        for i in 0..3 {
            for j in 0..3 {
                let want = if i == j { 1.0 } else { 0.0 };
                off = off.max((dot(lin[i], lin[j]) - want).abs());
            }
        }
        if off <= ORTHO_TOL {
            let r = orthonormalize(&lin, d < 0.0);
            let kind = if d > 0.0 {
                Kind::Rigid
            } else {
                Kind::Reflection
            };
            return Ok(Affine {
                lin: r,
                disp,
                inv: transpose(&r),
                kind,
            });
        }
        Ok(Affine {
            lin,
            disp,
            inv: inverse3(&lin, d),
            kind: Kind::General,
        })
    }

    /// The engine transform (parent → local) of a placement given the way
    /// GDML and ROOT give it: `parent = lin · local + disp`, as ROOT's
    /// `TGeoMatrix::LocalToMaster` maps a daughter's points into its mother.
    /// So `disp` is where the daughter's origin sits in the mother, and the
    /// columns of `lin` are the daughter's axes in mother coordinates.
    pub fn from_local_to_parent(lin: [Vec3; 3], disp: Vec3) -> Result<Affine, TransformError> {
        Affine::new(lin, disp).map(|t| t.inverse())
    }

    #[inline]
    pub fn lin(&self) -> &[Vec3; 3] {
        &self.lin
    }

    #[inline]
    pub fn disp(&self) -> Vec3 {
        self.disp
    }

    /// `lin⁻¹`.
    #[inline]
    pub fn lin_inv(&self) -> &[Vec3; 3] {
        &self.inv
    }

    #[inline]
    pub fn kind(&self) -> Kind {
        self.kind
    }

    /// Whether lengths are kept (rigid maps and reflections).
    #[inline]
    pub fn is_isometry(&self) -> bool {
        self.kind != Kind::General
    }

    /// Map a point.
    #[inline]
    pub fn apply(&self, p: Vec3) -> Vec3 {
        [
            dot(self.lin[0], p) + self.disp[0],
            dot(self.lin[1], p) + self.disp[1],
            dot(self.lin[2], p) + self.disp[2],
        ]
    }

    /// Map a point back: `lin⁻¹ · (p − disp)`.
    #[inline]
    pub fn apply_inv(&self, p: Vec3) -> Vec3 {
        let q = [
            p[0] - self.disp[0],
            p[1] - self.disp[1],
            p[2] - self.disp[2],
        ];
        [
            dot(self.inv[0], q),
            dot(self.inv[1], q),
            dot(self.inv[2], q),
        ]
    }

    /// Map a direction (no translation). Not normalised for general maps.
    #[inline]
    pub fn apply_dir(&self, v: Vec3) -> Vec3 {
        [
            dot(self.lin[0], v),
            dot(self.lin[1], v),
            dot(self.lin[2], v),
        ]
    }

    /// `lin⁻¹ · v`: a direction mapped back.
    #[inline]
    pub fn apply_dir_inv(&self, v: Vec3) -> Vec3 {
        [
            dot(self.inv[0], v),
            dot(self.inv[1], v),
            dot(self.inv[2], v),
        ]
    }

    /// `linᵀ · v`: a gradient (or normal) of the target frame pulled back to
    /// the source frame. The same as [`Affine::apply_dir_inv`] for rigid maps
    /// and reflections (llevant's `apply_dir_inv`).
    #[inline]
    pub fn apply_dir_t(&self, v: Vec3) -> Vec3 {
        let r = &self.lin;
        [
            r[0][0] * v[0] + r[1][0] * v[1] + r[2][0] * v[2],
            r[0][1] * v[0] + r[1][1] * v[1] + r[2][1] * v[2],
            r[0][2] * v[0] + r[1][2] * v[1] + r[2][2] * v[2],
        ]
    }

    /// The inverse map.
    pub fn inverse(&self) -> Affine {
        let d = [0, 1, 2].map(|i| -dot(self.inv[i], self.disp));
        Affine {
            lin: self.inv,
            disp: d,
            inv: self.lin,
            kind: self.kind,
        }
    }

    /// `self ∘ inner`: first `inner`, then `self`.
    pub fn compose(&self, inner: &Affine) -> Affine {
        let kind = match (self.kind, inner.kind) {
            (Kind::General, _) | (_, Kind::General) => Kind::General,
            (a, b) if a == b => Kind::Rigid,
            _ => Kind::Reflection,
        };
        Affine {
            lin: mul(&self.lin, &inner.lin),
            disp: self.apply(inner.disp),
            inv: mul(&inner.inv, &self.inv),
            kind,
        }
    }

    pub fn is_identity_linear(&self) -> bool {
        self.lin == I3
    }

    pub fn det(&self) -> f64 {
        det(&self.lin)
    }

    /// The daughter's origin in the parent (mother) frame: `self⁻¹(0)`.
    #[inline]
    pub fn local_to_parent_origin(&self) -> Vec3 {
        self.inverse().disp
    }

    /// A copy of this transform whose daughter origin in the mother frame is `pos`,
    /// preserving the linear part (rotation, reflection, or scale).
    pub fn with_mother_translation(&self, pos: Vec3) -> Affine {
        let disp = [
            -dot(self.lin[0], pos),
            -dot(self.lin[1], pos),
            -dot(self.lin[2], pos),
        ];
        Affine { disp, ..*self }
    }

    /// Rotate the daughter in place about its own origin by `angle_rad` (right-handed)
    /// around `axis_mother` (in mother coordinates), preserving any reflection or scale.
    pub fn rotate_around_axis(&self, axis_mother: Vec3, angle_rad: f64) -> Affine {
        let len = norm(axis_mother);
        if len == 0.0 || angle_rad == 0.0 {
            return *self;
        }
        let u = scale(axis_mother, 1.0 / len);
        let r_delta = rotation_rad(u, angle_rad);
        let r_delta_t = transpose(&r_delta);
        let pos = self.local_to_parent_origin();
        let lin = mul(&self.lin, &r_delta_t);
        let inv = mul(&r_delta, &self.inv);
        let disp = [-dot(lin[0], pos), -dot(lin[1], pos), -dot(lin[2], pos)];
        Affine {
            lin,
            disp,
            inv,
            kind: self.kind,
        }
    }

    /// Extract GDML-convention XYZ Euler angles `(rx, ry, rz)` in degrees from the
    /// rotation part of this transform (`R = Rz(rz) · Ry(ry) · Rx(rx)` for a rigid
    /// placement, matching `design.md` §5).
    pub fn to_xyz_euler_deg(&self) -> Vec3 {
        euler_xyz_from_matrix(&self.rotation_part())
    }

    /// Extract GDML **boolean operand** XYZ Euler angles `(rx, ry, rz)` in degrees
    /// (`design.md` §5: a boolean operand uses `p = R·q + pos`, so the engine transform
    /// `parent → operand` has linear part `Rᵀ`, the transpose of a physvol).
    pub fn to_boolean_euler_deg(&self) -> Vec3 {
        euler_xyz_from_matrix(&transpose(&self.rotation_part()))
    }

    /// Replace the rotation part of a GDML **boolean operand** transform (`parent →
    /// operand`, `lin = Rᵀ`) with XYZ Euler angles `(rx, ry, rz)` in degrees while
    /// keeping the operand's origin in the parent frame intact.
    pub fn with_boolean_euler_deg(&self, euler_deg: Vec3) -> Affine {
        let pos = self.local_to_parent_origin();
        let r_new = euler_xyz_matrix(euler_deg);
        let lin = transpose(&r_new);
        let disp = [-dot(lin[0], pos), -dot(lin[1], pos), -dot(lin[2], pos)];
        Affine {
            lin,
            disp,
            inv: r_new,
            kind: Kind::Rigid,
        }
    }

    /// Replace the rotation part with GDML-convention XYZ Euler angles `(rx, ry, rz)` in
    /// degrees while keeping the daughter's origin in the mother frame (and any
    /// reflection/scale factor) intact.
    pub fn with_xyz_euler_deg(&self, euler_deg: Vec3) -> Affine {
        let pos = self.local_to_parent_origin();
        let r_new = euler_xyz_matrix(euler_deg);
        let (lin, inv) = match self.kind {
            Kind::Rigid => (r_new, transpose(&r_new)),
            Kind::Reflection => {
                // `self.lin = S · R_old`, where `S = diag(-1, 1, 1)` flips row 0.
                let lin = [scale(r_new[0], -1.0), r_new[1], r_new[2]];
                (lin, transpose(&lin))
            }
            Kind::General => {
                let r_old = self.rotation_part();
                let delta = mul(&transpose(&r_old), &r_new);
                let lin = mul(&self.lin, &delta);
                let inv = mul(&transpose(&delta), &self.inv);
                (lin, inv)
            }
        };
        let disp = [-dot(lin[0], pos), -dot(lin[1], pos), -dot(lin[2], pos)];
        Affine {
            lin,
            disp,
            inv,
            kind: self.kind,
        }
    }

    /// Pure orthonormal rotation matrix (`det = +1`) extracted from `self.lin`.
    fn rotation_part(&self) -> [Vec3; 3] {
        match self.kind {
            Kind::Rigid => self.lin,
            Kind::Reflection => [scale(self.lin[0], -1.0), self.lin[1], self.lin[2]],
            Kind::General => {
                let mut m = self.lin;
                if det(&m) < 0.0 {
                    m[0] = scale(m[0], -1.0);
                }
                orthonormalize(&m, false)
            }
        }
    }
}

/// Extract GDML XYZ Euler angles `(rx, ry, rz)` in degrees from `R = Rz·Ry·Rx`.
fn euler_xyz_from_matrix(r: &[Vec3; 3]) -> Vec3 {
    let sb = (-r[2][0]).clamp(-1.0, 1.0);
    let b = sb.asin();
    let (a, c) = if b.cos().abs() > 1e-12 {
        (r[2][1].atan2(r[2][2]), r[1][0].atan2(r[0][0]))
    } else {
        ((-r[1][2]).atan2(r[1][1]), 0.0)
    };
    [a.to_degrees(), b.to_degrees(), c.to_degrees()]
}

/// GDML rotation matrix `R = Rz(rz) · Ry(ry) · Rx(rx)` for angles in degrees.
pub fn euler_xyz_matrix(deg: Vec3) -> [Vec3; 3] {
    let (sa, ca) = deg[0].to_radians().sin_cos();
    let (sb, cb) = deg[1].to_radians().sin_cos();
    let (sc, cc) = deg[2].to_radians().sin_cos();
    [
        [cb * cc, sa * sb * cc - ca * sc, ca * sb * cc + sa * sc],
        [cb * sc, sa * sb * sc + ca * cc, ca * sb * sc - sa * cc],
        [-sb, sa * cb, ca * cb],
    ]
}

/// Rotation by `rad` radians about unit axis `u` (right-handed).
fn rotation_rad(u: Vec3, rad: f64) -> [Vec3; 3] {
    let (s, c) = rad.sin_cos();
    let k = 1.0 - c;
    [
        [
            c + u[0] * u[0] * k,
            u[0] * u[1] * k - u[2] * s,
            u[0] * u[2] * k + u[1] * s,
        ],
        [
            u[1] * u[0] * k + u[2] * s,
            c + u[1] * u[1] * k,
            u[1] * u[2] * k - u[0] * s,
        ],
        [
            u[2] * u[0] * k - u[1] * s,
            u[2] * u[1] * k + u[0] * s,
            c + u[2] * u[2] * k,
        ],
    ]
}

fn det(m: &[Vec3; 3]) -> f64 {
    dot(m[0], cross(m[1], m[2]))
}

fn transpose(m: &[Vec3; 3]) -> [Vec3; 3] {
    [0, 1, 2].map(|i| [m[0][i], m[1][i], m[2][i]])
}

fn mul(a: &[Vec3; 3], b: &[Vec3; 3]) -> [Vec3; 3] {
    let mut out = [[0.0; 3]; 3];
    for (i, row) in out.iter_mut().enumerate() {
        for (j, v) in row.iter_mut().enumerate() {
            *v = (0..3).map(|k| a[i][k] * b[k][j]).sum();
        }
    }
    out
}

/// The inverse through the adjugate: columns of `m⁻¹` are the cross products
/// of pairs of rows, over the determinant `d`.
fn inverse3(m: &[Vec3; 3], d: f64) -> [Vec3; 3] {
    let c = [cross(m[1], m[2]), cross(m[2], m[0]), cross(m[0], m[1])];
    let t = transpose(&c);
    t.map(|row| scale(row, 1.0 / d))
}

/// Exactly orthonormal rows near `m`: Gram–Schmidt on the first two rows,
/// the third their cross product (negated for a reflection).
fn orthonormalize(m: &[Vec3; 3], reflection: bool) -> [Vec3; 3] {
    let r0 = scale(m[0], 1.0 / norm(m[0]));
    let p = dot(m[1], r0);
    let r1 = [0, 1, 2].map(|i| m[1][i] - p * r0[i]);
    let r1 = scale(r1, 1.0 / norm(r1));
    let r2 = cross(r0, r1);
    let r2 = if reflection { scale(r2, -1.0) } else { r2 };
    // Keep exact entries (0, ±1) of an already orthonormal matrix.
    if m.iter().zip([r0, r1, r2]).all(|(a, b)| a == &b) {
        *m
    } else {
        [r0, r1, r2]
    }
}

/// Rotation by `deg` degrees about unit axis `u` (right-handed), as a matrix
/// whose rows map a vector `v` to its rotated image.
#[cfg(any(test, feature = "testkit"))]
pub(crate) fn rotation(u: Vec3, deg: f64) -> [Vec3; 3] {
    let u = crate::vec3::normalize(u);
    let (s, c) = deg.to_radians().sin_cos();
    let k = 1.0 - c;
    [
        [
            c + u[0] * u[0] * k,
            u[0] * u[1] * k - u[2] * s,
            u[0] * u[2] * k + u[1] * s,
        ],
        [
            u[1] * u[0] * k + u[2] * s,
            c + u[1] * u[1] * k,
            u[1] * u[2] * k - u[0] * s,
        ],
        [
            u[2] * u[0] * k - u[1] * s,
            u[2] * u[1] * k + u[0] * s,
            c + u[2] * u[2] * k,
        ],
    ]
}

#[cfg(test)]
mod tests {
    use super::*;

    fn close(a: Vec3, b: Vec3, eps: f64) -> bool {
        (0..3).all(|i| (a[i] - b[i]).abs() < eps)
    }

    fn samples() -> Vec<Affine> {
        let rot = rotation([1.0, -2.0, 0.5], 37.0);
        let mirror = [[-1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
        let general = [[2.0, 0.3, 0.0], [0.1, 0.5, -0.2], [0.0, 0.4, 3.0]];
        vec![
            Affine::new(rot, [1.0, -2.0, 3.0]).unwrap(),
            Affine::new(mul(&mirror, &rot), [0.5, 4.0, -1.0]).unwrap(),
            Affine::new(general, [-3.0, 0.0, 2.5]).unwrap(),
            Affine::new(mul(&general, &rot), [0.0, 1.0, 0.0]).unwrap(),
        ]
    }

    #[test]
    fn kinds() {
        let k: Vec<Kind> = samples().iter().map(Affine::kind).collect();
        assert_eq!(
            k,
            [Kind::Rigid, Kind::Reflection, Kind::General, Kind::General]
        );
        assert_eq!(Affine::IDENTITY.kind(), Kind::Rigid);
        let flat = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [1.0, 1.0, 0.0]];
        assert_eq!(Affine::new(flat, [0.0; 3]), Err(TransformError::Singular));
        let nan = [[f64::NAN, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
        assert_eq!(Affine::new(nan, [0.0; 3]), Err(TransformError::NotFinite));
    }

    #[test]
    fn inverse_maps_back() {
        for t in samples() {
            let inv = t.inverse();
            assert_eq!(inv.kind(), t.kind());
            for p in [[0.3, 4.0, -7.5], [0.0; 3], [-100.0, 2.0, 1e3]] {
                assert!(close(inv.apply(t.apply(p)), p, 1e-9), "{t:?}");
                assert!(close(t.apply_inv(t.apply(p)), p, 1e-9), "{t:?}");
                assert!(close(t.apply_dir_inv(t.apply_dir(p)), p, 1e-9), "{t:?}");
            }
        }
    }

    #[test]
    fn rigid_inverse_is_the_transpose() {
        for t in &samples()[..2] {
            assert_eq!(t.lin_inv(), &transpose(t.lin()));
            let v = [0.2, -1.0, 3.0];
            assert_eq!(t.apply_dir_t(v), t.apply_dir_inv(v));
        }
    }

    #[test]
    fn compose_is_apply_twice() {
        let s = samples();
        for a in &s {
            for b in &s {
                let c = a.compose(b);
                let p = [1.5, -0.25, 2.0];
                assert!(close(c.apply(p), a.apply(b.apply(p)), 1e-9));
                assert!(close(c.apply_inv(c.apply(p)), p, 1e-9));
                let want = match (a.kind(), b.kind()) {
                    (Kind::General, _) | (_, Kind::General) => Kind::General,
                    (x, y) if x == y => Kind::Rigid,
                    _ => Kind::Reflection,
                };
                assert_eq!(c.kind(), want);
                assert_eq!(c.det() > 0.0, a.det() * b.det() > 0.0);
            }
        }
    }

    #[test]
    fn displacement_only() {
        let t = Affine::translation([-1.0, -2.0, -3.0]);
        assert_eq!(t.apply([1.0, 2.0, 3.0]), [0.0; 3]);
        assert!(t.is_identity_linear());
    }

    #[test]
    fn rotation_about_z() {
        // Local x is parent y: a point on parent +y is on local +x.
        let t = Affine::new(
            [[0.0, 1.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 0.0, 1.0]],
            [0.0; 3],
        )
        .unwrap();
        assert_eq!(t.kind(), Kind::Rigid);
        assert_eq!(t.apply([0.0, 1.0, 0.0]), [1.0, 0.0, 0.0]);
        assert_eq!(
            t.inverse().apply(t.apply([3.0, -2.0, 7.0])),
            [3.0, -2.0, 7.0]
        );
    }

    /// The pinned direction: a daughter placed at (10, 0, 0) in its mother,
    /// turned 90° about z (its x axis along the mother's y), as ROOT's
    /// `LocalToMaster` gives it.
    #[test]
    fn local_to_parent_is_inverted() {
        let rz90 = [[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]];
        let t = Affine::from_local_to_parent(rz90, [10.0, 0.0, 0.0]).unwrap();
        assert_eq!(t.kind(), Kind::Rigid);
        // The daughter's origin and axes, seen from the mother.
        assert_eq!(t.apply([10.0, 0.0, 0.0]), [0.0; 3]);
        assert_eq!(t.apply([10.0, 1.0, 0.0]), [1.0, 0.0, 0.0]);
        assert_eq!(t.apply_inv([0.0, 2.0, 0.0]), [8.0, 0.0, 0.0]);
        let s = Affine::from_local_to_parent(
            [[2.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
            [0.0; 3],
        )
        .unwrap();
        assert_eq!(s.kind(), Kind::General);
        assert_eq!(s.apply([4.0, 1.0, 1.0]), [2.0, 1.0, 1.0]);
    }

    #[test]
    fn nearly_orthogonal_is_cleaned() {
        let mut r = rotation([0.3, 0.1, 1.0], 71.0);
        r[0][1] += 3e-8;
        r[2][0] -= 2e-8;
        let t = Affine::new(r, [0.0; 3]).unwrap();
        assert_eq!(t.kind(), Kind::Rigid);
        for i in 0..3 {
            for j in 0..3 {
                let want = if i == j { 1.0 } else { 0.0 };
                assert!((dot(t.lin()[i], t.lin()[j]) - want).abs() < 1e-15);
            }
        }
    }
}
