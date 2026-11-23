//! GDML's transform convention (design.md, section 5, pinned 2026-11-19).
//!
//! `R = Rz(z)·Ry(y)·Rx(x)` is the right-handed rotation built from a GDML `rotation`:
//! x first, then y, then z, as Geant4's `G4GDMLReadDefine::GetRotationMatrix` builds it
//! with CLHEP (`rotateX; rotateY; rotateZ`, each multiplying on the left).
//!
//! A `physvol` and a boolean operand use it in **opposite** directions:
//!
//! | GDML | daughter → mother |
//! |---|---|
//! | `physvol` position, rotation, scale `S` | `p = Rᵀ·S·q + pos` |
//! | boolean operand (`second`, or `first` via `firstposition`/`firstrotation`) | `p = R·q + pos` |
//!
//! These are the same as Geant4's `PhysvolRead` (`GetRotationMatrix(rot).inverse()`) and
//! `BooleanRead` (`GetRotationMatrix(rot)`), and as ROOT's GDML import, which was measured
//! with PyROOT. The functions here return engine transforms, which go the other way
//! (mother → daughter, design.md section 4).

use talaia::{Affine, TransformError, Vec3};

/// `R = Rz(z)·Ry(y)·Rx(x)` for GDML angles in radians, as rows.
pub fn rotation(angles: Vec3) -> [Vec3; 3] {
    let (sx, cx) = angles[0].sin_cos();
    let (sy, cy) = angles[1].sin_cos();
    let (sz, cz) = angles[2].sin_cos();
    [
        [cy * cz, sx * sy * cz - cx * sz, cx * sy * cz + sx * sz],
        [cy * sz, sx * sy * sz + cx * cz, cx * sy * sz - sx * cz],
        [-sy, sx * cy, cx * cy],
    ]
}

/// The engine transform of a `physvol` from its position (mm), rotation angles (rad) and
/// scale (`1, 1, 1` when absent; `-1` on an axis is a mirror). The scale is applied first,
/// in the daughter's frame: daughter → mother is `p = Rᵀ·S·q + pos`.
pub fn physvol_transform(
    position: Vec3,
    angles: Vec3,
    scale: Vec3,
) -> Result<Affine, TransformError> {
    let r = rotation(angles);
    let lin = [0, 1, 2].map(|i| [0, 1, 2].map(|j| r[j][i] * scale[j]));
    Affine::from_local_to_parent(lin, position)
}

/// The engine transform of a boolean operand from its position (mm) and rotation angles
/// (rad): it maps the boolean's frame into the operand's. Operand → boolean is
/// `p = R·q + pos`; unlike a `physvol`, the rotation is not inverted.
pub fn operand_transform(position: Vec3, angles: Vec3) -> Result<Affine, TransformError> {
    Affine::from_local_to_parent(rotation(angles), position)
}

/// The engine transform of a `reflectedSolid` from its position (mm), rotation angles
/// (rad) and scale: it maps the reflected solid's frame into its solid's. Solid →
/// reflected is `p = R·S·q + pos` (Geant4's `G4Transform3D(R, pos) * G4Scale3D(S)`).
pub fn reflected_transform(
    position: Vec3,
    angles: Vec3,
    scale: Vec3,
) -> Result<Affine, TransformError> {
    let r = rotation(angles);
    let lin = [0, 1, 2].map(|i| [0, 1, 2].map(|j| r[i][j] * scale[j]));
    Affine::from_local_to_parent(lin, position)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn close(a: &[Vec3; 3], b: &[Vec3; 3]) -> bool {
        a.iter()
            .flatten()
            .zip(b.iter().flatten())
            .all(|(x, y)| (x - y).abs() < 1e-15)
    }

    fn mul(a: &[Vec3; 3], b: &[Vec3; 3]) -> [Vec3; 3] {
        [0, 1, 2].map(|i| [0, 1, 2].map(|j| (0..3).map(|k| a[i][k] * b[k][j]).sum()))
    }

    #[test]
    fn rotation_is_z_y_x_product() {
        let d = f64::to_radians;
        let rx = rotation([d(30.0), 0.0, 0.0]);
        let ry = rotation([0.0, d(40.0), 0.0]);
        let rz = rotation([0.0, 0.0, d(50.0)]);
        let all = rotation([d(30.0), d(40.0), d(50.0)]);
        assert!(close(&all, &mul(&rz, &mul(&ry, &rx))));
        // Right-handed: a positive turn about z takes x towards y.
        let q = rotation([0.0, 0.0, d(90.0)]);
        assert!((q[1][0] - 1.0).abs() < 1e-15);
    }

    #[test]
    fn physvol_and_operand_rotate_opposite_ways() {
        let a = [0.5, 0.7, 0.9];
        let pv = physvol_transform([0.0; 3], a, [1.0; 3]).unwrap();
        let op = operand_transform([0.0; 3], a).unwrap();
        // Engine transforms are mother → daughter: the physvol's is R, the operand's Rᵀ.
        assert!(close(pv.lin(), &rotation(a)));
        assert!(close(op.lin(), pv.lin_inv()));
    }

    #[test]
    fn mirror_is_applied_in_the_daughter_frame() {
        let a = [0.5, 0.7, 0.9];
        let t = physvol_transform([1.0, 2.0, 3.0], a, [-1.0, 1.0, 1.0]).unwrap();
        assert_eq!(t.kind(), talaia::Kind::Reflection);
        // The daughter's +x axis lands on minus the first column of Rᵀ.
        let back = t.inverse();
        let x = back.apply_dir([1.0, 0.0, 0.0]);
        let r = rotation(a);
        for i in 0..3 {
            assert!((x[i] + r[0][i]).abs() < 1e-15);
        }
    }
}
