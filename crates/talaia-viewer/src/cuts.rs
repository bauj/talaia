//! Cutaways of the 3D view (llevant `cuts.rs` + `CutState`): planes at any angle, wedges
//! about an axis, and section boxes. Helpers to build new cuts from what is being looked
//! at, and radial plane math shared with the slice view.

use serde::{Deserialize, Serialize};
use talaia::vec3::{add, cross, dot, scale};
use talaia::{Aabb, Clip, Cutaway, Vec3};

use crate::document::Document;

/// Maximum cut regions and planes the GPU shader supports (`talaia_gpu::MAX_CUT_*`).
pub const GPU_MAX_CUT_REGIONS: usize = 8;
pub const GPU_MAX_CUT_PLANES: usize = 16;

/// A cut of the 3D view ([`talaia::Cutaway`]), stored in the scene.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "lowercase")]
pub enum CutState {
    /// The half-space `normal` points into, from `point`.
    Plane {
        point: Vec3,
        normal: Vec3,
        /// Optional world-space cap (mm) on the gizmo's half-size, taken from the
        /// bounding box of the zone being cut so the gizmo stays inside it.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        max_radius: Option<f64>,
    },
    /// The wedge about the axis through `point` along `axis`, from angle `from` to `to`
    /// (degrees, right-handed about the axis, from `zero`).
    Wedge {
        point: Vec3,
        axis: Vec3,
        zero: Vec3,
        from: f64,
        to: f64,
        /// Optional world-space cap (mm) on the gizmo's half-size, taken from the
        /// bounding box of the zone being cut so the gizmo stays inside it.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        max_radius: Option<f64>,
    },
    /// Everything outside the box (`keep = true`), or inside it (`keep = false`).
    Box { lo: Vec3, hi: Vec3, keep: bool },
}

impl CutState {
    pub fn cutaway(&self) -> Cutaway {
        match *self {
            CutState::Plane { point, normal, .. } => Cutaway::plane(Clip { point, normal }),
            CutState::Wedge {
                point,
                axis,
                zero,
                from,
                to,
                ..
            } => Cutaway::wedge(point, axis, zero, from, to),
            CutState::Box { lo, hi, keep } => {
                let b = Aabb { lo, hi };
                if keep {
                    Cutaway::keep_box(&b)
                } else {
                    Cutaway::remove_box(&b)
                }
            }
        }
    }

    /// Short human-readable description for lists and undo history.
    pub fn describe(&self) -> String {
        match self {
            CutState::Plane { .. } => "plane cut".into(),
            CutState::Wedge { from, to, .. } => format!("wedge {from:.0}°–{to:.0}°"),
            CutState::Box { keep: true, .. } => "section box".into(),
            CutState::Box { keep: false, .. } => "box cut".into(),
        }
    }
}

/// Count `(regions, planes)` that `cut` would upload to the GPU (ignoring empty or
/// degenerate regions, matching `talaia_gpu::GpuGeometry::camera_params`).
pub fn gpu_cut_counts(cut: &Cutaway) -> (usize, usize) {
    let mut regions = 0;
    let mut planes = 0;
    for r in &cut.regions {
        if r.is_empty() {
            continue;
        }
        let valid = r.iter().all(|c| {
            let len = c.normal.iter().map(|x| x * x).sum::<f64>().sqrt();
            len > 0.0 && len.is_finite()
        });
        if valid {
            regions += 1;
            planes += r.len();
        }
    }
    (regions, planes)
}

/// Whether `cut` fits within the GPU shader's cut limits.
pub fn fits_gpu(cut: &Cutaway) -> bool {
    let (regions, planes) = gpu_cut_counts(cut);
    regions <= GPU_MAX_CUT_REGIONS && planes <= GPU_MAX_CUT_PLANES
}

/// Default point an axis passes through for a new wedge or radial slice: `(0, 0, 0)`
/// when `region` spans the origin in x and y, else `region.center()`.
pub fn default_axis_point(region: &Aabb) -> Vec3 {
    let c = region.center();
    if region.lo[0] <= 0.0 && region.hi[0] >= 0.0 && region.lo[1] <= 0.0 && region.hi[1] >= 0.0 {
        [0.0, 0.0, c[2]]
    } else {
        c
    }
}

/// Maximum half-extent (mm) for a cut gizmo that fits inside `b`.
pub fn box_half_extent(b: &Aabb) -> Option<f64> {
    if b.is_empty() || !b.is_finite() {
        return None;
    }
    let h = [0, 1, 2].map(|k| 0.5 * (b.hi[k] - b.lo[k]).max(0.0));
    let hi = h[0].max(h[1]).max(h[2]);
    if !(hi > 0.0 && hi.is_finite()) {
        return None;
    }
    let lo = h[0].min(h[1]).min(h[2]);
    Some(lo.max(0.25 * hi))
}

/// A plane through `p` cutting away the side the eye is on.
pub fn plane_facing(doc: &Document, p: Vec3, bounds: Option<Aabb>) -> CutState {
    let f = doc.orbit.forward();
    CutState::Plane {
        point: p,
        normal: f.map(|x| -x),
        max_radius: bounds.as_ref().and_then(box_half_extent),
    }
}

/// A quarter wedge about z through `axis_point`, open towards the eye.
pub fn wedge_facing(doc: &Document, axis_point: Vec3, bounds: Option<Aabb>) -> CutState {
    let eye = doc.orbit.eye();
    let towards = (eye[1] - axis_point[1])
        .atan2(eye[0] - axis_point[0])
        .to_degrees();
    CutState::Wedge {
        point: axis_point,
        axis: [0.0, 0.0, 1.0],
        zero: [1.0, 0.0, 0.0],
        from: towards - 45.0,
        to: towards + 45.0,
        max_radius: bounds.as_ref().and_then(box_half_extent),
    }
}

/// A section box keeping only the picked volume's box (with a small margin), or the
/// middle half of the model.
pub fn section_box(doc: &Document) -> CutState {
    let r = doc.active_region();
    let b = if doc.scene.hiding.isolate.is_some() {
        r
    } else {
        doc.picked
            .as_ref()
            .and_then(|p| p.world_box)
            .filter(|b| !b.is_empty() && b.is_finite())
            .unwrap_or_else(|| {
                let c = r.center();
                Aabb {
                    lo: [0, 1, 2].map(|k| c[k] - 0.25 * (r.hi[k] - r.lo[k])),
                    hi: [0, 1, 2].map(|k| c[k] + 0.25 * (r.hi[k] - r.lo[k])),
                }
            })
    };
    let pad = 0.02 * (0..3).map(|k| b.hi[k] - b.lo[k]).fold(0.0, f64::max);
    CutState::Box {
        lo: b.lo.map(|x| x - pad),
        hi: b.hi.map(|x| x + pad),
        keep: true,
    }
}

/// The axis of the radial planes about x, y and z, and where their angles start (matching
/// `Slice::radial`).
pub const RADIAL: [(Vec3, Vec3); 3] = [
    ([1.0, 0.0, 0.0], [0.0, 1.0, 0.0]),
    ([0.0, 1.0, 0.0], [0.0, 0.0, 1.0]),
    ([0.0, 0.0, 1.0], [1.0, 0.0, 0.0]),
];

/// The unit normal of the plane through axis `k` at `phi` degrees.
pub fn radial_normal(k: usize, phi: f64) -> Vec3 {
    let (a, zero) = RADIAL[k];
    let e90 = cross(a, zero);
    let (s, c) = phi.to_radians().sin_cos();
    cross(add(scale(zero, c), scale(e90, s)), a)
}

/// The angle (degrees) of the plane with unit normal `n` about axis `k`, if it goes
/// through that axis.
pub fn radial_angle(k: usize, n: Vec3) -> Option<f64> {
    if n[k].abs() > 1e-6 {
        return None;
    }
    let (a, zero) = RADIAL[k];
    let u = cross(a, n);
    Some(dot(u, cross(a, zero)).atan2(dot(u, zero)).to_degrees())
}

/// The axis (0, 1, 2) a unit vector lies along, either way, if it does.
pub fn along_axis(n: Vec3) -> Option<usize> {
    (0..3).find(|&k| n[k].abs() > 1.0 - 1e-9)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn radial_normal_and_angle_round_trip() {
        for k in 0..3 {
            for deg in [-135.0, -45.0, 0.0, 30.0, 90.0, 165.0] {
                let n = radial_normal(k, deg);
                let back = radial_angle(k, n).expect("radial plane has angle");
                let diff = (back - deg + 180.0).rem_euclid(360.0) - 180.0;
                assert!(diff.abs() < 1e-9, "k={k} deg={deg} back={back}");
            }
        }
    }

    #[test]
    fn gpu_cut_limit_counts_regions_and_planes() {
        let b = CutState::Box {
            lo: [-10.0; 3],
            hi: [10.0; 3],
            keep: true,
        };
        let p = CutState::Plane {
            point: [0.0; 3],
            normal: [0.0, 0.0, 1.0],
            max_radius: None,
        };
        let w = CutState::Wedge {
            point: [0.0; 3],
            axis: [0.0, 0.0, 1.0],
            zero: [1.0, 0.0, 0.0],
            from: 0.0,
            to: 90.0,
            max_radius: None,
        };
        let ok = b.cutaway().union(p.cutaway()).union(w.cutaway());
        assert_eq!(gpu_cut_counts(&ok), (8, 9));
        assert!(fits_gpu(&ok));
        let too_many = ok.union(p.cutaway());
        assert_eq!(gpu_cut_counts(&too_many), (9, 10));
        assert!(!fits_gpu(&too_many));
    }
}
