//! Exact face-to-parameter mapping for Alt-drag face editing across all 18 primitive
//! solids (`docs/superpowers/specs/2026-12-29-chunk-3b-editing-design.md`, §4.2).
//!
//! Each primitive's `face_idx` matches the deterministic shape order produced by
//! [`super::lower`]. Planar/end faces adjust the half-length by `delta / 2` and return a
//! compensating `local_shift` along that axis so the opposite face stays fixed; radial,
//! angular, and direct-coordinate faces adjust the solid directly with zero shift.

use std::f64::consts::{PI, TAU};

use super::{ANGLE_EPS, Phi, Solid, XSection, ZPlane, lower};
use crate::vec3::{Vec3, norm, sub};

/// Minimum positive dimension (mm) enforced when clamping dragged faces.
const MIN_DIM: f64 = 1e-3;
/// Minimum angular span (rad) enforced when clamping φ/θ ranges.
const MIN_ANG: f64 = 1e-4;

/// Result of dragging one face of a primitive solid by `delta_mm` along its outward normal.
#[derive(Clone, Debug, PartialEq)]
pub struct FaceEdit {
    /// Updated solid parameters (clamped to valid ranges).
    pub solid: Solid,
    /// Compensating translation in the solid's local frame (mm) so the opposite face
    /// stays fixed (`[0.0; 3]` for radial/angular/direct-coordinate faces).
    pub local_shift: Vec3,
    /// Short HUD label describing the parameter and value.
    pub label: String,
    /// Whether this face drag requires translating the placement (and thus a unique
    /// placement on shared volumes).
    pub shifts_placement: bool,
}

fn fmt_mm(x: f64) -> String {
    let s = format!("{x:.3}");
    let s = s.trim_end_matches('0').trim_end_matches('.');
    if s == "-0" { "0".into() } else { s.into() }
}

fn fmt_deg(rad: f64) -> String {
    let s = format!("{:.2}", rad.to_degrees());
    let s = s.trim_end_matches('0').trim_end_matches('.');
    if s == "-0" { "0".into() } else { s.into() }
}

fn fmt_delta(d: f64) -> String {
    if d >= 0.0 {
        format!("+{}", fmt_mm(d))
    } else {
        format!("-{}", fmt_mm(-d))
    }
}

/// Adjust a symmetric half-length `half` by dragging either the `-` (`sign = -1`) or `+`
/// (`sign = +1`) face along axis `axis` by `delta_mm`, keeping the opposite face pinned.
fn shift_half(
    half: f64,
    delta_mm: f64,
    axis: usize,
    sign: f64,
    min_half: f64,
    max_half: f64,
) -> (f64, Vec3, f64) {
    let new_half = (half + 0.5 * delta_mm).clamp(min_half, max_half);
    let actual_delta = 2.0 * (new_half - half);
    let mut shift = [0.0; 3];
    shift[axis] = sign * 0.5 * actual_delta;
    (new_half, shift, actual_delta)
}

/// Adjust a φ wedge plane (`which`: `0` = start plane, `1` = end plane).
fn drag_phi(phi: Phi, which: u32, local_point: Vec3, delta_mm: f64) -> Option<(Phi, String)> {
    let r = (local_point[0].hypot(local_point[1])).max(1.0);
    let d_ang = delta_mm / r;
    let mut p = phi;
    if which == 0 {
        // Outward normal of start plane points toward decreasing φ.
        let new_delta = (phi.delta + d_ang).clamp(MIN_ANG, TAU);
        let actual = new_delta - phi.delta;
        p.start = phi.start - actual;
        p.delta = new_delta;
        Some((
            p,
            format!("startphi = {}° (Δφ = {}°)", fmt_deg(p.start), fmt_deg(p.delta)),
        ))
    } else {
        // Outward normal of end plane points toward increasing φ.
        p.delta = (phi.delta + d_ang).clamp(MIN_ANG, TAU);
        Some((p, format!("deltaphi = {}°", fmt_deg(p.delta))))
    }
}

/// Count which non-collapsed lateral edge `i` (0..4) corresponds to `lateral_idx` in `arb8`.
fn arb8_lateral_edge(vertices: &[[f64; 2]; 8], dz: f64, lateral_idx: u32) -> Option<usize> {
    let scale = vertices
        .iter()
        .flat_map(|p| p.iter())
        .fold(dz, |m, x| m.max(x.abs()));
    let tol = 1e-9 * scale;
    let len = |a: Vec3, b: Vec3| norm(sub(a, b));
    let mut seen = 0u32;
    for i in 0..4 {
        let j = (i + 1) % 4;
        let c0 = [vertices[i][0], vertices[i][1], -dz];
        let c1 = [vertices[j][0], vertices[j][1], -dz];
        let c2 = [vertices[j + 4][0], vertices[j + 4][1], dz];
        let c3 = [vertices[i + 4][0], vertices[i + 4][1], dz];
        if len(c0, c1) <= tol && len(c2, c3) <= tol {
            continue;
        }
        if seen == lateral_idx {
            return Some(i);
        }
        seen += 1;
    }
    None
}

fn validate_lower(s: &Solid) -> bool {
    let mut shapes = Vec::new();
    lower(s, &mut shapes).is_ok()
}

/// Short human-readable label for hovering a face with Alt held (before dragging).
pub fn face_label(
    solid: &Solid,
    face_idx: u32,
    local_point: Vec3,
    local_normal: Vec3,
) -> Option<String> {
    let edit = apply_face_drag(solid, face_idx, local_point, local_normal, 0.0)?;
    let param = edit
        .label
        .split('=')
        .next()
        .unwrap_or(&edit.label)
        .trim();
    Some(format!("{} {param}", solid.kind_name()))
}

/// Map dragging face `face_idx` of `solid` by `delta_mm` along `local_normal` at
/// `local_point` into an updated [`Solid`] and optional compensating placement shift.
///
/// Returns `None` if `solid` is non-primitive (`Boolean`, `Transformed`, `HalfSpace`,
/// `Unsupported`) or `face_idx` is out of range for `solid`.
pub fn apply_face_drag(
    solid: &Solid,
    face_idx: u32,
    local_point: Vec3,
    local_normal: Vec3,
    delta_mm: f64,
) -> Option<FaceEdit> {
    if !delta_mm.is_finite() {
        return None;
    }
    match *solid {
        Solid::Box { dx, dy, dz } => {
            let (axis, sign, name) = match face_idx {
                0 => (0, -1.0, "dx (-X)"),
                1 => (0, 1.0, "dx (+X)"),
                2 => (1, -1.0, "dy (-Y)"),
                3 => (1, 1.0, "dy (+Y)"),
                4 => (2, -1.0, "dz (-Z)"),
                5 => (2, 1.0, "dz (+Z)"),
                _ => return None,
            };
            let (mut ndx, mut ndy, mut ndz) = (dx, dy, dz);
            let old = [dx, dy, dz][axis];
            let (new_h, shift, actual) = shift_half(old, delta_mm, axis, sign, MIN_DIM, 1e9);
            match axis {
                0 => ndx = new_h,
                1 => ndy = new_h,
                _ => ndz = new_h,
            }
            Some(FaceEdit {
                solid: Solid::Box {
                    dx: ndx,
                    dy: ndy,
                    dz: ndz,
                },
                local_shift: shift,
                label: format!("{name} = {} mm ({})", fmt_mm(new_h), fmt_delta(actual)),
                shifts_placement: true,
            })
        }

        Solid::Tube {
            rmin,
            rmax,
            dz,
            phi,
        } => {
            if rmin >= rmax || dz == 0.0 {
                return None;
            }
            match face_idx {
                0 | 1 => {
                    let sign = if face_idx == 0 { -1.0 } else { 1.0 };
                    let tag = if face_idx == 0 { "dz (-Z)" } else { "dz (+Z)" };
                    let (ndz, shift, actual) = shift_half(dz, delta_mm, 2, sign, MIN_DIM, 1e9);
                    Some(FaceEdit {
                        solid: Solid::Tube {
                            rmin,
                            rmax,
                            dz: ndz,
                            phi,
                        },
                        local_shift: shift,
                        label: format!("{tag} = {} mm ({})", fmt_mm(ndz), fmt_delta(actual)),
                        shifts_placement: true,
                    })
                }
                2 => {
                    let nrmax = (rmax + delta_mm).max(rmin + MIN_DIM);
                    let actual = nrmax - rmax;
                    Some(FaceEdit {
                        solid: Solid::Tube {
                            rmin,
                            rmax: nrmax,
                            dz,
                            phi,
                        },
                        local_shift: [0.0; 3],
                        label: format!("rmax = {} mm ({})", fmt_mm(nrmax), fmt_delta(actual)),
                        shifts_placement: false,
                    })
                }
                _ => {
                    let mut idx = 3u32;
                    if rmin > 0.0 {
                        if face_idx == idx {
                            let nrmin = (rmin - delta_mm).clamp(0.0, rmax - MIN_DIM);
                            let actual = nrmin - rmin;
                            return Some(FaceEdit {
                                solid: Solid::Tube {
                                    rmin: nrmin,
                                    rmax,
                                    dz,
                                    phi,
                                },
                                local_shift: [0.0; 3],
                                label: format!(
                                    "rmin = {} mm ({})",
                                    fmt_mm(nrmin),
                                    fmt_delta(actual)
                                ),
                                shifts_placement: false,
                            });
                        }
                        idx += 1;
                    }
                    if !phi.is_full() && (face_idx == idx || face_idx == idx + 1) {
                        let (nphi, label) = drag_phi(phi, face_idx - idx, local_point, delta_mm)?;
                        return Some(FaceEdit {
                            solid: Solid::Tube {
                                rmin,
                                rmax,
                                dz,
                                phi: nphi,
                            },
                            local_shift: [0.0; 3],
                            label,
                            shifts_placement: false,
                        });
                    }
                    None
                }
            }
        }

        Solid::Cone {
            rmin1,
            rmax1,
            rmin2,
            rmax2,
            dz,
            phi,
        } => {
            if face_idx <= 1 {
                let sign = if face_idx == 0 { -1.0 } else { 1.0 };
                let tag = if face_idx == 0 { "dz (-Z)" } else { "dz (+Z)" };
                let (ndz, shift, actual) = shift_half(dz, delta_mm, 2, sign, MIN_DIM, 1e9);
                return Some(FaceEdit {
                    solid: Solid::Cone {
                        rmin1,
                        rmax1,
                        rmin2,
                        rmax2,
                        dz: ndz,
                        phi,
                    },
                    local_shift: shift,
                    label: format!("{tag} = {} mm ({})", fmt_mm(ndz), fmt_delta(actual)),
                    shifts_placement: true,
                });
            }
            let w = ((local_point[2] / dz.max(MIN_DIM)) + 1.0) * 0.5;
            if face_idx == 2 {
                let slope = ((rmax2 - rmax1) / (2.0 * dz.max(MIN_DIM))).abs();
                let dr = delta_mm * (1.0 + slope * slope).sqrt();
                let (mut n1, mut n2, label) = (rmax1, rmax2, String::new());
                if w < 0.35 {
                    n1 = (rmax1 + dr).max(rmin1 + MIN_DIM);
                    let lbl = format!("rmax1 = {} mm ({})", fmt_mm(n1), fmt_delta(n1 - rmax1));
                    return Some(FaceEdit {
                        solid: Solid::Cone {
                            rmin1,
                            rmax1: n1,
                            rmin2,
                            rmax2: n2,
                            dz,
                            phi,
                        },
                        local_shift: [0.0; 3],
                        label: lbl,
                        shifts_placement: false,
                    });
                } else if w > 0.65 {
                    n2 = (rmax2 + dr).max(rmin2 + MIN_DIM);
                    let lbl = format!("rmax2 = {} mm ({})", fmt_mm(n2), fmt_delta(n2 - rmax2));
                    return Some(FaceEdit {
                        solid: Solid::Cone {
                            rmin1,
                            rmax1: n1,
                            rmin2,
                            rmax2: n2,
                            dz,
                            phi,
                        },
                        local_shift: [0.0; 3],
                        label: lbl,
                        shifts_placement: false,
                    });
                } else {
                    n1 = (rmax1 + dr).max(rmin1 + MIN_DIM);
                    n2 = (rmax2 + dr).max(rmin2 + MIN_DIM);
                    let _ = label;
                    return Some(FaceEdit {
                        solid: Solid::Cone {
                            rmin1,
                            rmax1: n1,
                            rmin2,
                            rmax2: n2,
                            dz,
                            phi,
                        },
                        local_shift: [0.0; 3],
                        label: format!("rmax = {}/{} mm", fmt_mm(n1), fmt_mm(n2)),
                        shifts_placement: false,
                    });
                }
            }
            let mut idx = 3u32;
            if rmin1 > 0.0 || rmin2 > 0.0 {
                if face_idx == idx {
                    let slope = ((rmin2 - rmin1) / (2.0 * dz.max(MIN_DIM))).abs();
                    let dr = -delta_mm * (1.0 + slope * slope).sqrt();
                    let (mut n1, mut n2) = (rmin1, rmin2);
                    let lbl = if w < 0.35 {
                        n1 = (rmin1 + dr).clamp(0.0, (rmax1 - MIN_DIM).max(0.0));
                        format!("rmin1 = {} mm ({})", fmt_mm(n1), fmt_delta(n1 - rmin1))
                    } else if w > 0.65 {
                        n2 = (rmin2 + dr).clamp(0.0, (rmax2 - MIN_DIM).max(0.0));
                        format!("rmin2 = {} mm ({})", fmt_mm(n2), fmt_delta(n2 - rmin2))
                    } else {
                        n1 = (rmin1 + dr).clamp(0.0, (rmax1 - MIN_DIM).max(0.0));
                        n2 = (rmin2 + dr).clamp(0.0, (rmax2 - MIN_DIM).max(0.0));
                        format!("rmin = {}/{} mm", fmt_mm(n1), fmt_mm(n2))
                    };
                    return Some(FaceEdit {
                        solid: Solid::Cone {
                            rmin1: n1,
                            rmax1,
                            rmin2: n2,
                            rmax2,
                            dz,
                            phi,
                        },
                        local_shift: [0.0; 3],
                        label: lbl,
                        shifts_placement: false,
                    });
                }
                idx += 1;
            }
            if !phi.is_full() && (face_idx == idx || face_idx == idx + 1) {
                let (nphi, label) = drag_phi(phi, face_idx - idx, local_point, delta_mm)?;
                return Some(FaceEdit {
                    solid: Solid::Cone {
                        rmin1,
                        rmax1,
                        rmin2,
                        rmax2,
                        dz,
                        phi: nphi,
                    },
                    local_shift: [0.0; 3],
                    label,
                    shifts_placement: false,
                });
            }
            None
        }

        Solid::CutTube {
            rmin,
            rmax,
            dz,
            phi,
            low,
            high,
        } => match face_idx {
            0 | 1 => {
                let sign = if face_idx == 0 { -1.0 } else { 1.0 };
                let nz = if face_idx == 0 { low[2].abs() } else { high[2].abs() }.max(0.1);
                let dz_delta = delta_mm / nz;
                let (ndz, shift, actual) = shift_half(dz, dz_delta, 2, sign, MIN_DIM, 1e9);
                let tag = if face_idx == 0 { "dz (-Z)" } else { "dz (+Z)" };
                Some(FaceEdit {
                    solid: Solid::CutTube {
                        rmin,
                        rmax,
                        dz: ndz,
                        phi,
                        low,
                        high,
                    },
                    local_shift: shift,
                    label: format!("{tag} = {} mm ({})", fmt_mm(ndz), fmt_delta(actual)),
                    shifts_placement: true,
                })
            }
            2 => {
                let nrmax = (rmax + delta_mm).max(rmin + MIN_DIM);
                Some(FaceEdit {
                    solid: Solid::CutTube {
                        rmin,
                        rmax: nrmax,
                        dz,
                        phi,
                        low,
                        high,
                    },
                    local_shift: [0.0; 3],
                    label: format!("rmax = {} mm ({})", fmt_mm(nrmax), fmt_delta(nrmax - rmax)),
                    shifts_placement: false,
                })
            }
            _ => {
                let mut idx = 3u32;
                if rmin > 0.0 {
                    if face_idx == idx {
                        let nrmin = (rmin - delta_mm).clamp(0.0, rmax - MIN_DIM);
                        return Some(FaceEdit {
                            solid: Solid::CutTube {
                                rmin: nrmin,
                                rmax,
                                dz,
                                phi,
                                low,
                                high,
                            },
                            local_shift: [0.0; 3],
                            label: format!(
                                "rmin = {} mm ({})",
                                fmt_mm(nrmin),
                                fmt_delta(nrmin - rmin)
                            ),
                            shifts_placement: false,
                        });
                    }
                    idx += 1;
                }
                if !phi.is_full() && (face_idx == idx || face_idx == idx + 1) {
                    let (nphi, label) = drag_phi(phi, face_idx - idx, local_point, delta_mm)?;
                    return Some(FaceEdit {
                        solid: Solid::CutTube {
                            rmin,
                            rmax,
                            dz,
                            phi: nphi,
                            low,
                            high,
                        },
                        local_shift: [0.0; 3],
                        label,
                        shifts_placement: false,
                    });
                }
                None
            }
        },

        Solid::Sphere {
            rmin,
            rmax,
            phi,
            theta_start,
            theta_delta,
        } => {
            if face_idx == 0 {
                let nrmax = (rmax + delta_mm).max(rmin + MIN_DIM);
                return Some(FaceEdit {
                    solid: Solid::Sphere {
                        rmin,
                        rmax: nrmax,
                        phi,
                        theta_start,
                        theta_delta,
                    },
                    local_shift: [0.0; 3],
                    label: format!("rmax = {} mm ({})", fmt_mm(nrmax), fmt_delta(nrmax - rmax)),
                    shifts_placement: false,
                });
            }
            let mut idx = 1u32;
            if rmin > 0.0 {
                if face_idx == idx {
                    let nrmin = (rmin - delta_mm).clamp(0.0, rmax - MIN_DIM);
                    return Some(FaceEdit {
                        solid: Solid::Sphere {
                            rmin: nrmin,
                            rmax,
                            phi,
                            theta_start,
                            theta_delta,
                        },
                        local_shift: [0.0; 3],
                        label: format!(
                            "rmin = {} mm ({})",
                            fmt_mm(nrmin),
                            fmt_delta(nrmin - rmin)
                        ),
                        shifts_placement: false,
                    });
                }
                idx += 1;
            }
            let r_hit = norm(local_point).max(1.0);
            let t1 = (theta_start + theta_delta).min(PI);
            if theta_start > ANGLE_EPS {
                if face_idx == idx {
                    let d_ang = delta_mm / r_hit;
                    let ns = (theta_start - d_ang).clamp(0.0, t1 - MIN_ANG);
                    let nd = (t1 - ns).max(MIN_ANG);
                    return Some(FaceEdit {
                        solid: Solid::Sphere {
                            rmin,
                            rmax,
                            phi,
                            theta_start: ns,
                            theta_delta: nd,
                        },
                        local_shift: [0.0; 3],
                        label: format!("starttheta = {}°", fmt_deg(ns)),
                        shifts_placement: false,
                    });
                }
                idx += 1;
            }
            if t1 < PI - ANGLE_EPS {
                if face_idx == idx {
                    let d_ang = delta_mm / r_hit;
                    let nd = (theta_delta + d_ang).clamp(MIN_ANG, PI - theta_start);
                    return Some(FaceEdit {
                        solid: Solid::Sphere {
                            rmin,
                            rmax,
                            phi,
                            theta_start,
                            theta_delta: nd,
                        },
                        local_shift: [0.0; 3],
                        label: format!("deltatheta = {}°", fmt_deg(nd)),
                        shifts_placement: false,
                    });
                }
                idx += 1;
            }
            if !phi.is_full() && (face_idx == idx || face_idx == idx + 1) {
                let (nphi, label) = drag_phi(phi, face_idx - idx, local_point, delta_mm)?;
                return Some(FaceEdit {
                    solid: Solid::Sphere {
                        rmin,
                        rmax,
                        phi: nphi,
                        theta_start,
                        theta_delta,
                    },
                    local_shift: [0.0; 3],
                    label,
                    shifts_placement: false,
                });
            }
            None
        }

        Solid::Torus {
            rmin,
            rmax,
            rtor,
            phi,
        } => {
            if face_idx == 0 {
                let nrmax = (rmax + delta_mm).clamp(rmin + MIN_DIM, (rtor - MIN_DIM).max(rmin + MIN_DIM));
                return Some(FaceEdit {
                    solid: Solid::Torus {
                        rmin,
                        rmax: nrmax,
                        rtor,
                        phi,
                    },
                    local_shift: [0.0; 3],
                    label: format!("rmax = {} mm ({})", fmt_mm(nrmax), fmt_delta(nrmax - rmax)),
                    shifts_placement: false,
                });
            }
            let mut idx = 1u32;
            if rmin > 0.0 {
                if face_idx == idx {
                    let nrmin = (rmin - delta_mm).clamp(0.0, rmax - MIN_DIM);
                    return Some(FaceEdit {
                        solid: Solid::Torus {
                            rmin: nrmin,
                            rmax,
                            rtor,
                            phi,
                        },
                        local_shift: [0.0; 3],
                        label: format!(
                            "rmin = {} mm ({})",
                            fmt_mm(nrmin),
                            fmt_delta(nrmin - rmin)
                        ),
                        shifts_placement: false,
                    });
                }
                idx += 1;
            }
            if !phi.is_full() && (face_idx == idx || face_idx == idx + 1) {
                let (nphi, label) = drag_phi(phi, face_idx - idx, local_point, delta_mm)?;
                return Some(FaceEdit {
                    solid: Solid::Torus {
                        rmin,
                        rmax,
                        rtor,
                        phi: nphi,
                    },
                    local_shift: [0.0; 3],
                    label,
                    shifts_placement: false,
                });
            }
            None
        }

        Solid::Eltube { dx, dy, dz } => match face_idx {
            0 => {
                if local_normal[0].abs() * dx >= local_normal[1].abs() * dy {
                    let ndx = (dx + delta_mm).max(MIN_DIM);
                    Some(FaceEdit {
                        solid: Solid::Eltube { dx: ndx, dy, dz },
                        local_shift: [0.0; 3],
                        label: format!("dx = {} mm ({})", fmt_mm(ndx), fmt_delta(ndx - dx)),
                        shifts_placement: false,
                    })
                } else {
                    let ndy = (dy + delta_mm).max(MIN_DIM);
                    Some(FaceEdit {
                        solid: Solid::Eltube { dx, dy: ndy, dz },
                        local_shift: [0.0; 3],
                        label: format!("dy = {} mm ({})", fmt_mm(ndy), fmt_delta(ndy - dy)),
                        shifts_placement: false,
                    })
                }
            }
            1 | 2 => {
                let sign = if face_idx == 1 { -1.0 } else { 1.0 };
                let tag = if face_idx == 1 { "dz (-Z)" } else { "dz (+Z)" };
                let (ndz, shift, actual) = shift_half(dz, delta_mm, 2, sign, MIN_DIM, 1e9);
                Some(FaceEdit {
                    solid: Solid::Eltube { dx, dy, dz: ndz },
                    local_shift: shift,
                    label: format!("{tag} = {} mm ({})", fmt_mm(ndz), fmt_delta(actual)),
                    shifts_placement: true,
                })
            }
            _ => None,
        },

        Solid::Ellipsoid {
            ax,
            by,
            cz,
            zlo,
            zhi,
        } => {
            if face_idx == 0 {
                let nx = local_normal[0].abs();
                let ny = local_normal[1].abs();
                let nz = local_normal[2].abs();
                let (mut nax, mut nby, mut ncz) = (ax, by, cz);
                let label = if nx >= ny && nx >= nz {
                    nax = (ax + delta_mm).max(MIN_DIM);
                    format!("ax = {} mm ({})", fmt_mm(nax), fmt_delta(nax - ax))
                } else if ny >= nz {
                    nby = (by + delta_mm).max(MIN_DIM);
                    format!("by = {} mm ({})", fmt_mm(nby), fmt_delta(nby - by))
                } else {
                    ncz = (cz + delta_mm).max(MIN_DIM);
                    format!("cz = {} mm ({})", fmt_mm(ncz), fmt_delta(ncz - cz))
                };
                return Some(FaceEdit {
                    solid: Solid::Ellipsoid {
                        ax: nax,
                        by: nby,
                        cz: ncz,
                        zlo,
                        zhi,
                    },
                    local_shift: [0.0; 3],
                    label,
                    shifts_placement: false,
                });
            }
            let mut idx = 1u32;
            let has_lo = zlo.is_some_and(|z| z > -cz);
            let has_hi = zhi.is_some_and(|z| z < cz);
            if has_lo {
                if face_idx == idx {
                    let lo = zlo.unwrap();
                    let hi = zhi.unwrap_or(cz).min(cz);
                    let nlo = (lo - delta_mm).clamp(-cz + MIN_DIM, hi - MIN_DIM);
                    return Some(FaceEdit {
                        solid: Solid::Ellipsoid {
                            ax,
                            by,
                            cz,
                            zlo: Some(nlo),
                            zhi,
                        },
                        local_shift: [0.0; 3],
                        label: format!("zlo = {} mm ({})", fmt_mm(nlo), fmt_delta(nlo - lo)),
                        shifts_placement: false,
                    });
                }
                idx += 1;
            }
            if has_hi && face_idx == idx {
                let hi = zhi.unwrap();
                let lo = zlo.unwrap_or(-cz).max(-cz);
                let nhi = (hi + delta_mm).clamp(lo + MIN_DIM, cz - MIN_DIM);
                return Some(FaceEdit {
                    solid: Solid::Ellipsoid {
                        ax,
                        by,
                        cz,
                        zlo,
                        zhi: Some(nhi),
                    },
                    local_shift: [0.0; 3],
                    label: format!("zhi = {} mm ({})", fmt_mm(nhi), fmt_delta(nhi - hi)),
                    shifts_placement: false,
                });
            }
            None
        }

        Solid::Trd {
            dx1,
            dx2,
            dy1,
            dy2,
            dz,
        } => {
            if face_idx <= 1 {
                let sign = if face_idx == 0 { -1.0 } else { 1.0 };
                let tag = if face_idx == 0 { "dz (-Z)" } else { "dz (+Z)" };
                let (ndz, shift, actual) = shift_half(dz, delta_mm, 2, sign, MIN_DIM, 1e9);
                return Some(FaceEdit {
                    solid: Solid::Trd {
                        dx1,
                        dx2,
                        dy1,
                        dy2,
                        dz: ndz,
                    },
                    local_shift: shift,
                    label: format!("{tag} = {} mm ({})", fmt_mm(ndz), fmt_delta(actual)),
                    shifts_placement: true,
                });
            }
            let (verts, _) = solid.arb8_vertices()?;
            let edge = arb8_lateral_edge(&verts, dz, face_idx - 2)?;
            // In Solid::trd: edge 0 = -X, edge 1 = +Y, edge 2 = +X, edge 3 = -Y.
            let w = ((local_point[2] / dz.max(MIN_DIM)) + 1.0) * 0.5;
            match edge {
                0 | 2 => {
                    let sign = if edge == 0 { -1.0 } else { 1.0 };
                    if w < 0.35 {
                        let ndx1 = (dx1 + delta_mm).max(MIN_DIM);
                        Some(FaceEdit {
                            solid: Solid::Trd {
                                dx1: ndx1,
                                dx2,
                                dy1,
                                dy2,
                                dz,
                            },
                            local_shift: [0.0; 3],
                            label: format!("dx1 = {} mm ({})", fmt_mm(ndx1), fmt_delta(ndx1 - dx1)),
                            shifts_placement: false,
                        })
                    } else if w > 0.65 {
                        let ndx2 = (dx2 + delta_mm).max(MIN_DIM);
                        Some(FaceEdit {
                            solid: Solid::Trd {
                                dx1,
                                dx2: ndx2,
                                dy1,
                                dy2,
                                dz,
                            },
                            local_shift: [0.0; 3],
                            label: format!("dx2 = {} mm ({})", fmt_mm(ndx2), fmt_delta(ndx2 - dx2)),
                            shifts_placement: false,
                        })
                    } else {
                        let half_d = 0.5 * delta_mm;
                        let min_d = MIN_DIM - dx1.min(dx2);
                        let step = half_d.max(min_d);
                        let (ndx1, ndx2) = (dx1 + step, dx2 + step);
                        Some(FaceEdit {
                            solid: Solid::Trd {
                                dx1: ndx1,
                                dx2: ndx2,
                                dy1,
                                dy2,
                                dz,
                            },
                            local_shift: [sign * step, 0.0, 0.0],
                            label: format!("dx = {}/{} mm", fmt_mm(ndx1), fmt_mm(ndx2)),
                            shifts_placement: true,
                        })
                    }
                }
                1 | 3 => {
                    let sign = if edge == 3 { -1.0 } else { 1.0 };
                    if w < 0.35 {
                        let ndy1 = (dy1 + delta_mm).max(MIN_DIM);
                        Some(FaceEdit {
                            solid: Solid::Trd {
                                dx1,
                                dx2,
                                dy1: ndy1,
                                dy2,
                                dz,
                            },
                            local_shift: [0.0; 3],
                            label: format!("dy1 = {} mm ({})", fmt_mm(ndy1), fmt_delta(ndy1 - dy1)),
                            shifts_placement: false,
                        })
                    } else if w > 0.65 {
                        let ndy2 = (dy2 + delta_mm).max(MIN_DIM);
                        Some(FaceEdit {
                            solid: Solid::Trd {
                                dx1,
                                dx2,
                                dy1,
                                dy2: ndy2,
                                dz,
                            },
                            local_shift: [0.0; 3],
                            label: format!("dy2 = {} mm ({})", fmt_mm(ndy2), fmt_delta(ndy2 - dy2)),
                            shifts_placement: false,
                        })
                    } else {
                        let half_d = 0.5 * delta_mm;
                        let min_d = MIN_DIM - dy1.min(dy2);
                        let step = half_d.max(min_d);
                        let (ndy1, ndy2) = (dy1 + step, dy2 + step);
                        Some(FaceEdit {
                            solid: Solid::Trd {
                                dx1,
                                dx2,
                                dy1: ndy1,
                                dy2: ndy2,
                                dz,
                            },
                            local_shift: [0.0, sign * step, 0.0],
                            label: format!("dy = {}/{} mm", fmt_mm(ndy1), fmt_mm(ndy2)),
                            shifts_placement: true,
                        })
                    }
                }
                _ => None,
            }
        }

        Solid::Para {
            dx,
            dy,
            dz,
            alpha,
            theta,
            phi,
        } => {
            if face_idx <= 1 {
                let sign = if face_idx == 0 { -1.0 } else { 1.0 };
                let tag = if face_idx == 0 { "dz (-Z)" } else { "dz (+Z)" };
                let (ndz, shift, actual) = shift_half(dz, delta_mm, 2, sign, MIN_DIM, 1e9);
                return Some(FaceEdit {
                    solid: Solid::Para {
                        dx,
                        dy,
                        dz: ndz,
                        alpha,
                        theta,
                        phi,
                    },
                    local_shift: shift,
                    label: format!("{tag} = {} mm ({})", fmt_mm(ndz), fmt_delta(actual)),
                    shifts_placement: true,
                });
            }
            let (verts, _) = solid.arb8_vertices()?;
            let edge = arb8_lateral_edge(&verts, dz, face_idx - 2)?;
            match edge {
                0 | 2 => {
                    let sign = if edge == 0 { -1.0 } else { 1.0 };
                    let (ndx, shift, actual) = shift_half(dx, delta_mm, 0, sign, MIN_DIM, 1e9);
                    Some(FaceEdit {
                        solid: Solid::Para {
                            dx: ndx,
                            dy,
                            dz,
                            alpha,
                            theta,
                            phi,
                        },
                        local_shift: shift,
                        label: format!("dx = {} mm ({})", fmt_mm(ndx), fmt_delta(actual)),
                        shifts_placement: true,
                    })
                }
                1 | 3 => {
                    let sign = if edge == 3 { -1.0 } else { 1.0 };
                    let (ndy, shift, actual) = shift_half(dy, delta_mm, 1, sign, MIN_DIM, 1e9);
                    Some(FaceEdit {
                        solid: Solid::Para {
                            dx,
                            dy: ndy,
                            dz,
                            alpha,
                            theta,
                            phi,
                        },
                        local_shift: shift,
                        label: format!("dy = {} mm ({})", fmt_mm(ndy), fmt_delta(actual)),
                        shifts_placement: true,
                    })
                }
                _ => None,
            }
        }

        Solid::Trap {
            dz,
            theta,
            phi,
            dy1,
            dx1,
            dx2,
            alpha1,
            dy2,
            dx3,
            dx4,
            alpha2,
        } => {
            if face_idx <= 1 {
                let sign = if face_idx == 0 { -1.0 } else { 1.0 };
                let tag = if face_idx == 0 { "dz (-Z)" } else { "dz (+Z)" };
                let (ndz, shift, actual) = shift_half(dz, delta_mm, 2, sign, MIN_DIM, 1e9);
                return Some(FaceEdit {
                    solid: Solid::Trap {
                        dz: ndz,
                        theta,
                        phi,
                        dy1,
                        dx1,
                        dx2,
                        alpha1,
                        dy2,
                        dx3,
                        dx4,
                        alpha2,
                    },
                    local_shift: shift,
                    label: format!("{tag} = {} mm ({})", fmt_mm(ndz), fmt_delta(actual)),
                    shifts_placement: true,
                });
            }
            let (verts, _) = solid.arb8_vertices()?;
            let edge = arb8_lateral_edge(&verts, dz, face_idx - 2)?;
            let w = ((local_point[2] / dz.max(MIN_DIM)) + 1.0) * 0.5;
            match edge {
                0 | 2 => {
                    let (mut n1, mut n2, mut n3, mut n4) = (dx1, dx2, dx3, dx4);
                    let lbl = if w < 0.35 {
                        n1 = (dx1 + delta_mm).max(MIN_DIM);
                        n2 = (dx2 + delta_mm).max(MIN_DIM);
                        format!("dx1/dx2 = {}/{} mm", fmt_mm(n1), fmt_mm(n2))
                    } else if w > 0.65 {
                        n3 = (dx3 + delta_mm).max(MIN_DIM);
                        n4 = (dx4 + delta_mm).max(MIN_DIM);
                        format!("dx3/dx4 = {}/{} mm", fmt_mm(n3), fmt_mm(n4))
                    } else {
                        n1 = (dx1 + delta_mm).max(MIN_DIM);
                        n2 = (dx2 + delta_mm).max(MIN_DIM);
                        n3 = (dx3 + delta_mm).max(MIN_DIM);
                        n4 = (dx4 + delta_mm).max(MIN_DIM);
                        format!("dx = {}/{}/{}/{} mm", fmt_mm(n1), fmt_mm(n2), fmt_mm(n3), fmt_mm(n4))
                    };
                    Some(FaceEdit {
                        solid: Solid::Trap {
                            dz,
                            theta,
                            phi,
                            dy1,
                            dx1: n1,
                            dx2: n2,
                            alpha1,
                            dy2,
                            dx3: n3,
                            dx4: n4,
                            alpha2,
                        },
                        local_shift: [0.0; 3],
                        label: lbl,
                        shifts_placement: false,
                    })
                }
                1 | 3 => {
                    let (mut ndy1, mut ndy2) = (dy1, dy2);
                    let lbl = if w < 0.35 {
                        ndy1 = (dy1 + delta_mm).max(MIN_DIM);
                        format!("dy1 = {} mm ({})", fmt_mm(ndy1), fmt_delta(ndy1 - dy1))
                    } else if w > 0.65 {
                        ndy2 = (dy2 + delta_mm).max(MIN_DIM);
                        format!("dy2 = {} mm ({})", fmt_mm(ndy2), fmt_delta(ndy2 - dy2))
                    } else {
                        ndy1 = (dy1 + delta_mm).max(MIN_DIM);
                        ndy2 = (dy2 + delta_mm).max(MIN_DIM);
                        format!("dy = {}/{} mm", fmt_mm(ndy1), fmt_mm(ndy2))
                    };
                    Some(FaceEdit {
                        solid: Solid::Trap {
                            dz,
                            theta,
                            phi,
                            dy1: ndy1,
                            dx1,
                            dx2,
                            alpha1,
                            dy2: ndy2,
                            dx3,
                            dx4,
                            alpha2,
                        },
                        local_shift: [0.0; 3],
                        label: lbl,
                        shifts_placement: false,
                    })
                }
                _ => None,
            }
        }

        Solid::Arb8 { vertices, dz } => {
            if face_idx <= 1 {
                let sign = if face_idx == 0 { -1.0 } else { 1.0 };
                let tag = if face_idx == 0 { "dz (-Z)" } else { "dz (+Z)" };
                let (ndz, shift, actual) = shift_half(dz, delta_mm, 2, sign, MIN_DIM, 1e9);
                return Some(FaceEdit {
                    solid: Solid::Arb8 { vertices, dz: ndz },
                    local_shift: shift,
                    label: format!("{tag} = {} mm ({})", fmt_mm(ndz), fmt_delta(actual)),
                    shifts_placement: true,
                });
            }
            let edge = arb8_lateral_edge(&vertices, dz, face_idx - 2)?;
            let j = (edge + 1) % 4;
            let n2 = [local_normal[0], local_normal[1]];
            let n2_len = n2[0].hypot(n2[1]);
            if n2_len < 1e-6 {
                return None;
            }
            let dir = [n2[0] / n2_len, n2[1] / n2_len];
            let mut nv = vertices;
            for k in [edge, j, edge + 4, j + 4] {
                nv[k][0] += dir[0] * delta_mm;
                nv[k][1] += dir[1] * delta_mm;
            }
            let candidate = Solid::Arb8 { vertices: nv, dz };
            let out = if validate_lower(&candidate) {
                candidate
            } else {
                Solid::Arb8 { vertices, dz }
            };
            Some(FaceEdit {
                solid: out,
                local_shift: [0.0; 3],
                label: format!("edge {} ({})", edge + 1, fmt_delta(delta_mm)),
                shifts_placement: false,
            })
        }

        Solid::Polycone { phi, ref planes } => {
            drag_polycone(phi, planes, face_idx, local_point, delta_mm)
        }

        Solid::Polyhedra {
            phi,
            sides,
            ref planes,
        } => drag_polyhedra(phi, sides, planes, face_idx, local_point, delta_mm),

        Solid::Xtru {
            ref polygon,
            ref sections,
        } => drag_xtru(polygon, sections, local_point, local_normal, delta_mm),

        Solid::Hype {
            rmin,
            rmax,
            inst,
            outst,
            dz,
        } => match face_idx {
            0 | 1 => {
                let sign = if face_idx == 0 { -1.0 } else { 1.0 };
                let tag = if face_idx == 0 { "dz (-Z)" } else { "dz (+Z)" };
                let (ndz, shift, actual) = shift_half(dz, delta_mm, 2, sign, MIN_DIM, 1e9);
                Some(FaceEdit {
                    solid: Solid::Hype {
                        rmin,
                        rmax,
                        inst,
                        outst,
                        dz: ndz,
                    },
                    local_shift: shift,
                    label: format!("{tag} = {} mm ({})", fmt_mm(ndz), fmt_delta(actual)),
                    shifts_placement: true,
                })
            }
            2 => {
                let nrmax = (rmax + delta_mm).max(rmin + MIN_DIM);
                Some(FaceEdit {
                    solid: Solid::Hype {
                        rmin,
                        rmax: nrmax,
                        inst,
                        outst,
                        dz,
                    },
                    local_shift: [0.0; 3],
                    label: format!("rmax = {} mm ({})", fmt_mm(nrmax), fmt_delta(nrmax - rmax)),
                    shifts_placement: false,
                })
            }
            3 if rmin > 0.0 || inst != 0.0 => {
                let nrmin = (rmin - delta_mm).clamp(0.0, rmax - MIN_DIM);
                Some(FaceEdit {
                    solid: Solid::Hype {
                        rmin: nrmin,
                        rmax,
                        inst,
                        outst,
                        dz,
                    },
                    local_shift: [0.0; 3],
                    label: format!("rmin = {} mm ({})", fmt_mm(nrmin), fmt_delta(nrmin - rmin)),
                    shifts_placement: false,
                })
            }
            _ => None,
        },

        Solid::Paraboloid { rlo, rhi, dz } => match face_idx {
            0 | 1 => {
                let sign = if face_idx == 0 { -1.0 } else { 1.0 };
                let tag = if face_idx == 0 { "dz (-Z)" } else { "dz (+Z)" };
                let (ndz, shift, actual) = shift_half(dz, delta_mm, 2, sign, MIN_DIM, 1e9);
                Some(FaceEdit {
                    solid: Solid::Paraboloid { rlo, rhi, dz: ndz },
                    local_shift: shift,
                    label: format!("{tag} = {} mm ({})", fmt_mm(ndz), fmt_delta(actual)),
                    shifts_placement: true,
                })
            }
            2 => {
                let w = ((local_point[2] / dz.max(MIN_DIM)) + 1.0) * 0.5;
                let (mut nlo, mut nhi) = (rlo, rhi);
                let label = if w < 0.35 {
                    nlo = (rlo + delta_mm).max(0.0);
                    if (nlo - nhi).abs() < MIN_DIM {
                        nlo = if rlo < rhi { (nhi - MIN_DIM).max(0.0) } else { nhi + MIN_DIM };
                    }
                    format!("rlo = {} mm ({})", fmt_mm(nlo), fmt_delta(nlo - rlo))
                } else if w > 0.65 {
                    nhi = (rhi + delta_mm).max(0.0);
                    if (nhi - nlo).abs() < MIN_DIM {
                        nhi = if rhi > rlo { nlo + MIN_DIM } else { (nlo - MIN_DIM).max(0.0) };
                    }
                    format!("rhi = {} mm ({})", fmt_mm(nhi), fmt_delta(nhi - rhi))
                } else {
                    nlo = (rlo + delta_mm).max(0.0);
                    nhi = (rhi + delta_mm).max(0.0);
                    if (nhi - nlo).abs() < MIN_DIM {
                        if rhi > rlo {
                            nhi = nlo + MIN_DIM;
                        } else {
                            nlo = nhi + MIN_DIM;
                        }
                    }
                    format!("rlo/rhi = {}/{} mm", fmt_mm(nlo), fmt_mm(nhi))
                };
                Some(FaceEdit {
                    solid: Solid::Paraboloid {
                        rlo: nlo,
                        rhi: nhi,
                        dz,
                    },
                    local_shift: [0.0; 3],
                    label,
                    shifts_placement: false,
                })
            }
            _ => None,
        },

        Solid::Elcone { dx, dy, zmax, zcut } => match face_idx {
            0 | 1 => {
                let sign = if face_idx == 0 { -1.0 } else { 1.0 };
                let tag = if face_idx == 0 { "zcut (-Z)" } else { "zcut (+Z)" };
                let (nzc, shift, actual) = shift_half(zcut, delta_mm, 2, sign, MIN_DIM, zmax);
                Some(FaceEdit {
                    solid: Solid::Elcone {
                        dx,
                        dy,
                        zmax,
                        zcut: nzc,
                    },
                    local_shift: shift,
                    label: format!("{tag} = {} mm ({})", fmt_mm(nzc), fmt_delta(actual)),
                    shifts_placement: true,
                })
            }
            2 => {
                let scale = (zmax - local_point[2]).max(MIN_DIM);
                if local_normal[0].abs() * dx >= local_normal[1].abs() * dy {
                    let ndx = (dx + delta_mm / scale).max(MIN_DIM / scale);
                    Some(FaceEdit {
                        solid: Solid::Elcone {
                            dx: ndx,
                            dy,
                            zmax,
                            zcut,
                        },
                        local_shift: [0.0; 3],
                        label: format!("dx = {}", fmt_mm(ndx)),
                        shifts_placement: false,
                    })
                } else {
                    let ndy = (dy + delta_mm / scale).max(MIN_DIM / scale);
                    Some(FaceEdit {
                        solid: Solid::Elcone {
                            dx,
                            dy: ndy,
                            zmax,
                            zcut,
                        },
                        local_shift: [0.0; 3],
                        label: format!("dy = {}", fmt_mm(ndy)),
                        shifts_placement: false,
                    })
                }
            }
            _ => None,
        },

        Solid::GenericPolycone { phi, ref points } => {
            drag_generic_polycone(phi, points, face_idx, local_point, local_normal, delta_mm)
        }

        Solid::HalfSpace { .. }
        | Solid::SurfaceRegion { .. }
        | Solid::Unsupported { .. }
        | Solid::Transformed { .. }
        | Solid::Boolean { .. }
        | Solid::MultiUnion(_) => None,
    }
}

fn clamp_z_plane(planes: &[ZPlane], i: usize, new_z: f64) -> f64 {
    let up = planes.last().unwrap().z >= planes[0].z;
    let mut z = new_z;
    if up {
        if i > 0 {
            z = z.max(planes[i - 1].z + MIN_DIM);
        }
        if i + 1 < planes.len() {
            z = z.min(planes[i + 1].z - MIN_DIM);
        }
    } else {
        if i > 0 {
            z = z.min(planes[i - 1].z - MIN_DIM);
        }
        if i + 1 < planes.len() {
            z = z.max(planes[i + 1].z + MIN_DIM);
        }
    }
    z
}

fn drag_polycone(
    phi: Phi,
    planes: &[ZPlane],
    face_idx: u32,
    local_point: Vec3,
    delta_mm: f64,
) -> Option<FaceEdit> {
    if planes.len() < 2 {
        return None;
    }
    let mut idx = 0u32;
    for s in 0..planes.len() - 1 {
        let (ia, ib) = if planes[s].z <= planes[s + 1].z {
            (s, s + 1)
        } else {
            (s + 1, s)
        };
        let (a, b) = (planes[ia], planes[ib]);
        if a.z == b.z || (a.rmax == 0.0 && b.rmax == 0.0) {
            continue;
        }
        // Slab planes: idx = z_lo (a.z), idx + 1 = z_hi (b.z)
        if face_idx == idx || face_idx == idx + 1 {
            let mut np = planes.to_vec();
            let target = if face_idx == idx { ia } else { ib };
            let sign = if face_idx == idx { -1.0 } else { 1.0 };
            let nz = clamp_z_plane(planes, target, planes[target].z + sign * delta_mm);
            let actual = nz - planes[target].z;
            np[target].z = nz;
            return Some(FaceEdit {
                solid: Solid::Polycone { phi, planes: np },
                local_shift: [0.0; 3],
                label: format!("z[{target}] = {} mm ({})", fmt_mm(nz), fmt_delta(actual)),
                shifts_placement: false,
            });
        }
        idx += 2;
        // Outer radial: idx
        let w = ((local_point[2] - a.z) / (b.z - a.z).max(MIN_DIM)).clamp(0.0, 1.0);
        if face_idx == idx {
            let mut np = planes.to_vec();
            let slope = ((b.rmax - a.rmax) / (b.z - a.z)).abs();
            let dr = delta_mm * (1.0 + slope * slope).sqrt();
            let label = if w < 0.35 {
                let nr = (a.rmax + dr).max(a.rmin + MIN_DIM);
                np[ia].rmax = nr;
                format!("rmax[{ia}] = {} mm ({})", fmt_mm(nr), fmt_delta(nr - a.rmax))
            } else if w > 0.65 {
                let nr = (b.rmax + dr).max(b.rmin + MIN_DIM);
                np[ib].rmax = nr;
                format!("rmax[{ib}] = {} mm ({})", fmt_mm(nr), fmt_delta(nr - b.rmax))
            } else {
                np[ia].rmax = (a.rmax + dr).max(a.rmin + MIN_DIM);
                np[ib].rmax = (b.rmax + dr).max(b.rmin + MIN_DIM);
                format!(
                    "rmax[{ia},{ib}] = {}/{} mm",
                    fmt_mm(np[ia].rmax),
                    fmt_mm(np[ib].rmax)
                )
            };
            return Some(FaceEdit {
                solid: Solid::Polycone { phi, planes: np },
                local_shift: [0.0; 3],
                label,
                shifts_placement: false,
            });
        }
        idx += 1;
        // Inner radial (if present): idx
        if a.rmin > 0.0 || b.rmin > 0.0 {
            if face_idx == idx {
                let mut np = planes.to_vec();
                let slope = ((b.rmin - a.rmin) / (b.z - a.z)).abs();
                let dr = -delta_mm * (1.0 + slope * slope).sqrt();
                let label = if w < 0.35 {
                    let nr = (a.rmin + dr).clamp(0.0, (a.rmax - MIN_DIM).max(0.0));
                    np[ia].rmin = nr;
                    format!("rmin[{ia}] = {} mm ({})", fmt_mm(nr), fmt_delta(nr - a.rmin))
                } else if w > 0.65 {
                    let nr = (b.rmin + dr).clamp(0.0, (b.rmax - MIN_DIM).max(0.0));
                    np[ib].rmin = nr;
                    format!("rmin[{ib}] = {} mm ({})", fmt_mm(nr), fmt_delta(nr - b.rmin))
                } else {
                    np[ia].rmin = (a.rmin + dr).clamp(0.0, (a.rmax - MIN_DIM).max(0.0));
                    np[ib].rmin = (b.rmin + dr).clamp(0.0, (b.rmax - MIN_DIM).max(0.0));
                    format!(
                        "rmin[{ia},{ib}] = {}/{} mm",
                        fmt_mm(np[ia].rmin),
                        fmt_mm(np[ib].rmin)
                    )
                };
                return Some(FaceEdit {
                    solid: Solid::Polycone { phi, planes: np },
                    local_shift: [0.0; 3],
                    label,
                    shifts_placement: false,
                });
            }
            idx += 1;
        }
    }
    if !phi.is_full() && (face_idx == idx || face_idx == idx + 1) {
        let (nphi, label) = drag_phi(phi, face_idx - idx, local_point, delta_mm)?;
        return Some(FaceEdit {
            solid: Solid::Polycone {
                phi: nphi,
                planes: planes.to_vec(),
            },
            local_shift: [0.0; 3],
            label,
            shifts_placement: false,
        });
    }
    None
}

fn drag_polyhedra(
    phi: Phi,
    sides: u32,
    planes: &[ZPlane],
    face_idx: u32,
    local_point: Vec3,
    delta_mm: f64,
) -> Option<FaceEdit> {
    if planes.len() < 2 || sides == 0 {
        return None;
    }
    let mut idx = 0u32;
    for s in 0..planes.len() - 1 {
        let (ia, ib) = if planes[s].z <= planes[s + 1].z {
            (s, s + 1)
        } else {
            (s + 1, s)
        };
        let (a, b) = (planes[ia], planes[ib]);
        if a.z == b.z || (a.rmax == 0.0 && b.rmax == 0.0) {
            continue;
        }
        if face_idx == idx || face_idx == idx + 1 {
            let mut np = planes.to_vec();
            let target = if face_idx == idx { ia } else { ib };
            let sign = if face_idx == idx { -1.0 } else { 1.0 };
            let nz = clamp_z_plane(planes, target, planes[target].z + sign * delta_mm);
            np[target].z = nz;
            return Some(FaceEdit {
                solid: Solid::Polyhedra {
                    phi,
                    sides,
                    planes: np,
                },
                local_shift: [0.0; 3],
                label: format!("z[{target}] = {} mm", fmt_mm(nz)),
                shifts_placement: false,
            });
        }
        idx += 2;
        let w = ((local_point[2] - a.z) / (b.z - a.z).max(MIN_DIM)).clamp(0.0, 1.0);
        if face_idx < idx + sides {
            let mut np = planes.to_vec();
            let slope = ((b.rmax - a.rmax) / (b.z - a.z)).abs();
            let dr = delta_mm * (1.0 + slope * slope).sqrt();
            let label = if w < 0.35 {
                np[ia].rmax = (a.rmax + dr).max(a.rmin + MIN_DIM);
                format!("rmax[{ia}] = {} mm", fmt_mm(np[ia].rmax))
            } else if w > 0.65 {
                np[ib].rmax = (b.rmax + dr).max(b.rmin + MIN_DIM);
                format!("rmax[{ib}] = {} mm", fmt_mm(np[ib].rmax))
            } else {
                np[ia].rmax = (a.rmax + dr).max(a.rmin + MIN_DIM);
                np[ib].rmax = (b.rmax + dr).max(b.rmin + MIN_DIM);
                format!(
                    "rmax[{ia},{ib}] = {}/{} mm",
                    fmt_mm(np[ia].rmax),
                    fmt_mm(np[ib].rmax)
                )
            };
            return Some(FaceEdit {
                solid: Solid::Polyhedra {
                    phi,
                    sides,
                    planes: np,
                },
                local_shift: [0.0; 3],
                label,
                shifts_placement: false,
            });
        }
        idx += sides;
        if a.rmin > 0.0 || b.rmin > 0.0 {
            if face_idx < idx + sides {
                let mut np = planes.to_vec();
                let slope = ((b.rmin - a.rmin) / (b.z - a.z)).abs();
                let dr = -delta_mm * (1.0 + slope * slope).sqrt();
                let label = if w < 0.35 {
                    np[ia].rmin = (a.rmin + dr).clamp(0.0, (a.rmax - MIN_DIM).max(0.0));
                    format!("rmin[{ia}] = {} mm", fmt_mm(np[ia].rmin))
                } else if w > 0.65 {
                    np[ib].rmin = (b.rmin + dr).clamp(0.0, (b.rmax - MIN_DIM).max(0.0));
                    format!("rmin[{ib}] = {} mm", fmt_mm(np[ib].rmin))
                } else {
                    np[ia].rmin = (a.rmin + dr).clamp(0.0, (a.rmax - MIN_DIM).max(0.0));
                    np[ib].rmin = (b.rmin + dr).clamp(0.0, (b.rmax - MIN_DIM).max(0.0));
                    format!(
                        "rmin[{ia},{ib}] = {}/{} mm",
                        fmt_mm(np[ia].rmin),
                        fmt_mm(np[ib].rmin)
                    )
                };
                return Some(FaceEdit {
                    solid: Solid::Polyhedra {
                        phi,
                        sides,
                        planes: np,
                    },
                    local_shift: [0.0; 3],
                    label,
                    shifts_placement: false,
                });
            }
            idx += sides;
        }
    }
    if !phi.is_full() && (face_idx == idx || face_idx == idx + 1) {
        let (nphi, label) = drag_phi(phi, face_idx - idx, local_point, delta_mm)?;
        return Some(FaceEdit {
            solid: Solid::Polyhedra {
                phi: nphi,
                sides,
                planes: planes.to_vec(),
            },
            local_shift: [0.0; 3],
            label,
            shifts_placement: false,
        });
    }
    None
}

fn drag_xtru(
    polygon: &[[f64; 2]],
    sections: &[XSection],
    local_point: Vec3,
    local_normal: Vec3,
    delta_mm: f64,
) -> Option<FaceEdit> {
    if polygon.len() < 3 || sections.len() < 2 {
        return None;
    }
    if local_normal[2].abs() > 0.99 {
        // Section z cap plane: find closest section z.
        let (si, _) = sections
            .iter()
            .enumerate()
            .min_by(|(_, a), (_, b)| {
                (a.z - local_point[2])
                    .abs()
                    .total_cmp(&(b.z - local_point[2]).abs())
            })?;
        let mut ns = sections.to_vec();
        let mut nz = sections[si].z + delta_mm * local_normal[2].signum();
        if si > 0 {
            nz = nz.max(sections[si - 1].z + MIN_DIM);
        }
        if si + 1 < sections.len() {
            nz = nz.min(sections[si + 1].z - MIN_DIM);
        }
        let actual = nz - sections[si].z;
        ns[si].z = nz;
        return Some(FaceEdit {
            solid: Solid::Xtru {
                polygon: polygon.to_vec(),
                sections: ns,
            },
            local_shift: [0.0; 3],
            label: format!("section[{si}].z = {} mm ({})", fmt_mm(nz), fmt_delta(actual)),
            shifts_placement: false,
        });
    }
    // Lateral face: find closest polygon edge at local_point.z (interpolating section scale/offset).
    let (scale, off) = interpolate_xsection(sections, local_point[2]);
    let px = (local_point[0] - off[0]) / scale.max(1e-6);
    let py = (local_point[1] - off[1]) / scale.max(1e-6);
    let n = polygon.len();
    let mut best_edge = 0usize;
    let mut best_d2 = f64::INFINITY;
    for i in 0..n {
        let a = polygon[i];
        let b = polygon[(i + 1) % n];
        let ab = [b[0] - a[0], b[1] - a[1]];
        let len2 = ab[0] * ab[0] + ab[1] * ab[1];
        let t = if len2 > 1e-12 {
            (((px - a[0]) * ab[0] + (py - a[1]) * ab[1]) / len2).clamp(0.0, 1.0)
        } else {
            0.0
        };
        let dx = px - (a[0] + t * ab[0]);
        let dy = py - (a[1] + t * ab[1]);
        let d2 = dx * dx + dy * dy;
        if d2 < best_d2 {
            best_d2 = d2;
            best_edge = i;
        }
    }
    let n2_len = local_normal[0].hypot(local_normal[1]);
    if n2_len < 1e-6 {
        return None;
    }
    let dir = [local_normal[0] / n2_len, local_normal[1] / n2_len];
    let step = delta_mm / scale.max(1e-6);
    let mut np = polygon.to_vec();
    let j = (best_edge + 1) % n;
    np[best_edge][0] += dir[0] * step;
    np[best_edge][1] += dir[1] * step;
    np[j][0] += dir[0] * step;
    np[j][1] += dir[1] * step;
    let candidate = Solid::Xtru {
        polygon: np,
        sections: sections.to_vec(),
    };
    let out = if validate_lower(&candidate) {
        candidate
    } else {
        Solid::Xtru {
            polygon: polygon.to_vec(),
            sections: sections.to_vec(),
        }
    };
    Some(FaceEdit {
        solid: out,
        local_shift: [0.0; 3],
        label: format!("edge {} ({})", best_edge + 1, fmt_delta(delta_mm)),
        shifts_placement: false,
    })
}

fn interpolate_xsection(sections: &[XSection], z: f64) -> (f64, [f64; 2]) {
    for w in sections.windows(2) {
        if z >= w[0].z && z <= w[1].z && w[1].z > w[0].z {
            let t = (z - w[0].z) / (w[1].z - w[0].z);
            let s = w[0].scale + t * (w[1].scale - w[0].scale);
            let ox = w[0].offset[0] + t * (w[1].offset[0] - w[0].offset[0]);
            let oy = w[0].offset[1] + t * (w[1].offset[1] - w[0].offset[1]);
            return (s, [ox, oy]);
        }
    }
    let nearest = sections
        .iter()
        .min_by(|a, b| (a.z - z).abs().total_cmp(&(b.z - z).abs()))
        .unwrap();
    (nearest.scale, nearest.offset)
}

fn drag_generic_polycone(
    phi: Phi,
    points: &[[f64; 2]],
    face_idx: u32,
    local_point: Vec3,
    local_normal: Vec3,
    delta_mm: f64,
) -> Option<FaceEdit> {
    if points.len() < 3 {
        return None;
    }
    // Check if face_idx is one of the φ wedge planes at the end of the lowered shape list.
    if !phi.is_full() {
        let mut shapes = Vec::new();
        if lower(
            &Solid::GenericPolycone {
                phi,
                points: points.to_vec(),
            },
            &mut shapes,
        )
        .is_ok()
        {
            let total = shapes.len() as u32;
            if total >= 2 && (face_idx == total - 2 || face_idx == total - 1) {
                let (nphi, label) = drag_phi(phi, face_idx - (total - 2), local_point, delta_mm)?;
                return Some(FaceEdit {
                    solid: Solid::GenericPolycone {
                        phi: nphi,
                        points: points.to_vec(),
                    },
                    local_shift: [0.0; 3],
                    label,
                    shifts_placement: false,
                });
            }
        }
    }
    // Otherwise shift the closest (r, z) edge of the outline along the local (n_r, n_z) normal.
    let r = local_point[0].hypot(local_point[1]);
    let z = local_point[2];
    let (ur, uz) = if r > 1e-6 {
        (
            (local_normal[0] * local_point[0] + local_normal[1] * local_point[1]) / r,
            local_normal[2],
        )
    } else {
        (local_normal[0].hypot(local_normal[1]), local_normal[2])
    };
    let n = points.len();
    let mut best_edge = 0usize;
    let mut best_d2 = f64::INFINITY;
    for i in 0..n {
        let a = points[i];
        let b = points[(i + 1) % n];
        let ab = [b[0] - a[0], b[1] - a[1]];
        let len2 = ab[0] * ab[0] + ab[1] * ab[1];
        let t = if len2 > 1e-12 {
            (((r - a[0]) * ab[0] + (z - a[1]) * ab[1]) / len2).clamp(0.0, 1.0)
        } else {
            0.0
        };
        let dr = r - (a[0] + t * ab[0]);
        let dz = z - (a[1] + t * ab[1]);
        let d2 = dr * dr + dz * dz;
        if d2 < best_d2 {
            best_d2 = d2;
            best_edge = i;
        }
    }
    let j = (best_edge + 1) % n;
    let mut np = points.to_vec();
    np[best_edge][0] = (np[best_edge][0] + ur * delta_mm).max(0.0);
    np[best_edge][1] += uz * delta_mm;
    np[j][0] = (np[j][0] + ur * delta_mm).max(0.0);
    np[j][1] += uz * delta_mm;
    let candidate = Solid::GenericPolycone { phi, points: np };
    let out = if validate_lower(&candidate) {
        candidate
    } else {
        Solid::GenericPolycone {
            phi,
            points: points.to_vec(),
        }
    };
    Some(FaceEdit {
        solid: out,
        local_shift: [0.0; 3],
        label: format!("edge {} ({})", best_edge + 1, fmt_delta(delta_mm)),
        shifts_placement: false,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::f64::consts::FRAC_PI_2;

    #[test]
    fn box_face_drag_keeps_opposite_face_fixed_and_clamps() {
        let s = Solid::Box {
            dx: 10.0,
            dy: 20.0,
            dz: 30.0,
        };
        // Drag +X face (face 1) outward by +4 mm -> dx becomes 12, shift +2 along X.
        let e = apply_face_drag(&s, 1, [10.0, 0.0, 0.0], [1.0, 0.0, 0.0], 4.0).unwrap();
        assert_eq!(
            e.solid,
            Solid::Box {
                dx: 12.0,
                dy: 20.0,
                dz: 30.0
            }
        );
        assert_eq!(e.local_shift, [2.0, 0.0, 0.0]);
        assert!(e.shifts_placement);
        // Opposite face (-X) was at -10; now at shift - new_dx = 2 - 12 = -10.
        assert!(((e.local_shift[0] - 12.0) - (-10.0)).abs() < 1e-12);

        // Drag +X face inward past minimum -> clamps cleanly, opposite face still at -10.
        let c = apply_face_drag(&s, 1, [10.0, 0.0, 0.0], [1.0, 0.0, 0.0], -100.0).unwrap();
        let Solid::Box { dx: ndx, .. } = c.solid else {
            unreachable!()
        };
        assert!((ndx - MIN_DIM).abs() < 1e-12);
        assert!(((c.local_shift[0] - ndx) - (-10.0)).abs() < 1e-12);
    }

    #[test]
    fn all_18_primitives_support_face_drag_and_remain_valid() {
        let cases: Vec<(Solid, u32, Vec3, Vec3, f64)> = vec![
            (Solid::Box { dx: 10.0, dy: 20.0, dz: 30.0 }, 3, [0.0, 20.0, 0.0], [0.0, 1.0, 0.0], 5.0),
            (Solid::Tube { rmin: 5.0, rmax: 15.0, dz: 20.0, phi: Phi { start: 0.0, delta: PI } }, 2, [15.0, 0.0, 0.0], [1.0, 0.0, 0.0], 3.0),
            (Solid::Cone { rmin1: 2.0, rmax1: 10.0, rmin2: 4.0, rmax2: 14.0, dz: 20.0, phi: Phi::FULL }, 2, [12.0, 0.0, 0.0], [1.0, 0.0, 0.0], 2.0),
            (Solid::CutTube { rmin: 3.0, rmax: 12.0, dz: 15.0, phi: Phi::FULL, low: [0.0, 0.0, -1.0], high: [0.0, 0.0, 1.0] }, 1, [5.0, 0.0, 15.0], [0.0, 0.0, 1.0], 4.0),
            (Solid::Sphere { rmin: 5.0, rmax: 15.0, phi: Phi::FULL, theta_start: 0.2, theta_delta: 2.0 }, 0, [15.0, 0.0, 0.0], [1.0, 0.0, 0.0], 2.0),
            (Solid::Torus { rmin: 2.0, rmax: 6.0, rtor: 20.0, phi: Phi::FULL }, 0, [26.0, 0.0, 0.0], [1.0, 0.0, 0.0], 1.5),
            (Solid::Eltube { dx: 10.0, dy: 20.0, dz: 15.0 }, 0, [10.0, 0.0, 0.0], [1.0, 0.0, 0.0], 2.0),
            (Solid::Ellipsoid { ax: 10.0, by: 12.0, cz: 15.0, zlo: Some(-8.0), zhi: Some(8.0) }, 2, [0.0, 0.0, 8.0], [0.0, 0.0, 1.0], 2.0),
            (Solid::Trd { dx1: 8.0, dx2: 12.0, dy1: 6.0, dy2: 10.0, dz: 15.0 }, 4, [10.0, 0.0, 0.0], [1.0, 0.0, 0.0], 3.0),
            (Solid::Para { dx: 10.0, dy: 12.0, dz: 15.0, alpha: 0.1, theta: 0.1, phi: 0.2 }, 1, [0.0, 0.0, 15.0], [0.0, 0.0, 1.0], 2.0),
            (Solid::Trap { dz: 15.0, theta: 0.0, phi: 0.0, dy1: 8.0, dx1: 10.0, dx2: 12.0, alpha1: 0.0, dy2: 8.0, dx3: 10.0, dx4: 12.0, alpha2: 0.0 }, 4, [11.0, 0.0, 0.0], [1.0, 0.0, 0.0], 2.0),
            (Solid::Arb8 { vertices: [[-10.0, -10.0], [-10.0, 10.0], [10.0, 10.0], [10.0, -10.0], [-10.0, -10.0], [-10.0, 10.0], [10.0, 10.0], [10.0, -10.0]], dz: 15.0 }, 4, [10.0, 0.0, 0.0], [1.0, 0.0, 0.0], 2.0),
            (Solid::Polycone { phi: Phi::FULL, planes: vec![ZPlane { z: -10.0, rmin: 2.0, rmax: 10.0 }, ZPlane { z: 10.0, rmin: 2.0, rmax: 15.0 }] }, 2, [12.5, 0.0, 0.0], [1.0, 0.0, 0.0], 2.0),
            (Solid::Polyhedra { phi: Phi::FULL, sides: 6, planes: vec![ZPlane { z: -10.0, rmin: 2.0, rmax: 10.0 }, ZPlane { z: 10.0, rmin: 2.0, rmax: 12.0 }] }, 2, [11.0, 0.0, 0.0], [1.0, 0.0, 0.0], 2.0),
            (Solid::Xtru { polygon: vec![[-10.0, -10.0], [10.0, -10.0], [10.0, 10.0], [-10.0, 10.0]], sections: vec![XSection { z: -10.0, offset: [0.0, 0.0], scale: 1.0 }, XSection { z: 10.0, offset: [0.0, 0.0], scale: 1.0 }] }, 1, [0.0, 0.0, 10.0], [0.0, 0.0, 1.0], 3.0),
            (Solid::Hype { rmin: 4.0, rmax: 10.0, inst: 0.1, outst: 0.2, dz: 15.0 }, 2, [10.0, 0.0, 0.0], [1.0, 0.0, 0.0], 2.0),
            (Solid::Paraboloid { rlo: 4.0, rhi: 12.0, dz: 15.0 }, 2, [12.0, 0.0, 12.0], [1.0, 0.0, 0.0], 2.0),
            (Solid::Elcone { dx: 0.5, dy: 0.4, zmax: 20.0, zcut: 10.0 }, 1, [0.0, 0.0, 10.0], [0.0, 0.0, 1.0], 2.0),
            (Solid::GenericPolycone { phi: Phi { start: 0.0, delta: FRAC_PI_2 }, points: vec![[5.0, -10.0], [15.0, -10.0], [15.0, 10.0], [5.0, 10.0]] }, 2, [15.0, 0.0, 0.0], [1.0, 0.0, 0.0], 2.0),
        ];
        for (solid, face, pt, n, delta) in cases {
            let e = apply_face_drag(&solid, face, pt, n, delta)
                .unwrap_or_else(|| panic!("face_drag returned None for {}", solid.kind_name()));
            assert_ne!(
                e.solid,
                solid,
                "face_drag did not change {}",
                solid.kind_name()
            );
            assert!(
                validate_lower(&e.solid),
                "edited {} failed lowering: {:?}",
                solid.kind_name(),
                e.solid
            );
        }
    }
}
