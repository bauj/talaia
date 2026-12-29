//! Portable ROOT placement edit list (`.edits.json`, design.md §8.6;
//! `docs/superpowers/specs/2026-12-26-placement-writeback-design.md`).
//!
//! Written by the viewer when saving edits to a ROOT geometry; replayed onto the
//! original `.root` file by `tools/root-export/apply.py`.

use serde::{Deserialize, Serialize};
use talaia::solid::{Phi, Solid, XSection, ZPlane};
use talaia::Affine;

pub const EDITS_FORMAT: &str = "talaia-edits";
pub const EDITS_VERSION: u32 = 1;

/// ROOT local → mother matrix in **cm** (same convention as `tools/root-export/export.py`).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct RootMatrix {
    /// 3×3 row-major local → mother linear part.
    pub r: [f64; 9],
    /// Daughter origin in mother frame, in cm.
    pub t: [f64; 3],
}

impl RootMatrix {
    /// Convert an engine transform (mother → daughter, in mm) to a ROOT matrix (local →
    /// mother, in cm).
    pub fn from_affine(tf: &Affine) -> RootMatrix {
        let m = tf.lin_inv();
        let o = tf.local_to_parent_origin();
        RootMatrix {
            r: [
                m[0][0], m[0][1], m[0][2], m[1][0], m[1][1], m[1][2], m[2][0], m[2][1], m[2][2],
            ],
            t: [o[0] / 10.0, o[1] / 10.0, o[2] / 10.0],
        }
    }

    /// Convert back to an engine transform (mother → daughter, in mm).
    pub fn to_affine(&self) -> Result<Affine, String> {
        let r = self.r;
        Affine::from_local_to_parent(
            [[r[0], r[1], r[2]], [r[3], r[4], r[5]], [r[6], r[7], r[8]]],
            [self.t[0] * 10.0, self.t[1] * 10.0, self.t[2] * 10.0],
        )
        .map_err(|e| e.to_string())
    }
}

/// One node step in a `make_unique` chain.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct UniqueStep {
    pub mother: String,
    pub node: String,
    pub copy: i64,
}

/// One cloned volume in a `make_unique` chain.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ClonedVolume {
    pub from: String,
    pub to: String,
}

/// One cloned solid in a `make_unique` edit.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ClonedSolid {
    pub from: String,
    pub to: String,
    /// Volume whose shape is reassigned to `to` when `cloned` volumes is empty.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub owner: Option<String>,
}

/// Solid parameters in ROOT conventions (half-lengths in **cm**, angles in **degrees**).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "lowercase")]
pub enum RootSolid {
    Box {
        dx: f64,
        dy: f64,
        dz: f64,
    },
    Tube {
        rmin: f64,
        rmax: f64,
        dz: f64,
        phi1: f64,
        phi2: f64,
    },
    Ctub {
        rmin: f64,
        rmax: f64,
        dz: f64,
        phi1: f64,
        phi2: f64,
        nlow: [f64; 3],
        nhigh: [f64; 3],
    },
    Cone {
        dz: f64,
        rmin1: f64,
        rmax1: f64,
        rmin2: f64,
        rmax2: f64,
        phi1: f64,
        phi2: f64,
    },
    Sphere {
        rmin: f64,
        rmax: f64,
        theta1: f64,
        theta2: f64,
        phi1: f64,
        phi2: f64,
    },
    Torus {
        r: f64,
        rmin: f64,
        rmax: f64,
        phi1: f64,
        dphi: f64,
    },
    Eltu {
        a: f64,
        b: f64,
        dz: f64,
    },
    Trd2 {
        dx1: f64,
        dx2: f64,
        dy1: f64,
        dy2: f64,
        dz: f64,
    },
    Para {
        x: f64,
        y: f64,
        z: f64,
        alpha: f64,
        theta: f64,
        phi: f64,
    },
    Trap {
        dz: f64,
        theta: f64,
        phi: f64,
        h1: f64,
        bl1: f64,
        tl1: f64,
        alpha1: f64,
        h2: f64,
        bl2: f64,
        tl2: f64,
        alpha2: f64,
    },
    Arb8 {
        dz: f64,
        vertices: [[f64; 2]; 8],
    },
    Pcon {
        phi1: f64,
        dphi: f64,
        z: Vec<f64>,
        rmin: Vec<f64>,
        rmax: Vec<f64>,
    },
    Pgon {
        phi1: f64,
        dphi: f64,
        nedges: u32,
        z: Vec<f64>,
        rmin: Vec<f64>,
        rmax: Vec<f64>,
    },
    Xtru {
        x: Vec<f64>,
        y: Vec<f64>,
        z: Vec<f64>,
        x0: Vec<f64>,
        y0: Vec<f64>,
        scale: Vec<f64>,
    },
    Hype {
        rmin: f64,
        rmax: f64,
        stin: f64,
        stout: f64,
        dz: f64,
    },
    Paraboloid {
        rlo: f64,
        rhi: f64,
        dz: f64,
    },
    /// Operand matrices of a `TGeoCompositeShape` (`fLeftMat`, `fRightMat`), in cm.
    Composite {
        left_matrix: RootMatrix,
        right_matrix: RootMatrix,
    },
}

impl RootSolid {
    /// Convert an engine [`Solid`] (mm, rad) to ROOT conventions (cm, deg).
    pub fn from_solid(s: &Solid) -> Result<RootSolid, String> {
        let cm = |mm: f64| mm / 10.0;
        let deg = |rad: f64| rad.to_degrees();
        let phi_pair = |p: Phi| -> (f64, f64) {
            if p.is_full() {
                (0.0, 360.0)
            } else {
                let p1 = deg(p.start);
                (p1, p1 + deg(p.delta))
            }
        };
        Ok(match s {
            Solid::Box { dx, dy, dz } => RootSolid::Box {
                dx: cm(*dx),
                dy: cm(*dy),
                dz: cm(*dz),
            },
            Solid::Tube {
                rmin,
                rmax,
                dz,
                phi,
            } => {
                let (phi1, phi2) = phi_pair(*phi);
                RootSolid::Tube {
                    rmin: cm(*rmin),
                    rmax: cm(*rmax),
                    dz: cm(*dz),
                    phi1,
                    phi2,
                }
            }
            Solid::CutTube {
                rmin,
                rmax,
                dz,
                phi,
                low,
                high,
            } => {
                let (phi1, phi2) = phi_pair(*phi);
                RootSolid::Ctub {
                    rmin: cm(*rmin),
                    rmax: cm(*rmax),
                    dz: cm(*dz),
                    phi1,
                    phi2,
                    nlow: *low,
                    nhigh: *high,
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
                let (phi1, phi2) = phi_pair(*phi);
                RootSolid::Cone {
                    dz: cm(*dz),
                    rmin1: cm(*rmin1),
                    rmax1: cm(*rmax1),
                    rmin2: cm(*rmin2),
                    rmax2: cm(*rmax2),
                    phi1,
                    phi2,
                }
            }
            Solid::Sphere {
                rmin,
                rmax,
                phi,
                theta_start,
                theta_delta,
            } => {
                let (phi1, phi2) = phi_pair(*phi);
                RootSolid::Sphere {
                    rmin: cm(*rmin),
                    rmax: cm(*rmax),
                    theta1: deg(*theta_start),
                    theta2: deg(*theta_start + *theta_delta),
                    phi1,
                    phi2,
                }
            }
            Solid::Torus {
                rmin,
                rmax,
                rtor,
                phi,
            } => RootSolid::Torus {
                r: cm(*rtor),
                rmin: cm(*rmin),
                rmax: cm(*rmax),
                phi1: deg(phi.start),
                dphi: if phi.is_full() { 360.0 } else { deg(phi.delta) },
            },
            Solid::Eltube { dx, dy, dz } => RootSolid::Eltu {
                a: cm(*dx),
                b: cm(*dy),
                dz: cm(*dz),
            },
            Solid::Trd {
                dx1,
                dx2,
                dy1,
                dy2,
                dz,
            } => RootSolid::Trd2 {
                dx1: cm(*dx1),
                dx2: cm(*dx2),
                dy1: cm(*dy1),
                dy2: cm(*dy2),
                dz: cm(*dz),
            },
            Solid::Para {
                dx,
                dy,
                dz,
                alpha,
                theta,
                phi,
            } => RootSolid::Para {
                x: cm(*dx),
                y: cm(*dy),
                z: cm(*dz),
                alpha: deg(*alpha),
                theta: deg(*theta),
                phi: deg(*phi),
            },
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
            } => RootSolid::Trap {
                dz: cm(*dz),
                theta: deg(*theta),
                phi: deg(*phi),
                h1: cm(*dy1),
                bl1: cm(*dx1),
                tl1: cm(*dx2),
                alpha1: deg(*alpha1),
                h2: cm(*dy2),
                bl2: cm(*dx3),
                tl2: cm(*dx4),
                alpha2: deg(*alpha2),
            },
            Solid::Arb8 { vertices, dz } => RootSolid::Arb8 {
                dz: cm(*dz),
                vertices: vertices.map(|v| [cm(v[0]), cm(v[1])]),
            },
            Solid::Polycone { phi, planes } => RootSolid::Pcon {
                phi1: deg(phi.start),
                dphi: if phi.is_full() { 360.0 } else { deg(phi.delta) },
                z: planes.iter().map(|p: &ZPlane| cm(p.z)).collect(),
                rmin: planes.iter().map(|p: &ZPlane| cm(p.rmin)).collect(),
                rmax: planes.iter().map(|p: &ZPlane| cm(p.rmax)).collect(),
            },
            Solid::Polyhedra { phi, sides, planes } => RootSolid::Pgon {
                phi1: deg(phi.start),
                dphi: if phi.is_full() { 360.0 } else { deg(phi.delta) },
                nedges: *sides,
                z: planes.iter().map(|p: &ZPlane| cm(p.z)).collect(),
                rmin: planes.iter().map(|p: &ZPlane| cm(p.rmin)).collect(),
                rmax: planes.iter().map(|p: &ZPlane| cm(p.rmax)).collect(),
            },
            Solid::Xtru { polygon, sections } => RootSolid::Xtru {
                x: polygon.iter().map(|v| cm(v[0])).collect(),
                y: polygon.iter().map(|v| cm(v[1])).collect(),
                z: sections.iter().map(|s: &XSection| cm(s.z)).collect(),
                x0: sections.iter().map(|s: &XSection| cm(s.offset[0])).collect(),
                y0: sections.iter().map(|s: &XSection| cm(s.offset[1])).collect(),
                scale: sections.iter().map(|s: &XSection| s.scale).collect(),
            },
            Solid::Hype {
                rmin,
                rmax,
                inst,
                outst,
                dz,
            } => RootSolid::Hype {
                rmin: cm(*rmin),
                rmax: cm(*rmax),
                stin: deg(*inst),
                stout: deg(*outst),
                dz: cm(*dz),
            },
            Solid::Paraboloid { rlo, rhi, dz } => RootSolid::Paraboloid {
                rlo: cm(*rlo),
                rhi: cm(*rhi),
                dz: cm(*dz),
            },
            Solid::Boolean { ta, tb, .. } => RootSolid::Composite {
                left_matrix: RootMatrix::from_affine(ta),
                right_matrix: RootMatrix::from_affine(tb),
            },
            other => {
                return Err(format!(
                    "ROOT .edits.json does not support {} solids",
                    other.kind_name()
                ));
            }
        })
    }
}

/// One geometry edit in a `.edits.json` file.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum RootEdit {
    MakeUnique {
        steps: Vec<UniqueStep>,
        cloned: Vec<ClonedVolume>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        cloned_solid: Option<ClonedSolid>,
    },
    MovePlacement {
        mother: String,
        node: String,
        copy: i64,
        old_matrix: RootMatrix,
        new_matrix: RootMatrix,
    },
    SetSolid {
        solid: String,
        old_solid: RootSolid,
        new_solid: RootSolid,
    },
}

/// Top-level `.edits.json` document.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct EditFile {
    pub format: String,
    pub version: u32,
    pub source: String,
    pub edits: Vec<RootEdit>,
}

impl EditFile {
    /// Build a coalesced edit file for `source` from raw recorded edits.
    ///
    /// Consecutive `MovePlacement` edits targeting the same `(mother, node, copy)`
    /// without an intervening `MakeUnique` are collapsed, preserving the original
    /// `old_matrix` and taking the final `new_matrix`.
    pub fn new(source: impl Into<String>, edits: &[RootEdit]) -> EditFile {
        EditFile {
            format: EDITS_FORMAT.to_string(),
            version: EDITS_VERSION,
            source: source.into(),
            edits: coalesce_edits(edits),
        }
    }

    pub fn to_json_pretty(&self) -> Result<String, String> {
        serde_json::to_string_pretty(self).map_err(|e| e.to_string())
    }

    pub fn from_json(text: &str) -> Result<EditFile, String> {
        let f: EditFile = serde_json::from_str(text).map_err(|e| e.to_string())?;
        if f.format != EDITS_FORMAT {
            return Err(format!("unexpected edit file format '{}'", f.format));
        }
        if f.version != EDITS_VERSION {
            return Err(format!("unsupported edit file version {}", f.version));
        }
        Ok(f)
    }
}

fn coalesce_edits(edits: &[RootEdit]) -> Vec<RootEdit> {
    let mut out: Vec<RootEdit> = Vec::with_capacity(edits.len());
    for edit in edits {
        match edit {
            RootEdit::MakeUnique { .. } => out.push(edit.clone()),
            RootEdit::MovePlacement {
                mother,
                node,
                copy,
                old_matrix,
                new_matrix,
            } => {
                let last_mu = out
                    .iter()
                    .rposition(|e| matches!(e, RootEdit::MakeUnique { .. }));
                let start = last_mu.map_or(0, |i| i + 1);
                if let Some(RootEdit::MovePlacement {
                    new_matrix: existing_new,
                    ..
                }) = out[start..].iter_mut().find(|e| {
                    matches!(
                        e,
                        RootEdit::MovePlacement {
                            mother: m,
                            node: n,
                            copy: c,
                            ..
                        } if m == mother && n == node && c == copy
                    )
                }) {
                    *existing_new = new_matrix.clone();
                } else {
                    out.push(RootEdit::MovePlacement {
                        mother: mother.clone(),
                        node: node.clone(),
                        copy: *copy,
                        old_matrix: old_matrix.clone(),
                        new_matrix: new_matrix.clone(),
                    });
                }
            }
            RootEdit::SetSolid {
                solid,
                old_solid,
                new_solid,
            } => {
                let last_mu = out
                    .iter()
                    .rposition(|e| matches!(e, RootEdit::MakeUnique { .. }));
                let start = last_mu.map_or(0, |i| i + 1);
                if let Some(RootEdit::SetSolid {
                    new_solid: existing_new,
                    ..
                }) = out[start..].iter_mut().find(|e| {
                    matches!(e, RootEdit::SetSolid { solid: s, .. } if s == solid)
                }) {
                    *existing_new = new_solid.clone();
                } else {
                    out.push(RootEdit::SetSolid {
                        solid: solid.clone(),
                        old_solid: old_solid.clone(),
                        new_solid: new_solid.clone(),
                    });
                }
            }
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn root_matrix_round_trips_affine_in_cm() {
        let tf = Affine::IDENTITY
            .with_mother_translation([15.0, -25.0, 100.0])
            .with_xyz_euler_deg([20.0, -35.0, 50.0]);
        let m = RootMatrix::from_affine(&tf);
        assert!((m.t[0] - 1.5).abs() < 1e-12);
        assert!((m.t[1] + 2.5).abs() < 1e-12);
        assert!((m.t[2] - 10.0).abs() < 1e-12);
        let back = m.to_affine().unwrap();
        let p = back.local_to_parent_origin();
        assert!((p[0] - 15.0).abs() < 1e-11);
        assert!((p[1] + 25.0).abs() < 1e-11);
        assert!((p[2] - 100.0).abs() < 1e-11);
        for i in 0..3 {
            for j in 0..3 {
                assert!((back.lin()[i][j] - tf.lin()[i][j]).abs() < 1e-11);
            }
        }
    }

    #[test]
    fn coalesces_moves_preserving_first_old_matrix() {
        let m0 = RootMatrix::from_affine(&Affine::IDENTITY);
        let m1 = RootMatrix::from_affine(&Affine::IDENTITY.with_mother_translation([10.0, 0.0, 0.0]));
        let m2 = RootMatrix::from_affine(&Affine::IDENTITY.with_mother_translation([30.0, 0.0, 0.0]));
        let file = EditFile::new(
            "geom.root",
            &[
                RootEdit::MovePlacement {
                    mother: "World".into(),
                    node: "A_1".into(),
                    copy: 1,
                    old_matrix: m0.clone(),
                    new_matrix: m1.clone(),
                },
                RootEdit::MovePlacement {
                    mother: "World".into(),
                    node: "A_1".into(),
                    copy: 1,
                    old_matrix: m1,
                    new_matrix: m2.clone(),
                },
            ],
        );
        assert_eq!(file.edits.len(), 1);
        let json = file.to_json_pretty().unwrap();
        let parsed = EditFile::from_json(&json).unwrap();
        assert_eq!(parsed, file);
        match &parsed.edits[0] {
            RootEdit::MovePlacement {
                old_matrix,
                new_matrix,
                ..
            } => {
                assert_eq!(old_matrix, &m0);
                assert_eq!(new_matrix, &m2);
            }
            _ => panic!("expected MovePlacement"),
        }
    }
}
