//! Portable ROOT placement edit list (`.edits.json`, design.md §8.6;
//! `docs/superpowers/specs/2026-12-26-placement-writeback-design.md`).
//!
//! Written by the viewer when saving edits to a ROOT geometry; replayed onto the
//! original `.root` file by `tools/root-export/apply.py`.

use serde::{Deserialize, Serialize};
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

/// One geometry edit in a `.edits.json` file.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum RootEdit {
    MakeUnique {
        steps: Vec<UniqueStep>,
        cloned: Vec<ClonedVolume>,
    },
    MovePlacement {
        mother: String,
        node: String,
        copy: i64,
        old_matrix: RootMatrix,
        new_matrix: RootMatrix,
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
