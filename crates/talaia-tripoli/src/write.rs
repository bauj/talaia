//! Lossless byte-span write-back for TRIPOLI-4 `COMBI` geometry edits.
//!
//! Edits are applied directly to exact `(file_id, byte_range)` spans tracked by
//! [`crate::lexer::SourceMap`] so comments (`/* */`, `//`, `COMMENT..COMMENT`),
//! French/English keywords, formatting, and unrelated simulation blocks (`SOURCES`,
//! `SCORE`, `COMPOSITION`, etc.) remain byte-for-byte identical.

use std::collections::{BTreeMap, HashMap, HashSet};
use std::f64::consts::PI;
use std::ops::Range;
use std::path::{Path, PathBuf};

use talaia::solid::Solid;
use talaia::vec3::{Vec3, add, norm, normalize, scale, sub};
use talaia::Affine;

use crate::lexer::{SourceMap, Span, tokenize_with_includes};
use crate::model::*;
use crate::parser::parse_tokens;

const MM_TO_CM: f64 = 0.1;
const EPS: f64 = 1e-9;

/// One geometry edit to write back into a TRIPOLI-4 input deck.
#[derive(Clone, Debug)]
pub enum TripoliEdit {
    /// Set the transform of a top-level placement (in mm, mother → daughter).
    SetPlacement {
        mother: String,
        copy_number: i64,
        transform: Affine,
    },
    /// Set the parameters of a `COMBI` primitive solid (in mm / rad).
    SetSolid {
        solid: String,
        value: Solid,
    },
    /// Lattice/shared-volume unsharing (unsupported in TRIPOLI-4; refused with a clear error).
    MakeUnique,
}

/// One modified source file produced by [`apply_edits`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PatchedFile {
    pub file_id: usize,
    pub path: Option<PathBuf>,
    pub text: String,
}

/// Result of applying [`TripoliEdit`]s to a TRIPOLI-4 [`SourceMap`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PatchedDeck {
    /// Every file in the [`SourceMap`] that was modified by the edits.
    pub modified_files: Vec<PatchedFile>,
    /// Patched (or unchanged) text of the root file (`file_id == 0`).
    pub root_text: String,
}

/// Apply `edits` to an in-memory TRIPOLI-4 deck string (single file, no `FILE` includes).
pub fn apply_edits_str(src: &str, edits: &[TripoliEdit]) -> Result<String, String> {
    if edits.is_empty() {
        return Ok(src.to_string());
    }
    let source_map = SourceMap::from_str_source(src);
    let toks = crate::lexer::tokenize_file(src, 0)?;
    let doc = parse_tokens(&toks, None)?;
    let patched = apply_edits(&source_map, &doc, edits)?;
    Ok(patched.root_text)
}

/// Load `path` (with any `FILE` includes) and apply `edits` in memory, returning patched file
/// contents without writing to disk.
pub fn apply_edits_file(path: &Path, edits: &[TripoliEdit]) -> Result<PatchedDeck, String> {
    let (source_map, toks) = tokenize_with_includes(path)?;
    let doc = parse_tokens(&toks, path.parent())?;
    apply_edits(&source_map, &doc, edits)
}

/// Atomically write every modified file in `patched` back to disk in place (`Save`).
/// Returns the list of written file paths.
pub fn save_in_place(patched: &PatchedDeck, root_path: &Path) -> Result<Vec<PathBuf>, String> {
    let mut written = Vec::with_capacity(patched.modified_files.len());
    for mf in &patched.modified_files {
        let target = mf
            .path
            .as_deref()
            .unwrap_or(root_path);
        write_atomic(target, &mf.text)?;
        written.push(target.to_path_buf());
    }
    if written.is_empty() {
        // No edits modified any bytes; nothing to rewrite, but report root_path.
        written.push(root_path.to_path_buf());
    }
    Ok(written)
}

/// Atomically write the patched root deck to `dest` (`Save As`).
/// Refuses with a clear error if any included file (`file_id != 0`) was modified.
pub fn save_as(patched: &PatchedDeck, dest: &Path) -> Result<(), String> {
    let inc_paths: Vec<String> = patched
        .modified_files
        .iter()
        .filter(|mf| mf.file_id != 0)
        .map(|mf| {
            mf.path
                .as_ref()
                .map_or_else(|| format!("file#{}", mf.file_id), |p| p.display().to_string())
        })
        .collect();
    if !inc_paths.is_empty() {
        return Err(format!(
            "cannot Save As: edits modify included FILE(s) ({}); use Save to patch them in place",
            inc_paths.join(", ")
        ));
    }
    write_atomic(dest, &patched.root_text)
}

/// Atomically write `content` to `path` via a sibling temporary file + rename.
pub fn write_atomic(path: &Path, content: &str) -> Result<(), String> {
    let parent = path.parent().unwrap_or_else(|| Path::new("."));
    let stem = path
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or("tripoli");
    let pid = std::process::id();
    let tmp = parent.join(format!(".{stem}.{pid}.tmp"));
    std::fs::write(&tmp, content).map_err(|e| format!("{}: {e}", tmp.display()))?;
    std::fs::rename(&tmp, path).map_err(|e| {
        let _ = std::fs::remove_file(&tmp);
        format!("{}: {e}", path.display())
    })
}

/// Core byte-span patcher operating on a parsed [`Document`] and its [`SourceMap`].
pub fn apply_edits(
    source_map: &SourceMap,
    doc: &Document,
    edits: &[TripoliEdit],
) -> Result<PatchedDeck, String> {
    if edits.is_empty() {
        let root_text = source_map
            .files
            .first()
            .map_or_else(String::new, |f| f.text.clone());
        return Ok(PatchedDeck {
            modified_files: Vec::new(),
            root_text,
        });
    }

    let coalesced = coalesce_edits(edits)?;
    let vol_by_id: HashMap<i64, &Volume> = doc.volumes.iter().map(|v| (v.id, v)).collect();
    let copy_lookup = build_copy_lookup(doc);

    // Count how many COMBI volumes currently reference each TYPE id.
    let mut type_ref_counts: BTreeMap<i64, usize> = BTreeMap::new();
    for v in &doc.volumes {
        if let VolumeBody::Combi { type_id, .. } = v.body {
            *type_ref_counts.entry(type_id).or_insert(0) += 1;
        }
    }
    let mut max_type_id = doc.types.keys().copied().max().unwrap_or(0);

    // Per-file byte patches: file_id -> Vec<(range, replacement)>.
    let mut patches_by_file: BTreeMap<usize, Vec<(Range<usize>, String)>> = BTreeMap::new();

    // Track world-space center shifts (in cm) for each COMBI volume (from SetPlacement
    // and/or CONE apex compensation) so V_ORIGIN children can be counter-shifted accurately.
    let mut world_center_deltas: BTreeMap<i64, Vec3> = BTreeMap::new();
    let mut copy_deltas: BTreeMap<(usize, usize), Vec3> = BTreeMap::new();

    for edit in &coalesced {
        match edit {
            TripoliEdit::MakeUnique => {
                return Err(
                    "cannot save MakeUnique edits in TRIPOLI-4 (lattice cell unsharing is not supported)"
                        .into(),
                );
            }
            TripoliEdit::SetSolid { solid, value } => {
                let vol_id = parse_combi_prim_vol_id(solid)?;
                if let Some(cl) = copy_lookup.get(&vol_id) {
                    let src = match *cl {
                        CopyEntry::Root { source_vol, .. }
                        | CopyEntry::Daughter { source_vol, .. } => source_vol,
                    };
                    return Err(format!(
                        "cannot edit solid of COPY-generated VOLU {vol_id}; edit source VOLU {src} instead"
                    ));
                }
                let vol = vol_by_id.get(&vol_id).ok_or_else(|| {
                    format!("unknown TRIPOLI-4 VOLU {vol_id} referenced by solid '{solid}'")
                })?;
                let (type_id, old_cone_height) = match vol.body {
                    VolumeBody::Combi {
                        type_id,
                        cone_height,
                        ..
                    } => (type_id, cone_height),
                    VolumeBody::Equa { .. } => {
                        return Err(format!(
                            "cannot edit EQUA volume VOLU {vol_id} (EQUA write-back is not supported yet)"
                        ));
                    }
                    VolumeBody::Rotation { .. } => {
                        return Err(format!("cannot edit ROTATION volume VOLU {vol_id}"));
                    }
                    VolumeBody::Lattice { .. } => {
                        return Err(format!("cannot edit lattice VOLU {vol_id}"));
                    }
                    VolumeBody::CellReplace { .. } | VolumeBody::LowerCell { .. } => {
                        return Err(format!("cannot edit lattice cell VOLU {vol_id}"));
                    }
                };
                let vspans = vol.combi_spans.as_ref().ok_or_else(|| {
                    format!("VOLU {vol_id} is missing source spans for write-back")
                })?;
                let st = doc.types.get(&type_id).ok_or_else(|| {
                    format!("VOLU {vol_id} references undefined TYPE {type_id}")
                })?;

                let type_patch = compute_type_patch(st, old_cone_height, value)?;

                // Clone-on-write when TYPE is shared by more than one VOLU.
                let ref_count = type_ref_counts.get(&type_id).copied().unwrap_or(0);
                if ref_count > 1 {
                    max_type_id += 1;
                    let new_tid = max_type_id;
                    *type_ref_counts.entry(type_id).or_insert(0) -= 1;

                    let cloned_decl =
                        build_cloned_type_decl(source_map, st, new_tid, &type_patch.param_updates)?;
                    let decl_file = st.spans.decl.file_id;
                    let decl_start = st.spans.decl.range.start;
                    let decl_end =
                        line_comment_end(&source_map.file(decl_file).text, st.spans.decl.range.end);
                    let indent = line_indent(&source_map.file(decl_file).text, decl_start);

                    patches_by_file.entry(decl_file).or_default().push((
                        decl_end..decl_end,
                        format!("\n{indent}{cloned_decl}"),
                    ));
                    patches_by_file
                        .entry(vspans.type_id.file_id)
                        .or_default()
                        .push((vspans.type_id.range.clone(), new_tid.to_string()));
                } else {
                    for &(idx, val) in &type_patch.param_updates {
                        let sp = st.spans.params.get(idx).ok_or_else(|| {
                            format!("TYPE {type_id} missing parameter span at index {idx}")
                        })?;
                        patches_by_file
                            .entry(sp.file_id)
                            .or_default()
                            .push((sp.range.clone(), format_num(val)));
                    }
                }

                if let Some((new_h_cm, apex_shift_cm)) = type_patch.cone_update {
                    let h_span = vspans.cone_height.as_ref().ok_or_else(|| {
                        format!("VOLU {vol_id} CONE is missing height span")
                    })?;
                    patches_by_file
                        .entry(h_span.file_id)
                        .or_default()
                        .push((h_span.range.clone(), format_num(new_h_cm)));
                    if !is_zero_vec(apex_shift_cm) {
                        let entry = world_center_deltas.entry(vol_id).or_insert([0.0; 3]);
                        *entry = add(*entry, apex_shift_cm);
                    }
                }
            }
            TripoliEdit::SetPlacement {
                mother,
                copy_number,
                transform,
            } => {
                if mother != "World" {
                    return Err(format!(
                        "cannot save placement edit inside non-World mother '{mother}' (lattice cells and mother daughters are not individually editable in TRIPOLI-4)"
                    ));
                }
                if !is_identity_linear(transform.lin()) {
                    return Err(format!(
                        "cannot save rotation on TRIPOLI-4 VOLU {copy_number}: COMBI volumes only support pure translations"
                    ));
                }
                let delta_mm = transform.local_to_parent_origin();
                let delta_cm = scale(delta_mm, MM_TO_CM);

                if let Some(vol) = vol_by_id.get(copy_number) {
                    match vol.body {
                        VolumeBody::Combi { .. } => {
                            let entry = world_center_deltas.entry(*copy_number).or_insert([0.0; 3]);
                            *entry = add(*entry, delta_cm);
                        }
                        VolumeBody::Equa { .. } => {
                            return Err(format!(
                                "cannot move EQUA volume VOLU {copy_number} (EQUA write-back is not supported yet)"
                            ));
                        }
                        VolumeBody::Rotation { .. } => {
                            return Err(format!(
                                "cannot move ROTATION volume VOLU {copy_number}"
                            ));
                        }
                        VolumeBody::Lattice { .. } => {
                            return Err(format!("cannot move lattice VOLU {copy_number}"));
                        }
                        VolumeBody::CellReplace { .. } => {
                            return Err(format!(
                                "cannot move CELL replacement VOLU {copy_number}"
                            ));
                        }
                        VolumeBody::LowerCell { .. } => {
                            return Err(format!(
                                "cannot move LOWER_CELL volume VOLU {copy_number}"
                            ));
                        }
                    }
                } else if let Some(cl) = copy_lookup.get(copy_number) {
                    match *cl {
                        CopyEntry::Root {
                            copy_idx,
                            target_idx,
                            ..
                        } => {
                            let entry =
                                copy_deltas.entry((copy_idx, target_idx)).or_insert([0.0; 3]);
                            *entry = add(*entry, delta_cm);
                        }
                        CopyEntry::Daughter {
                            orig_id,
                            source_vol,
                            root_id,
                        } => {
                            return Err(format!(
                                "cannot move non-root COPY daughter VOLU {copy_number} (copied from VOLU {orig_id} via COPY {source_vol}; move COPY root VOLU {root_id} instead)"
                            ));
                        }
                    }
                } else {
                    return Err(format!("unknown TRIPOLI-4 volume ID {copy_number}"));
                }
            }
        }
    }

    // Compute written center deltas, counter-shifting any COMBI volume whose V_ORIGIN
    // parent moved in world space so children stay visually where they were.
    let mut written_center_deltas = world_center_deltas.clone();
    for vol in &doc.volumes {
        if let VolumeBody::Combi {
            origin_ref: OriginRef::Volume(parent_id),
            ..
        } = vol.body
            && let Some(&parent_world_delta) = world_center_deltas.get(&parent_id)
            && !is_zero_vec(parent_world_delta)
        {
            let entry = written_center_deltas.entry(vol.id).or_insert([0.0; 3]);
            *entry = sub(*entry, parent_world_delta);
        }
    }

    // Emit center patches for COMBI volumes.
    for (vol_id, delta_cm) in written_center_deltas {
        if is_zero_vec(delta_cm) {
            continue;
        }
        let vol = vol_by_id[&vol_id];
        let VolumeBody::Combi { center, .. } = vol.body else {
            continue;
        };
        let vspans = vol.combi_spans.as_ref().ok_or_else(|| {
            format!("VOLU {vol_id} is missing source spans for center write-back")
        })?;
        let new_center = add(center, delta_cm);
        if let Some(cspans) = &vspans.center {
            for (sp, &val) in cspans.iter().zip(&new_center) {
                patches_by_file
                    .entry(sp.file_id)
                    .or_default()
                    .push((sp.range.clone(), format_num(val)));
            }
        } else {
            // Shorthand `VOLU id COMBI tid ENDV`: insert coordinates right after `tid`.
            let ins = format!(
                " {} {} {}",
                format_num(new_center[0]),
                format_num(new_center[1]),
                format_num(new_center[2]),
            );
            patches_by_file
                .entry(vspans.center_insert.file_id)
                .or_default()
                .push((vspans.center_insert.range.clone(), ins));
        }
    }

    // Emit center patches for COPY root targets.
    for ((copy_idx, target_idx), delta_cm) in copy_deltas {
        if is_zero_vec(delta_cm) {
            continue;
        }
        let target = &doc.copies[copy_idx].copies[target_idx];
        let new_center = add(target.center, delta_cm);
        for (sp, &val) in target.center_spans.iter().zip(&new_center) {
            patches_by_file
                .entry(sp.file_id)
                .or_default()
                .push((sp.range.clone(), format_num(val)));
        }
    }

    // Apply collected patches per file.
    let mut modified_files = Vec::new();
    let mut root_text = None;
    for (file_id, patches) in patches_by_file {
        if patches.is_empty() {
            continue;
        }
        let sf = source_map.file(file_id);
        let patched = apply_patches(&sf.text, patches);
        if file_id == 0 {
            root_text = Some(patched.clone());
        }
        modified_files.push(PatchedFile {
            file_id,
            path: sf.path.clone(),
            text: patched,
        });
    }

    let root_text = root_text.unwrap_or_else(|| {
        source_map
            .files
            .first()
            .map_or_else(String::new, |f| f.text.clone())
    });

    Ok(PatchedDeck {
        modified_files,
        root_text,
    })
}

/// Collapse duplicate `SetPlacement` or `SetSolid` edits targeting the same item, keeping
/// the last value. Rejects `MakeUnique` immediately.
fn coalesce_edits(edits: &[TripoliEdit]) -> Result<Vec<TripoliEdit>, String> {
    let mut out: Vec<TripoliEdit> = Vec::with_capacity(edits.len());
    for edit in edits {
        match edit {
            TripoliEdit::MakeUnique => {
                return Err(
                    "cannot save MakeUnique edits in TRIPOLI-4 (lattice cell unsharing is not supported)"
                        .into(),
                );
            }
            TripoliEdit::SetPlacement {
                mother,
                copy_number,
                transform,
            } => {
                if let Some(existing) = out.iter_mut().find(|e| {
                    matches!(
                        e,
                        TripoliEdit::SetPlacement {
                            mother: m,
                            copy_number: cn,
                            ..
                        } if m == mother && cn == copy_number
                    )
                }) {
                    *existing = TripoliEdit::SetPlacement {
                        mother: mother.clone(),
                        copy_number: *copy_number,
                        transform: *transform,
                    };
                } else {
                    out.push(edit.clone());
                }
            }
            TripoliEdit::SetSolid { solid, value } => {
                if let Some(existing) = out
                    .iter_mut()
                    .find(|e| matches!(e, TripoliEdit::SetSolid { solid: s, .. } if s == solid))
                {
                    *existing = TripoliEdit::SetSolid {
                        solid: solid.clone(),
                        value: value.clone(),
                    };
                } else {
                    out.push(edit.clone());
                }
            }
        }
    }
    Ok(out)
}

#[derive(Clone, Copy, Debug)]
enum CopyEntry {
    Root {
        copy_idx: usize,
        target_idx: usize,
        source_vol: i64,
    },
    Daughter {
        orig_id: i64,
        source_vol: i64,
        root_id: i64,
    },
}

fn build_copy_lookup(doc: &Document) -> HashMap<i64, CopyEntry> {
    let mut map = HashMap::new();
    for (copy_idx, copy) in doc.copies.iter().enumerate() {
        let mut group_set: HashSet<i64> = [copy.source_vol].into_iter().collect();
        let mut changed = true;
        while changed {
            changed = false;
            for v in &doc.volumes {
                if !group_set.contains(&v.id) && v.smash.iter().any(|t| group_set.contains(t)) {
                    group_set.insert(v.id);
                    changed = true;
                }
            }
        }
        for (target_idx, target) in copy.copies.iter().enumerate() {
            let root_id = copy.source_vol + target.increment;
            map.insert(
                root_id,
                CopyEntry::Root {
                    copy_idx,
                    target_idx,
                    source_vol: copy.source_vol,
                },
            );
            for &orig_id in &group_set {
                if orig_id == copy.source_vol {
                    continue;
                }
                map.insert(
                    orig_id + target.increment,
                    CopyEntry::Daughter {
                        orig_id,
                        source_vol: copy.source_vol,
                        root_id,
                    },
                );
            }
        }
    }
    map
}

/// Extract the TRIPOLI-4 `VOLU` ID from a `COMBI` primitive solid name (`V<id>_prim_<n>`).
fn parse_combi_prim_vol_id(solid: &str) -> Result<i64, String> {
    if let Some(rest) = solid.strip_prefix('V')
        && let Some((id_str, suffix)) = rest.split_once("_prim_")
        && !suffix.is_empty()
        && suffix.bytes().all(|b| b.is_ascii_digit())
        && let Ok(vol_id) = id_str.parse::<i64>()
    {
        return Ok(vol_id);
    }
    if solid.ends_with("_equa") || solid.ends_with("_combi") {
        return Err(format!(
            "cannot edit EQUA/SURF solid '{solid}' (EQUA write-back is not supported yet)"
        ));
    }
    if solid.ends_with("_para") {
        return Err(format!(
            "cannot edit PARALLELEPIPEDE solid '{solid}' in TRIPOLI-4"
        ));
    }
    if solid.ends_with("_base")
        || solid.ends_with("_rot")
        || solid.ends_with("_cell")
        || solid.ends_with("_lowercell")
        || solid.contains("_inte_")
        || solid.contains("_union_")
        || solid.contains("_vminus_")
        || solid.contains("_smashed_by_")
        || solid.contains("_minus_L")
    {
        return Err(format!(
            "cannot edit boolean or transformed wrapper solid '{solid}' in TRIPOLI-4 (no per-operand transforms)"
        ));
    }
    Err(format!(
        "cannot map solid '{solid}' to an editable TRIPOLI-4 COMBI primitive"
    ))
}

struct TypePatch {
    /// `(param_index, new_value_in_t4_units)` for `st.spans.params`.
    param_updates: Vec<(usize, f64)>,
    /// For `CONE`: `(new_cone_height_cm, apex_shift_cm_to_keep_midpoint_consistent)`.
    cone_update: Option<(f64, Vec3)>,
}

fn compute_type_patch(
    st: &ShapeType,
    old_cone_height: Option<f64>,
    value: &Solid,
) -> Result<TypePatch, String> {
    match (&st.kind, value) {
        (
            ShapeTypeKind::Sphere { .. },
            Solid::Sphere {
                rmin,
                rmax,
                phi,
                theta_start,
                theta_delta,
            },
        ) => {
            if rmin.abs() > EPS {
                return Err(format!(
                    "TYPE {} SPHERE does not support inner radius (rmin = {rmin} > 0)",
                    st.id
                ));
            }
            if !phi.is_full() {
                return Err(format!(
                    "TYPE {} SPHERE does not support partial phi sector",
                    st.id
                ));
            }
            if theta_start.abs() > EPS || (theta_delta - PI).abs() > 1e-6 {
                return Err(format!(
                    "TYPE {} SPHERE does not support partial theta sector",
                    st.id
                ));
            }
            if *rmax <= 0.0 {
                return Err(format!("TYPE {} SPHERE radius must be positive", st.id));
            }
            Ok(TypePatch {
                param_updates: vec![(0, rmax * MM_TO_CM)],
                cone_update: None,
            })
        }
        (ShapeTypeKind::Box { .. }, Solid::Box { dx, dy, dz }) => {
            if *dx <= 0.0 || *dy <= 0.0 || *dz <= 0.0 {
                return Err(format!(
                    "TYPE {} BOX dimensions must be positive",
                    st.id
                ));
            }
            Ok(TypePatch {
                param_updates: vec![
                    (0, 2.0 * dx * MM_TO_CM),
                    (1, 2.0 * dy * MM_TO_CM),
                    (2, 2.0 * dz * MM_TO_CM),
                ],
                cone_update: None,
            })
        }
        (
            ShapeTypeKind::CylAxis { .. } | ShapeTypeKind::Cyl { .. },
            Solid::Tube {
                rmin,
                rmax,
                dz,
                phi,
            },
        ) => {
            if rmin.abs() > EPS {
                return Err(format!(
                    "TYPE {} CYL does not support hollow tubes (rmin = {rmin} > 0)",
                    st.id
                ));
            }
            if !phi.is_full() {
                return Err(format!(
                    "TYPE {} CYL does not support partial phi sector",
                    st.id
                ));
            }
            if *rmax <= 0.0 || *dz <= 0.0 {
                return Err(format!(
                    "TYPE {} CYL radius and height must be positive",
                    st.id
                ));
            }
            let h_param = match st.spans.syntax {
                TypeSyntax::CylinderFullHeight => 2.0 * dz * MM_TO_CM,
                _ => dz * MM_TO_CM,
            };
            Ok(TypePatch {
                param_updates: vec![(0, rmax * MM_TO_CM), (1, h_param)],
                cone_update: None,
            })
        }
        (
            ShapeTypeKind::Torus { .. },
            Solid::Torus {
                rmin,
                rmax,
                rtor,
                phi,
            },
        ) => {
            if rmin.abs() > EPS {
                return Err(format!(
                    "TYPE {} TORUS does not support hollow torus (rmin = {rmin} > 0)",
                    st.id
                ));
            }
            if !phi.is_full() {
                return Err(format!(
                    "TYPE {} TORUS does not support partial phi sector",
                    st.id
                ));
            }
            if *rtor <= 0.0 || *rmax <= 0.0 {
                return Err(format!(
                    "TYPE {} TORUS radii must be positive",
                    st.id
                ));
            }
            // `TORUS ax ay az r_major r_minor`: indices 3 and 4.
            Ok(TypePatch {
                param_updates: vec![(3, rtor * MM_TO_CM), (4, rmax * MM_TO_CM)],
                cone_update: None,
            })
        }
        (
            ShapeTypeKind::Hexa { .. },
            Solid::Polyhedra { phi, sides, planes },
        ) => {
            if *sides != 6 {
                return Err(format!(
                    "TYPE {} HEXA requires sides == 6 (got {sides})",
                    st.id
                ));
            }
            if !phi.is_full() {
                return Err(format!(
                    "TYPE {} HEXA does not support partial phi sector",
                    st.id
                ));
            }
            if planes.len() != 2 {
                return Err(format!(
                    "TYPE {} HEXA requires 2 Z-planes (got {})",
                    st.id,
                    planes.len()
                ));
            }
            if planes[0].rmin.abs() > EPS || planes[1].rmin.abs() > EPS {
                return Err(format!(
                    "TYPE {} HEXA does not support inner radius (rmin > 0)",
                    st.id
                ));
            }
            if (planes[0].rmax - planes[1].rmax).abs() > 1e-6 {
                return Err(format!(
                    "TYPE {} HEXA requires constant radius across Z-planes",
                    st.id
                ));
            }
            if (planes[0].z + planes[1].z).abs() > 1e-6 {
                return Err(format!(
                    "TYPE {} HEXA requires symmetric Z-planes",
                    st.id
                ));
            }
            let apothem_cm = planes[0].rmax * MM_TO_CM;
            let height_cm = (planes[1].z - planes[0].z).abs() * MM_TO_CM;
            if apothem_cm <= 0.0 || height_cm <= 0.0 {
                return Err(format!(
                    "TYPE {} HEXA dimensions must be positive",
                    st.id
                ));
            }
            let r_param = match st.spans.syntax {
                TypeSyntax::HexaApothem => apothem_cm,
                _ => 2.0 * apothem_cm,
            };
            Ok(TypePatch {
                param_updates: vec![(0, r_param), (1, height_cm)],
                cone_update: None,
            })
        }
        (
            ShapeTypeKind::Cone { axis, .. },
            Solid::Cone {
                rmin1,
                rmax1,
                rmin2,
                rmax2,
                dz,
                phi,
            },
        ) => {
            if rmin1.abs() > EPS || rmin2.abs() > EPS {
                return Err(format!(
                    "TYPE {} CONE does not support inner radius (rmin > 0)",
                    st.id
                ));
            }
            if rmax1.abs() > EPS {
                return Err(format!(
                    "TYPE {} CONE does not support truncated cones (rmax1 = {rmax1} > 0)",
                    st.id
                ));
            }
            if !phi.is_full() {
                return Err(format!(
                    "TYPE {} CONE does not support partial phi sector",
                    st.id
                ));
            }
            let h_mm = 2.0 * dz;
            if h_mm <= 0.0 || *rmax2 <= 0.0 {
                return Err(format!(
                    "TYPE {} CONE height and base radius must be positive",
                    st.id
                ));
            }
            if norm(*axis) <= EPS {
                return Err(format!("TYPE {} CONE has zero axis", st.id));
            }
            let new_h_cm = h_mm * MM_TO_CM;
            let theta_deg = (rmax2 / h_mm).atan().to_degrees();
            // `build.rs` centers `Solid::Cone` at `apex + 0.5 * h * u`. If height changed
            // without a compensating placement move, shift the apex by `0.5 * (old_h - new_h) * u`
            // so the reloaded midpoint matches what the viewer displays.
            let old_h_cm = old_cone_height.unwrap_or(new_h_cm);
            let apex_shift_cm = scale(normalize(*axis), 0.5 * (old_h_cm - new_h_cm));
            Ok(TypePatch {
                param_updates: vec![(0, theta_deg)],
                cone_update: Some((new_h_cm, apex_shift_cm)),
            })
        }
        (ShapeTypeKind::Parallelepiped { .. }, _) => Err(format!(
            "TYPE {} PARALLELEPIPEDE editing is not supported",
            st.id
        )),
        (ShapeTypeKind::CombiSurfs(_), _) => Err(format!(
            "TYPE {} COMBI surface-list editing is not supported",
            st.id
        )),
        _ => Err(format!(
            "solid kind mismatch while patching TRIPOLI-4 TYPE {}",
            st.id
        )),
    }
}

fn build_cloned_type_decl(
    source_map: &SourceMap,
    st: &ShapeType,
    new_tid: i64,
    param_updates: &[(usize, f64)],
) -> Result<String, String> {
    let decl_file = st.spans.decl.file_id;
    let base = st.spans.decl.range.start;
    let check_span = |sp: &Span, label: &str| -> Result<Range<usize>, String> {
        if sp.file_id != decl_file
            || sp.range.start < base
            || sp.range.end > st.spans.decl.range.end
        {
            return Err(format!(
                "TYPE {} {label} spans across FILE boundaries and cannot be cloned",
                st.id
            ));
        }
        Ok((sp.range.start - base)..(sp.range.end - base))
    };

    let mut local_patches = Vec::with_capacity(1 + param_updates.len());
    local_patches.push((check_span(&st.spans.id, "id")?, new_tid.to_string()));
    for &(idx, val) in param_updates {
        let sp = st.spans.params.get(idx).ok_or_else(|| {
            format!("TYPE {} missing parameter span at index {idx}", st.id)
        })?;
        local_patches.push((check_span(sp, "param")?, format_num(val)));
    }
    Ok(apply_patches(source_map.slice(&st.spans.decl), local_patches))
}

fn is_identity_linear(lin: &[Vec3; 3]) -> bool {
    for (i, row) in lin.iter().enumerate() {
        for (j, &v) in row.iter().enumerate() {
            let target = if i == j { 1.0 } else { 0.0 };
            if (v - target).abs() > EPS {
                return false;
            }
        }
    }
    true
}

fn is_zero_vec(v: Vec3) -> bool {
    v[0].abs() <= 1e-12 && v[1].abs() <= 1e-12 && v[2].abs() <= 1e-12
}

/// Replace non-overlapping byte spans in `src` (applied from right to left).
fn apply_patches(src: &str, mut patches: Vec<(Range<usize>, String)>) -> String {
    patches.sort_by(|a, b| b.0.start.cmp(&a.0.start).then(b.0.end.cmp(&a.0.end)));
    let mut out = src.to_string();
    for (span, repl) in patches {
        out.replace_range(span, &repl);
    }
    out
}

/// Advance `offset` past trailing horizontal whitespace and an optional inline comment
/// (`// ...` or single-line `/* ... */`) up to `\n`, so an inserted line does not split
/// an inline comment off the original declaration.
fn line_comment_end(src: &str, offset: usize) -> usize {
    let rest = &src[offset..];
    let line_len = rest.find('\n').unwrap_or(rest.len());
    let tail = &rest[..line_len];
    let trimmed = tail.trim();
    if trimmed.is_empty()
        || trimmed.starts_with("//")
        || (trimmed.starts_with("/*") && trimmed.ends_with("*/"))
    {
        offset + line_len
    } else {
        offset
    }
}

/// Leading horizontal whitespace on the line containing `offset`.
fn line_indent(src: &str, offset: usize) -> &str {
    let line_start = src[..offset].rfind('\n').map_or(0, |i| i + 1);
    let rest = &src[line_start..offset];
    let n = rest
        .bytes()
        .take_while(|&b| b == b' ' || b == b'\t')
        .count();
    &rest[..n]
}

fn format_num(v: f64) -> String {
    if v.abs() < 1e-12 {
        return "0".to_string();
    }
    let s = format!("{v:.12}");
    let trimmed = s.trim_end_matches('0').trim_end_matches('.');
    if trimmed == "-0" || trimmed.is_empty() {
        "0".to_string()
    } else {
        trimmed.to_string()
    }
}
