//! Lossless GDML write-back for placement edits and `MakeUnique` (design.md §8.6;
//! `docs/superpowers/specs/2026-12-26-placement-writeback-design.md`).
//!
//! Edits are applied directly to byte spans in the original GDML XML text so comments,
//! formatting, `<define>` entries, and all untouched elements stay byte-for-byte
//! identical.

use std::ops::Range;

use talaia::{Affine, Vec3};

use crate::eval::{self, Dim};
use crate::xml::{self, Element};

/// One geometry edit to write back into a GDML source string.
#[derive(Clone, Debug)]
pub enum GdmlEdit {
    /// Clone a chain of volumes along a placement path so the final placement's mother is
    /// placed once.
    MakeUnique {
        /// `(mother_volume_name, physvol_index_in_mother)` for each step from the first
        /// non-cloned ancestor down to the cloned mother's parent.
        /// `steps.len() == cloned.len()`.
        steps: Vec<(String, usize)>,
        /// `(original_volume_name, new_volume_name)` in top-to-bottom order.
        cloned: Vec<(String, String)>,
    },
    /// Set the transform of a `<physvol>` (identified by its mother volume name and
    /// 0-based index among that mother's `<physvol>` children).
    SetPlacement {
        mother: String,
        physvol_index: usize,
        /// New engine transform (mother → daughter), in mm.
        transform: Affine,
    },
}

/// Apply `edits` to GDML XML `src` without touching unrelated bytes.
pub fn apply_edits(src: &str, edits: &[GdmlEdit]) -> Result<String, String> {
    if edits.is_empty() {
        return Ok(src.to_string());
    }
    let coalesced = coalesce_edits(edits);
    let mut text = src.to_string();
    for edit in &coalesced {
        match edit {
            GdmlEdit::MakeUnique { steps, cloned } => {
                text = apply_make_unique(&text, steps, cloned)?;
            }
            GdmlEdit::SetPlacement {
                mother,
                physvol_index,
                transform,
            } => {
                text = apply_set_placement(&text, mother, *physvol_index, *transform)?;
            }
        }
    }
    Ok(text)
}

/// Collapse duplicate `SetPlacement` edits targeting the same `(mother, physvol_index)`
/// within each run between `MakeUnique` barriers, keeping the last transform.
fn coalesce_edits(edits: &[GdmlEdit]) -> Vec<GdmlEdit> {
    let mut out: Vec<GdmlEdit> = Vec::with_capacity(edits.len());
    for edit in edits {
        match edit {
            GdmlEdit::MakeUnique { .. } => out.push(edit.clone()),
            GdmlEdit::SetPlacement {
                mother,
                physvol_index,
                transform,
            } => {
                // Only coalesce with a SetPlacement after the last MakeUnique.
                let last_mu = out
                    .iter()
                    .rposition(|e| matches!(e, GdmlEdit::MakeUnique { .. }));
                let start = last_mu.map_or(0, |i| i + 1);
                if let Some(existing) = out[start..].iter_mut().find(|e| {
                    matches!(
                        e,
                        GdmlEdit::SetPlacement {
                            mother: m,
                            physvol_index: idx,
                            ..
                        } if m == mother && idx == physvol_index
                    )
                }) {
                    *existing = GdmlEdit::SetPlacement {
                        mother: mother.clone(),
                        physvol_index: *physvol_index,
                        transform: *transform,
                    };
                } else {
                    out.push(edit.clone());
                }
            }
        }
    }
    out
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

/// Find `<structure>` in the parsed GDML root.
fn structure<'a>(root: &'a Element<'a>) -> Result<&'a Element<'a>, String> {
    root.child("structure")
        .ok_or_else(|| "GDML document has no <structure> element".to_string())
}

/// Find `<volume name="...">` or `<assembly name="...">` inside `<structure>`.
fn find_volume<'a>(struc: &'a Element<'a>, name: &str) -> Result<&'a Element<'a>, String> {
    struc
        .children
        .iter()
        .find(|c| (c.name == "volume" || c.name == "assembly") && c.value("name") == Some(name))
        .ok_or_else(|| format!("GDML <structure> has no volume or assembly named '{name}'"))
}

/// Find the `physvol_index`-th `<physvol>` child of `vol`.
fn find_physvol<'a>(
    vol: &'a Element<'a>,
    mother: &str,
    physvol_index: usize,
) -> Result<&'a Element<'a>, String> {
    if vol
        .children
        .iter()
        .any(|c| c.name == "divisionvol" || c.name == "replicavol")
    {
        return Err(format!(
            "cannot save individual placement edits inside divided/replicated volume '{mother}'"
        ));
    }
    vol.children
        .iter()
        .filter(|c| c.name == "physvol")
        .nth(physvol_index)
        .ok_or_else(|| {
            format!("volume '{mother}' has no <physvol> at index {physvol_index}")
        })
}

fn apply_make_unique(
    src: &str,
    steps: &[(String, usize)],
    cloned: &[(String, String)],
) -> Result<String, String> {
    if cloned.is_empty() {
        return Ok(src.to_string());
    }
    if steps.len() != cloned.len() {
        return Err(format!(
            "MakeUnique steps ({}) and cloned ({}) lengths differ",
            steps.len(),
            cloned.len()
        ));
    }
    let root = xml::parse(src).map_err(|e| format!("GDML XML parse error: {}", e.message))?;
    let struc = structure(&root)?;

    let (top_mother, top_pv_idx) = &steps[0];
    let top_vol = find_volume(struc, top_mother)?;
    let top_pv = find_physvol(top_vol, top_mother, *top_pv_idx)?;
    let top_vref = top_pv
        .child("volumeref")
        .and_then(|c| c.attr("ref"))
        .ok_or_else(|| {
            format!("physvol {top_pv_idx} in '{top_mother}' has no <volumeref ref=\"...\"/>")
        })?;

    let indent = line_indent(src, top_vol.span.start);
    let mut inserted = String::new();

    // Emit cloned volumes in bottom-to-top order immediately before `top_vol` so every
    // volume is defined before any volume that references it (valid GDML order).
    for k in (0..cloned.len()).rev() {
        let (orig_name, new_name) = &cloned[k];
        let orig_vol = find_volume(struc, orig_name)?;
        let base = orig_vol.span.start;
        let orig_text = &src[orig_vol.span.clone()];

        let mut local_patches: Vec<(Range<usize>, String)> = Vec::new();
        let name_attr = orig_vol
            .attr("name")
            .ok_or_else(|| format!("volume '{orig_name}' has no name attribute"))?;
        local_patches.push((
            (name_attr.span.start - base)..(name_attr.span.end - base),
            new_name.clone(),
        ));

        if k + 1 < cloned.len() {
            let next_pv_idx = steps[k + 1].1;
            let pv = find_physvol(orig_vol, orig_name, next_pv_idx)?;
            let vref = pv
                .child("volumeref")
                .and_then(|c| c.attr("ref"))
                .ok_or_else(|| {
                    format!(
                        "physvol {next_pv_idx} in '{orig_name}' has no <volumeref ref=\"...\"/>"
                    )
                })?;
            local_patches.push((
                (vref.span.start - base)..(vref.span.end - base),
                cloned[k + 1].1.clone(),
            ));
        }

        let cloned_xml = apply_patches(orig_text, local_patches);
        inserted.push_str(&cloned_xml);
        inserted.push('\n');
        inserted.push_str(indent);
    }

    let patches = vec![
        (top_vol.span.start..top_vol.span.start, inserted),
        (top_vref.span.clone(), cloned[0].1.clone()),
    ];
    Ok(apply_patches(src, patches))
}

fn apply_set_placement(
    src: &str,
    mother: &str,
    physvol_index: usize,
    transform: Affine,
) -> Result<String, String> {
    let root = xml::parse(src).map_err(|e| format!("GDML XML parse error: {}", e.message))?;
    let struc = structure(&root)?;
    let vol = find_volume(struc, mother)?;
    let pv = find_physvol(vol, mother, physvol_index)?;

    let pos_mm = transform.local_to_parent_origin();
    let rot_deg = transform.to_xyz_euler_deg();
    let mut patches: Vec<(Range<usize>, String)> = Vec::new();
    let mut inserts: Vec<String> = Vec::new();

    let pv_indent = line_indent(src, pv.span.start);
    let child_indent = pv
        .children
        .first()
        .map(|c| line_indent(src, c.span.start).to_string())
        .unwrap_or_else(|| format!("{pv_indent}  "));

    // --- Position ---
    if let Some(pos_el) = pv.child("position") {
        let unit_name = pos_el.value("unit").unwrap_or("mm");
        let scale = eval::unit(unit_name, Dim::Length)
            .map_err(|e| format!("position unit '{unit_name}': {e}"))?;
        let vals = [pos_mm[0] / scale, pos_mm[1] / scale, pos_mm[2] / scale];
        patch_xyz_element(src, pos_el, vals, &mut patches)?;
    } else if let Some(ref_el) = pv.child("positionref") {
        let repl = format!(
            "<position x=\"{}\" y=\"{}\" z=\"{}\" unit=\"mm\"/>",
            format_num(pos_mm[0]),
            format_num(pos_mm[1]),
            format_num(pos_mm[2]),
        );
        patches.push((ref_el.span.clone(), repl));
    } else if !is_zero_vec(pos_mm) {
        inserts.push(format!(
            "<position x=\"{}\" y=\"{}\" z=\"{}\" unit=\"mm\"/>",
            format_num(pos_mm[0]),
            format_num(pos_mm[1]),
            format_num(pos_mm[2]),
        ));
    }

    // --- Rotation ---
    if let Some(rot_el) = pv.child("rotation") {
        let unit_name = rot_el.value("unit").unwrap_or("rad");
        let vals = if unit_name == "deg" || unit_name == "degree" {
            rot_deg
        } else {
            let scale = eval::unit(unit_name, Dim::Angle)
                .map_err(|e| format!("rotation unit '{unit_name}': {e}"))?;
            [
                rot_deg[0].to_radians() / scale,
                rot_deg[1].to_radians() / scale,
                rot_deg[2].to_radians() / scale,
            ]
        };
        patch_xyz_element(src, rot_el, vals, &mut patches)?;
    } else if let Some(ref_el) = pv.child("rotationref") {
        let repl = format!(
            "<rotation x=\"{}\" y=\"{}\" z=\"{}\" unit=\"deg\"/>",
            format_num(rot_deg[0]),
            format_num(rot_deg[1]),
            format_num(rot_deg[2]),
        );
        patches.push((ref_el.span.clone(), repl));
    } else if !is_zero_vec(rot_deg) {
        inserts.push(format!(
            "<rotation x=\"{}\" y=\"{}\" z=\"{}\" unit=\"deg\"/>",
            format_num(rot_deg[0]),
            format_num(rot_deg[1]),
            format_num(rot_deg[2]),
        ));
    }

    if !inserts.is_empty() {
        let pv_text = &src[pv.span.clone()];
        let close_rel = pv_text
            .rfind("</physvol>")
            .ok_or_else(|| format!("physvol {physvol_index} in '{mother}' has no </physvol>"))?;
        let close_pos = pv.span.start + close_rel;
        let line_start = src[..close_pos].rfind('\n').map_or(close_pos, |i| i + 1);
        let before_close = &src[line_start..close_pos];
        let mut snippet = String::new();
        if before_close.trim().is_empty() {
            // `</physvol>` is on its own line; insert before its indentation.
            for line in &inserts {
                snippet.push_str(&child_indent);
                snippet.push_str(line);
                snippet.push('\n');
            }
            patches.push((line_start..line_start, snippet));
        } else {
            // Single-line `<physvol>...</physvol>`.
            for line in &inserts {
                snippet.push_str(line);
            }
            patches.push((close_pos..close_pos, snippet));
        }
    }

    Ok(apply_patches(src, patches))
}

/// Patch `x`, `y`, `z` attribute values on an inline `<position>` or `<rotation>` element.
/// Missing attributes with non-zero values are inserted right before `/>` or `>`.
fn patch_xyz_element(
    src: &str,
    el: &Element<'_>,
    vals: Vec3,
    patches: &mut Vec<(Range<usize>, String)>,
) -> Result<(), String> {
    let mut missing = String::new();
    for (axis, val) in [("x", vals[0]), ("y", vals[1]), ("z", vals[2])] {
        if let Some(attr) = el.attr(axis) {
            patches.push((attr.span.clone(), format_num(val)));
        } else if val.abs() >= 1e-12 {
            missing.push_str(&format!(" {axis}=\"{}\"", format_num(val)));
        }
    }
    if !missing.is_empty() {
        let el_text = &src[el.span.clone()];
        let insert_rel = el_text
            .find("/>")
            .or_else(|| el_text.find('>'))
            .ok_or_else(|| format!("malformed <{}> element", el.name))?;
        let pos = el.span.start + insert_rel;
        patches.push((pos..pos, missing));
    }
    Ok(())
}

fn is_zero_vec(v: Vec3) -> bool {
    v[0].abs() < 1e-12 && v[1].abs() < 1e-12 && v[2].abs() < 1e-12
}

/// Format a number cleanly without trailing zeros or `-0`.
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{build, read_str};

    const SAMPLE_GDML: &str = r#"<?xml version="1.0" encoding="UTF-8"?>
<!-- header comment kept verbatim -->
<gdml>
  <define>
    <position name="p_shared" x="10" y="20" z="30" unit="mm"/>
    <rotation name="r_shared" x="0" y="0" z="45" unit="deg"/>
  </define>
  <materials>
    <material name="Air" Z="7">
      <D value="0.0012"/>
      <atom value="14.0"/>
    </material>
    <material name="Lead" Z="82">
      <D value="11.35"/>
      <atom value="207.2"/>
    </material>
  </materials>
  <solids>
    <box name="WorldBox" x="400" y="400" z="400" lunit="mm"/>
    <box name="ModBox" x="80" y="80" z="80" lunit="mm"/>
    <box name="CrysBox" x="20" y="20" z="20" lunit="mm"/>
  </solids>
  <structure>
    <volume name="Crystal">
      <materialref ref="Lead"/>
      <solidref ref="CrysBox"/>
    </volume>
    <volume name="Module">
      <materialref ref="Air"/>
      <solidref ref="ModBox"/>
      <physvol name="Crys_0">
        <volumeref ref="Crystal"/>
        <position x="1" y="2" z="3" unit="cm"/>
        <rotation x="0" y="0" z="0.5" unit="rad"/>
      </physvol>
    </volume>
    <volume name="World">
      <materialref ref="Air"/>
      <solidref ref="WorldBox"/>
      <physvol name="Mod_0">
        <volumeref ref="Module"/>
        <positionref ref="p_shared"/>
        <rotationref ref="r_shared"/>
      </physvol>
      <physvol name="Mod_1">
        <volumeref ref="Module"/>
      </physvol>
    </volume>
  </structure>
  <setup name="Default" version="1.0">
    <world ref="World"/>
  </setup>
</gdml>
"#;

    fn assert_affine_close(a: &Affine, b: &Affine) {
        let pa = a.local_to_parent_origin();
        let pb = b.local_to_parent_origin();
        for i in 0..3 {
            assert!(
                (pa[i] - pb[i]).abs() < 1e-9,
                "origin[{i}] differs: {pa:?} vs {pb:?}"
            );
        }
        for i in 0..3 {
            for j in 0..3 {
                assert!(
                    (a.lin()[i][j] - b.lin()[i][j]).abs() < 1e-9,
                    "lin[{i}][{j}] differs: {:?} vs {:?}",
                    a.lin(),
                    b.lin()
                );
            }
        }
    }

    #[test]
    fn inline_position_and_rotation_preserve_units_and_comments() {
        let target = Affine::IDENTITY
            .with_mother_translation([25.0, -15.0, 5.0])
            .with_xyz_euler_deg([15.0, -30.0, 45.0]);
        let out = apply_edits(
            SAMPLE_GDML,
            &[GdmlEdit::SetPlacement {
                mother: "Module".into(),
                physvol_index: 0,
                transform: target,
            }],
        )
        .unwrap();

        assert!(out.contains("<!-- header comment kept verbatim -->"));
        assert!(out.contains(r#"<position x="2.5" y="-1.5" z="0.5" unit="cm"/>"#));
        assert!(out.contains(r#"unit="rad"/>"#));

        let doc = read_str(&out).unwrap();
        let (g, _) = build(&doc).unwrap();
        let mod_v = g.volumes.iter().find(|v| v.name == "Module").unwrap();
        let got = g.placements[mod_v.placements.start as usize].transform;
        assert_affine_close(&got, &target);
    }

    #[test]
    fn refs_replaced_inline_leaving_define_untouched() {
        let target = Affine::IDENTITY
            .with_mother_translation([-12.5, 4.0, 0.0])
            .with_xyz_euler_deg([0.0, 20.0, -10.0]);
        let out = apply_edits(
            SAMPLE_GDML,
            &[GdmlEdit::SetPlacement {
                mother: "World".into(),
                physvol_index: 0,
                transform: target,
            }],
        )
        .unwrap();

        // <define> stayed byte-for-byte unchanged.
        assert!(out.contains(r#"<position name="p_shared" x="10" y="20" z="30" unit="mm"/>"#));
        assert!(out.contains(r#"<rotation name="r_shared" x="0" y="0" z="45" unit="deg"/>"#));
        assert!(!out.contains("<positionref"));
        assert!(!out.contains("<rotationref"));

        let doc = read_str(&out).unwrap();
        let (g, _) = build(&doc).unwrap();
        let world = &g.volumes[g.world as usize];
        let got = g.placements[world.placements.start as usize].transform;
        assert_affine_close(&got, &target);
    }

    #[test]
    fn missing_position_and_rotation_are_inserted() {
        let target = Affine::IDENTITY
            .with_mother_translation([50.0, 0.0, -25.0])
            .with_xyz_euler_deg([0.0, 0.0, 90.0]);
        let out = apply_edits(
            SAMPLE_GDML,
            &[GdmlEdit::SetPlacement {
                mother: "World".into(),
                physvol_index: 1,
                transform: target,
            }],
        )
        .unwrap();

        let doc = read_str(&out).unwrap();
        let (g, _) = build(&doc).unwrap();
        let world = &g.volumes[g.world as usize];
        let got = g.placements[(world.placements.start + 1) as usize].transform;
        assert_affine_close(&got, &target);
    }

    #[test]
    fn make_unique_clones_volume_and_moves_only_that_instance() {
        let target = Affine::IDENTITY.with_mother_translation([0.0, 18.0, 0.0]);
        let out = apply_edits(
            SAMPLE_GDML,
            &[
                GdmlEdit::MakeUnique {
                    steps: vec![("World".into(), 1)],
                    cloned: vec![("Module".into(), "Module_u1".into())],
                },
                GdmlEdit::SetPlacement {
                    mother: "Module_u1".into(),
                    physvol_index: 0,
                    transform: target,
                },
            ],
        )
        .unwrap();

        let doc = read_str(&out).unwrap();
        let (g, _) = build(&doc).unwrap();
        let orig_mod = g.volumes.iter().find(|v| v.name == "Module").unwrap();
        let cloned_mod = g.volumes.iter().find(|v| v.name == "Module_u1").unwrap();
        // Original Module untouched at (10, 20, 30) mm.
        let orig_pos = g.placements[orig_mod.placements.start as usize]
            .transform
            .local_to_parent_origin();
        assert!((orig_pos[0] - 10.0).abs() < 1e-9);
        assert!((orig_pos[1] - 20.0).abs() < 1e-9);
        assert!((orig_pos[2] - 30.0).abs() < 1e-9);
        // Cloned Module_u1 moved to (0, 18, 0) mm.
        let cloned_tf = g.placements[cloned_mod.placements.start as usize].transform;
        assert_affine_close(&cloned_tf, &target);
    }

    #[test]
    fn division_volume_returns_clear_error() {
        let div_gdml = r#"<?xml version="1.0"?>
<gdml>
  <materials><material name="Air" Z="7"><D value="0.0012"/><atom value="14"/></material></materials>
  <solids>
    <box name="B" x="100" y="100" z="100" lunit="mm"/>
    <box name="C" x="50" y="100" z="100" lunit="mm"/>
  </solids>
  <structure>
    <volume name="Cell"><materialref ref="Air"/><solidref ref="C"/></volume>
    <volume name="World">
      <materialref ref="Air"/><solidref ref="B"/>
      <divisionvol axis="kXAxis" number="2" width="50" offset="0" unit="mm">
        <volumeref ref="Cell"/>
      </divisionvol>
    </volume>
  </structure>
  <setup name="Default" version="1.0"><world ref="World"/></setup>
</gdml>"#;
        let err = apply_edits(
            div_gdml,
            &[GdmlEdit::SetPlacement {
                mother: "World".into(),
                physvol_index: 0,
                transform: Affine::IDENTITY,
            }],
        )
        .unwrap_err();
        assert!(err.contains("divided/replicated"), "err={err}");
    }
}
