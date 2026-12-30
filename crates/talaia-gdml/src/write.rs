//! Lossless GDML write-back for placement edits and `MakeUnique` (design.md §8.6;
//! `docs/superpowers/specs/2026-12-26-placement-writeback-design.md`).
//!
//! Edits are applied directly to byte spans in the original GDML XML text so comments,
//! formatting, `<define>` entries, and all untouched elements stay byte-for-byte
//! identical.

use std::ops::Range;

use talaia::solid::Solid;
use talaia::{Affine, Vec3};

use crate::eval::{self, Dim};
use crate::xml::{self, Element};

/// One geometry edit to write back into a GDML source string.
#[derive(Clone, Debug)]
pub enum GdmlEdit {
    /// Clone a chain of volumes along a placement path so the final placement's mother is
    /// placed once (or the target volume itself + its solid for solid editing).
    MakeUnique {
        /// `(mother_volume_name, physvol_index_in_mother)` for each step from the first
        /// non-cloned ancestor down to the last cloned volume's parent.
        /// `steps.len() == cloned.len()`.
        steps: Vec<(String, usize)>,
        /// `(original_volume_name, new_volume_name)` in top-to-bottom order.
        cloned: Vec<(String, String)>,
        /// `(original_solid_name, new_solid_name)` when the target volume's solid was also
        /// cloned. `target_volume` is either `cloned.last().1` or `solid_owner` when no
        /// volume was cloned.
        cloned_solid: Option<(String, String)>,
        /// Volume whose `<solidref>` should be updated to `cloned_solid.1` when `cloned`
        /// is empty (solid cloned on a volume that was already placed once).
        solid_owner: Option<String>,
    },
    /// Set the transform of a `<physvol>` (identified by its mother volume name and
    /// 0-based index among that mother's `<physvol>` children).
    SetPlacement {
        mother: String,
        physvol_index: usize,
        /// New engine transform (mother → daughter), in mm.
        transform: Affine,
    },
    /// Set the parameters of a solid in `<solids>` (identified by its `name` attribute).
    SetSolid {
        solid: String,
        value: Solid,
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
            GdmlEdit::MakeUnique {
                steps,
                cloned,
                cloned_solid,
                solid_owner,
            } => {
                text = apply_make_unique(
                    &text,
                    steps,
                    cloned,
                    cloned_solid.as_ref(),
                    solid_owner.as_deref(),
                )?;
            }
            GdmlEdit::SetPlacement {
                mother,
                physvol_index,
                transform,
            } => {
                text = apply_set_placement(&text, mother, *physvol_index, *transform)?;
            }
            GdmlEdit::SetSolid { solid, value } => {
                text = apply_set_solid(&text, solid, value)?;
            }
        }
    }
    Ok(text)
}

/// Collapse duplicate `SetPlacement` or `SetSolid` edits targeting the same item
/// within each run between `MakeUnique` barriers, keeping the last value.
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
            GdmlEdit::SetSolid { solid, value } => {
                let last_mu = out
                    .iter()
                    .rposition(|e| matches!(e, GdmlEdit::MakeUnique { .. }));
                let start = last_mu.map_or(0, |i| i + 1);
                if let Some(existing) = out[start..].iter_mut().find(|e| {
                    matches!(e, GdmlEdit::SetSolid { solid: s, .. } if s == solid)
                }) {
                    *existing = GdmlEdit::SetSolid {
                        solid: solid.clone(),
                        value: value.clone(),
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

/// Find `<solids>` in the parsed GDML root.
fn solids_el<'a>(root: &'a Element<'a>) -> Result<&'a Element<'a>, String> {
    root.child("solids")
        .ok_or_else(|| "GDML document has no <solids> element".to_string())
}

/// Find a solid element by its `name` attribute inside `<solids>`.
fn find_solid<'a>(solids: &'a Element<'a>, name: &str) -> Result<&'a Element<'a>, String> {
    solids
        .children
        .iter()
        .find(|c| c.value("name") == Some(name))
        .ok_or_else(|| format!("GDML <solids> has no solid named '{name}'"))
}

fn apply_make_unique(
    src: &str,
    steps: &[(String, usize)],
    cloned: &[(String, String)],
    cloned_solid: Option<&(String, String)>,
    solid_owner: Option<&str>,
) -> Result<String, String> {
    if cloned.is_empty() && cloned_solid.is_none() {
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
    let mut patches: Vec<(Range<usize>, String)> = Vec::new();

    // 1. If a solid was cloned, duplicate its XML element right after the original in <solids>.
    if let Some((orig_s, new_s)) = cloned_solid {
        let sol_sec = solids_el(&root)?;
        let orig_el = find_solid(sol_sec, orig_s)?;
        let base = orig_el.span.start;
        let name_attr = orig_el
            .attr("name")
            .ok_or_else(|| format!("solid '{orig_s}' has no name attribute"))?;
        let cloned_xml = apply_patches(
            &src[orig_el.span.clone()],
            vec![(
                (name_attr.span.start - base)..(name_attr.span.end - base),
                new_s.clone(),
            )],
        );
        let indent = line_indent(src, orig_el.span.start);
        patches.push((
            orig_el.span.end..orig_el.span.end,
            format!("\n{indent}{cloned_xml}"),
        ));
    }

    // 2. Clone volume chain (if any), updating the last cloned volume's <solidref> if solid was cloned.
    if !cloned.is_empty() {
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
            } else if let Some((_, new_s)) = cloned_solid {
                let sref = orig_vol
                    .child("solidref")
                    .and_then(|c| c.attr("ref"))
                    .ok_or_else(|| {
                        format!("volume '{orig_name}' has no <solidref ref=\"...\"/>")
                    })?;
                local_patches.push((
                    (sref.span.start - base)..(sref.span.end - base),
                    new_s.clone(),
                ));
            }

            let cloned_xml = apply_patches(orig_text, local_patches);
            inserted.push_str(&cloned_xml);
            inserted.push('\n');
            inserted.push_str(indent);
        }

        patches.push((top_vol.span.start..top_vol.span.start, inserted));
        patches.push((top_vref.span.clone(), cloned[0].1.clone()));
    } else if let (Some((_, new_s)), Some(owner)) = (cloned_solid, solid_owner) {
        // Solid cloned on a volume that was already placed once: update its <solidref>.
        let vol = find_volume(struc, owner)?;
        let sref = vol
            .child("solidref")
            .and_then(|c| c.attr("ref"))
            .ok_or_else(|| format!("volume '{owner}' has no <solidref ref=\"...\"/>"))?;
        patches.push((sref.span.clone(), new_s.clone()));
    }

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

/// Patch a list of `(attr_name, value, skip_if_missing_and_default)` attributes on an XML
/// element. Existing attributes are patched in place; missing attributes that are not
/// skipped are inserted right before `/>` or `>`.
fn patch_attrs(
    src: &str,
    el: &Element<'_>,
    attrs: &[(&str, f64, bool)],
    patches: &mut Vec<(Range<usize>, String)>,
) -> Result<(), String> {
    let mut missing = String::new();
    for &(name, val, skip_if_missing) in attrs {
        if let Some(attr) = el.attr(name) {
            patches.push((attr.span.clone(), format_num(val)));
        } else if !skip_if_missing {
            missing.push_str(&format!(" {name}=\"{}\"", format_num(val)));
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

fn apply_set_solid(src: &str, solid_name: &str, value: &Solid) -> Result<String, String> {
    let root = xml::parse(src).map_err(|e| format!("GDML XML parse error: {}", e.message))?;
    let sol_sec = solids_el(&root)?;
    let el = find_solid(sol_sec, solid_name)?;

    let lunit_name = el.value("lunit").unwrap_or("mm");
    let aunit_name = el.value("aunit").unwrap_or("rad");
    let lscale = eval::unit(lunit_name, Dim::Length)
        .map_err(|e| format!("solid '{solid_name}' lunit '{lunit_name}': {e}"))?;
    let ascale = eval::unit(aunit_name, Dim::Angle)
        .map_err(|e| format!("solid '{solid_name}' aunit '{aunit_name}': {e}"))?;
    let len = |mm: f64| mm / lscale;
    let ang = |rad: f64| rad / ascale;

    let mut patches: Vec<(Range<usize>, String)> = Vec::new();
    match value {
        Solid::Box { dx, dy, dz } => {
            patch_attrs(
                src,
                el,
                &[
                    ("x", len(2.0 * dx), false),
                    ("y", len(2.0 * dy), false),
                    ("z", len(2.0 * dz), false),
                ],
                &mut patches,
            )?;
        }
        Solid::Tube {
            rmin,
            rmax,
            dz,
            phi,
        } => {
            patch_attrs(
                src,
                el,
                &[
                    ("rmin", len(*rmin), *rmin == 0.0),
                    ("rmax", len(*rmax), false),
                    ("z", len(2.0 * dz), false),
                    ("startphi", ang(phi.start), phi.start.abs() < 1e-12),
                    ("deltaphi", ang(phi.delta), phi.is_full()),
                ],
                &mut patches,
            )?;
        }
        Solid::Cone {
            rmin1,
            rmax1,
            rmin2,
            rmax2,
            dz,
            phi,
        } => {
            patch_attrs(
                src,
                el,
                &[
                    ("rmin1", len(*rmin1), *rmin1 == 0.0),
                    ("rmax1", len(*rmax1), false),
                    ("rmin2", len(*rmin2), *rmin2 == 0.0),
                    ("rmax2", len(*rmax2), false),
                    ("z", len(2.0 * dz), false),
                    ("startphi", ang(phi.start), phi.start.abs() < 1e-12),
                    ("deltaphi", ang(phi.delta), phi.is_full()),
                ],
                &mut patches,
            )?;
        }
        Solid::CutTube {
            rmin,
            rmax,
            dz,
            phi,
            low,
            high,
        } => {
            patch_attrs(
                src,
                el,
                &[
                    ("rmin", len(*rmin), *rmin == 0.0),
                    ("rmax", len(*rmax), false),
                    ("z", len(2.0 * dz), false),
                    ("startphi", ang(phi.start), phi.start.abs() < 1e-12),
                    ("deltaphi", ang(phi.delta), phi.is_full()),
                    ("lowX", low[0], false),
                    ("lowY", low[1], false),
                    ("lowZ", low[2], false),
                    ("highX", high[0], false),
                    ("highY", high[1], false),
                    ("highZ", high[2], false),
                ],
                &mut patches,
            )?;
        }
        Solid::Sphere {
            rmin,
            rmax,
            phi,
            theta_start,
            theta_delta,
        } => {
            if el.name == "orb" {
                patch_attrs(src, el, &[("r", len(*rmax), false)], &mut patches)?;
            } else {
                patch_attrs(
                    src,
                    el,
                    &[
                        ("rmin", len(*rmin), *rmin == 0.0),
                        ("rmax", len(*rmax), false),
                        ("startphi", ang(phi.start), phi.start.abs() < 1e-12),
                        ("deltaphi", ang(phi.delta), phi.is_full()),
                        ("starttheta", ang(*theta_start), theta_start.abs() < 1e-12),
                        (
                            "deltatheta",
                            ang(*theta_delta),
                            (*theta_delta - std::f64::consts::PI).abs() < 1e-12,
                        ),
                    ],
                    &mut patches,
                )?;
            }
        }
        Solid::Torus {
            rmin,
            rmax,
            rtor,
            phi,
        } => {
            patch_attrs(
                src,
                el,
                &[
                    ("rmin", len(*rmin), *rmin == 0.0),
                    ("rmax", len(*rmax), false),
                    ("rtor", len(*rtor), false),
                    ("startphi", ang(phi.start), phi.start.abs() < 1e-12),
                    ("deltaphi", ang(phi.delta), phi.is_full()),
                ],
                &mut patches,
            )?;
        }
        Solid::Eltube { dx, dy, dz } => {
            patch_attrs(
                src,
                el,
                &[
                    ("dx", len(*dx), false),
                    ("dy", len(*dy), false),
                    ("dz", len(*dz), false),
                ],
                &mut patches,
            )?;
        }
        Solid::Ellipsoid {
            ax,
            by,
            cz,
            zlo,
            zhi,
        } => {
            let mut attrs = vec![
                ("ax", len(*ax), false),
                ("by", len(*by), false),
                ("cz", len(*cz), false),
            ];
            if let Some(z) = zlo {
                attrs.push(("zcut1", len(*z), false));
            }
            if let Some(z) = zhi {
                attrs.push(("zcut2", len(*z), false));
            }
            patch_attrs(src, el, &attrs, &mut patches)?;
        }
        Solid::Trd {
            dx1,
            dx2,
            dy1,
            dy2,
            dz,
        } => {
            patch_attrs(
                src,
                el,
                &[
                    ("x1", len(2.0 * dx1), false),
                    ("x2", len(2.0 * dx2), false),
                    ("y1", len(2.0 * dy1), false),
                    ("y2", len(2.0 * dy2), false),
                    ("z", len(2.0 * dz), false),
                ],
                &mut patches,
            )?;
        }
        Solid::Para {
            dx,
            dy,
            dz,
            alpha,
            theta,
            phi,
        } => {
            patch_attrs(
                src,
                el,
                &[
                    ("x", len(2.0 * dx), false),
                    ("y", len(2.0 * dy), false),
                    ("z", len(2.0 * dz), false),
                    ("alpha", ang(*alpha), false),
                    ("theta", ang(*theta), false),
                    ("phi", ang(*phi), false),
                ],
                &mut patches,
            )?;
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
            patch_attrs(
                src,
                el,
                &[
                    ("z", len(2.0 * dz), false),
                    ("theta", ang(*theta), false),
                    ("phi", ang(*phi), false),
                    ("y1", len(2.0 * dy1), false),
                    ("x1", len(2.0 * dx1), false),
                    ("x2", len(2.0 * dx2), false),
                    ("alpha1", ang(*alpha1), false),
                    ("y2", len(2.0 * dy2), false),
                    ("x3", len(2.0 * dx3), false),
                    ("x4", len(2.0 * dx4), false),
                    ("alpha2", ang(*alpha2), false),
                ],
                &mut patches,
            )?;
        }
        Solid::Arb8 { vertices, dz } => {
            let mut attrs = Vec::with_capacity(17);
            attrs.push(("dz", len(*dz), false));
            const VN: [(&str, &str); 8] = [
                ("v1x", "v1y"),
                ("v2x", "v2y"),
                ("v3x", "v3y"),
                ("v4x", "v4y"),
                ("v5x", "v5y"),
                ("v6x", "v6y"),
                ("v7x", "v7y"),
                ("v8x", "v8y"),
            ];
            for (v, &(nx, ny)) in vertices.iter().zip(&VN) {
                attrs.push((nx, len(v[0]), false));
                attrs.push((ny, len(v[1]), false));
            }
            patch_attrs(src, el, &attrs, &mut patches)?;
        }
        Solid::Hype {
            rmin,
            rmax,
            inst,
            outst,
            dz,
        } => {
            patch_attrs(
                src,
                el,
                &[
                    ("rmin", len(*rmin), *rmin == 0.0),
                    ("rmax", len(*rmax), false),
                    ("inst", ang(*inst), false),
                    ("outst", ang(*outst), false),
                    ("z", len(2.0 * dz), false),
                ],
                &mut patches,
            )?;
        }
        Solid::Paraboloid { rlo, rhi, dz } => {
            patch_attrs(
                src,
                el,
                &[
                    ("rlo", len(*rlo), false),
                    ("rhi", len(*rhi), false),
                    ("dz", len(*dz), false),
                ],
                &mut patches,
            )?;
        }
        Solid::Elcone { dx, dy, zmax, zcut } => {
            patch_attrs(
                src,
                el,
                &[
                    ("dx", *dx, false),
                    ("dy", *dy, false),
                    ("zmax", len(*zmax), false),
                    ("zcut", len(*zcut), false),
                ],
                &mut patches,
            )?;
        }
        Solid::Polycone { phi, planes } => {
            patch_attrs(
                src,
                el,
                &[
                    ("startphi", ang(phi.start), phi.start.abs() < 1e-12),
                    ("deltaphi", ang(phi.delta), phi.is_full()),
                ],
                &mut patches,
            )?;
            let zps: Vec<&Element<'_>> =
                el.children.iter().filter(|c| c.name == "zplane").collect();
            if zps.len() != planes.len() {
                return Err(format!(
                    "polycone '{solid_name}': zplane count changed ({} vs {})",
                    zps.len(),
                    planes.len()
                ));
            }
            for (zp, pl) in zps.iter().zip(planes) {
                patch_attrs(
                    src,
                    zp,
                    &[
                        ("rmin", len(pl.rmin), pl.rmin == 0.0),
                        ("rmax", len(pl.rmax), false),
                        ("z", len(pl.z), false),
                    ],
                    &mut patches,
                )?;
            }
        }
        Solid::Polyhedra { phi, sides, planes } => {
            patch_attrs(
                src,
                el,
                &[
                    ("startphi", ang(phi.start), phi.start.abs() < 1e-12),
                    ("deltaphi", ang(phi.delta), phi.is_full()),
                    ("numsides", *sides as f64, false),
                ],
                &mut patches,
            )?;
            let zps: Vec<&Element<'_>> =
                el.children.iter().filter(|c| c.name == "zplane").collect();
            if zps.len() != planes.len() {
                return Err(format!(
                    "polyhedra '{solid_name}': zplane count changed ({} vs {})",
                    zps.len(),
                    planes.len()
                ));
            }
            for (zp, pl) in zps.iter().zip(planes) {
                patch_attrs(
                    src,
                    zp,
                    &[
                        ("rmin", len(pl.rmin), pl.rmin == 0.0),
                        ("rmax", len(pl.rmax), false),
                        ("z", len(pl.z), false),
                    ],
                    &mut patches,
                )?;
            }
        }
        Solid::Xtru { polygon, sections } => {
            let verts: Vec<&Element<'_>> = el
                .children
                .iter()
                .filter(|c| c.name == "twoDimVertex")
                .collect();
            if verts.len() != polygon.len() {
                return Err(format!(
                    "xtru '{solid_name}': vertex count changed ({} vs {})",
                    verts.len(),
                    polygon.len()
                ));
            }
            for (ve, pt) in verts.iter().zip(polygon) {
                patch_attrs(
                    src,
                    ve,
                    &[("x", len(pt[0]), false), ("y", len(pt[1]), false)],
                    &mut patches,
                )?;
            }
            let secs: Vec<&Element<'_>> = el
                .children
                .iter()
                .filter(|c| c.name == "section")
                .collect();
            if secs.len() != sections.len() {
                return Err(format!(
                    "xtru '{solid_name}': section count changed ({} vs {})",
                    secs.len(),
                    sections.len()
                ));
            }
            for (se, sc) in secs.iter().zip(sections) {
                patch_attrs(
                    src,
                    se,
                    &[
                        ("zPosition", len(sc.z), false),
                        ("xOffset", len(sc.offset[0]), sc.offset[0] == 0.0),
                        ("yOffset", len(sc.offset[1]), sc.offset[1] == 0.0),
                        ("scalingFactor", sc.scale, (sc.scale - 1.0).abs() < 1e-12),
                    ],
                    &mut patches,
                )?;
            }
        }
        Solid::Boolean { ta, tb, .. } => {
            let mut inserts = Vec::new();
            patch_pos_rot_pair(
                src,
                el,
                "position",
                "positionref",
                "rotation",
                "rotationref",
                tb.local_to_parent_origin(),
                tb.to_boolean_euler_deg(),
                &mut patches,
                &mut inserts,
            )?;
            patch_pos_rot_pair(
                src,
                el,
                "firstposition",
                "firstpositionref",
                "firstrotation",
                "firstrotationref",
                ta.local_to_parent_origin(),
                ta.to_boolean_euler_deg(),
                &mut patches,
                &mut inserts,
            )?;
            if !inserts.is_empty() {
                let close_tag = format!("</{}>", el.name);
                let el_text = &src[el.span.clone()];
                let close_rel = el_text
                    .rfind(&close_tag)
                    .ok_or_else(|| format!("solid '{solid_name}' has no {close_tag}"))?;
                let close_pos = el.span.start + close_rel;
                let parent_indent = line_indent(src, el.span.start);
                let child_indent = el
                    .children
                    .first()
                    .map(|c| line_indent(src, c.span.start).to_string())
                    .unwrap_or_else(|| format!("{parent_indent}  "));
                let line_start = src[..close_pos].rfind('\n').map_or(close_pos, |i| i + 1);
                let before_close = &src[line_start..close_pos];
                let mut snippet = String::new();
                if before_close.trim().is_empty() {
                    for line in &inserts {
                        snippet.push_str(&child_indent);
                        snippet.push_str(line);
                        snippet.push('\n');
                    }
                    patches.push((line_start..line_start, snippet));
                } else {
                    for line in &inserts {
                        snippet.push_str(line);
                    }
                    patches.push((close_pos..close_pos, snippet));
                }
            }
        }
        Solid::MultiUnion(nodes) => {
            let node_els: Vec<_> = el
                .children
                .iter()
                .filter(|c| c.name == "multiUnionNode")
                .collect();
            if node_els.len() != nodes.len() {
                return Err(format!(
                    "solid '{solid_name}' has {} <multiUnionNode> elements in GDML but {} in edit",
                    node_els.len(),
                    nodes.len()
                ));
            }
            for (node_el, &(_, t)) in node_els.iter().zip(nodes.iter()) {
                let mut inserts = Vec::new();
                patch_pos_rot_pair(
                    src,
                    node_el,
                    "position",
                    "positionref",
                    "rotation",
                    "rotationref",
                    t.local_to_parent_origin(),
                    t.to_boolean_euler_deg(),
                    &mut patches,
                    &mut inserts,
                )?;
                if !inserts.is_empty() {
                    let close_tag = "</multiUnionNode>";
                    let el_text = &src[node_el.span.clone()];
                    let close_rel = el_text.rfind(close_tag).ok_or_else(|| {
                        format!("multiUnionNode in '{solid_name}' has no {close_tag}")
                    })?;
                    let close_pos = node_el.span.start + close_rel;
                    let parent_indent = line_indent(src, node_el.span.start);
                    let child_indent = node_el
                        .children
                        .first()
                        .map(|c| line_indent(src, c.span.start).to_string())
                        .unwrap_or_else(|| format!("{parent_indent}  "));
                    let line_start = src[..close_pos].rfind('\n').map_or(close_pos, |i| i + 1);
                    let before_close = &src[line_start..close_pos];
                    let mut snippet = String::new();
                    if before_close.trim().is_empty() {
                        for line in &inserts {
                            snippet.push_str(&child_indent);
                            snippet.push_str(line);
                            snippet.push('\n');
                        }
                        patches.push((line_start..line_start, snippet));
                    } else {
                        for line in &inserts {
                            snippet.push_str(line);
                        }
                        patches.push((close_pos..close_pos, snippet));
                    }
                }
            }
        }
        Solid::Transformed { transform, .. } => {
            if let Some(sc_el) = el.child("scale") {
                let m = transform.lin_inv();
                let sx = (m[0][0] * m[0][0] + m[1][0] * m[1][0] + m[2][0] * m[2][0]).sqrt();
                let sy = (m[0][1] * m[0][1] + m[1][1] * m[1][1] + m[2][1] * m[2][1]).sqrt();
                let sz = (m[0][2] * m[0][2] + m[1][2] * m[1][2] + m[2][2] * m[2][2]).sqrt();
                patch_attrs(
                    src,
                    sc_el,
                    &[("x", sx, false), ("y", sy, false), ("z", sz, false)],
                    &mut patches,
                )?;
            } else {
                return Err(format!(
                    "GDML write-back for transformed solid '{solid_name}' requires <scale>"
                ));
            }
        }
        other => {
            return Err(format!(
                "GDML write-back not yet supported for {} solid '{solid_name}'",
                other.kind_name()
            ));
        }
    }

    Ok(apply_patches(src, patches))
}

#[allow(clippy::too_many_arguments)]
fn patch_pos_rot_pair(
    src: &str,
    el: &Element<'_>,
    pos_tag: &str,
    pos_ref_tag: &str,
    rot_tag: &str,
    rot_ref_tag: &str,
    pos_mm: Vec3,
    rot_deg: Vec3,
    patches: &mut Vec<(Range<usize>, String)>,
    inserts: &mut Vec<String>,
) -> Result<(), String> {
    if let Some(pos_el) = el.child(pos_tag) {
        let unit_name = pos_el.value("unit").unwrap_or("mm");
        let scale = eval::unit(unit_name, Dim::Length)
            .map_err(|e| format!("{pos_tag} unit '{unit_name}': {e}"))?;
        let vals = [pos_mm[0] / scale, pos_mm[1] / scale, pos_mm[2] / scale];
        patch_xyz_element(src, pos_el, vals, patches)?;
    } else if let Some(ref_el) = el.child(pos_ref_tag) {
        let repl = format!(
            "<{pos_tag} x=\"{}\" y=\"{}\" z=\"{}\" unit=\"mm\"/>",
            format_num(pos_mm[0]),
            format_num(pos_mm[1]),
            format_num(pos_mm[2]),
        );
        patches.push((ref_el.span.clone(), repl));
    } else if !is_zero_vec(pos_mm) {
        inserts.push(format!(
            "<{pos_tag} x=\"{}\" y=\"{}\" z=\"{}\" unit=\"mm\"/>",
            format_num(pos_mm[0]),
            format_num(pos_mm[1]),
            format_num(pos_mm[2]),
        ));
    }

    if let Some(rot_el) = el.child(rot_tag) {
        let unit_name = rot_el.value("unit").unwrap_or("rad");
        let vals = if unit_name == "deg" || unit_name == "degree" {
            rot_deg
        } else {
            let scale = eval::unit(unit_name, Dim::Angle)
                .map_err(|e| format!("{rot_tag} unit '{unit_name}': {e}"))?;
            [
                rot_deg[0].to_radians() / scale,
                rot_deg[1].to_radians() / scale,
                rot_deg[2].to_radians() / scale,
            ]
        };
        patch_xyz_element(src, rot_el, vals, patches)?;
    } else if let Some(ref_el) = el.child(rot_ref_tag) {
        let repl = format!(
            "<{rot_tag} x=\"{}\" y=\"{}\" z=\"{}\" unit=\"deg\"/>",
            format_num(rot_deg[0]),
            format_num(rot_deg[1]),
            format_num(rot_deg[2]),
        );
        patches.push((ref_el.span.clone(), repl));
    } else if !is_zero_vec(rot_deg) {
        inserts.push(format!(
            "<{rot_tag} x=\"{}\" y=\"{}\" z=\"{}\" unit=\"deg\"/>",
            format_num(rot_deg[0]),
            format_num(rot_deg[1]),
            format_num(rot_deg[2]),
        ));
    }
    Ok(())
}

/// Patch `x`, `y`, `z` attribute values on an inline `<position>` or `<rotation>` element.
/// Missing attributes with non-zero values are inserted right before `/>` or `>`.
fn patch_xyz_element(
    src: &str,
    el: &Element<'_>,
    vals: Vec3,
    patches: &mut Vec<(Range<usize>, String)>,
) -> Result<(), String> {
    patch_attrs(
        src,
        el,
        &[
            ("x", vals[0], vals[0].abs() < 1e-12),
            ("y", vals[1], vals[1].abs() < 1e-12),
            ("z", vals[2], vals[2].abs() < 1e-12),
        ],
        patches,
    )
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
                    cloned_solid: None,
                    solid_owner: None,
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

    #[test]
    fn set_solid_and_make_unique_solid_round_trip_gdml() {
        use std::f64::consts::PI;
        use talaia::solid::{Phi, ZPlane};

        let gdml = r#"<?xml version="1.0" encoding="UTF-8"?>
<!-- keep comment -->
<gdml>
  <materials>
    <material name="Air" Z="7"><D value="0.0012"/><atom value="14"/></material>
  </materials>
  <solids>
    <box name="WorldBox" x="100" y="100" z="100" lunit="cm"/>
    <tube name="Pipe" rmax="20" z="40" lunit="mm" aunit="deg"/>
    <trd name="Wedge" x1="10" x2="20" y1="30" y2="40" z="50" lunit="mm"/>
    <para name="Skew" x="10" y="20" z="30" alpha="5" theta="10" phi="15" lunit="mm" aunit="deg"/>
    <trap name="Trapezoid" z="40" theta="5" phi="10" y1="10" x1="12" x2="14" alpha1="2" y2="16" x3="18" x4="20" alpha2="3" lunit="mm" aunit="deg"/>
    <polycone name="Pcon" startphi="0" deltaphi="360" lunit="mm" aunit="deg">
      <zplane rmin="0" rmax="10" z="-20"/>
      <zplane rmin="2" rmax="15" z="20"/>
    </polycone>
  </solids>
  <structure>
    <volume name="PipeVol"><materialref ref="Air"/><solidref ref="Pipe"/></volume>
    <volume name="World">
      <materialref ref="Air"/>
      <solidref ref="WorldBox"/>
      <physvol name="P0"><volumeref ref="PipeVol"/></physvol>
      <physvol name="P1"><volumeref ref="PipeVol"/><position x="100" y="0" z="0" unit="mm"/></physvol>
    </volume>
  </structure>
  <setup name="Default" version="1.0"><world ref="World"/></setup>
</gdml>"#;

        let new_pipe = Solid::Tube {
            rmin: 5.0,
            rmax: 25.0,
            dz: 30.0,
            phi: Phi {
                start: 15.0_f64.to_radians(),
                delta: 180.0_f64.to_radians(),
            },
        };
        let new_trd = Solid::Trd {
            dx1: 8.0,
            dx2: 14.0,
            dy1: 12.0,
            dy2: 18.0,
            dz: 22.0,
        };
        let new_para = Solid::Para {
            dx: 7.0,
            dy: 9.0,
            dz: 11.0,
            alpha: 8.0_f64.to_radians(),
            theta: 12.0_f64.to_radians(),
            phi: 20.0_f64.to_radians(),
        };
        let new_trap = Solid::Trap {
            dz: 25.0,
            theta: 6.0_f64.to_radians(),
            phi: 12.0_f64.to_radians(),
            dy1: 6.0,
            dx1: 7.0,
            dx2: 8.0,
            alpha1: 1.0_f64.to_radians(),
            dy2: 9.0,
            dx3: 10.0,
            dx4: 11.0,
            alpha2: 2.0_f64.to_radians(),
        };
        let new_pcon = Solid::Polycone {
            phi: Phi {
                start: 0.0,
                delta: PI,
            },
            planes: vec![
                ZPlane { z: -25.0, rmin: 1.0, rmax: 12.0 },
                ZPlane { z: 25.0, rmin: 3.0, rmax: 18.0 },
            ],
        };

        let out = apply_edits(
            gdml,
            &[
                GdmlEdit::MakeUnique {
                    steps: vec![("World".into(), 1)],
                    cloned: vec![("PipeVol".into(), "PipeVol_u1".into())],
                    cloned_solid: Some(("Pipe".into(), "Pipe_u1".into())),
                    solid_owner: None,
                },
                GdmlEdit::SetSolid {
                    solid: "Pipe_u1".into(),
                    value: new_pipe.clone(),
                },
                GdmlEdit::SetSolid {
                    solid: "Wedge".into(),
                    value: new_trd.clone(),
                },
                GdmlEdit::SetSolid {
                    solid: "Skew".into(),
                    value: new_para.clone(),
                },
                GdmlEdit::SetSolid {
                    solid: "Trapezoid".into(),
                    value: new_trap.clone(),
                },
                GdmlEdit::SetSolid {
                    solid: "Pcon".into(),
                    value: new_pcon.clone(),
                },
            ],
        )
        .unwrap();

        assert!(out.contains("<!-- keep comment -->"));
        let doc = read_str(&out).unwrap();
        let (g, _) = build(&doc).unwrap();
        let find = |name: &str| g.solids.iter().find(|s| s.name == name).unwrap().solid.clone();
        // Original Pipe untouched; Pipe_u1 updated.
        assert_eq!(
            find("Pipe"),
            Solid::Tube {
                rmin: 0.0,
                rmax: 20.0,
                dz: 20.0,
                phi: Phi::FULL,
            }
        );
        assert_eq!(find("Pipe_u1"), new_pipe);
        assert_eq!(find("Wedge"), new_trd);
        assert_eq!(find("Skew"), new_para);
        assert_eq!(find("Trapezoid"), new_trap);
        assert_eq!(find("Pcon"), new_pcon);
    }

    #[test]
    fn boolean_operand_transform_write_back_round_trip() {
        let src = r#"<?xml version="1.0" encoding="UTF-8"?>
<gdml>
  <define>
    <position name="cut_pos" x="0" y="0" z="0" unit="mm"/>
    <rotation name="cut_rot" x="0" y="0" z="0" unit="deg"/>
  </define>
  <materials>
    <material name="Air" Z="7"><D value="0.0012"/><atom value="14.0"/></material>
    <material name="Iron" Z="26"><D value="7.87"/><atom value="55.85"/></material>
  </materials>
  <solids>
    <box name="WorldBox" x="200" y="200" z="200" lunit="mm"/>
    <box name="Base" x="60" y="60" z="60" lunit="mm"/>
    <box name="Cut" x="20" y="10" z="80" lunit="mm"/>
    <subtraction name="Plate">
      <first ref="Base"/>
      <second ref="Cut"/>
      <positionref ref="cut_pos"/>
      <rotationref ref="cut_rot"/>
    </subtraction>
  </solids>
  <structure>
    <volume name="PlateV">
      <materialref ref="Iron"/>
      <solidref ref="Plate"/>
    </volume>
    <volume name="World">
      <materialref ref="Air"/>
      <solidref ref="WorldBox"/>
      <physvol name="Plate_0"><volumeref ref="PlateV"/></physvol>
    </volume>
  </structure>
  <setup name="Default" version="1.0"><world ref="World"/></setup>
</gdml>
"#;
        let doc0 = read_str(src).unwrap();
        let (g0, _) = build(&doc0).unwrap();
        let s_plate = g0.solids.iter().position(|s| s.name == "Plate").unwrap();
        let Solid::Boolean { op, a, b, ta, .. } = g0.solids[s_plate].solid else {
            panic!("expected boolean");
        };
        let new_tb = Affine::IDENTITY
            .with_mother_translation([12.0, -5.0, 0.0])
            .with_boolean_euler_deg([10.0, 20.0, 30.0]);
        let new_solid = Solid::Boolean {
            op,
            a,
            b,
            ta,
            tb: new_tb,
        };
        let out = apply_edits(
            src,
            &[GdmlEdit::SetSolid {
                solid: "Plate".into(),
                value: new_solid,
            }],
        )
        .unwrap();
        // `<define>` untouched, refs replaced inline.
        assert!(out.contains("<position name=\"cut_pos\""));
        assert!(!out.contains("<positionref ref=\"cut_pos\""));

        let doc1 = read_str(&out).unwrap();
        let (g1, _) = build(&doc1).unwrap();
        let Solid::Boolean { tb: got_tb, .. } = g1.solids[s_plate].solid else {
            panic!("expected boolean");
        };
        let p_exp = new_tb.local_to_parent_origin();
        let p_got = got_tb.local_to_parent_origin();
        let r_exp = new_tb.to_boolean_euler_deg();
        let r_got = got_tb.to_boolean_euler_deg();
        for k in 0..3 {
            assert!((p_exp[k] - p_got[k]).abs() < 1e-6);
            assert!((r_exp[k] - r_got[k]).abs() < 1e-6);
        }
    }

    #[test]
    fn multi_union_matches_chained_union_and_writes_back() {
        let src = r#"<?xml version="1.0" encoding="UTF-8"?>
<gdml>
  <define>
    <position name="p1" x="20" y="5" z="0" unit="mm"/>
    <rotation name="r1" x="0" y="0" z="30" unit="deg"/>
  </define>
  <materials>
    <material name="Air" Z="7"><D value="0.0012"/><atom value="14.0"/></material>
    <material name="Iron" Z="26"><D value="7.87"/><atom value="55.85"/></material>
  </materials>
  <solids>
    <box name="WorldBox" x="200" y="200" z="200" lunit="mm"/>
    <box name="B1" x="20" y="10" z="10" lunit="mm"/>
    <box name="B2" x="20" y="10" z="10" lunit="mm"/>
    <box name="B3" x="10" y="10" z="10" lunit="mm"/>
    <multiUnion name="MU">
      <multiUnionNode name="n0">
        <solid ref="B1"/>
      </multiUnionNode>
      <multiUnionNode name="n1">
        <solid ref="B2"/>
        <positionref ref="p1"/>
        <rotationref ref="r1"/>
      </multiUnionNode>
      <multiUnionNode name="n2">
        <solid ref="B3"/>
        <position x="0" y="-20" z="5" unit="mm"/>
        <rotation x="15" y="0" z="0" unit="deg"/>
      </multiUnionNode>
    </multiUnion>
    <union name="U01">
      <first ref="B1"/>
      <second ref="B2"/>
      <positionref ref="p1"/>
      <rotationref ref="r1"/>
    </union>
    <union name="U012">
      <first ref="U01"/>
      <second ref="B3"/>
      <position x="0" y="-20" z="5" unit="mm"/>
      <rotation x="15" y="0" z="0" unit="deg"/>
    </union>
  </solids>
  <structure>
    <volume name="MUV"><materialref ref="Iron"/><solidref ref="MU"/></volume>
    <volume name="World">
      <materialref ref="Air"/>
      <solidref ref="WorldBox"/>
      <physvol name="MU_0"><volumeref ref="MUV"/></physvol>
    </volume>
  </structure>
  <setup name="Default" version="1.0"><world ref="World"/></setup>
</gdml>
"#;
        let doc0 = read_str(src).unwrap();
        let (g0, _) = build(&doc0).unwrap();
        let s_mu = g0.solids.iter().position(|s| s.name == "MU").unwrap() as u32;
        let s_u = g0.solids.iter().position(|s| s.name == "U012").unwrap() as u32;

        // Point-for-point identity between <multiUnion> and chained <union> (same operand convention).
        for ix in -8..=8 {
            for iy in -8..=8 {
                for iz in -4..=4 {
                    let q = [ix as f64 * 4.7, iy as f64 * 4.7, iz as f64 * 4.7];
                    assert_eq!(g0.contains(s_mu, q), g0.contains(s_u, q), "at {q:?}");
                }
            }
        }

        // Lossless write-back: update node 0 (inserts position/rotation) and node 1 (replaces refs).
        let Solid::MultiUnion(mut nodes) = g0.solids[s_mu as usize].solid.clone() else {
            panic!("expected multiUnion");
        };
        nodes[0].1 = Affine::IDENTITY.with_mother_translation([-15.0, 2.0, 0.0]);
        nodes[1].1 = Affine::IDENTITY
            .with_mother_translation([30.0, -5.0, 4.0])
            .with_boolean_euler_deg([5.0, 15.0, 45.0]);
        let out = apply_edits(
            src,
            &[GdmlEdit::SetSolid {
                solid: "MU".into(),
                value: Solid::MultiUnion(nodes.clone()),
            }],
        )
        .unwrap();
        assert!(out.contains("<position name=\"p1\""));
        assert!(!out.contains("<positionref ref=\"p1\"/>\n        <rotationref ref=\"r1\"/>\n      </multiUnionNode>\n      <multiUnionNode name=\"n2\">"));

        let doc1 = read_str(&out).unwrap();
        let (g1, _) = build(&doc1).unwrap();
        let Solid::MultiUnion(got_nodes) = &g1.solids[s_mu as usize].solid else {
            panic!("expected multiUnion");
        };
        assert_eq!(got_nodes.len(), nodes.len());
        for (exp, got) in nodes.iter().zip(got_nodes.iter()) {
            let pe = exp.1.local_to_parent_origin();
            let pg = got.1.local_to_parent_origin();
            let re = exp.1.to_boolean_euler_deg();
            let rg = got.1.to_boolean_euler_deg();
            for k in 0..3 {
                assert!((pe[k] - pg[k]).abs() < 1e-6);
                assert!((re[k] - rg[k]).abs() < 1e-6);
            }
        }
    }
}
