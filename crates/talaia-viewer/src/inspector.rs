//! The inspector (llevant `panels/inspector/`), first version: the page of what is
//! picked. Its path level by level (each level picks that ancestor), its volume, solid
//! and material, the placement's transform in its mother, and the point.

use talaia::check::{FixSuggestion, LocalCheck, LocalProblemKind};
use talaia::geometry::VolumeKind;
use talaia::view::short_name;
use talaia::{Affine, Geometry, Status};
use talaia_scene::CompiledHiding;

use crate::document::GizmoFrame;
use crate::pick::{Picked, instance_box, placements_of};

/// What the inspector asks for.
pub enum Asked {
    /// Pick the ancestor whose path is this long (a prefix of the pick's).
    Ancestor(usize),
    /// Hide this volume and everything inside it.
    HideVolume(String),
    /// Isolate this volume and everything inside it.
    IsolateVolume(String),
    /// Make this volume a semi-transparent ghost shell.
    GhostVolume(String),
    /// Stop drawing this volume as a ghost shell.
    UnghostVolume(String),
    /// Toggle hiding this material.
    ToggleMaterial(String),
    /// Isolate strictly volumes of this material.
    IsolateMaterial(String),
    /// Frame the picked instance in 3D and slice.
    Frame,
    /// Pin the picked point.
    Pin([f64; 3]),
    /// Clone the minimal shared mother chain along the picked path.
    MakeUnique,
    /// Begin a live draft drag on placement `p` from an inspector DragValue.
    BeginPlacementDrag(u32),
    /// Update the active inspector DragValue drag to `Affine`.
    StepPlacementDrag(Affine),
    /// Commit the active inspector DragValue drag.
    CommitPlacementDrag,
    /// Apply a discrete typed placement transform edit.
    SetPlacementTransform(u32, Affine),
    /// Switch the 3D placement gizmo reference frame.
    SetGizmoFrame(GizmoFrame),
}

fn row(ui: &mut egui::Ui, key: &str, value: impl Into<egui::WidgetText>) {
    ui.horizontal_wrapped(|ui| {
        ui.label(egui::RichText::new(key).weak());
        ui.label(value);
    });
}

fn mm(x: f64) -> String {
    let r = format!("{x:.4}");
    let r = r.trim_end_matches('0').trim_end_matches('.');
    if r == "-0" { "0".into() } else { r.into() }
}

fn point(p: [f64; 3]) -> String {
    format!("{}, {}, {}", mm(p[0]), mm(p[1]), mm(p[2]))
}

/// Draw the page of `picked` (or a hint without one).
#[allow(clippy::too_many_arguments)]
pub fn ui(
    ui: &mut egui::Ui,
    g: &Geometry,
    picked: Option<&Picked>,
    hiding: &CompiledHiding,
    gizmo_frame: GizmoFrame,
    dragging: bool,
    local_check: Option<&LocalCheck>,
    local_fixes: &[FixSuggestion],
) -> Option<Asked> {
    let Some(pk) = picked else {
        ui.weak("Click a volume in either view to inspect it.");
        return None;
    };
    let mut asked = None;
    let l = &pk.label;
    egui::ScrollArea::vertical().show(ui, |ui| {
        ui.heading(match pk.volume(g) {
            Some(v) => short_name(&g.volumes[v as usize].name).to_string(),
            None => l.status.name().to_string(),
        });
        if l.status != Status::Inside {
            ui.colored_label(
                ui.visuals().warn_fg_color,
                format!("{}: {}", l.status.name(), talaia::describe(g, l)),
            );
        }

        if let Some(v) = pk.volume(g) {
            let vname = &g.volumes[v as usize].name;
            ui.horizontal_wrapped(|ui| {
                if ui
                    .small_button("Hide")
                    .on_hover_text("Hide this volume and its contents (H)")
                    .clicked()
                {
                    asked = Some(Asked::HideVolume(vname.clone()));
                }
                if ui
                    .small_button("Isolate")
                    .on_hover_text("Show only this volume and its contents (Shift+H)")
                    .clicked()
                {
                    asked = Some(Asked::IsolateVolume(vname.clone()));
                }
                if hiding.is_ghost(v) {
                    if ui
                        .small_button("Unghost")
                        .on_hover_text("Stop drawing this volume as a ghost shell")
                        .clicked()
                    {
                        asked = Some(Asked::UnghostVolume(vname.clone()));
                    }
                } else if ui
                    .small_button("Ghost")
                    .on_hover_text("Draw this volume as a semi-transparent ghost shell (G)")
                    .clicked()
                {
                    asked = Some(Asked::GhostVolume(vname.clone()));
                }
                if ui
                    .small_button("Frame")
                    .on_hover_text("Frame this instance in 3D and slice (F)")
                    .clicked()
                {
                    asked = Some(Asked::Frame);
                }
                if ui
                    .small_button("Pin")
                    .on_hover_text("Pin this point in both views")
                    .clicked()
                {
                    asked = Some(Asked::Pin(pk.point));
                }
                if let VolumeKind::Solid { material, .. } = g.volumes[v as usize].kind {
                    let mname = &g.materials[material as usize].name;
                    if ui
                        .small_button("Hide mat")
                        .on_hover_text(format!("Hide material {mname} (daughters stay visible)"))
                        .clicked()
                    {
                        asked = Some(Asked::ToggleMaterial(mname.clone()));
                    }
                    if ui
                        .small_button("Isolate mat")
                        .on_hover_text(format!("Show only volumes made of {mname}"))
                        .clicked()
                    {
                        asked = Some(Asked::IsolateMaterial(mname.clone()));
                    }
                }
            });
        }

        ui.separator();
        ui.strong("Path");
        let world = &g.volumes[g.world as usize].name;
        if ui
            .add(egui::Label::new(format!("/{}", short_name(world))).sense(egui::Sense::click()))
            .on_hover_text("pick the world")
            .clicked()
        {
            asked = Some(Asked::Ancestor(0));
        }
        for (k, &p) in l.path.iter().enumerate() {
            let pl = &g.placements[p as usize];
            let text = format!(
                "{}{}[{}]  {}",
                "  ".repeat(k + 1),
                short_name(&pl.name),
                pl.copy_number,
                short_name(&g.volumes[pl.volume as usize].name)
            );
            let last = k + 1 == l.path.len();
            let t = if last {
                egui::RichText::new(text).strong()
            } else {
                egui::RichText::new(text)
            };
            if ui
                .add(egui::Label::new(t).sense(egui::Sense::click()))
                .on_hover_text("pick this instance")
                .clicked()
            {
                asked = Some(Asked::Ancestor(k + 1));
            }
        }
        if ui.small_button("Copy path").clicked() {
            ui.ctx().copy_text(g.path_text(&l.path));
        }

        if let Some(v) = pk.volume(g) {
            let vol = &g.volumes[v as usize];
            ui.separator();
            ui.strong("Volume");
            row(ui, "name", vol.name.as_str());
            row(ui, "placed", format!("{} times", placements_of(g, v)));
            row(ui, "daughters", format!("{}", vol.placements.len()));
            match vol.kind {
                VolumeKind::Solid { solid, material } => {
                    let s = &g.solids[solid as usize];
                    row(ui, "solid", s.name.as_str());
                    if let Some(why) = &s.unsupported {
                        row(ui, "unsupported", why.as_str());
                    }
                    let b = s.bbox;
                    if b.is_finite() {
                        row(
                            ui,
                            "solid box",
                            format!("{} .. {} mm", point(b.lo), point(b.hi)),
                        );
                    }
                    let m = &g.materials[material as usize];
                    ui.separator();
                    ui.strong("Material");
                    row(ui, "name", m.name.as_str());
                    row(
                        ui,
                        "density",
                        m.density
                            .map_or_else(|| "not given".to_string(), |d| format!("{d} g/cm³")),
                    );
                    if !m.elements.is_empty() {
                        let parts: Vec<String> = m
                            .elements
                            .iter()
                            .map(|(z, f)| format!("Z={z} {:.2} %", 100.0 * f))
                            .collect();
                        row(ui, "by mass", parts.join(", "));
                    }
                }
                VolumeKind::Assembly => row(ui, "kind", "assembly"),
            }
        }

        let edit_path = pk.edit_path();
        if let Some(&p) = edit_path.last() {
            let pl = &g.placements[p as usize];
            ui.separator();
            ui.strong("Placement in its mother");
            row(ui, "name", format!("{} [{}]", pl.name, pl.copy_number));
            let n_inst = g.placement_instance_count(p);
            ui.horizontal_wrapped(|ui| {
                if n_inst > 1 {
                    ui.colored_label(
                        ui.visuals().warn_fg_color,
                        format!("Affects {n_inst} instances"),
                    );
                    if ui
                        .small_button("Make unique")
                        .on_hover_text(
                            "Clone the shared mother volume chain along this path so edits affect only this instance",
                        )
                        .clicked()
                    {
                        asked = Some(Asked::MakeUnique);
                    }
                } else {
                    ui.weak("Affects 1 instance");
                }
            });

            let mut pos = pl.transform.local_to_parent_origin();
            let mut pos_changed = false;
            let mut pos_drag_started = false;
            let mut pos_drag_stopped = false;
            let mut pos_dragged = false;
            ui.horizontal(|ui| {
                ui.label(egui::RichText::new("pos (mm)").weak());
                for (i, lbl) in ["x", "y", "z"].iter().enumerate() {
                    let r = ui.add(
                        egui::DragValue::new(&mut pos[i])
                            .prefix(format!("{lbl}: "))
                            .speed(0.5)
                            .fixed_decimals(2),
                    );
                    if r.drag_started() {
                        pos_drag_started = true;
                    }
                    if r.dragged() {
                        pos_dragged = true;
                    }
                    if r.drag_stopped() {
                        pos_drag_stopped = true;
                    }
                    if r.changed() {
                        pos_changed = true;
                    }
                }
            });
            if pos_drag_started {
                asked = Some(Asked::BeginPlacementDrag(p));
            } else if pos_drag_stopped {
                asked = Some(Asked::CommitPlacementDrag);
            } else if pos_changed {
                let new_tf = pl.transform.with_mother_translation(pos);
                if pos_dragged || dragging {
                    asked = Some(Asked::StepPlacementDrag(new_tf));
                } else {
                    asked = Some(Asked::SetPlacementTransform(p, new_tf));
                }
            }

            let mut rot = pl.transform.to_xyz_euler_deg();
            let mut rot_changed = false;
            let mut rot_drag_started = false;
            let mut rot_drag_stopped = false;
            let mut rot_dragged = false;
            ui.horizontal(|ui| {
                ui.label(egui::RichText::new("rot (°)").weak());
                for (i, lbl) in ["rx", "ry", "rz"].iter().enumerate() {
                    let r = ui.add(
                        egui::DragValue::new(&mut rot[i])
                            .prefix(format!("{lbl}: "))
                            .speed(0.5)
                            .fixed_decimals(2),
                    );
                    if r.drag_started() {
                        rot_drag_started = true;
                    }
                    if r.dragged() {
                        rot_dragged = true;
                    }
                    if r.drag_stopped() {
                        rot_drag_stopped = true;
                    }
                    if r.changed() {
                        rot_changed = true;
                    }
                }
            });
            if rot_drag_started {
                asked = Some(Asked::BeginPlacementDrag(p));
            } else if rot_drag_stopped {
                asked = Some(Asked::CommitPlacementDrag);
            } else if rot_changed {
                let new_tf = pl.transform.with_xyz_euler_deg(rot);
                if rot_dragged || dragging {
                    asked = Some(Asked::StepPlacementDrag(new_tf));
                } else {
                    asked = Some(Asked::SetPlacementTransform(p, new_tf));
                }
            }

            ui.horizontal(|ui| {
                ui.label(egui::RichText::new("gizmo").weak());
                if ui
                    .selectable_label(gizmo_frame == GizmoFrame::Mother, "Mother")
                    .on_hover_text("Align 3D move/rotate handles to the mother volume's axes")
                    .clicked()
                {
                    asked = Some(Asked::SetGizmoFrame(GizmoFrame::Mother));
                }
                if ui
                    .selectable_label(gizmo_frame == GizmoFrame::Local, "Local")
                    .on_hover_text("Align 3D move/rotate handles to the placement's own axes")
                    .clicked()
                {
                    asked = Some(Asked::SetGizmoFrame(GizmoFrame::Local));
                }
            });

            if pl.many {
                row(ui, "MANY", "yes");
            }

            // Local live check & overlap-breaking suggestions.
            if let Some(chk) = local_check
                && chk.placement == p
            {
                ui.add_space(4.0);
                if chk.problems.is_empty() {
                    ui.colored_label(
                        egui::Color32::from_rgb(100, 210, 120),
                        "✓ Clear (no local overlaps or protrusions)",
                    );
                } else {
                    let n = chk.problems.len();
                    ui.colored_label(
                        crate::problems::OVERLAP_COLOUR,
                        format!(
                            "⚠ {n} local problem{}",
                            if n == 1 { "" } else { "s" }
                        ),
                    );
                    for prob in chk.problems.iter().take(4) {
                        let (desc, col) = match prob.kind {
                            LocalProblemKind::Overlap { other_volume, .. } => (
                                format!(
                                    "overlap with {} ({:.2} mm)",
                                    short_name(&g.volumes[other_volume as usize].name),
                                    prob.depth
                                ),
                                crate::problems::OVERLAP_COLOUR,
                            ),
                            LocalProblemKind::Protrusion => (
                                format!("protrudes mother ({:.2} mm)", prob.depth),
                                crate::problems::PROTRUSION_COLOUR,
                            ),
                        };
                        ui.label(egui::RichText::new(format!("  • {desc}")).small().color(col));
                    }
                    if !local_fixes.is_empty() {
                        ui.add_space(2.0);
                        ui.label(egui::RichText::new("Suggested fixes").small().weak());
                        for fix in local_fixes {
                            let status = if fix.remaining_problems == 0 {
                                "clears all".to_string()
                            } else {
                                format!("{} left", fix.remaining_problems)
                            };
                            let lbl = format!(
                                "Move {:.2} mm ({}) — {status}",
                                fix.distance_mm, fix.label
                            );
                            if ui
                                .small_button(lbl)
                                .on_hover_text(format!(
                                    "Δ = ({:.2}, {:.2}, {:.2}) mm in mother frame",
                                    fix.delta_mother[0], fix.delta_mother[1], fix.delta_mother[2]
                                ))
                                .clicked()
                            {
                                asked = Some(Asked::SetPlacementTransform(p, fix.transform));
                            }
                        }
                    }
                }
            }
        }
        if let Some(b) = pk.world_box.or_else(|| instance_box(g, &l.path)) {
            row(ui, "world box", format!("{} .. {} mm", point(b.lo), point(b.hi)));
        }

        ui.separator();
        ui.strong("Point");
        let p = pk.point;
        row(ui, "x, y, z", format!("{} mm", point(p)));
        let r = (p[0] * p[0] + p[1] * p[1]).sqrt();
        row(
            ui,
            "r, φ",
            format!("{} mm, {:.3}°", mm(r), p[1].atan2(p[0]).to_degrees()),
        );
    });
    asked
}
