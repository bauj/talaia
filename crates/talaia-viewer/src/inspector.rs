//! The inspector (llevant `panels/inspector/`), first version: the page of what is
//! picked. Its path level by level (each level picks that ancestor), its volume, solid
//! and material, the placement's transform in its mother, and the point.

use talaia::check::{FixSuggestion, LocalCheck, LocalProblemKind, SolidFixSuggestion};
use talaia::geometry::VolumeKind;
use talaia::solid::{Phi, Solid};
use talaia::view::short_name;
use talaia::{Affine, Geometry, Status};
use talaia_scene::CompiledHiding;

use crate::document::{GizmoFrame, OperandSide, OperandTarget};
use crate::pick::{Picked, instance_box, placements_of};

/// What the inspector asks for.
pub enum Asked {
    /// Pick the ancestor whose path is this long (a prefix of the pick's).
    Ancestor(usize),
    /// Pick a specific placement path (e.g. clicking an overlapping sibling or daughter).
    PickPath(Vec<u32>, Option<[f64; 3]>),
    /// Hide this volume and everything inside it.
    HideVolume(String),
    /// Isolate this volume and everything inside it.
    IsolateVolume(String),
    /// Isolate a set of volumes together, keeping `solid` opaque and ghosting the rest.
    IsolateProblem {
        all: Vec<String>,
        solid: Option<String>,
    },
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
    /// Clone the minimal shared volume chain + solid so solid edits affect only this instance.
    MakeUniqueSolid,
    /// Begin a live draft drag on solid `s` from an inspector DragValue.
    BeginSolidDrag(u32),
    /// Update the active inspector DragValue drag on the solid.
    StepSolidDrag(Solid),
    /// Commit the active inspector solid DragValue drag.
    CommitSolidDrag,
    /// Apply a discrete typed solid parameter edit.
    SetSolid(u32, Solid),
    /// Select (or deselect) an operand inside a boolean solid tree.
    SelectOperand(Option<OperandTarget>),
    /// Apply a pre-verified solid-parameter (and optional compensating shift) fix.
    ApplyFaceEdit {
        solid: u32,
        new_solid: Box<Solid>,
        placement: Option<(u32, Affine)>,
        label: String,
    },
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
    dragging_solid: bool,
    edit_operand: Option<OperandTarget>,
    local_check: Option<&LocalCheck>,
    local_fixes: &[FixSuggestion],
    local_solid_fixes: &[SolidFixSuggestion],
) -> Option<Asked> {
    let Some(pk) = picked else {
        ui.weak("Click a volume in either view to inspect it.");
        return None;
    };
    let mut asked = None;
    let l = &pk.label;
    egui::ScrollArea::both()
        .auto_shrink([false, false])
        .show(ui, |ui| {
        ui.heading(match pk.volume(g) {
            Some(v) => short_name(&g.volumes[v as usize].name).to_string(),
            None => l.status.name().to_string(),
        });
        if l.status != Status::Inside {
            ui.colored_label(
                ui.visuals().warn_fg_color,
                format!("{}: {}", l.status.name(), talaia::describe(g, l)),
            );
            if l.status == Status::Overlap && !l.involved.is_empty() {
                ui.horizontal_wrapped(|ui| {
                    ui.label(egui::RichText::new("Select:").small().weak());
                    let mut all_names: Vec<String> = Vec::new();
                    for rel in &l.involved {
                        let Some(&leaf_p) = rel.last() else {
                            continue;
                        };
                        let pl = &g.placements[leaf_p as usize];
                        let full = &g.volumes[pl.volume as usize].name;
                        if !all_names.contains(full) {
                            all_names.push(full.clone());
                        }
                        let vname = short_name(full);
                        let lbl = format!("{vname} [{}]", pl.copy_number);
                        if ui
                            .small_button(lbl)
                            .on_hover_text("Select this overlapping volume in the inspector")
                            .clicked()
                        {
                            let mut path = l.path.clone();
                            path.extend_from_slice(rel);
                            asked = Some(Asked::PickPath(path, Some(pk.point)));
                        }
                    }
                    if !all_names.is_empty()
                        && ui
                            .small_button("Isolate overlap")
                            .on_hover_text(
                                "Isolate the overlapping volumes, ghosting the other volume(s) so both are visible",
                            )
                            .clicked()
                    {
                        let solid = all_names.first().cloned();
                        asked = Some(Asked::IsolateProblem {
                            all: all_names,
                            solid,
                        });
                    }
                });
            }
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
            let v = pl.volume;
            let vname = &g.volumes[v as usize].name;
            let text = format!(
                "{}{}[{}]  {}",
                "  ".repeat(k + 1),
                short_name(&pl.name),
                pl.copy_number,
                short_name(vname)
            );
            let last = k + 1 == l.path.len();
            let t = if last {
                egui::RichText::new(text).strong()
            } else {
                egui::RichText::new(text)
            };
            let resp = ui
                .add(egui::Label::new(t).sense(egui::Sense::click()))
                .on_hover_text("Click to pick · Right-click to isolate, hide, or ghost");
            if resp.clicked() {
                asked = Some(Asked::Ancestor(k + 1));
            }
            resp.context_menu(|ui| {
                ui.label(egui::RichText::new(short_name(vname)).strong());
                ui.separator();
                if ui.button("Isolate").clicked() {
                    asked = Some(Asked::IsolateVolume(vname.clone()));
                    ui.close();
                }
                if ui.button("Hide").clicked() {
                    asked = Some(Asked::HideVolume(vname.clone()));
                    ui.close();
                }
                if hiding.is_ghost(v) {
                    if ui.button("Unghost").clicked() {
                        asked = Some(Asked::UnghostVolume(vname.clone()));
                        ui.close();
                    }
                } else if ui.button("Ghost").clicked() {
                    asked = Some(Asked::GhostVolume(vname.clone()));
                    ui.close();
                }
                ui.separator();
                if ui.button("Pick").clicked() {
                    asked = Some(Asked::Ancestor(k + 1));
                    ui.close();
                }
            });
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
                    if let Some(a) = solid_section(ui, g, solid, dragging_solid, edit_operand) {
                        asked = Some(a);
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
                    let self_vol_name = g.volumes[pl.volume as usize].name.clone();
                    let mut all_prob_vols = vec![self_vol_name.clone()];
                    for prob in &chk.problems {
                        let partner = match prob.kind {
                            LocalProblemKind::Overlap { other_volume, .. } => other_volume,
                            LocalProblemKind::Protrusion => prob.mother,
                            LocalProblemKind::DaughterProtrusion {
                                daughter_volume, ..
                            } => daughter_volume,
                        };
                        let pname = &g.volumes[partner as usize].name;
                        if !all_prob_vols.contains(pname) {
                            all_prob_vols.push(pname.clone());
                        }
                    }
                    ui.horizontal_wrapped(|ui| {
                        ui.colored_label(
                            crate::problems::OVERLAP_COLOUR,
                            format!(
                                "⚠ {n} local problem{}",
                                if n == 1 { "" } else { "s" }
                            ),
                        );
                        if ui
                            .small_button("Isolate problem")
                            .on_hover_text(
                                "Isolate the conflicting volumes, ghosting the partner(s) so both are visible",
                            )
                            .clicked()
                        {
                            asked = Some(Asked::IsolateProblem {
                                all: all_prob_vols,
                                solid: Some(self_vol_name.clone()),
                            });
                        }
                    });
                    for prob in chk.problems.iter().take(4) {
                        let (desc, col, target_path, partner_v) = match prob.kind {
                            LocalProblemKind::Overlap {
                                other_volume,
                                other_placement,
                            } => {
                                let tp = prefix_to_volume(g, &edit_path, prob.mother).and_then(
                                    |mut base| {
                                        let chain =
                                            resolve_entry_chain(g, prob.mother, other_placement)?;
                                        base.extend_from_slice(&chain);
                                        Some(base)
                                    },
                                );
                                (
                                    format!(
                                        "overlap with {} ({:.2} mm)",
                                        short_name(&g.volumes[other_volume as usize].name),
                                        prob.depth
                                    ),
                                    crate::problems::OVERLAP_COLOUR,
                                    tp,
                                    other_volume,
                                )
                            }
                            LocalProblemKind::Protrusion => (
                                format!("protrudes mother ({:.2} mm)", prob.depth),
                                crate::problems::PROTRUSION_COLOUR,
                                prefix_to_volume(g, &edit_path, prob.mother),
                                prob.mother,
                            ),
                            LocalProblemKind::DaughterProtrusion {
                                daughter_volume,
                                daughter_placement,
                            } => {
                                let tp = resolve_entry_chain(g, prob.mother, daughter_placement)
                                    .map(|chain| {
                                        let mut base = edit_path.clone();
                                        base.extend_from_slice(&chain);
                                        base
                                    });
                                (
                                    format!(
                                        "daughter {} protrudes ({:.2} mm)",
                                        short_name(&g.volumes[daughter_volume as usize].name),
                                        prob.depth
                                    ),
                                    crate::problems::PROTRUSION_COLOUR,
                                    tp,
                                    daughter_volume,
                                )
                            }
                        };
                        ui.horizontal(|ui| {
                            let resp = ui.add(
                                egui::Label::new(
                                    egui::RichText::new(format!("  • {desc}")).small().color(col),
                                )
                                .sense(egui::Sense::click()),
                            );
                            if let Some(tp) = target_path {
                                let resp = resp
                                    .on_hover_cursor(egui::CursorIcon::PointingHand)
                                    .on_hover_text("Click to select this volume");
                                if resp.clicked() {
                                    asked = Some(Asked::PickPath(tp, prob.world_point));
                                }
                            }
                            if n > 1 && ui.small_button("Iso").on_hover_text("Isolate just these two volumes (ghosting partner)").clicked() {
                                let mut pair = vec![self_vol_name.clone()];
                                let pn = g.volumes[partner_v as usize].name.clone();
                                if !pair.contains(&pn) {
                                    pair.push(pn);
                                }
                                asked = Some(Asked::IsolateProblem {
                                    all: pair,
                                    solid: Some(self_vol_name.clone()),
                                });
                            }
                        });
                    }
                    if !local_fixes.is_empty() || !local_solid_fixes.is_empty() {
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
                        for sfix in local_solid_fixes {
                            let status = if sfix.remaining_problems == 0 {
                                "clears all".to_string()
                            } else {
                                format!("{} left", sfix.remaining_problems)
                            };
                            let lbl = format!(
                                "{} {:.2} mm — {status}",
                                sfix.label, sfix.delta_mm
                            );
                            if ui
                                .small_button(lbl.clone())
                                .on_hover_text(if sfix.placement.is_some() {
                                    "Adjusts solid parameter and shifts placement so opposite face stays fixed"
                                } else {
                                    "Adjusts solid parameter symmetrically"
                                })
                                .clicked()
                            {
                                asked = Some(Asked::ApplyFaceEdit {
                                    solid: sfix.solid,
                                    new_solid: Box::new(sfix.new_solid.clone()),
                                    placement: sfix.placement,
                                    label: lbl,
                                });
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

fn prefix_to_volume(g: &Geometry, path: &[u32], target_v: u32) -> Option<Vec<u32>> {
    if g.world == target_v {
        return Some(Vec::new());
    }
    for (k, &p) in path.iter().enumerate() {
        if g.placements[p as usize].volume == target_v {
            return Some(path[..=k].to_vec());
        }
    }
    None
}

fn resolve_entry_chain(g: &Geometry, mother_v: u32, target_p: u32) -> Option<Vec<u32>> {
    g.entry_chain(mother_v, target_p)
}

/// Interactive drag state accumulated across DragValues in the Solid section.
#[derive(Default)]
struct DragAgg {
    started: bool,
    dragged: bool,
    stopped: bool,
    changed: bool,
}

impl DragAgg {
    fn track(&mut self, r: &egui::Response) {
        if r.drag_started() {
            self.started = true;
        }
        if r.dragged() {
            self.dragged = true;
        }
        if r.drag_stopped() {
            self.stopped = true;
        }
        if r.changed() {
            self.changed = true;
        }
    }

    fn dv_len(&mut self, ui: &mut egui::Ui, lbl: &str, val: &mut f64, lo: f64, hi: f64) {
        let r = ui.add(
            egui::DragValue::new(val)
                .prefix(format!("{lbl}: "))
                .speed(0.5)
                .range(lo..=hi)
                .fixed_decimals(2),
        );
        self.track(&r);
    }

    fn dv_deg(&mut self, ui: &mut egui::Ui, lbl: &str, rad: &mut f64, lo_deg: f64, hi_deg: f64) {
        let mut deg = rad.to_degrees();
        let r = ui.add(
            egui::DragValue::new(&mut deg)
                .prefix(format!("{lbl}: "))
                .suffix("°")
                .speed(0.5)
                .range(lo_deg..=hi_deg)
                .fixed_decimals(2),
        );
        if r.changed() {
            *rad = deg.to_radians();
        }
        self.track(&r);
    }

    fn dv_phi(&mut self, ui: &mut egui::Ui, phi: &mut Phi) {
        ui.horizontal(|ui| {
            ui.label(egui::RichText::new("φ (°)").weak());
            self.dv_deg(ui, "start", &mut phi.start, -360.0, 360.0);
            self.dv_deg(ui, "Δ", &mut phi.delta, 0.1, 360.0);
        });
    }
}

fn solid_section(
    ui: &mut egui::Ui,
    g: &Geometry,
    solid_id: u32,
    dragging_solid: bool,
    edit_operand: Option<OperandTarget>,
) -> Option<Asked> {
    let info = &g.solids[solid_id as usize];
    ui.separator();
    ui.strong(format!("Solid ({})", info.solid.kind_name()));

    let (n_vols, n_insts) = g.solid_usage(solid_id);
    let mut asked = None;
    ui.horizontal_wrapped(|ui| {
        if n_vols > 1 || n_insts > 1 {
            let msg = if n_vols > 1 {
                format!("Affects {n_insts} instances ({n_vols} volumes)")
            } else {
                format!("Affects {n_insts} instances")
            };
            ui.colored_label(ui.visuals().warn_fg_color, msg);
            if ui
                .small_button("Make solid unique")
                .on_hover_text(
                    "Clone the shared volume chain and solid so solid edits affect only this instance",
                )
                .clicked()
            {
                asked = Some(Asked::MakeUniqueSolid);
            }
        } else {
            ui.weak("Affects 1 instance");
        }
    });
    if asked.is_some() {
        return asked;
    }

    let mut s = info.solid.clone();
    let mut agg = DragAgg::default();
    const EPS: f64 = 0.01;
    const BIG: f64 = 1e6;

    match &mut s {
        Solid::Box { dx, dy, dz } => {
            ui.horizontal(|ui| {
                ui.label(egui::RichText::new("half (mm)").weak());
                agg.dv_len(ui, "dx", dx, EPS, BIG);
                agg.dv_len(ui, "dy", dy, EPS, BIG);
                agg.dv_len(ui, "dz", dz, EPS, BIG);
            });
        }
        Solid::Tube {
            rmin,
            rmax,
            dz,
            phi,
        } => {
            ui.horizontal(|ui| {
                ui.label(egui::RichText::new("mm").weak());
                agg.dv_len(ui, "rmin", rmin, 0.0, (*rmax - EPS).max(0.0));
                agg.dv_len(ui, "rmax", rmax, *rmin + EPS, BIG);
                agg.dv_len(ui, "dz", dz, EPS, BIG);
            });
            agg.dv_phi(ui, phi);
        }
        Solid::Cone {
            rmin1,
            rmax1,
            rmin2,
            rmax2,
            dz,
            phi,
        } => {
            ui.horizontal(|ui| {
                ui.label(egui::RichText::new("-z (mm)").weak());
                agg.dv_len(ui, "rmin1", rmin1, 0.0, *rmax1);
                agg.dv_len(ui, "rmax1", rmax1, *rmin1, BIG);
            });
            ui.horizontal(|ui| {
                ui.label(egui::RichText::new("+z (mm)").weak());
                agg.dv_len(ui, "rmin2", rmin2, 0.0, *rmax2);
                agg.dv_len(ui, "rmax2", rmax2, *rmin2, BIG);
                agg.dv_len(ui, "dz", dz, EPS, BIG);
            });
            if *rmax1 <= 0.0 && *rmax2 <= 0.0 {
                *rmax1 = EPS;
            }
            agg.dv_phi(ui, phi);
        }
        Solid::CutTube {
            rmin,
            rmax,
            dz,
            phi,
            low,
            high,
        } => {
            ui.horizontal(|ui| {
                ui.label(egui::RichText::new("mm").weak());
                agg.dv_len(ui, "rmin", rmin, 0.0, (*rmax - EPS).max(0.0));
                agg.dv_len(ui, "rmax", rmax, *rmin + EPS, BIG);
                agg.dv_len(ui, "dz", dz, EPS, BIG);
            });
            agg.dv_phi(ui, phi);
            ui.horizontal(|ui| {
                ui.label(egui::RichText::new("low n").weak());
                agg.dv_len(ui, "x", &mut low[0], -1.0, 1.0);
                agg.dv_len(ui, "y", &mut low[1], -1.0, 1.0);
                agg.dv_len(ui, "z", &mut low[2], -1.0, -0.05);
            });
            ui.horizontal(|ui| {
                ui.label(egui::RichText::new("high n").weak());
                agg.dv_len(ui, "x", &mut high[0], -1.0, 1.0);
                agg.dv_len(ui, "y", &mut high[1], -1.0, 1.0);
                agg.dv_len(ui, "z", &mut high[2], 0.05, 1.0);
            });
        }
        Solid::Sphere {
            rmin,
            rmax,
            phi,
            theta_start,
            theta_delta,
        } => {
            ui.horizontal(|ui| {
                ui.label(egui::RichText::new("r (mm)").weak());
                agg.dv_len(ui, "rmin", rmin, 0.0, (*rmax - EPS).max(0.0));
                agg.dv_len(ui, "rmax", rmax, *rmin + EPS, BIG);
            });
            agg.dv_phi(ui, phi);
            ui.horizontal(|ui| {
                ui.label(egui::RichText::new("θ (°)").weak());
                agg.dv_deg(ui, "start", theta_start, 0.0, 179.9);
                let max_d = (180.0 - theta_start.to_degrees()).max(0.1);
                agg.dv_deg(ui, "Δ", theta_delta, 0.1, max_d);
            });
        }
        Solid::Torus {
            rmin,
            rmax,
            rtor,
            phi,
        } => {
            ui.horizontal(|ui| {
                ui.label(egui::RichText::new("mm").weak());
                agg.dv_len(ui, "rmin", rmin, 0.0, (*rmax - EPS).max(0.0));
                agg.dv_len(ui, "rmax", rmax, *rmin + EPS, BIG);
                agg.dv_len(ui, "rtor", rtor, *rmax + EPS, BIG);
            });
            agg.dv_phi(ui, phi);
        }
        Solid::Eltube { dx, dy, dz } => {
            ui.horizontal(|ui| {
                ui.label(egui::RichText::new("half (mm)").weak());
                agg.dv_len(ui, "dx", dx, EPS, BIG);
                agg.dv_len(ui, "dy", dy, EPS, BIG);
                agg.dv_len(ui, "dz", dz, EPS, BIG);
            });
        }
        Solid::Ellipsoid {
            ax,
            by,
            cz,
            zlo,
            zhi,
        } => {
            ui.horizontal(|ui| {
                ui.label(egui::RichText::new("semi (mm)").weak());
                agg.dv_len(ui, "ax", ax, EPS, BIG);
                agg.dv_len(ui, "by", by, EPS, BIG);
                agg.dv_len(ui, "cz", cz, EPS, BIG);
            });
            ui.horizontal(|ui| {
                let mut has_lo = zlo.is_some();
                if ui.checkbox(&mut has_lo, "zlo").changed() {
                    *zlo = has_lo.then_some(-*cz);
                    agg.changed = true;
                }
                if let Some(z) = zlo {
                    let max_lo = zhi.unwrap_or(*cz) - EPS;
                    agg.dv_len(ui, "", z, -*cz, max_lo.max(-*cz));
                }
                let mut has_hi = zhi.is_some();
                if ui.checkbox(&mut has_hi, "zhi").changed() {
                    *zhi = has_hi.then_some(*cz);
                    agg.changed = true;
                }
                if let Some(z) = zhi {
                    let min_hi = zlo.unwrap_or(-*cz) + EPS;
                    agg.dv_len(ui, "", z, min_hi.min(*cz), *cz);
                }
            });
        }
        Solid::Trd {
            dx1,
            dx2,
            dy1,
            dy2,
            dz,
        } => {
            ui.horizontal(|ui| {
                ui.label(egui::RichText::new("-z (mm)").weak());
                agg.dv_len(ui, "dx1", dx1, EPS, BIG);
                agg.dv_len(ui, "dy1", dy1, EPS, BIG);
            });
            ui.horizontal(|ui| {
                ui.label(egui::RichText::new("+z (mm)").weak());
                agg.dv_len(ui, "dx2", dx2, EPS, BIG);
                agg.dv_len(ui, "dy2", dy2, EPS, BIG);
                agg.dv_len(ui, "dz", dz, EPS, BIG);
            });
        }
        Solid::Para {
            dx,
            dy,
            dz,
            alpha,
            theta,
            phi,
        } => {
            ui.horizontal(|ui| {
                ui.label(egui::RichText::new("half (mm)").weak());
                agg.dv_len(ui, "dx", dx, EPS, BIG);
                agg.dv_len(ui, "dy", dy, EPS, BIG);
                agg.dv_len(ui, "dz", dz, EPS, BIG);
            });
            ui.horizontal(|ui| {
                ui.label(egui::RichText::new("angles").weak());
                agg.dv_deg(ui, "α", alpha, -85.0, 85.0);
                agg.dv_deg(ui, "θ", theta, 0.0, 85.0);
                agg.dv_deg(ui, "φ", phi, -360.0, 360.0);
            });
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
            ui.horizontal(|ui| {
                agg.dv_len(ui, "dz", dz, EPS, BIG);
                agg.dv_deg(ui, "θ", theta, 0.0, 85.0);
                agg.dv_deg(ui, "φ", phi, -360.0, 360.0);
            });
            ui.horizontal(|ui| {
                ui.label(egui::RichText::new("-z").weak());
                agg.dv_len(ui, "dy1", dy1, EPS, BIG);
                agg.dv_len(ui, "dx1", dx1, EPS, BIG);
                agg.dv_len(ui, "dx2", dx2, EPS, BIG);
                agg.dv_deg(ui, "α1", alpha1, -85.0, 85.0);
            });
            ui.horizontal(|ui| {
                ui.label(egui::RichText::new("+z").weak());
                agg.dv_len(ui, "dy2", dy2, EPS, BIG);
                agg.dv_len(ui, "dx3", dx3, EPS, BIG);
                agg.dv_len(ui, "dx4", dx4, EPS, BIG);
                agg.dv_deg(ui, "α2", alpha2, -85.0, 85.0);
            });
        }
        Solid::Arb8 { vertices, dz } => {
            ui.horizontal(|ui| {
                ui.label(egui::RichText::new("half (mm)").weak());
                agg.dv_len(ui, "dz", dz, EPS, BIG);
            });
            egui::CollapsingHeader::new("Vertices (8)").show(ui, |ui| {
                for (i, v) in vertices.iter_mut().enumerate() {
                    ui.horizontal(|ui| {
                        ui.label(egui::RichText::new(format!("v{}", i + 1)).weak());
                        agg.dv_len(ui, "x", &mut v[0], -BIG, BIG);
                        agg.dv_len(ui, "y", &mut v[1], -BIG, BIG);
                    });
                }
            });
        }
        Solid::Hype {
            rmin,
            rmax,
            inst,
            outst,
            dz,
        } => {
            ui.horizontal(|ui| {
                agg.dv_len(ui, "rmin", rmin, 0.0, (*rmax - EPS).max(0.0));
                agg.dv_len(ui, "rmax", rmax, *rmin + EPS, BIG);
                agg.dv_len(ui, "dz", dz, EPS, BIG);
            });
            ui.horizontal(|ui| {
                agg.dv_deg(ui, "inst", inst, 0.0, 85.0);
                agg.dv_deg(ui, "outst", outst, 0.0, 85.0);
            });
        }
        Solid::Paraboloid { rlo, rhi, dz } => {
            ui.horizontal(|ui| {
                agg.dv_len(ui, "rlo", rlo, 0.0, BIG);
                agg.dv_len(ui, "rhi", rhi, 0.0, BIG);
                agg.dv_len(ui, "dz", dz, EPS, BIG);
            });
        }
        Solid::Elcone { dx, dy, zmax, zcut } => {
            ui.horizontal(|ui| {
                agg.dv_len(ui, "dx", dx, EPS, BIG);
                agg.dv_len(ui, "dy", dy, EPS, BIG);
            });
            ui.horizontal(|ui| {
                agg.dv_len(ui, "zmax", zmax, EPS, BIG);
                agg.dv_len(ui, "zcut", zcut, EPS, *zmax);
            });
        }
        Solid::Polycone { phi, planes } => {
            agg.dv_phi(ui, phi);
            egui::CollapsingHeader::new(format!("Z planes ({})", planes.len())).show(ui, |ui| {
                for (i, pl) in planes.iter_mut().enumerate() {
                    ui.horizontal(|ui| {
                        ui.label(egui::RichText::new(format!("#{i}")).weak());
                        agg.dv_len(ui, "z", &mut pl.z, -BIG, BIG);
                        agg.dv_len(ui, "rmin", &mut pl.rmin, 0.0, pl.rmax);
                        agg.dv_len(ui, "rmax", &mut pl.rmax, pl.rmin, BIG);
                    });
                }
            });
        }
        Solid::Polyhedra { phi, sides, planes } => {
            agg.dv_phi(ui, phi);
            ui.horizontal(|ui| {
                ui.label(egui::RichText::new("sides").weak());
                let r = ui.add(egui::DragValue::new(sides).range(3..=1024));
                agg.track(&r);
            });
            egui::CollapsingHeader::new(format!("Z planes ({})", planes.len())).show(ui, |ui| {
                for (i, pl) in planes.iter_mut().enumerate() {
                    ui.horizontal(|ui| {
                        ui.label(egui::RichText::new(format!("#{i}")).weak());
                        agg.dv_len(ui, "z", &mut pl.z, -BIG, BIG);
                        agg.dv_len(ui, "rmin", &mut pl.rmin, 0.0, pl.rmax);
                        agg.dv_len(ui, "rmax", &mut pl.rmax, pl.rmin, BIG);
                    });
                }
            });
        }
        Solid::Xtru { polygon, sections } => {
            egui::CollapsingHeader::new(format!("Sections ({})", sections.len())).show(ui, |ui| {
                for (i, sc) in sections.iter_mut().enumerate() {
                    ui.horizontal(|ui| {
                        ui.label(egui::RichText::new(format!("#{i}")).weak());
                        agg.dv_len(ui, "z", &mut sc.z, -BIG, BIG);
                        agg.dv_len(ui, "x0", &mut sc.offset[0], -BIG, BIG);
                        agg.dv_len(ui, "y0", &mut sc.offset[1], -BIG, BIG);
                        agg.dv_len(ui, "s", &mut sc.scale, EPS, BIG);
                    });
                }
            });
            egui::CollapsingHeader::new(format!("Polygon ({} vertices)", polygon.len())).show(
                ui,
                |ui| {
                    for (i, pt) in polygon.iter_mut().enumerate() {
                        ui.horizontal(|ui| {
                            ui.label(egui::RichText::new(format!("v{i}")).weak());
                            agg.dv_len(ui, "x", &mut pt[0], -BIG, BIG);
                            agg.dv_len(ui, "y", &mut pt[1], -BIG, BIG);
                        });
                    }
                },
            );
        }
        Solid::Boolean { .. } | Solid::MultiUnion(_) => {
            return boolean_tree_ui(ui, g, solid_id, dragging_solid, edit_operand);
        }
        Solid::Transformed { solid: inner, .. } => {
            row(ui, "base", short_name(&g.solids[*inner as usize].name));
            if let Some(a) = solid_section(ui, g, *inner, dragging_solid, edit_operand) {
                return Some(a);
            }
            return None;
        }
        Solid::GenericPolycone { .. }
        | Solid::HalfSpace { .. }
        | Solid::SurfaceRegion { .. }
        | Solid::Unsupported { .. } => {
            ui.weak("Editing not available for this solid kind.");
        }
    }

    if agg.started {
        Some(Asked::BeginSolidDrag(solid_id))
    } else if agg.stopped {
        Some(Asked::CommitSolidDrag)
    } else if agg.changed {
        if agg.dragged || dragging_solid {
            Some(Asked::StepSolidDrag(s))
        } else {
            Some(Asked::SetSolid(solid_id, s))
        }
    } else {
        None
    }
}

fn boolean_tree_ui(
    ui: &mut egui::Ui,
    g: &Geometry,
    root_solid: u32,
    dragging_solid: bool,
    edit_operand: Option<OperandTarget>,
) -> Option<Asked> {
    let mut asked = None;
    let active = edit_operand.filter(|o| o.root_solid == root_solid);
    ui.label(egui::RichText::new("Boolean tree (click operand to edit):").small().weak());
    render_bool_node(ui, g, root_solid, root_solid, 0, active, &mut asked);

    if let Some(op) = active {
        ui.add_space(4.0);
        ui.separator();
        let side_lbl = match op.side {
            OperandSide::Left => "A (left)".to_string(),
            OperandSide::Right => "B (right)".to_string(),
            OperandSide::Node(i) => format!("Node {i}"),
        };
        let op_name = short_name(&g.solids[op.operand_solid as usize].name);
        ui.horizontal(|ui| {
            ui.strong(format!("Operand {side_lbl}: {op_name}"));
            if ui.small_button("×").on_hover_text("Deselect operand").clicked() {
                asked = Some(Asked::SelectOperand(None));
            }
        });

        // Edit operand transform on `op.bool_solid` (`Boolean` or `MultiUnion`).
        let cur_tf = match (&g.solids[op.bool_solid as usize].solid, op.side) {
            (Solid::Boolean { ta, .. }, OperandSide::Left) => Some(*ta),
            (Solid::Boolean { tb, .. }, OperandSide::Right) => Some(*tb),
            (Solid::MultiUnion(nodes), OperandSide::Node(i)) => nodes.get(i).map(|&(_, t)| t),
            _ => None,
        };
        if let Some(cur_tf) = cur_tf {
            let mut pos = cur_tf.local_to_parent_origin();
            let mut rot = cur_tf.to_boolean_euler_deg();
            let mut pos_agg = DragAgg::default();
            let mut rot_agg = DragAgg::default();
            ui.horizontal(|ui| {
                ui.label(egui::RichText::new("pos (mm)").weak());
                for (i, prefix) in ["x ", "y ", "z "].iter().enumerate() {
                    let r = ui.add(
                        egui::DragValue::new(&mut pos[i])
                            .prefix(*prefix)
                            .speed(0.5)
                            .max_decimals(3),
                    );
                    pos_agg.track(&r);
                }
            });
            ui.horizontal(|ui| {
                ui.label(egui::RichText::new("rot (°)").weak());
                for (i, prefix) in ["x ", "y ", "z "].iter().enumerate() {
                    let r = ui.add(
                        egui::DragValue::new(&mut rot[i])
                            .prefix(*prefix)
                            .speed(0.5)
                            .max_decimals(2),
                    );
                    rot_agg.track(&r);
                }
            });
            let started = pos_agg.started || rot_agg.started;
            let stopped = pos_agg.stopped || rot_agg.stopped;
            let changed = pos_agg.changed || rot_agg.changed;
            let dragged = pos_agg.dragged || rot_agg.dragged;
            if started {
                asked = Some(Asked::BeginSolidDrag(op.bool_solid));
            } else if stopped {
                asked = Some(Asked::CommitSolidDrag);
            } else if changed {
                let mut next_tf = cur_tf;
                if pos_agg.changed {
                    next_tf = next_tf.with_mother_translation(pos);
                }
                if rot_agg.changed {
                    next_tf = next_tf.with_boolean_euler_deg(rot);
                }
                let next_solid = match (&g.solids[op.bool_solid as usize].solid, op.side) {
                    (Solid::Boolean { op: bool_op, a, b, tb, .. }, OperandSide::Left) => {
                        Solid::Boolean {
                            op: *bool_op,
                            a: *a,
                            b: *b,
                            ta: next_tf,
                            tb: *tb,
                        }
                    }
                    (Solid::Boolean { op: bool_op, a, b, ta, .. }, OperandSide::Right) => {
                        Solid::Boolean {
                            op: *bool_op,
                            a: *a,
                            b: *b,
                            ta: *ta,
                            tb: next_tf,
                        }
                    }
                    (Solid::MultiUnion(nodes), OperandSide::Node(i)) if i < nodes.len() => {
                        let mut next = nodes.clone();
                        next[i].1 = next_tf;
                        Solid::MultiUnion(next)
                    }
                    _ => g.solids[op.bool_solid as usize].solid.clone(),
                };
                if dragged || dragging_solid {
                    asked = Some(Asked::StepSolidDrag(next_solid));
                } else {
                    asked = Some(Asked::SetSolid(op.bool_solid, next_solid));
                }
            }
        }

        // Inline primitive parameter editor for the selected operand (when primitive).
        if !matches!(
            g.solids[op.operand_solid as usize].solid,
            Solid::Boolean { .. } | Solid::Transformed { .. } | Solid::MultiUnion(_)
        ) {
            ui.push_id(("operand_solid", op.operand_solid), |ui| {
                if let Some(a) = solid_section(ui, g, op.operand_solid, dragging_solid, None) {
                    asked = Some(a);
                }
            });
        }
    }
    asked
}

fn render_bool_node(
    ui: &mut egui::Ui,
    g: &Geometry,
    root_solid: u32,
    sid: u32,
    depth: usize,
    active: Option<OperandTarget>,
    asked: &mut Option<Asked>,
) {
    if depth > 12 {
        return;
    }
    match g.solids[sid as usize].solid {
        Solid::Boolean { op, a, b, .. } => {
            let op_str = match op {
                talaia::solid::BoolOp::Union => "Union (+)",
                talaia::solid::BoolOp::Subtraction => "Subtraction (−)",
                talaia::solid::BoolOp::Intersection => "Intersection (∩)",
            };
            ui.label(egui::RichText::new(op_str).small().strong());
            ui.indent(("bool_node", sid, depth), |ui| {
                for (side, tag, child) in [
                    (OperandSide::Left, "A", a),
                    (OperandSide::Right, "B", b),
                ] {
                    let tgt = OperandTarget {
                        root_solid,
                        bool_solid: sid,
                        side,
                        operand_solid: child,
                    };
                    let sel = active == Some(tgt);
                    let cname = short_name(&g.solids[child as usize].name);
                    let ckind = g.solids[child as usize].solid.kind_name();
                    if ui
                        .selectable_label(sel, format!("{tag}: {cname} ({ckind})"))
                        .on_hover_text("Click to edit operand transform (and parameters); press T for 3D gizmo")
                        .clicked()
                    {
                        *asked = Some(Asked::SelectOperand(if sel { None } else { Some(tgt) }));
                    }
                    if matches!(
                        g.solids[child as usize].solid,
                        Solid::Boolean { .. } | Solid::Transformed { .. } | Solid::MultiUnion(_)
                    ) {
                        render_bool_node(ui, g, root_solid, child, depth + 1, active, asked);
                    }
                }
            });
        }
        Solid::MultiUnion(ref nodes) => {
            ui.label(
                egui::RichText::new(format!("MultiUnion ({} nodes)", nodes.len()))
                    .small()
                    .strong(),
            );
            ui.indent(("multi_union_node", sid, depth), |ui| {
                for (i, &(child, _)) in nodes.iter().enumerate() {
                    let tgt = OperandTarget {
                        root_solid,
                        bool_solid: sid,
                        side: OperandSide::Node(i),
                        operand_solid: child,
                    };
                    let sel = active == Some(tgt);
                    let cname = short_name(&g.solids[child as usize].name);
                    let ckind = g.solids[child as usize].solid.kind_name();
                    if ui
                        .selectable_label(sel, format!("#{i}: {cname} ({ckind})"))
                        .on_hover_text("Click to edit node transform (and parameters); press T for 3D gizmo")
                        .clicked()
                    {
                        *asked = Some(Asked::SelectOperand(if sel { None } else { Some(tgt) }));
                    }
                    if matches!(
                        g.solids[child as usize].solid,
                        Solid::Boolean { .. } | Solid::Transformed { .. } | Solid::MultiUnion(_)
                    ) {
                        render_bool_node(ui, g, root_solid, child, depth + 1, active, asked);
                    }
                }
            });
        }
        Solid::Transformed { solid: inner, .. } => {
            render_bool_node(ui, g, root_solid, inner, depth + 1, active, asked);
        }
        _ => {}
    }
}
