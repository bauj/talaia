//! The inspector (llevant `panels/inspector/`), first version: the page of what is
//! picked. Its path level by level (each level picks that ancestor), its volume, solid
//! and material, the placement's transform in its mother, and the point.

use talaia::geometry::VolumeKind;
use talaia::view::short_name;
use talaia::{Geometry, Status};
use talaia_scene::CompiledHiding;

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
pub fn ui(
    ui: &mut egui::Ui,
    g: &Geometry,
    picked: Option<&Picked>,
    hiding: &CompiledHiding,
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

        if let Some(&p) = l.path.last() {
            let pl = &g.placements[p as usize];
            ui.separator();
            ui.strong("Placement in its mother");
            row(ui, "name", format!("{} [{}]", pl.name, pl.copy_number));
            // Mother → daughter, so the daughter's origin in the mother and its axes.
            let inv = pl.transform.inverse();
            row(ui, "origin", format!("{} mm", point(inv.apply([0.0; 3]))));
            let axes = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]
                .map(|a| inv.apply_dir(a));
            for (n, a) in ["x axis", "y axis", "z axis"].iter().zip(axes) {
                row(
                    ui,
                    n,
                    format!("{:.4}, {:.4}, {:.4}", a[0], a[1], a[2]),
                );
            }
            if pl.many {
                row(ui, "MANY", "yes");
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
