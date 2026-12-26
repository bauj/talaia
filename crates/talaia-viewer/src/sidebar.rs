//! Left-hand sidebar (llevant Explore workspace): **Find** (selection rules, matching
//! volumes, hide/isolate/frame actions) and **Materials** (filterable legend with colour
//! swatches and show/hide toggles).

use talaia::geometry::VolumeKind;
use talaia::hit::is_gas;
use talaia::view::short_name;
use talaia::Geometry;
use talaia_render::colours::{material_colour, volume_colour};
use talaia_scene::Rule;

use crate::document::{Document, with_contents};
use crate::places::{self, PlacesAction, PlacesState};
use crate::problems::{self, ProblemsAction, ProblemsState};

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum SidebarTab {
    #[default]
    Find,
    Materials,
    Problems,
    Places,
}

/// Persistent UI state for the left sidebar (not undoable).
#[derive(Default)]
pub struct SidebarState {
    pub tab: SidebarTab,
    pub rule_text: String,
    pub rule_error: Option<String>,
    pub material_filter: String,
    pub problems: ProblemsState,
    pub places: PlacesState,
    /// Cached per-material volume counts and sorted material indices for the open
    /// geometry, invalidated when the geometry pointer changes.
    cached_geom: usize,
    material_rows: Vec<(usize, usize)>,
}

impl SidebarState {
    fn ensure_materials(&mut self, g: &Geometry) {
        let ptr = (g as *const Geometry) as usize;
        if self.cached_geom == ptr {
            return;
        }
        self.cached_geom = ptr;
        let mut counts = vec![0usize; g.materials.len()];
        for v in &g.volumes {
            if let VolumeKind::Solid { material, .. } = v.kind {
                counts[material as usize] += 1;
            }
        }
        let mut rows: Vec<(usize, usize)> = counts
            .into_iter()
            .enumerate()
            .filter(|&(_, c)| c > 0)
            .collect();
        rows.sort_by(|&(ia, ca), &(ib, cb)| {
            cb.cmp(&ca)
                .then_with(|| g.materials[ia].name.cmp(&g.materials[ib].name))
        });
        self.material_rows = rows;
    }
}

/// Action requested by the sidebar UI.
pub enum SidebarAction {
    SelectRule(Rule),
    ClearSelection,
    HideRule(Rule),
    RemoveHideRule(usize),
    GhostRule(Rule),
    RemoveGhostRule(usize),
    ClearGhosts,
    Isolate(Option<Rule>),
    Frame,
    ShowAll,
    ToggleMaterial(String),
    Problems(ProblemsAction),
    Places(PlacesAction),
}

fn swatch(ui: &mut egui::Ui, rgb: [u8; 3]) {
    let (rect, _) = ui.allocate_exact_size(egui::vec2(10.0, 10.0), egui::Sense::hover());
    ui.painter()
        .rect_filled(rect, 2.0, egui::Color32::from_rgb(rgb[0], rgb[1], rgb[2]));
}

pub fn ui(ui: &mut egui::Ui, state: &mut SidebarState, doc: &Document) -> Option<SidebarAction> {
    let mut action = None;
    ui.horizontal(|ui| {
        ui.selectable_value(&mut state.tab, SidebarTab::Find, "Find");
        ui.selectable_value(&mut state.tab, SidebarTab::Materials, "Materials");
        let n = problems::badge_count(doc);
        let label = if n > 0 {
            format!("Problems ({n})")
        } else {
            "Problems".to_string()
        };
        ui.selectable_value(&mut state.tab, SidebarTab::Problems, label);
        ui.selectable_value(&mut state.tab, SidebarTab::Places, "Places");
    });
    ui.separator();

    // Active isolate banner (visible on all tabs).
    if let Some(iso) = &doc.scene.hiding.isolate {
        egui::Frame::group(ui.style()).show(ui, |ui| {
            ui.horizontal_wrapped(|ui| {
                ui.strong("Isolated:");
                ui.label(iso.to_string());
                if ui.small_button("Stop").clicked() {
                    action = Some(SidebarAction::Isolate(None));
                }
            });
        });
        ui.add_space(4.0);
    }

    let tab_action = match state.tab {
        SidebarTab::Find => find_tab(ui, state, doc),
        SidebarTab::Materials => materials_tab(ui, state, doc),
        SidebarTab::Problems => {
            problems::ui(ui, &mut state.problems, doc).map(SidebarAction::Problems)
        }
        SidebarTab::Places => places::ui(ui, &mut state.places, doc).map(SidebarAction::Places),
    };
    tab_action.or(action)
}

fn find_tab(ui: &mut egui::Ui, state: &mut SidebarState, doc: &Document) -> Option<SidebarAction> {
    let mut action = None;

    // Active hide rules.
    if !doc.scene.hiding.hide.is_empty() {
        ui.horizontal(|ui| {
            ui.strong(format!("Hidden ({})", doc.scene.hiding.hide.len()));
            if ui.small_button("Show all").clicked() {
                action = Some(SidebarAction::ShowAll);
            }
        });
        for (i, r) in doc.scene.hiding.hide.iter().enumerate() {
            ui.horizontal(|ui| {
                if ui
                    .small_button("×")
                    .on_hover_text("Remove hide rule")
                    .clicked()
                {
                    action = Some(SidebarAction::RemoveHideRule(i));
                }
                ui.label(r.to_string());
            });
        }
        ui.separator();
    }

    // Active ghost rules.
    if !doc.scene.hiding.ghost.is_empty() {
        ui.horizontal(|ui| {
            ui.strong(format!("Ghosts ({})", doc.scene.hiding.ghost.len()));
            if ui.small_button("No ghosts").clicked() {
                action = Some(SidebarAction::ClearGhosts);
            }
        });
        for (i, r) in doc.scene.hiding.ghost.iter().enumerate() {
            ui.horizontal(|ui| {
                if ui
                    .small_button("×")
                    .on_hover_text("Remove ghost rule")
                    .clicked()
                {
                    action = Some(SidebarAction::RemoveGhostRule(i));
                }
                ui.label(r.to_string());
            });
        }
        ui.separator();
    }

    // Rule input.
    ui.label("Selection rule");
    let resp = ui.add(
        egui::TextEdit::singleline(&mut state.rule_text)
            .hint_text("lv \"ECAL*\", mat G4_Fe, in lv INNE…")
            .desired_width(f32::INFINITY),
    );
    let submit = (resp.lost_focus() && ui.input(|i| i.key_pressed(egui::Key::Enter)))
        || ui.button("Select").clicked();
    if submit {
        let trimmed = state.rule_text.trim();
        if trimmed.is_empty() {
            state.rule_error = None;
            action = Some(SidebarAction::ClearSelection);
        } else {
            match trimmed.parse::<Rule>() {
                Ok(r) => match r.compile(&doc.g) {
                    Ok(_) => {
                        state.rule_error = None;
                        action = Some(SidebarAction::SelectRule(r));
                    }
                    Err(e) => state.rule_error = Some(e),
                },
                Err(e) => state.rule_error = Some(e),
            }
        }
    }
    if let Some(err) = &state.rule_error {
        ui.colored_label(ui.visuals().warn_fg_color, err);
    }

    ui.add_space(4.0);
    if let Some(sel) = &doc.selection {
        ui.horizontal_wrapped(|ui| {
            if ui
                .button("Hide")
                .on_hover_text("Hide selected volumes and their contents (H)")
                .clicked()
            {
                action = Some(SidebarAction::HideRule(with_contents(sel.rule.clone())));
            }
            if ui
                .button("Isolate")
                .on_hover_text("Show only selected volumes and their contents (Shift+H)")
                .clicked()
            {
                action = Some(SidebarAction::Isolate(Some(sel.rule.clone())));
            }
            if ui
                .button("Ghost")
                .on_hover_text("Draw selected volumes as semi-transparent ghost shells (G)")
                .clicked()
            {
                action = Some(SidebarAction::GhostRule(sel.rule.clone()));
            }
            if ui
                .button("Frame")
                .on_hover_text("Frame selection in 3D and slice (F)")
                .clicked()
            {
                action = Some(SidebarAction::Frame);
            }
            if ui.button("Clear").clicked() {
                action = Some(SidebarAction::ClearSelection);
            }
        });
        ui.separator();
        ui.label(format!("{} volumes match", sel.volume_list.len()));
        let row_h = ui.text_style_height(&egui::TextStyle::Body) + 4.0;
        let list = &sel.volume_list;
        egui::ScrollArea::vertical().id_salt("find_list").show_rows(
            ui,
            row_h,
            list.len(),
            |ui, range| {
                for idx in range {
                    let v = list[idx];
                    let vol = &doc.g.volumes[v as usize];
                    let label = short_name(&vol.name);
                    ui.horizontal(|ui| {
                        swatch(ui, volume_colour(&vol.name));
                        if ui
                            .add(egui::Label::new(label).sense(egui::Sense::click()))
                            .on_hover_text(&vol.name)
                            .clicked()
                        {
                            let r = Rule::Volumes(vec![vol.name.clone()]);
                            state.rule_text = r.to_string();
                            state.rule_error = None;
                            action = Some(SidebarAction::SelectRule(r));
                        }
                        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                            if ui
                                .small_button("Hide")
                                .on_hover_text("Hide this volume and its contents")
                                .clicked()
                            {
                                action = Some(SidebarAction::HideRule(with_contents(
                                    Rule::Volumes(vec![vol.name.clone()]),
                                )));
                            }
                            if ui
                                .small_button("Ghost")
                                .on_hover_text("Draw this volume as a ghost shell")
                                .clicked()
                            {
                                action = Some(SidebarAction::GhostRule(Rule::Volumes(vec![
                                    vol.name.clone(),
                                ])));
                            }
                        });
                    });
                }
            },
        );
    } else {
        ui.weak("Type a rule and press Enter to select volumes.");
        ui.weak("Examples: lv *Barrel*, mat G4_Fe, in lv INNE");
    }

    action
}

fn materials_tab(
    ui: &mut egui::Ui,
    state: &mut SidebarState,
    doc: &Document,
) -> Option<SidebarAction> {
    state.ensure_materials(&doc.g);
    let mut action = None;

    ui.horizontal(|ui| {
        ui.add(
            egui::TextEdit::singleline(&mut state.material_filter)
                .hint_text("Filter materials…")
                .desired_width(ui.available_width()),
        );
    });
    if !doc.scene.hiding.hidden_materials.is_empty() {
        ui.horizontal(|ui| {
            ui.label(format!(
                "{} hidden",
                doc.scene.hiding.hidden_materials.len()
            ));
            if ui.small_button("Show all").clicked() {
                action = Some(SidebarAction::ShowAll);
            }
        });
    }
    ui.separator();

    let needle = state.material_filter.trim().to_ascii_lowercase();
    let filtered: Vec<(usize, usize)> = state
        .material_rows
        .iter()
        .copied()
        .filter(|&(mi, _)| {
            needle.is_empty()
                || doc.g.materials[mi]
                    .name
                    .to_ascii_lowercase()
                    .contains(&needle)
        })
        .collect();

    let row_h = ui.text_style_height(&egui::TextStyle::Body) + 4.0;
    egui::ScrollArea::vertical()
        .id_salt("materials_list")
        .show_rows(ui, row_h, filtered.len(), |ui, range| {
            for idx in range {
                let (mi, count) = filtered[idx];
                let mat = &doc.g.materials[mi];
                let gas = is_gas(mat);
                let hidden_by_mat = doc.scene.hiding.is_material_hidden(&mat.name);
                let hidden_by_air = gas && doc.scene.hiding.hide_air;
                let mut shown = !hidden_by_mat && !hidden_by_air;
                ui.horizontal(|ui| {
                    let cb = ui.add_enabled(
                        !hidden_by_air,
                        egui::Checkbox::without_text(&mut shown),
                    );
                    let tip = if hidden_by_air {
                        "Hidden by Air/Gas toggle in the tool row"
                    } else if hidden_by_mat {
                        "Show this material"
                    } else {
                        "Hide this material (daughters stay visible)"
                    };
                    if cb.on_hover_text(tip).clicked() {
                        action = Some(SidebarAction::ToggleMaterial(mat.name.clone()));
                    }
                    swatch(ui, material_colour(&mat.name));
                    let name = short_name(&mat.name);
                    let text = if gas {
                        format!("{name} ({count}, gas)")
                    } else {
                        format!("{name} ({count})")
                    };
                    let rich = if !shown {
                        egui::RichText::new(text).weak()
                    } else {
                        egui::RichText::new(text)
                    };
                    if ui
                        .add(egui::Label::new(rich).sense(egui::Sense::click()))
                        .on_hover_text("Click to select volumes of this material")
                        .clicked()
                    {
                        let r = Rule::Materials(vec![mat.name.clone()]);
                        state.rule_text = r.to_string();
                        state.rule_error = None;
                        action = Some(SidebarAction::SelectRule(r));
                    }
                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        if ui
                            .small_button("Isolate")
                            .on_hover_text(format!("Show only volumes made of {}", mat.name))
                            .clicked()
                        {
                            action = Some(SidebarAction::Isolate(Some(Rule::Materials(vec![
                                mat.name.clone(),
                            ]))));
                        }
                    });
                });
            }
        });

    action
}
