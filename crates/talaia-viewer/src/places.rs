//! Places sidebar tab (llevant `panels/views.rs` + `panels/pins.rs`) and pin overlays
//! (llevant `overlay.rs`): named saved views and pinned 3D points with notes and banners.

use crate::document::Document;
use crate::handles::Proj;

/// Teal accent colour for pin markers and banners (matching llevant).
pub const PIN_COLOUR: egui::Color32 = egui::Color32::from_rgb(45, 212, 191);

/// Pins further off the slice plane than this (in screen points) are faded with no banner.
const NEAR_PLANE_PTS: f32 = 3.0;

#[derive(Default)]
pub struct PlacesState {
    view_name: String,
    view_names: Vec<String>,
    shown_views: Vec<String>,
    pin_notes: Vec<String>,
    shown_notes: Vec<String>,
}

pub enum PlacesAction {
    SaveView(String),
    GoToView(usize),
    RenameView(usize, String),
    DeleteView(usize),
    PinNote(usize, String),
    GoToPin(usize),
    RemovePin(usize),
    ClearPins,
}

pub fn ui(ui: &mut egui::Ui, state: &mut PlacesState, doc: &Document) -> Option<PlacesAction> {
    let mut action = None;
    egui::ScrollArea::vertical().id_salt("places_scroll").show(ui, |ui| {
        // --- Saved views ---
        ui.strong(if doc.views.is_empty() {
            "Saved views".to_string()
        } else {
            format!("Saved views ({})", doc.views.len())
        });
        ui.horizontal(|ui| {
            let hint = format!("view {}", doc.views.len() + 1);
            let r = ui.add(
                egui::TextEdit::singleline(&mut state.view_name)
                    .hint_text(&hint)
                    .desired_width(120.0),
            );
            let enter = r.lost_focus() && ui.input(|i| i.key_pressed(egui::Key::Enter));
            if ui
                .button("Save")
                .on_hover_text("Save current camera, slice, colours, hiding, and cuts")
                .clicked()
                || enter
            {
                let name = match state.view_name.trim() {
                    "" => hint,
                    n => n.to_string(),
                };
                action = Some(PlacesAction::SaveView(name));
                state.view_name.clear();
            }
        });
        if doc.views.is_empty() {
            ui.weak("Saved views restore camera, slice, colours, hiding, and cuts in one click.");
        } else {
            let current: Vec<String> = doc.views.iter().map(|v| v.name.clone()).collect();
            if state.shown_views != current {
                state.view_names = current.clone();
                state.shown_views = current;
            }
            ui.add_space(4.0);
            for (k, v) in doc.views.iter().enumerate() {
                ui.horizontal(|ui| {
                    if ui
                        .small_button("Go")
                        .on_hover_text("Go back to this view (pins stay as they are)")
                        .clicked()
                    {
                        action = Some(PlacesAction::GoToView(k));
                    }
                    let r = ui.add(
                        egui::TextEdit::singleline(&mut state.view_names[k]).desired_width(115.0),
                    );
                    if r.lost_focus() {
                        let trimmed = state.view_names[k].trim();
                        if !trimmed.is_empty() && trimmed != v.name {
                            action = Some(PlacesAction::RenameView(k, trimmed.to_string()));
                        } else {
                            state.view_names[k] = v.name.clone();
                        }
                    }
                    if ui
                        .small_button("×")
                        .on_hover_text("Delete saved view")
                        .clicked()
                    {
                        action = Some(PlacesAction::DeleteView(k));
                    }
                });
                let c = v.camera.target;
                ui.weak(format!("  ({:.0}, {:.0}, {:.0}) mm", c[0], c[1], c[2]));
            }
        }

        ui.add_space(8.0);
        ui.separator();
        ui.add_space(4.0);

        // --- Pins ---
        let pins = &doc.scene.pins;
        ui.horizontal(|ui| {
            ui.strong(if pins.is_empty() {
                "Pins".to_string()
            } else {
                format!("Pins ({})", pins.len())
            });
            if !pins.is_empty()
                && ui
                    .small_button("Remove all")
                    .on_hover_text("Remove every pin")
                    .clicked()
            {
                action = Some(PlacesAction::ClearPins);
            }
        });
        if pins.is_empty() {
            ui.weak("Right-click any point → Pin here, or click Pin in the Inspector.");
        } else {
            let current: Vec<String> = pins.iter().map(|p| p.note.clone()).collect();
            if state.shown_notes != current {
                state.pin_notes = current.clone();
                state.shown_notes = current;
            }
            ui.add_space(4.0);
            for (k, pin) in pins.iter().enumerate() {
                ui.horizontal(|ui| {
                    ui.colored_label(PIN_COLOUR, egui::RichText::new(format!("{}", k + 1)).strong());
                    let r = ui.add(
                        egui::TextEdit::singleline(&mut state.pin_notes[k])
                            .hint_text("note")
                            .desired_width(105.0),
                    );
                    if r.lost_focus() && state.pin_notes[k] != pin.note {
                        action = Some(PlacesAction::PinNote(k, state.pin_notes[k].clone()));
                    }
                    if ui
                        .small_button("Go")
                        .on_hover_text("Select this point and slice through it")
                        .clicked()
                    {
                        action = Some(PlacesAction::GoToPin(k));
                    }
                    if ui.small_button("×").on_hover_text("Remove pin").clicked() {
                        action = Some(PlacesAction::RemovePin(k));
                    }
                });
                let p = pin.point;
                let summary = doc
                    .pin_info
                    .get(k)
                    .and_then(|o| o.as_ref())
                    .map(|info| info.summary.as_str())
                    .unwrap_or("…");
                ui.weak(format!("  ({:.1}, {:.1}, {:.1}) · {summary}", p[0], p[1], p[2]));
            }
        }
    });
    action
}

/// Draw every pin and its banner over the 3D view.
pub fn draw_pins_3d(proj: &Proj<'_>, doc: &Document, painter: &egui::Painter) {
    if doc.scene.pins.is_empty() {
        return;
    }
    let rect = proj.rect;
    let painter = painter.with_clip_rect(rect);
    for (k, pin) in doc.scene.pins.iter().enumerate() {
        let Some(pos) = proj.to_screen(pin.point) else {
            continue;
        };
        if !rect.contains(pos) {
            continue;
        }
        draw_marker(&painter, pos, PIN_COLOUR);
        let title = pin_title(k, &pin.note);
        let subtitle = doc
            .pin_info
            .get(k)
            .and_then(|o| o.as_ref())
            .map(|i| i.summary.as_str());
        draw_banner(&painter, rect, pos, PIN_COLOUR, &title, subtitle);
    }
}

/// Draw every pin over the 2D slice view. Pins further than `NEAR_PLANE_PTS` off the
/// slice plane are drawn as a faded dot without a banner.
pub fn draw_pins_slice(painter: &egui::Painter, rect: egui::Rect, doc: &Document) {
    if doc.scene.pins.is_empty() {
        return;
    }
    let painter = painter.with_clip_rect(rect);
    let f = doc.slice.frame();
    let s = &doc.slice.state;
    let pts_per_mm = rect.width() as f64 / s.width.max(1e-9);
    let aspect = (rect.width() / rect.height().max(1.0)) as f64;
    let h = s.width / aspect.max(1e-6);
    for (k, pin) in doc.scene.pins.iter().enumerate() {
        let ([u, v], off_mm) = f.coords(pin.point);
        let nx = ((u - s.centre[0]) / s.width + 0.5) as f32;
        let ny = (0.5 - (v - s.centre[1]) / h) as f32;
        let pos = egui::pos2(rect.left() + nx * rect.width(), rect.top() + ny * rect.height());
        if !rect.contains(pos) {
            continue;
        }
        let off_pts = (off_mm.abs() * pts_per_mm) as f32;
        if off_pts > NEAR_PLANE_PTS {
            draw_marker(&painter, pos, PIN_COLOUR.gamma_multiply(0.45));
            continue;
        }
        draw_marker(&painter, pos, PIN_COLOUR);
        let title = pin_title(k, &pin.note);
        let subtitle = doc
            .pin_info
            .get(k)
            .and_then(|o| o.as_ref())
            .map(|i| i.summary.as_str());
        draw_banner(&painter, rect, pos, PIN_COLOUR, &title, subtitle);
    }
}

fn pin_title(k: usize, note: &str) -> String {
    if note.is_empty() {
        format!("Pin {}", k + 1)
    } else {
        format!("{} · {note}", k + 1)
    }
}

fn draw_marker(painter: &egui::Painter, pos: egui::Pos2, colour: egui::Color32) {
    painter.circle_filled(pos, 5.5, egui::Color32::from_black_alpha(180));
    painter.circle_filled(pos, 3.8, colour);
}

fn draw_banner(
    painter: &egui::Painter,
    rect: egui::Rect,
    pos: egui::Pos2,
    accent: egui::Color32,
    title: &str,
    subtitle: Option<&str>,
) {
    let title_font = egui::FontId::proportional(12.0);
    let sub_font = egui::FontId::monospace(10.5);
    let title_galley = painter.layout_no_wrap(title.to_string(), title_font, egui::Color32::WHITE);
    let sub_galley = subtitle
        .filter(|s| !s.is_empty())
        .map(|s| painter.layout_no_wrap(s.to_string(), sub_font, egui::Color32::from_gray(200)));

    let pad_x = 6.0;
    let pad_y = 3.0;
    let text_w = title_galley
        .size()
        .x
        .max(sub_galley.as_ref().map_or(0.0, |g| g.size().x));
    let text_h = title_galley.size().y
        + sub_galley.as_ref().map_or(0.0, |g| g.size().y + 1.0);
    let box_size = egui::vec2(text_w + 2.0 * pad_x, text_h + 2.0 * pad_y);

    // Place to the right-above the pin, clamped inside `rect`.
    let mut top_left = egui::pos2(pos.x + 8.0, pos.y - box_size.y - 6.0);
    if top_left.x + box_size.x > rect.right() - 4.0 {
        top_left.x = (pos.x - box_size.x - 8.0).max(rect.left() + 4.0);
    }
    if top_left.y < rect.top() + 4.0 {
        top_left.y = (pos.y + 8.0).min(rect.bottom() - box_size.y - 4.0);
    }
    let box_rect = egui::Rect::from_min_size(top_left, box_size);
    painter.rect(
        box_rect,
        3.0,
        egui::Color32::from_rgba_unmultiplied(18, 18, 22, 220),
        egui::Stroke::new(1.0, accent.gamma_multiply(0.85)),
        egui::StrokeKind::Inside,
    );
    let mut y = top_left.y + pad_y;
    let title_h = title_galley.size().y;
    painter.galley(egui::pos2(top_left.x + pad_x, y), title_galley, egui::Color32::WHITE);
    if let Some(sg) = sub_galley {
        y += title_h + 1.0;
        painter.galley(egui::pos2(top_left.x + pad_x, y), sg, egui::Color32::from_gray(200));
    }
}
