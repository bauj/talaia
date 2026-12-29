//! Moving the 3D camera, CAD style (llevant `navigation.rs`, decision 0012): middle-drag
//! orbits about the point under the cursor where the drag starts (over the background,
//! about the view's centre), Alt+middle-drag looks around, Shift+middle-drag or
//! right-drag slides, scroll moves towards the point under the cursor, W/A/S/D/Q/E fly
//! (Shift 4× faster, Ctrl 4× slower). The left button picks.
//!
//! What is under the cursor is the last hover pick (made on a worker): nothing is traced
//! on the UI thread.

use crate::document::{Document, Where};

pub fn navigate_3d(ui: &egui::Ui, response: &egui::Response, rect: egui::Rect, doc: &mut Document) {
    let mods = ui.input(|i| i.modifiers);
    let under = || match &doc.hovered {
        Some((Where::View3d, p)) => Some(p.point),
        _ => None,
    };
    let middle = response.dragged_by(egui::PointerButton::Middle);
    if response.drag_started_by(egui::PointerButton::Middle) {
        doc.drag_pivot = under();
    }
    if !middle || mods.shift {
        doc.drag_pivot = None;
    }
    if middle && !mods.shift {
        let d = response.drag_delta();
        if mods.alt {
            doc.orbit.look(d.x as f64, d.y as f64);
        } else {
            let pivot = doc.drag_pivot.unwrap_or(doc.orbit.state.target);
            doc.orbit.orbit_about(pivot, d.x as f64, d.y as f64);
        }
    }
    let panning = (middle && mods.shift) || response.dragged_by(egui::PointerButton::Secondary);
    if panning {
        let depth = *doc.pan_depth.get_or_insert_with(|| {
            let eye = doc.orbit.eye();
            let fw = doc.orbit.forward();
            let depth_of = |p: talaia::Vec3| -> Option<f64> {
                let d = (0..3).map(|i| (p[i] - eye[i]) * fw[i]).sum::<f64>();
                (d > 1e-3 && d.is_finite()).then_some(d)
            };
            under()
                .and_then(depth_of)
                .or_else(|| {
                    doc.picked
                        .as_ref()
                        .and_then(|pk| pk.world_box)
                        .and_then(|b| depth_of(b.center()))
                })
                .unwrap_or(doc.orbit.state.distance)
        });
        let d = response.drag_delta();
        doc.orbit.pan_at(d.x as f64, d.y as f64, rect.height() as f64, depth);
    } else {
        doc.pan_depth = None;
    }
    if !response.hovered() {
        return;
    }
    let scroll = ui.input(|i| i.smooth_scroll_delta.y) as f64;
    if scroll != 0.0 {
        let p = under().unwrap_or_else(|| {
            // Over the background: along the cursor's ray, as far as the target.
            let cam = doc.camera.clone();
            match (cam, response.hover_pos()) {
                (Some(cam), Some(pos)) => {
                    let ppp = ui.ctx().pixels_per_point();
                    let i = (((pos.x - rect.min.x) * ppp) as usize).min(cam.width - 1);
                    let j = (((pos.y - rect.min.y) * ppp) as usize).min(cam.height - 1);
                    cam.point(i, j, doc.orbit.state.distance)
                }
                _ => doc.orbit.state.target,
            }
        });
        doc.orbit.towards(p, scroll);
    }
    if !ui.ctx().egui_wants_keyboard_input() {
        use egui::Key;
        let (axes, dt) = ui.input(|i| {
            let k = |a: Key, b: Key| i.key_down(a) as i32 as f64 - i.key_down(b) as i32 as f64;
            (
                [k(Key::D, Key::A), k(Key::E, Key::Q), k(Key::W, Key::S)],
                i.stable_dt.min(0.1) as f64,
            )
        });
        if axes != [0.0; 3] {
            let mut speed = 0.25 * doc.orbit.radius;
            if mods.shift {
                speed *= 4.0;
            }
            if mods.ctrl {
                speed *= 0.25;
            }
            let s = speed * dt;
            doc.orbit.fly(s * axes[0], s * axes[1], s * axes[2]);
            ui.ctx().request_repaint();
        }
    }
}
