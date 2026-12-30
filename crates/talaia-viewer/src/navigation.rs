//! Moving the 3D camera, CAD style (llevant `navigation.rs`, decision 0012): middle-drag
//! orbits about the point under the cursor where the drag starts (over the background,
//! about the view's centre), Alt+middle-drag looks around, Shift+middle-drag or
//! right-drag slides, scroll moves towards the point under the cursor, W/A/S/D/Q/E fly
//! (Shift 4× faster, Ctrl 4× slower). The left button picks.
//!
//! What is under the cursor is the last hover pick (made on a worker): nothing is traced
//! on the UI thread.

use crate::document::{Document, Where};

fn background_zoom_depth(
    orbit: &crate::camera::Orbit,
    picked_box: Option<talaia::Aabb>,
) -> f64 {
    let eye = orbit.eye();
    let fw = orbit.forward();
    let min_bg = (0.01 * orbit.radius).max(1.0);
    picked_box
        .and_then(|b| {
            let c = b.center();
            let d = (0..3).map(|k| (c[k] - eye[k]) * fw[k]).sum::<f64>();
            (d > 1e-3 && d.is_finite()).then_some(d)
        })
        .unwrap_or_else(|| orbit.state.distance.max(min_bg))
}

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
        let eye = doc.orbit.eye();
        let fw = doc.orbit.forward();
        let depth_of = |pt: talaia::Vec3| -> Option<f64> {
            let d = (0..3).map(|k| (pt[k] - eye[k]) * fw[k]).sum::<f64>();
            (d > 1e-3 && d.is_finite()).then_some(d)
        };
        let p = under()
            .filter(|&pt| depth_of(pt).is_some())
            .unwrap_or_else(|| {
                // Over the background: intersect the cursor ray with a reference depth
                // plane (the picked object's center if in front of the eye, else orbit
                // distance floored relative to the scene radius so empty-space scrolling
                // cannot collapse distance to 1e-3 mm and freeze zoom).
                let ref_depth = background_zoom_depth(
                    &doc.orbit,
                    doc.picked.as_ref().and_then(|pk| pk.world_box),
                );
                let cam = doc.camera.clone();
                match (cam, response.hover_pos()) {
                    (Some(cam), Some(pos)) => {
                        let ppp = ui.ctx().pixels_per_point();
                        let i = (((pos.x - rect.min.x) * ppp) as usize).min(cam.width - 1);
                        let j = (((pos.y - rect.min.y) * ppp) as usize).min(cam.height - 1);
                        let dir = cam.direction(i, j);
                        let cos_a = (0..3).map(|k| dir[k] * fw[k]).sum::<f64>();
                        let t = if cos_a.abs() > 1e-3 {
                            ref_depth / cos_a
                        } else {
                            ref_depth
                        };
                        cam.point(i, j, t)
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::camera::{CameraState, Orbit};
    use talaia::Aabb;

    #[test]
    fn background_zoom_depth_uses_picked_box_and_never_collapses() {
        let mut orbit = Orbit {
            state: CameraState {
                target: [0.0, 0.0, 0.0],
                distance: 1e-3, // collapsed distance
                yaw_deg: 0.0,
                pitch_deg: 0.0,
                fov_deg: 45.0,
                ortho: false,
            },
            radius: 1000.0,
        };
        // No selection: floored at 1% of scene radius (10 mm), never 1e-3 mm.
        assert!((background_zoom_depth(&orbit, None) - 10.0).abs() < 1e-9);

        // With a selected object 500 mm in front of the eye, uses its center depth.
        let picked = Aabb {
            lo: [-510.0, -10.0, -10.0],
            hi: [-490.0, 10.0, 10.0],
        };
        // Eye is at (+1e-3, 0, 0), forward is (-1, 0, 0), so x = -500 is ~500 mm ahead.
        let d = background_zoom_depth(&orbit, Some(picked));
        assert!((d - 500.001).abs() < 1e-6, "d={d}");

        // If the selected object is behind the eye, falls back to the floored distance.
        orbit.state.target = [-600.0, 0.0, 0.0];
        let d_behind = background_zoom_depth(&orbit, Some(picked));
        assert!((d_behind - 10.0).abs() < 1e-9, "d_behind={d_behind}");
    }
}
