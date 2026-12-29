//! The axes in a corner of the 3D view, turning with the camera: click the
//! end of an axis to look along it (from +x, -y, above...), keeping what
//! the view is centred on and how far away it is. From llevant's `gizmo.rs`.

use crate::camera::Orbit;

/// Size of the gizmo's square (points).
const SIZE: f32 = 84.0;
/// Radius of an axis end's disc.
const END: f32 = 9.0;

/// The direction the eye sits in from the target for each end: ±x, ±y, ±z,
/// as yaw and pitch (degrees).
const ENDS: [(&str, [f32; 3], f64, f64); 6] = [
    ("X", [1.0, 0.0, 0.0], 0.0, 0.0),
    ("-X", [-1.0, 0.0, 0.0], 180.0, 0.0),
    ("Y", [0.0, 1.0, 0.0], 90.0, 0.0),
    ("-Y", [0.0, -1.0, 0.0], 270.0, 0.0),
    ("Z", [0.0, 0.0, 1.0], 270.0, 89.0),
    ("-Z", [0.0, 0.0, -1.0], 270.0, -89.0),
];

const COLOURS: [egui::Color32; 3] = [
    egui::Color32::from_rgb(230, 80, 80),
    egui::Color32::from_rgb(110, 200, 90),
    egui::Color32::from_rgb(90, 150, 255),
];

/// Draw the gizmo in the top right of `view` and snap `orbit` when an end
/// is clicked. Whether the pointer is over it (so that the view leaves the
/// click alone).
pub fn ui(ui: &mut egui::Ui, view: egui::Rect, orbit: &mut Orbit) -> bool {
    let rect = egui::Rect::from_min_size(
        egui::pos2(view.max.x - SIZE - 8.0, view.min.y + 8.0),
        egui::vec2(SIZE, SIZE),
    );
    if !view.contains_rect(rect) {
        return false;
    }
    let centre = rect.center();
    let reach = 0.5 * SIZE - END - 2.0;
    let cam = orbit.camera(64, 64, talaia::Cutaway::none());
    let [_, r, u] = cam.basis();
    let f = orbit.forward();
    let painter = ui.painter_at(rect);
    let bg = ui.visuals().extreme_bg_color.gamma_multiply(0.7);
    painter.circle_filled(centre, 0.5 * SIZE, bg);
    // Back to front, so that the ends nearer the eye cover the others.
    let mut ends: Vec<(usize, egui::Pos2, f32)> = ENDS
        .iter()
        .enumerate()
        .map(|(k, (_, d, ..))| {
            let d = d.map(|x| x as f64);
            let x = (d[0] * r[0] + d[1] * r[1] + d[2] * r[2]) as f32;
            let y = (d[0] * u[0] + d[1] * u[1] + d[2] * u[2]) as f32;
            let depth = (d[0] * f[0] + d[1] * f[1] + d[2] * f[2]) as f32;
            (k, centre + egui::vec2(x, -y) * reach, depth)
        })
        .collect();
    ends.sort_by(|a, b| b.2.total_cmp(&a.2));
    let pointer = ui.input(|i| i.pointer.hover_pos());
    let mut over = pointer.is_some_and(|p| (p - centre).length() < 0.5 * SIZE);
    let mut clicked = None;
    for &(k, pos, _) in &ends {
        let (name, ..) = ENDS[k];
        let colour = COLOURS[k / 2];
        let positive = k % 2 == 0;
        if positive {
            painter.line_segment([centre, pos], egui::Stroke::new(2.0, colour));
        }
        let id = ui.id().with(("gizmo", k));
        let hit = egui::Rect::from_center_size(pos, egui::vec2(2.0 * END, 2.0 * END));
        let resp = ui.interact(hit, id, egui::Sense::click());
        resp.widget_info(|| {
            egui::WidgetInfo::labeled(egui::WidgetType::Button, true, format!("View from {name}"))
        });
        let resp = resp.on_hover_text(format!("View from {name}"));
        let hot = resp.hovered();
        over |= hot;
        if positive {
            painter.circle_filled(
                pos,
                END,
                if hot {
                    colour.gamma_multiply(1.3)
                } else {
                    colour
                },
            );
            painter.text(
                pos,
                egui::Align2::CENTER_CENTER,
                name,
                egui::FontId::proportional(11.0),
                egui::Color32::BLACK,
            );
        } else {
            let fill = if hot { colour.gamma_multiply(0.6) } else { bg };
            painter.circle(pos, END - 1.0, fill, egui::Stroke::new(1.5, colour));
        }
        if resp.clicked() {
            clicked = Some(k);
        }
    }
    if let Some(k) = clicked {
        let (_, _, yaw, pitch) = ENDS[k];
        orbit.state.yaw_deg = yaw;
        orbit.state.pitch_deg = pitch;
    }
    over
}

/// Screen rectangle of the moveable XYZ triad widget inside `view`.
pub fn triad_rect(view: egui::Rect, offset: egui::Vec2) -> Option<egui::Rect> {
    const W: f32 = 72.0;
    if view.width() < W + 12.0 || view.height() < W + 12.0 {
        return None;
    }
    let max_x = (view.width() - W - 6.0).max(6.0);
    let max_y = (view.height() - W - 6.0).max(6.0);
    let x = offset.x.clamp(6.0, max_x);
    let y = offset.y.clamp(6.0, max_y);
    let min = egui::pos2(view.min.x + x, view.max.y - W - y);
    Some(egui::Rect::from_min_size(min, egui::vec2(W, W)))
}

/// Draw a moveable 3D XYZ triad widget anchored at the bottom-left of `view` (offset by
/// `offset`, updated when dragged). Projects world `(X, Y, Z)` onto the view's `(right,
/// up, out_normal)` basis; when `tilt_depth` is true (used in the 2D slice view), adds a
/// subtle depth tilt so the out-of-plane axis stays legible on axis-aligned and radial
/// slices alike. Returns `true` when the pointer is over or dragging the widget.
#[allow(clippy::too_many_arguments)]
pub fn triad_widget(
    ui: &mut egui::Ui,
    id_salt: &str,
    view: egui::Rect,
    right: talaia::Vec3,
    up: talaia::Vec3,
    out_normal: talaia::Vec3,
    tilt_depth: bool,
    offset: &mut egui::Vec2,
) -> bool {
    const W: f32 = 72.0;
    const ARM: f32 = 23.0;
    if view.width() < W + 12.0 || view.height() < W + 12.0 {
        return false;
    }

    let max_x = (view.width() - W - 6.0).max(6.0);
    let max_y = (view.height() - W - 6.0).max(6.0);
    offset.x = offset.x.clamp(6.0, max_x);
    offset.y = offset.y.clamp(6.0, max_y);

    let min = egui::pos2(view.min.x + offset.x, view.max.y - W - offset.y);
    let rect = egui::Rect::from_min_size(min, egui::vec2(W, W));

    let resp = ui.interact(rect, ui.id().with(id_salt), egui::Sense::click_and_drag());
    if resp.dragged_by(egui::PointerButton::Primary) {
        let d = resp.drag_delta();
        offset.x = (offset.x + d.x).clamp(6.0, max_x);
        offset.y = (offset.y - d.y).clamp(6.0, max_y);
        ui.ctx().set_cursor_icon(egui::CursorIcon::Grabbing);
    } else if resp.hovered() {
        ui.ctx().set_cursor_icon(egui::CursorIcon::Grab);
    }
    let resp = resp.on_hover_text("Drag to move XYZ axes");

    let min = egui::pos2(view.min.x + offset.x, view.max.y - W - offset.y);
    let rect = egui::Rect::from_min_size(min, egui::vec2(W, W));
    let centre = rect.center();

    let painter = ui.painter_at(rect);
    let bg = ui
        .visuals()
        .extreme_bg_color
        .gamma_multiply(if resp.hovered() || resp.dragged() { 0.85 } else { 0.65 });
    painter.rect_filled(rect, 6.0, bg);
    if resp.hovered() || resp.dragged() {
        painter.rect_stroke(
            rect,
            6.0,
            egui::Stroke::new(1.0, egui::Color32::from_white_alpha(80)),
            egui::StrokeKind::Inside,
        );
    }

    let world_axes: [(&str, talaia::Vec3, egui::Color32); 3] = [
        ("X", [1.0, 0.0, 0.0], COLOURS[0]),
        ("Y", [0.0, 1.0, 0.0], COLOURS[1]),
        ("Z", [0.0, 0.0, 1.0], COLOURS[2]),
    ];
    let dot3 = |a: talaia::Vec3, b: talaia::Vec3| a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
    let mut items: Vec<(usize, egui::Vec2, f32)> = world_axes
        .iter()
        .enumerate()
        .map(|(k, (_, d, _))| {
            let mut sx = dot3(*d, right) as f32;
            let mut sy = dot3(*d, up) as f32;
            let sz = dot3(*d, out_normal) as f32;
            if tilt_depth {
                // Subtle isometric depth hint so out-of-plane axes stay visible on
                // axis-aligned and radial slices.
                sx += 0.30 * sz;
                sy += 0.24 * sz;
            }
            (k, egui::vec2(sx, -sy) * ARM, sz)
        })
        .collect();
    // Farthest (smallest depth along out_normal) drawn first.
    items.sort_by(|a, b| a.2.total_cmp(&b.2));

    for (k, v, sz) in items {
        let (label, _, base_col) = world_axes[k];
        let col = if sz < -0.25 {
            base_col.gamma_multiply(0.65)
        } else {
            base_col
        };
        let tip = centre + v;
        let len = v.length();
        if len > 2.5 {
            painter.line_segment(
                [centre, tip],
                egui::Stroke::new(3.2, egui::Color32::from_black_alpha(150)),
            );
            painter.line_segment([centre, tip], egui::Stroke::new(2.0, col));
            painter.circle_filled(tip, 2.8, col);
            let lbl_pos = tip + v * (8.5 / len);
            painter.text(
                lbl_pos,
                egui::Align2::CENTER_CENTER,
                label,
                egui::FontId::proportional(10.5),
                col,
            );
        } else {
            // Nearly perpendicular to the screen: draw a dot + offset label.
            painter.circle_filled(centre, 3.5, col);
            painter.text(
                centre + egui::vec2(9.0, -9.0),
                egui::Align2::CENTER_CENTER,
                label,
                egui::FontId::proportional(10.5),
                col,
            );
        }
    }
    painter.circle_filled(centre, 2.4, egui::Color32::WHITE);
    painter.circle_stroke(centre, 2.4, egui::Stroke::new(0.8, egui::Color32::BLACK));

    resp.hovered() || resp.dragged()
}
