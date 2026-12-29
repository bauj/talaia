//! The axes in a corner of the 3D view, turning with the camera: click the
//! end of an axis to look along it (from +x, -y, above...), keeping what
//! the view is centred on and how far away it is. From llevant's `gizmo.rs`.

use crate::camera::Orbit;
use crate::handles::Proj;
use crate::slice::SliceState;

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

/// Draw the world-origin XYZ coordinate axes `(0, 0, 0)` in the 3D view.
pub fn draw_origin_axes_3d(proj: &Proj<'_>, len_mm: f64, painter: &egui::Painter) {
    let origin = [0.0, 0.0, 0.0];
    let Some(o_pos) = proj.to_screen(origin) else {
        return;
    };
    let len = len_mm.max(1e-3);
    let axes = [
        ("X", [len, 0.0, 0.0], COLOURS[0]),
        ("Y", [0.0, len, 0.0], COLOURS[1]),
        ("Z", [0.0, 0.0, len], COLOURS[2]),
    ];
    let eye = proj.cam.eye;
    let mut order: Vec<(usize, f64)> = axes
        .iter()
        .enumerate()
        .map(|(k, (_, tip, _))| {
            let d2 = (0..3).map(|i| (tip[i] - eye[i]).powi(2)).sum::<f64>();
            (k, d2)
        })
        .collect();
    // Draw farthest axis first so closer axes sit on top.
    order.sort_by(|a, b| b.1.total_cmp(&a.1));

    for (k, _) in order {
        let (label, tip, col) = axes[k];
        let Some(t_pos) = proj.to_screen(tip) else {
            continue;
        };
        painter.line_segment(
            [o_pos, t_pos],
            egui::Stroke::new(3.5, egui::Color32::from_black_alpha(170)),
        );
        painter.line_segment([o_pos, t_pos], egui::Stroke::new(2.0, col));
        painter.circle_filled(t_pos, 3.0, col);
        let dir = t_pos - o_pos;
        let dlen = dir.length();
        if dlen > 6.0 {
            let lbl_pos = t_pos + dir * (10.0 / dlen);
            painter.text(
                lbl_pos,
                egui::Align2::CENTER_CENTER,
                label,
                egui::FontId::proportional(11.0),
                col,
            );
        }
    }
    painter.circle_filled(o_pos, 3.0, egui::Color32::WHITE);
    painter.circle_stroke(o_pos, 3.0, egui::Stroke::new(1.0, egui::Color32::BLACK));
}

/// Draw the projected world-origin axes and a small bottom-left coordinate triad in the
/// 2D slice view.
pub fn draw_axes_slice(state: &SliceState, rect: egui::Rect, painter: &egui::Painter) {
    let (u_label, u_col, v_label, v_col) = if let Some(r) = state.radial {
        let ax = r.axis_index();
        let (vl, vc) = match ax {
            Some(0) => ("X", COLOURS[0]),
            Some(1) => ("Y", COLOURS[1]),
            Some(2) => ("Z", COLOURS[2]),
            _ => ("axis", egui::Color32::from_rgb(200, 200, 200)),
        };
        ("r", egui::Color32::from_rgb(245, 190, 70), vl, vc)
    } else {
        let (a, b) = crate::slice::plane_axes(state.axis);
        let names = ["X", "Y", "Z"];
        (names[a], COLOURS[a], names[b], COLOURS[b])
    };

    // 1. Projected world-origin axes (when origin is inside the slice viewport).
    let frame = state.frame();
    let mpp = state.width / rect.width().max(1.0) as f64;
    let c = rect.center();
    let ([ou, ov], _) = frame.coords([0.0, 0.0, 0.0]);
    let o_pos = egui::pos2(
        c.x + ((ou - state.centre[0]) / mpp) as f32,
        c.y - ((ov - state.centre[1]) / mpp) as f32,
    );
    if rect.expand(40.0).contains(o_pos) {
        let len_px = 36.0;
        let ux = o_pos + egui::vec2(len_px, 0.0);
        let vy = o_pos + egui::vec2(0.0, -len_px);
        painter.line_segment(
            [o_pos, ux],
            egui::Stroke::new(3.0, egui::Color32::from_black_alpha(150)),
        );
        painter.line_segment([o_pos, ux], egui::Stroke::new(1.8, u_col));
        painter.line_segment(
            [o_pos, vy],
            egui::Stroke::new(3.0, egui::Color32::from_black_alpha(150)),
        );
        painter.line_segment([o_pos, vy], egui::Stroke::new(1.8, v_col));
        painter.circle_filled(o_pos, 2.8, egui::Color32::WHITE);
        painter.circle_stroke(o_pos, 2.8, egui::Stroke::new(1.0, egui::Color32::BLACK));
        painter.text(
            ux + egui::vec2(8.0, 0.0),
            egui::Align2::CENTER_CENTER,
            u_label,
            egui::FontId::proportional(10.5),
            u_col,
        );
        painter.text(
            vy + egui::vec2(0.0, -8.0),
            egui::Align2::CENTER_CENTER,
            v_label,
            egui::FontId::proportional(10.5),
            v_col,
        );
    }

    // 2. Small bottom-left corner triad (always visible regardless of pan/zoom).
    if rect.width() > 90.0 && rect.height() > 90.0 {
        let base = egui::pos2(rect.min.x + 18.0, rect.max.y - 18.0);
        let arm = 26.0;
        let bg = egui::Rect::from_min_max(
            egui::pos2(rect.min.x + 6.0, rect.max.y - 54.0),
            egui::pos2(rect.min.x + 56.0, rect.max.y - 6.0),
        );
        painter.rect_filled(bg, 4.0, egui::Color32::from_black_alpha(130));
        let tx = base + egui::vec2(arm, 0.0);
        let ty = base + egui::vec2(0.0, -arm);
        painter.line_segment([base, tx], egui::Stroke::new(2.0, u_col));
        painter.line_segment([base, ty], egui::Stroke::new(2.0, v_col));
        painter.circle_filled(base, 2.2, egui::Color32::WHITE);
        painter.text(
            tx + egui::vec2(6.0, 0.0),
            egui::Align2::CENTER_CENTER,
            u_label,
            egui::FontId::proportional(10.0),
            u_col,
        );
        painter.text(
            ty + egui::vec2(0.0, -6.0),
            egui::Align2::CENTER_CENTER,
            v_label,
            egui::FontId::proportional(10.0),
            v_col,
        );
    }
}
