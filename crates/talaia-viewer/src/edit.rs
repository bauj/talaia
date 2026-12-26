//! Interactive 3D placement gizmo and 2D slice drag for moving and rotating placements
//! (`docs/superpowers/specs/2026-12-26-placement-editing-design.md`, §6.2–6.3).

use talaia::vec3::{add, cross, dot, norm, normalize, scale, sub};
use talaia::{Affine, Geometry, Vec3};

use crate::document::{Document, GizmoFrame};
use crate::handles::{Proj, handle_size};
use crate::ruler::Tool;

const GRAB: f32 = 9.0;
const STEP_DEG: f64 = 15.0;

const AXIS_COLOURS: [egui::Color32; 3] = [
    egui::Color32::from_rgb(230, 80, 80),
    egui::Color32::from_rgb(110, 200, 90),
    egui::Color32::from_rgb(90, 150, 255),
];

const COLOUR_CENTER: egui::Color32 = egui::Color32::from_rgb(255, 214, 10);

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Grip {
    Center,
    Axis(usize),
    Ring(usize),
}

struct Drag3d {
    grip: Grip,
    anchor: Vec3,
    axis_world: Vec3,
    world_to_mother: Affine,
    start_tf: Affine,
    start_origin_mother: Vec3,
    from: egui::Pos2,
    pressed_world: Vec3,
    hud: String,
}

struct DragSlice {
    start_world: Vec3,
    world_to_mother: Affine,
    start_tf: Affine,
    start_origin_mother: Vec3,
}

/// Interactive state for the 3D placement gizmo and 2D slice drag.
#[derive(Default)]
pub struct PlacementGizmo {
    drag_3d: Option<Drag3d>,
    drag_slice: Option<DragSlice>,
}

/// Composed `world → mother` transform for `path` (all placements strictly before the
/// target placement `*path.last()`).
pub fn world_to_mother(g: &Geometry, path: &[u32]) -> Affine {
    let mut t = Affine::IDENTITY;
    if path.len() > 1 {
        for &p in &path[..path.len() - 1] {
            t = g.placements[p as usize].transform.compose(&t);
        }
    }
    t
}

/// Anchor point (world space) and three unit gizmo axes (world space) for the picked
/// placement, or `None` if nothing non-world is picked.
fn gizmo_frame_world(doc: &Document) -> Option<(u32, Vec3, [Vec3; 3], Affine)> {
    let pk = doc.picked.as_ref()?;
    let path = pk.edit_path();
    let &p = path.last()?;
    let w2m = world_to_mother(&doc.g, &path);
    let m2w = w2m.inverse();
    let tf = doc.g.placements[p as usize].transform;
    let origin_world = m2w.apply(tf.local_to_parent_origin());
    let anchor = pk
        .world_box
        .filter(|b| b.is_finite() && !b.is_empty())
        .map_or(origin_world, |b| b.center());
    let basis_tf = match doc.gizmo_frame {
        GizmoFrame::Mother => m2w,
        GizmoFrame::Local => m2w.compose(&tf.inverse()),
    };
    let axes = [
        [1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [0.0, 0.0, 1.0],
    ]
    .map(|e| normalize(basis_tf.apply_dir(e)));
    Some((p, anchor, axes, w2m))
}

fn along(
    proj: &Proj<'_>,
    at: Vec3,
    dir: Vec3,
    step: f64,
    from: egui::Pos2,
    pos: egui::Pos2,
) -> Option<f64> {
    let a = proj.to_screen(at)?;
    let b = proj.to_screen(add(at, scale(dir, step)))?;
    let sx = (b.x - a.x) as f64;
    let sy = (b.y - a.y) as f64;
    let len2 = sx * sx + sy * sy;
    if len2 < 1e-4 {
        return None;
    }
    let dx = (pos.x - from.x) as f64;
    let dy = (pos.y - from.y) as f64;
    Some(step * (dx * sx + dy * sy) / len2)
}

fn hit_plane(proj: &Proj<'_>, pos: egui::Pos2, point: Vec3, normal: Vec3) -> Option<Vec3> {
    let (i, j) = proj.pixel(pos)?;
    let (o, d) = (proj.cam.origin(i, j), proj.cam.direction(i, j));
    let den = dot(d, normal);
    if den.abs() < 1e-6 {
        return None;
    }
    let t = dot(sub(point, o), normal) / den;
    (t > 0.0).then(|| add(o, scale(d, t)))
}

fn ring_basis(axis: Vec3) -> (Vec3, Vec3) {
    let a = normalize(axis);
    let ref_v = if a[0].abs() < 0.9 {
        [1.0, 0.0, 0.0]
    } else {
        [0.0, 1.0, 0.0]
    };
    let u = normalize(cross(a, ref_v));
    let v = cross(a, u);
    (u, v)
}

fn ring_distance(
    proj: &Proj<'_>,
    center: Vec3,
    axis: Vec3,
    radius: f64,
    cursor: egui::Pos2,
) -> Option<f32> {
    const N: usize = 48;
    let (u, v) = ring_basis(axis);
    let mut best = f32::INFINITY;
    let mut prev: Option<egui::Pos2> = None;
    for k in 0..=N {
        let th = std::f64::consts::TAU * (k as f64) / (N as f64);
        let (s, c) = th.sin_cos();
        let p = add(center, add(scale(u, radius * c), scale(v, radius * s)));
        let cur = proj.to_screen(p);
        if let (Some(a), Some(b)) = (prev, cur) {
            let ab = b - a;
            let len2 = ab.length_sq();
            let t = if len2 > 1e-6 {
                ((cursor - a).dot(ab) / len2).clamp(0.0, 1.0)
            } else {
                0.0
            };
            let d = (cursor - (a + ab * t)).length();
            if d < best {
                best = d;
            }
        }
        prev = cur;
    }
    best.is_finite().then_some(best)
}

fn pick_grip(
    proj: &Proj<'_>,
    anchor: Vec3,
    axes: &[Vec3; 3],
    radius: f64,
    cursor: egui::Pos2,
) -> Option<Grip> {
    let mut best: Option<(f32, Grip)> = None;
    if let Some(c) = proj.to_screen(anchor) {
        let d = (cursor - c).length();
        if d <= GRAB + 2.0 {
            best = Some((d, Grip::Center));
        }
    }
    for (a, &dir) in axes.iter().enumerate() {
        let tip = add(anchor, scale(dir, radius));
        if let Some(p) = proj.to_screen(tip) {
            let d = (cursor - p).length();
            if d <= GRAB + 2.0 && best.is_none_or(|(bd, _)| d < bd) {
                best = Some((d, Grip::Axis(a)));
            }
        }
        // Also allow grabbing along the outer half of the axis shaft.
        if let (Some(s0), Some(s1)) = (proj.to_screen(anchor), proj.to_screen(tip)) {
            let ab = s1 - s0;
            let len2 = ab.length_sq();
            if len2 > 16.0 {
                let t = ((cursor - s0).dot(ab) / len2).clamp(0.25, 1.0);
                let d = (cursor - (s0 + ab * t)).length();
                if d <= GRAB && best.is_none_or(|(bd, _)| d < bd) {
                    best = Some((d, Grip::Axis(a)));
                }
            }
        }
    }
    let ring_r = 0.8 * radius;
    for (a, &dir) in axes.iter().enumerate() {
        if let Some(d) = ring_distance(proj, anchor, dir, ring_r, cursor)
            && d <= GRAB
            && best.is_none_or(|(bd, _)| d < bd)
        {
            best = Some((d, Grip::Ring(a)));
        }
    }
    best.map(|(_, g)| g)
}

impl PlacementGizmo {
    pub fn dragging(&self) -> bool {
        self.drag_3d.is_some() || self.drag_slice.is_some()
    }

    pub fn cancel(&mut self, doc: &mut Document) {
        if self.drag_3d.take().is_some() || self.drag_slice.take().is_some() {
            doc.cancel_placement_drag();
        }
    }

    /// Handle 3D gizmo pointer input. Returns `true` if the gizmo claimed the event.
    pub fn input_3d(
        &mut self,
        proj: &Proj<'_>,
        response: &egui::Response,
        doc: &mut Document,
    ) -> bool {
        if doc.tool != Tool::Move {
            if self.drag_3d.is_some() {
                self.cancel(doc);
            }
            return false;
        }
        let Some((p, anchor, axes, w2m)) = gizmo_frame_world(doc) else {
            return false;
        };
        let r = handle_size(doc);

        if let Some(drag) = &mut self.drag_3d {
            if response.drag_stopped_by(egui::PointerButton::Primary)
                || !response.ctx.input(|i| i.pointer.primary_down())
            {
                self.drag_3d = None;
                doc.commit_placement_drag();
                return true;
            }
            if let Some(pos) = response.interact_pointer_pos() {
                let free = response
                    .ctx
                    .input(|i| i.modifiers.shift || i.modifiers.alt);
                match drag.grip {
                    Grip::Center => {
                        let view_n = normalize(sub(proj.cam.target, proj.cam.eye));
                        if let Some(cur) = hit_plane(proj, pos, drag.anchor, view_n) {
                            let dw = sub(cur, drag.pressed_world);
                            let dm = drag.world_to_mother.apply_dir(dw);
                            let tf = drag
                                .start_tf
                                .with_mother_translation(add(drag.start_origin_mother, dm));
                            drag.hud = format!("Δ {:.2} mm", norm(dm));
                            doc.step_placement_drag(tf);
                        }
                    }
                    Grip::Axis(a) => {
                        if let Some(dist) =
                            along(proj, drag.anchor, drag.axis_world, r, drag.from, pos)
                        {
                            let dw = scale(drag.axis_world, dist);
                            let dm = drag.world_to_mother.apply_dir(dw);
                            let tf = drag
                                .start_tf
                                .with_mother_translation(add(drag.start_origin_mother, dm));
                            let name = ["x", "y", "z"][a];
                            drag.hud = format!("Δ{name} {dist:+.2} mm");
                            doc.step_placement_drag(tf);
                        }
                    }
                    Grip::Ring(a) => {
                        if let Some(cur) = hit_plane(proj, pos, drag.anchor, drag.axis_world) {
                            let v0 = sub(drag.pressed_world, drag.anchor);
                            let v1 = sub(cur, drag.anchor);
                            if norm(v0) > 1e-6 && norm(v1) > 1e-6 {
                                let v0 = normalize(v0);
                                let v1 = normalize(v1);
                                let s = dot(drag.axis_world, cross(v0, v1));
                                let c = dot(v0, v1);
                                let mut deg = s.atan2(c).to_degrees();
                                if !free {
                                    deg = (deg / STEP_DEG).round() * STEP_DEG;
                                }
                                let mut axis_m =
                                    normalize(drag.world_to_mother.apply_dir(drag.axis_world));
                                if drag.world_to_mother.det() < 0.0 {
                                    axis_m = scale(axis_m, -1.0);
                                }
                                let tf = drag.start_tf.rotate_around_axis(axis_m, deg.to_radians());
                                let name = ["x", "y", "z"][a];
                                drag.hud = format!("Δr{name} {deg:+.1}°");
                                doc.step_placement_drag(tf);
                            }
                        }
                    }
                }
            }
            return true;
        }

        // Start a new drag if primary drag begins on a handle.
        if response.drag_started_by(egui::PointerButton::Primary)
            && let Some(pos) = response.interact_pointer_pos()
            && let Some(grip) = pick_grip(proj, anchor, &axes, r, pos)
        {
            let axis_world = match grip {
                Grip::Center => normalize(sub(proj.cam.target, proj.cam.eye)),
                Grip::Axis(a) | Grip::Ring(a) => axes[a],
            };
            let pressed_world = hit_plane(proj, pos, anchor, axis_world).unwrap_or(anchor);
            let start_tf = doc.g.placements[p as usize].transform;
            let start_origin_mother = start_tf.local_to_parent_origin();
            doc.begin_placement_drag(p);
            self.drag_3d = Some(Drag3d {
                grip,
                anchor,
                axis_world,
                world_to_mother: w2m,
                start_tf,
                start_origin_mother,
                from: pos,
                pressed_world,
                hud: String::new(),
            });
            return true;
        }

        // Hover cursor feedback.
        if let Some(pos) = response.hover_pos()
            && pick_grip(proj, anchor, &axes, r, pos).is_some()
        {
            response.ctx.set_cursor_icon(egui::CursorIcon::Grab);
        }
        false
    }

    /// Draw the 3D placement gizmo over the 3D viewport.
    pub fn overlay_3d(
        &self,
        proj: &Proj<'_>,
        response: &egui::Response,
        doc: &Document,
        painter: &egui::Painter,
    ) {
        if doc.tool != Tool::Move {
            return;
        }
        let Some((_, anchor, axes, _)) = gizmo_frame_world(doc) else {
            return;
        };
        let r = handle_size(doc);
        let hovered = if let Some(d) = &self.drag_3d {
            Some(d.grip)
        } else {
            response
                .hover_pos()
                .and_then(|pos| pick_grip(proj, anchor, &axes, r, pos))
        };

        // Rotation rings (drawn first, behind arrows).
        let ring_r = 0.8 * r;
        for (a, &dir) in axes.iter().enumerate() {
            let active = hovered == Some(Grip::Ring(a));
            let col = if active {
                AXIS_COLOURS[a]
            } else {
                AXIS_COLOURS[a].gamma_multiply(0.55)
            };
            let width = if active { 3.0 } else { 1.6 };
            let (u, v) = ring_basis(dir);
            const N: usize = 48;
            let mut pts = Vec::with_capacity(N + 1);
            for k in 0..=N {
                let th = std::f64::consts::TAU * (k as f64) / (N as f64);
                let (s, c) = th.sin_cos();
                let p = add(anchor, add(scale(u, ring_r * c), scale(v, ring_r * s)));
                if let Some(sp) = proj.to_screen(p) {
                    pts.push(sp);
                } else if pts.len() >= 2 {
                    painter.add(egui::Shape::line(
                        std::mem::take(&mut pts),
                        egui::Stroke::new(width, col),
                    ));
                } else {
                    pts.clear();
                }
            }
            if pts.len() >= 2 {
                painter.add(egui::Shape::line(pts, egui::Stroke::new(width, col)));
            }
        }

        // Translation arrows.
        let Some(c_pos) = proj.to_screen(anchor) else {
            return;
        };
        for (a, &dir) in axes.iter().enumerate() {
            let tip = add(anchor, scale(dir, r));
            let Some(t_pos) = proj.to_screen(tip) else {
                continue;
            };
            let active = hovered == Some(Grip::Axis(a));
            let col = AXIS_COLOURS[a];
            let w = if active { 3.5 } else { 2.2 };
            painter.line_segment([c_pos, t_pos], egui::Stroke::new(w, col));
            let dot_r = if active { 6.5 } else { 4.5 };
            painter.circle_filled(t_pos, dot_r, col);
            painter.circle_stroke(t_pos, dot_r, egui::Stroke::new(1.0, egui::Color32::WHITE));
            let label = ["X", "Y", "Z"][a];
            let dir2 = (t_pos - c_pos).normalized();
            painter.text(
                t_pos + dir2 * 11.0,
                egui::Align2::CENTER_CENTER,
                label,
                egui::FontId::proportional(11.0),
                col,
            );
        }

        // Centre free-move dot.
        let c_active = hovered == Some(Grip::Center);
        let cr = if c_active { 7.0 } else { 5.0 };
        painter.circle_filled(c_pos, cr, COLOUR_CENTER);
        painter.circle_stroke(c_pos, cr, egui::Stroke::new(1.2, egui::Color32::BLACK));

        // Live delta HUD while dragging.
        if let Some(d) = &self.drag_3d
            && !d.hud.is_empty()
            && let Some(pos) = response.interact_pointer_pos()
        {
            let p = pos + egui::vec2(14.0, -18.0);
            let galley = painter.layout_no_wrap(
                d.hud.clone(),
                egui::FontId::monospace(12.0),
                egui::Color32::WHITE,
            );
            let bg = egui::Rect::from_min_size(p - egui::vec2(4.0, 2.0), galley.size() + egui::vec2(8.0, 4.0));
            painter.rect_filled(bg, 3.0, egui::Color32::from_black_alpha(200));
            painter.galley(p, galley, egui::Color32::WHITE);
        }
    }

    /// Handle 2D slice drag in `Tool::Move` mode.
    pub fn input_slice(
        &mut self,
        events: &crate::slice::SliceEvents,
        doc: &mut Document,
    ) {
        if doc.tool != Tool::Move {
            if self.drag_slice.is_some() {
                self.cancel(doc);
            }
            return;
        }
        if let Some(drag) = &self.drag_slice {
            if events.drag_stopped.is_some() {
                self.drag_slice = None;
                doc.commit_placement_drag();
                return;
            }
            if let Some(cur) = events.dragged {
                let dw = sub(cur, drag.start_world);
                let dm = drag.world_to_mother.apply_dir(dw);
                let tf = drag
                    .start_tf
                    .with_mother_translation(add(drag.start_origin_mother, dm));
                doc.step_placement_drag(tf);
                return;
            }
        }
        if let Some(start_world) = events.drag_started
            && let Some(pk) = &doc.picked
            && let path = pk.edit_path()
            && let Some(&p) = path.last()
        {
            let w2m = world_to_mother(&doc.g, &path);
            let start_tf = doc.g.placements[p as usize].transform;
            let start_origin_mother = start_tf.local_to_parent_origin();
            doc.begin_placement_drag(p);
            self.drag_slice = Some(DragSlice {
                start_world,
                world_to_mother: w2m,
                start_tf,
                start_origin_mother,
            });
            return;
        }
        if let Some(p) = events.clicked {
            doc.pick_slice(p, true);
        }
    }
}
