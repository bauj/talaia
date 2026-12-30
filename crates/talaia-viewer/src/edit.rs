//! Interactive 3D placement gizmo and 2D slice drag for moving and rotating placements
//! (`docs/superpowers/specs/2026-12-26-placement-editing-design.md`, §6.2–6.3).

use talaia::draft::placement_with_local_shift;
use talaia::geometry::VolumeKind;
use talaia::solid::{Solid, apply_face_drag, face_label};
use talaia::vec3::{add, cross, dot, norm, normalize, scale, sub};
use talaia::{Affine, Depth, Geometry, Vec3};

use crate::document::{Document, GizmoFrame, OperandSide, Where};
use crate::handles::{Proj, box_scale, handle_size_capped};
use crate::pick;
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

enum GizmoTarget {
    Placement(u32),
    Operand {
        bool_solid: u32,
        side: OperandSide,
        orig_solid: Box<Solid>,
    },
}

struct Drag3d {
    target: GizmoTarget,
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

struct FaceDrag3d {
    orig_solid: Solid,
    face_idx: u32,
    local_point: Vec3,
    local_normal: Vec3,
    anchor_world: Vec3,
    world_normal: Vec3,
    start_tf: Option<Affine>,
    from: egui::Pos2,
    step: f64,
    hud: String,
}

struct FaceDragSlice {
    orig_solid: Solid,
    face_idx: u32,
    local_point: Vec3,
    local_normal: Vec3,
    start_world: Vec3,
    world_normal: Vec3,
    start_tf: Option<Affine>,
    hud: String,
}

/// Interactive state for the 3D placement gizmo, 2D slice drag, and Alt-drag face editing.
#[derive(Default)]
pub struct PlacementGizmo {
    drag_3d: Option<Drag3d>,
    drag_slice: Option<DragSlice>,
    face_drag_3d: Option<FaceDrag3d>,
    face_drag_slice: Option<FaceDragSlice>,
}

/// Find the composed `root_solid → target_solid` transform inside a `Boolean`/`Transformed`
/// solid tree, or `Some(Affine::IDENTITY)` when `root == target`.
fn find_operand_transform(g: &Geometry, root: u32, target: u32) -> Option<Affine> {
    if root == target {
        return Some(Affine::IDENTITY);
    }
    match g.solids[root as usize].solid {
        Solid::Transformed { solid, transform } => {
            let inner = find_operand_transform(g, solid, target)?;
            Some(inner.compose(&transform))
        }
        Solid::Boolean { a, b, ta, tb, .. } => {
            if let Some(inner) = find_operand_transform(g, a, target) {
                return Some(inner.compose(&ta));
            }
            if let Some(inner) = find_operand_transform(g, b, target) {
                return Some(inner.compose(&tb));
            }
            None
        }
        Solid::MultiUnion(ref nodes) => {
            for &(child, t) in nodes {
                if let Some(inner) = find_operand_transform(g, child, target) {
                    return Some(inner.compose(&t));
                }
            }
            None
        }
        _ => None,
    }
}

/// Resolve `(world_to_solid, optional_placement_for_shift)` for face `face_solid` hit on
/// instance `path`.
pub(crate) fn face_solid_frame(
    g: &Geometry,
    path: &[u32],
    face_solid: u32,
) -> Option<(Affine, Option<u32>)> {
    let vol = path
        .last()
        .map_or(g.world, |&p| g.placements[p as usize].volume);
    let VolumeKind::Solid { solid: vol_solid, .. } = g.volumes[vol as usize].kind else {
        return None;
    };
    let w2v = pick::world_to_local(g, path);
    let op_tf = find_operand_transform(g, vol_solid, face_solid)?;
    let w2s = op_tf.compose(&w2v);
    let placement = if vol_solid == face_solid {
        path.last().copied()
    } else {
        None
    };
    Some((w2s, placement))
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

/// Anchor point (world space), three unit gizmo axes (world space), parent frame
/// transform, target transform, and optional operand world box for the 3D gizmo.
#[allow(clippy::type_complexity)]
fn gizmo_frame_world(
    doc: &Document,
) -> Option<(GizmoTarget, Vec3, [Vec3; 3], Affine, Affine, Option<talaia::Aabb>)> {
    let pk = doc.picked.as_ref()?;
    let path = pk.edit_path();

    // If a boolean or multiUnion operand is selected inside the picked volume's solid, attach to it.
    if let Some(op) = doc.edit_operand
        && let Some(vol) = pk.volume(&doc.g)
        && let VolumeKind::Solid { solid: vol_solid, .. } = doc.g.volumes[vol as usize].kind
        && vol_solid == op.root_solid
        && let Some(tf) = operand_tf(&doc.g.solids[op.bool_solid as usize].solid, op.side)
        && let Some(root_to_bool) = find_operand_transform(&doc.g, op.root_solid, op.bool_solid)
    {
        let w2v = pick::world_to_local(&doc.g, &path);
        let w2b = root_to_bool.compose(&w2v);
        let b2w = w2b.inverse();
        let op_box_local = doc.g.solids[op.operand_solid as usize].bbox;
        let op_to_world = b2w.compose(&tf.inverse());
        let op_world_box = (op_box_local.is_finite() && !op_box_local.is_empty())
            .then(|| op_box_local.transformed(&op_to_world));
        let origin_world = b2w.apply(tf.local_to_parent_origin());
        let anchor = op_world_box.map_or(origin_world, |b| b.center());
        let basis_tf = match doc.gizmo_frame {
            GizmoFrame::Mother => b2w,
            GizmoFrame::Local => op_to_world,
        };
        let axes = [
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
        ]
        .map(|e| normalize(basis_tf.apply_dir(e)));
        return Some((
            GizmoTarget::Operand {
                bool_solid: op.bool_solid,
                side: op.side,
                orig_solid: Box::new(doc.g.solids[op.bool_solid as usize].solid.clone()),
            },
            anchor,
            axes,
            w2b,
            tf,
            op_world_box,
        ));
    }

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
    Some((GizmoTarget::Placement(p), anchor, axes, w2m, tf, None))
}

fn operand_tf(s: &Solid, side: OperandSide) -> Option<Affine> {
    match (s, side) {
        (Solid::Boolean { ta, .. }, OperandSide::Left) => Some(*ta),
        (Solid::Boolean { tb, .. }, OperandSide::Right) => Some(*tb),
        (Solid::MultiUnion(nodes), OperandSide::Node(i)) => nodes.get(i).map(|&(_, t)| t),
        _ => None,
    }
}

fn with_operand_tf(orig: &Solid, side: OperandSide, tf: Affine) -> Solid {
    match (orig, side) {
        (Solid::Boolean { op, a, b, tb, .. }, OperandSide::Left) => Solid::Boolean {
            op: *op,
            a: *a,
            b: *b,
            ta: tf,
            tb: *tb,
        },
        (Solid::Boolean { op, a, b, ta, .. }, OperandSide::Right) => Solid::Boolean {
            op: *op,
            a: *a,
            b: *b,
            ta: *ta,
            tb: tf,
        },
        (Solid::MultiUnion(nodes), OperandSide::Node(i)) if i < nodes.len() => {
            let mut next = nodes.clone();
            next[i].1 = tf;
            Solid::MultiUnion(next)
        }
        _ => orig.clone(),
    }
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
        self.drag_3d.is_some()
            || self.drag_slice.is_some()
            || self.face_drag_3d.is_some()
            || self.face_drag_slice.is_some()
    }

    pub fn cancel(&mut self, doc: &mut Document) {
        if let Some(d) = self.drag_3d.take() {
            match d.target {
                GizmoTarget::Placement(_) => doc.cancel_placement_drag(),
                GizmoTarget::Operand { .. } => doc.cancel_solid_drag(),
            }
        }
        if self.drag_slice.take().is_some() {
            doc.cancel_placement_drag();
        }
        if self.face_drag_3d.take().is_some() || self.face_drag_slice.take().is_some() {
            doc.cancel_face_drag();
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
        let Some((target, anchor, axes, w2m, cur_tf, op_box)) = gizmo_frame_world(doc) else {
            return false;
        };
        let cap = op_box
            .or_else(|| doc.picked.as_ref().and_then(|p| p.world_box))
            .and_then(|b| box_scale(&b))
            .map(|s| 0.75 * s);
        let r = handle_size_capped(doc, anchor, cap);

        if let Some(drag) = &mut self.drag_3d {
            if response.drag_stopped_by(egui::PointerButton::Primary)
                || !response.ctx.input(|i| i.pointer.primary_down())
            {
                let finished = self.drag_3d.take().unwrap();
                match finished.target {
                    GizmoTarget::Placement(_) => doc.commit_placement_drag(),
                    GizmoTarget::Operand { .. } => doc.commit_solid_drag(),
                }
                return true;
            }
            if let Some(pos) = response.interact_pointer_pos() {
                let free = response
                    .ctx
                    .input(|i| i.modifiers.shift || i.modifiers.alt);
                let mut next_tf = None;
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
                            next_tf = Some(tf);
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
                            next_tf = Some(tf);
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
                                next_tf = Some(tf);
                            }
                        }
                    }
                }
                if let Some(tf) = next_tf {
                    match &drag.target {
                        GizmoTarget::Placement(_) => doc.step_placement_drag(tf),
                        GizmoTarget::Operand {
                            side, orig_solid, ..
                        } => doc.step_solid_drag(with_operand_tf(orig_solid, *side, tf)),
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
            let start_origin_mother = cur_tf.local_to_parent_origin();
            match &target {
                GizmoTarget::Placement(p) => doc.begin_placement_drag(*p),
                GizmoTarget::Operand { bool_solid, .. } => doc.begin_solid_drag(*bool_solid),
            }
            self.drag_3d = Some(Drag3d {
                target,
                grip,
                anchor,
                axis_world,
                world_to_mother: w2m,
                start_tf: cur_tf,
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
        let Some((_, anchor, axes, _, _, op_box)) = gizmo_frame_world(doc) else {
            return;
        };
        if let Some(b) = op_box {
            let corner = |k: usize| {
                [
                    if k & 1 == 0 { b.lo[0] } else { b.hi[0] },
                    if k & 2 == 0 { b.lo[1] } else { b.hi[1] },
                    if k & 4 == 0 { b.lo[2] } else { b.hi[2] },
                ]
            };
            let c = egui::Color32::from_rgb(80, 220, 255);
            for a in 0..8usize {
                for bit in [1usize, 2, 4] {
                    let bb = a | bit;
                    if bb == a {
                        continue;
                    }
                    if let (Some(p), Some(q)) =
                        (proj.to_screen(corner(a)), proj.to_screen(corner(bb)))
                    {
                        painter.line_segment([p, q], egui::Stroke::new(1.5, c));
                    }
                }
            }
        }
        let cap = op_box
            .or_else(|| doc.picked.as_ref().and_then(|p| p.world_box))
            .and_then(|b| box_scale(&b))
            .map(|s| 0.75 * s);
        let r = handle_size_capped(doc, anchor, cap);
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

    /// Handle Alt+Left-drag face editing in the 3D view. Returns `true` when input was
    /// consumed by a face drag.
    pub fn input_face_3d(
        &mut self,
        proj: &Proj<'_>,
        response: &egui::Response,
        doc: &mut Document,
    ) -> bool {
        let alt = response.ctx.input(|i| i.modifiers.alt);
        if let Some(drag) = &mut self.face_drag_3d {
            if response.ctx.input(|i| i.key_pressed(egui::Key::Escape)) {
                self.face_drag_3d = None;
                doc.cancel_face_drag();
                return true;
            }
            if response.drag_stopped_by(egui::PointerButton::Primary)
                || !response.ctx.input(|i| i.pointer.primary_down())
            {
                let label = (!drag.hud.is_empty()).then(|| drag.hud.clone());
                self.face_drag_3d = None;
                doc.commit_face_drag(label);
                return true;
            }
            if let Some(pos) = response.interact_pointer_pos()
                && let Some(delta) = along(
                    proj,
                    drag.anchor_world,
                    drag.world_normal,
                    drag.step,
                    drag.from,
                    pos,
                )
                && let Some(fe) = apply_face_drag(
                    &drag.orig_solid,
                    drag.face_idx,
                    drag.local_point,
                    drag.local_normal,
                    delta,
                )
            {
                let new_tf = drag
                    .start_tf
                    .map(|tf| placement_with_local_shift(&tf, fe.local_shift));
                drag.hud = fe.label;
                doc.step_face_drag(fe.solid, new_tf);
            }
            return true;
        }

        if !alt || !response.drag_started_by(egui::PointerButton::Primary) {
            return false;
        }
        let Some(from) = response.interact_pointer_pos() else {
            return false;
        };
        let pk = match &doc.hovered {
            Some((Where::View3d, p)) => p.clone(),
            _ => match &doc.picked {
                Some(p) => p.clone(),
                None => return false,
            },
        };
        let (Some(face), Some(world_normal)) = (pk.face, pk.normal) else {
            return false;
        };
        let ep = pk.edit_path();
        let Some((w2s, placement_opt)) = face_solid_frame(&doc.g, &ep, face.solid) else {
            return false;
        };
        let orig_solid = doc.g.solids[face.solid as usize].solid.clone();
        let local_point = w2s.apply(pk.point);
        let local_normal = normalize(w2s.apply_dir(world_normal));
        let Some(fe0) = apply_face_drag(&orig_solid, face.face, local_point, local_normal, 0.0) else {
            return false;
        };
        doc.picked = Some(pk.clone());
        if fe0.shifts_placement
            && let Some(p) = placement_opt
        {
            let inst = doc.g.placement_instance_count(p);
            let (vols, _) = doc.g.solid_usage(face.solid);
            if inst > 1 || vols > 1 {
                doc.shared_face_prompt = Some(format!(
                    "Dragging this face shifts a shared volume ({inst} instances, {vols} volumes) — click Make unique first."
                ));
                return true;
            }
        }
        let shift_p = fe0.shifts_placement.then_some(placement_opt).flatten();
        let start_tf = shift_p.map(|p| doc.g.placements[p as usize].transform);
        let cap = pk.world_box.and_then(|b| box_scale(&b)).map(|s| 0.75 * s);
        let step = handle_size_capped(doc, pk.point, cap).max(1.0);
        doc.begin_face_drag(face.solid, shift_p);
        self.face_drag_3d = Some(FaceDrag3d {
            orig_solid,
            face_idx: face.face,
            local_point,
            local_normal,
            anchor_world: pk.point,
            world_normal: normalize(world_normal),
            start_tf,
            from,
            step,
            hud: fe0.label,
        });
        true
    }

    /// Draw the Alt-hover face normal indicator or live face-drag HUD in the 3D view.
    pub fn overlay_face_3d(
        &self,
        proj: &Proj<'_>,
        response: &egui::Response,
        doc: &Document,
        painter: &egui::Painter,
    ) {
        let col = egui::Color32::from_rgb(80, 220, 255);
        if let Some(d) = &self.face_drag_3d {
            if let (Some(a), Some(b)) = (
                proj.to_screen(d.anchor_world),
                proj.to_screen(add(d.anchor_world, scale(d.world_normal, d.step * 0.7))),
            ) {
                painter.line_segment([a, b], egui::Stroke::new(2.5, col));
                painter.circle_filled(a, 4.0, col);
            }
            if !d.hud.is_empty()
                && let Some(pos) = response.interact_pointer_pos()
            {
                draw_hud_pill(painter, pos + egui::vec2(14.0, -18.0), &d.hud);
            }
            return;
        }
        let alt = response.ctx.input(|i| i.modifiers.alt);
        if !alt {
            return;
        }
        if let Some((Where::View3d, pk)) = &doc.hovered
            && let (Some(face), Some(world_normal)) = (pk.face, pk.normal)
        {
            let ep = pk.edit_path();
            if let Some((w2s, _)) = face_solid_frame(&doc.g, &ep, face.solid) {
                let s = &doc.g.solids[face.solid as usize].solid;
                let lp = w2s.apply(pk.point);
                let ln = normalize(w2s.apply_dir(world_normal));
                if let Some(lbl) = face_label(s, face.face, lp, ln) {
                    let cap = pk.world_box.and_then(|b| box_scale(&b)).map(|s| 0.75 * s);
                    let step = handle_size_capped(doc, pk.point, cap) * 0.55;
                    if let (Some(a), Some(b)) = (
                        proj.to_screen(pk.point),
                        proj.to_screen(add(pk.point, scale(world_normal, step))),
                    ) {
                        painter.line_segment([a, b], egui::Stroke::new(2.5, col));
                        painter.circle_filled(b, 4.0, col);
                    }
                    if let Some(pos) = response.hover_pos() {
                        draw_hud_pill(
                            painter,
                            pos + egui::vec2(14.0, -18.0),
                            &format!("Alt-drag: {lbl}"),
                        );
                    }
                }
            }
        }
    }

    /// Handle Alt+Left-drag face editing in the 2D slice view. Returns `true` when input
    /// was consumed.
    pub fn input_face_slice(
        &mut self,
        events: &crate::slice::SliceEvents,
        response: &egui::Response,
        snap_radius: f64,
        doc: &mut Document,
    ) -> bool {
        let alt = response.ctx.input(|i| i.modifiers.alt);
        if let Some(drag) = &mut self.face_drag_slice {
            if response.ctx.input(|i| i.key_pressed(egui::Key::Escape)) {
                self.face_drag_slice = None;
                doc.cancel_face_drag();
                return true;
            }
            if events.drag_stopped.is_some()
                || !response.ctx.input(|i| i.pointer.primary_down())
            {
                let label = (!drag.hud.is_empty()).then(|| drag.hud.clone());
                self.face_drag_slice = None;
                doc.commit_face_drag(label);
                return true;
            }
            if let Some(cur) = events.dragged {
                let delta = dot(sub(cur, drag.start_world), drag.world_normal);
                if let Some(fe) = apply_face_drag(
                    &drag.orig_solid,
                    drag.face_idx,
                    drag.local_point,
                    drag.local_normal,
                    delta,
                ) {
                    let new_tf = drag
                        .start_tf
                        .map(|tf| placement_with_local_shift(&tf, fe.local_shift));
                    drag.hud = fe.label;
                    doc.step_face_drag(fe.solid, new_tf);
                }
            }
            return true;
        }
        if !alt {
            return false;
        }
        let Some(start_world) = events.drag_started else {
            return false;
        };
        let fr = doc.slice.state.frame();
        let (u, v) = (fr.u, fr.v);
        let depth = doc.scene.hiding.level.map_or(Depth::All, Depth::Level);
        let Some((pk, face, world_normal)) =
            pick::pick_slice_face(&doc.g, u, v, start_world, snap_radius, depth)
        else {
            return false;
        };
        let ep = pk.edit_path();
        let Some((w2s, placement_opt)) = face_solid_frame(&doc.g, &ep, face.solid) else {
            return false;
        };
        let orig_solid = doc.g.solids[face.solid as usize].solid.clone();
        let local_point = w2s.apply(pk.point);
        let local_normal = normalize(w2s.apply_dir(world_normal));
        let Some(fe0) = apply_face_drag(&orig_solid, face.face, local_point, local_normal, 0.0) else {
            return false;
        };
        doc.picked = Some(pk.clone());
        if fe0.shifts_placement
            && let Some(p) = placement_opt
        {
            let inst = doc.g.placement_instance_count(p);
            let (vols, _) = doc.g.solid_usage(face.solid);
            if inst > 1 || vols > 1 {
                doc.shared_face_prompt = Some(format!(
                    "Dragging this face shifts a shared volume ({inst} instances, {vols} volumes) — click Make unique first."
                ));
                return true;
            }
        }
        let shift_p = fe0.shifts_placement.then_some(placement_opt).flatten();
        let start_tf = shift_p.map(|p| doc.g.placements[p as usize].transform);
        doc.begin_face_drag(face.solid, shift_p);
        self.face_drag_slice = Some(FaceDragSlice {
            orig_solid,
            face_idx: face.face,
            local_point,
            local_normal,
            start_world: pk.point,
            world_normal: normalize(world_normal),
            start_tf,
            hud: fe0.label,
        });
        true
    }

    /// Draw Alt-hover face normal indicator or live face-drag HUD in the 2D slice view.
    pub fn overlay_face_slice(
        &self,
        state: &crate::slice::SliceState,
        rect: egui::Rect,
        response: &egui::Response,
        doc: &Document,
        painter: &egui::Painter,
    ) {
        let col = egui::Color32::from_rgb(80, 220, 255);
        let draw_slice_arrow = |pt: Vec3, n: Vec3| {
            let frame = state.frame();
            let mpp = state.width / rect.width().max(1.0) as f64;
            let c = rect.center();
            let ([u, v], _) = frame.coords(pt);
            let pa = egui::pos2(
                c.x + ((u - state.centre[0]) / mpp) as f32,
                c.y - ((v - state.centre[1]) / mpp) as f32,
            );
            let du = dot(n, frame.u) as f32;
            let dv = dot(n, frame.v) as f32;
            let dir2 = egui::vec2(du, -dv);
            let len = dir2.length();
            if len > 1e-4 {
                let pb = pa + dir2 * (28.0 / len);
                painter.line_segment([pa, pb], egui::Stroke::new(2.5, col));
                painter.circle_filled(pb, 4.0, col);
            }
            painter.circle_filled(pa, 3.5, col);
        };
        if let Some(d) = &self.face_drag_slice {
            draw_slice_arrow(d.start_world, d.world_normal);
            if !d.hud.is_empty()
                && let Some(pos) = response.interact_pointer_pos()
            {
                draw_hud_pill(painter, pos + egui::vec2(14.0, -18.0), &d.hud);
            }
            return;
        }
        let alt = response.ctx.input(|i| i.modifiers.alt);
        if !alt {
            return;
        }
        if let Some((pt, n, lbl)) = &doc.face_slice_hover {
            draw_slice_arrow(*pt, *n);
            if let Some(pos) = response.hover_pos() {
                draw_hud_pill(
                    painter,
                    pos + egui::vec2(14.0, -18.0),
                    &format!("Alt-drag: {lbl}"),
                );
            }
        }
    }
}

fn draw_hud_pill(painter: &egui::Painter, p: egui::Pos2, text: &str) {
    let galley = painter.layout_no_wrap(
        text.to_string(),
        egui::FontId::monospace(12.0),
        egui::Color32::WHITE,
    );
    let bg = egui::Rect::from_min_size(
        p - egui::vec2(4.0, 2.0),
        galley.size() + egui::vec2(8.0, 4.0),
    );
    painter.rect_filled(bg, 3.0, egui::Color32::from_black_alpha(200));
    painter.galley(p, galley, egui::Color32::WHITE);
}
