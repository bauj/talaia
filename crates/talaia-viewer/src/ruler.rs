//! The ruler (after llevant `ruler.rs` and `panels/ruler.rs`): a line through the
//! geometry and every volume it crosses with its material and length, measured by the
//! engine's exact line tracing ([`Geometry::trace_to`]) at the level shown.
//!
//! Two modes:
//! - [`RulerMode::TwoPoints`]: between two points picked (click–click or click–drag) in
//!   either the 3D view or the 2D slice.
//! - [`RulerMode::Layers`]: from a surface picked in 3D or near a boundary in the slice,
//!   along its normal through the solid layers behind it until `Outside` or an air/gas
//!   volume.
//!
//! Navigation state: not undoable and not saved in the scene.

use talaia::geometry::VolumeKind;
use talaia::hit::is_gas;
use talaia::trace::NO_SURFACE;
use talaia::vec3::{add, dot, norm, scale, sub};
use talaia::view::short_name;
use talaia::{Camera, Depth, Geometry, Label, Line, Status, Vec3};
use talaia_scene::{CompiledHiding, Rule};

use crate::document::Document;
use crate::handles::Proj;
use crate::slice::{Frame, SliceState};

/// Active left-mouse tool in both views.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Tool {
    #[default]
    Select,
    Ruler,
}

/// How the ruler lays a line.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum RulerMode {
    /// Between two points picked.
    #[default]
    TwoPoints,
    /// From a surface picked, along its normal through the solid layers behind it,
    /// stopping at `Outside` or the next air/vacuum/gas volume.
    Layers,
}

/// One stretch of the ruler line in a single volume (or outside / overlap / etc.).
#[derive(Clone, Debug, PartialEq)]
pub struct Stretch {
    /// Distances from the start (mm).
    pub from: f64,
    pub to: f64,
    /// The deepest logical volume (index into `g.volumes`), if inside one.
    pub volume: Option<u32>,
    /// The material index into `g.materials`, if inside a solid volume.
    pub material: Option<u32>,
    pub status: Status,
}

impl Stretch {
    pub fn length(&self) -> f64 {
        self.to - self.from
    }
}

/// A measured line through the geometry.
#[derive(Clone, Debug, PartialEq)]
pub struct Ruler {
    pub a: Vec3,
    pub b: Vec3,
    pub mode: RulerMode,
    pub stretches: Vec<Stretch>,
}

impl Ruler {
    pub fn length(&self) -> f64 {
        norm(sub(self.b, self.a))
    }

    /// The point `d` mm along the ruler from `a` towards `b`.
    pub fn at(&self, d: f64) -> Vec3 {
        let dir = sub(self.b, self.a);
        let len = norm(dir);
        if !(len > 0.0) {
            return self.a;
        }
        add(self.a, scale(dir, d / len))
    }

    /// The stretches as CSV: `volume,material,from_mm,to_mm,length_mm`.
    pub fn csv(&self, g: &Geometry) -> String {
        let mut out = String::from("volume,material,from_mm,to_mm,length_mm\n");
        for s in &self.stretches {
            let (vol, mat) = match s.volume {
                Some(v) => {
                    let vn = short_name(&g.volumes[v as usize].name);
                    let mn = s
                        .material
                        .map(|m| short_name(&g.materials[m as usize].name))
                        .unwrap_or("");
                    (csv_field(vn), csv_field(mn))
                }
                None => (status_name(s.status).to_string(), String::new()),
            };
            out.push_str(&format!(
                "{vol},{mat},{:.6},{:.6},{:.6}\n",
                s.from,
                s.to,
                s.length()
            ));
        }
        out
    }
}

fn csv_field(s: &str) -> String {
    if s.contains([',', '"', '\n', '\r']) {
        format!("\"{}\"", s.replace('"', "\"\""))
    } else {
        s.to_string()
    }
}

/// Human-readable name for a non-inside stretch status.
pub fn status_name(s: Status) -> &'static str {
    match s {
        Status::Inside => "inside",
        Status::Outside => "outside",
        Status::Overlap => "overlap",
        Status::OnSurface => "on surface",
        Status::Unsupported => "unsupported",
        Status::TooDeep => "too deep",
    }
}

/// Whether a stretch is empty space (`Outside`, `OnSurface`, or an air/vacuum/gas
/// material), used to trim and stop "Through the layers".
fn is_empty_stretch(g: &Geometry, s: &Stretch) -> bool {
    match s.status {
        Status::Outside | Status::OnSurface => true,
        Status::Inside => match s.material {
            Some(m) => is_gas(&g.materials[m as usize]),
            None => true,
        },
        Status::Overlap | Status::Unsupported | Status::TooDeep => false,
    }
}

fn is_empty_label(g: &Geometry, l: &Label) -> bool {
    match l.status {
        Status::Outside | Status::OnSurface => true,
        Status::Inside => match l.volume(g).map(|v| &g.volumes[v as usize].kind) {
            Some(VolumeKind::Solid { material, .. }) => is_gas(&g.materials[*material as usize]),
            _ => true,
        },
        Status::Overlap | Status::Unsupported | Status::TooDeep => false,
    }
}

/// Measure the line from `a` to `b` at `depth`.
pub fn measure(g: &Geometry, a: Vec3, b: Vec3, mode: RulerMode, depth: Depth) -> Option<Ruler> {
    let d = sub(b, a);
    let len = norm(d);
    if !(len > 0.0) || !len.is_finite() {
        return None;
    }
    let line = Line::new(a, scale(d, 1.0 / len), 0.0, len);
    let tr = g.trace_to(&[line], depth).ok()?;
    let mut stretches: Vec<Stretch> = Vec::new();
    for k in tr.segments(0) {
        let label = &tr.labels[tr.ids[k] as usize];
        let volume = (label.status == Status::Inside)
            .then(|| label.volume(g))
            .flatten();
        let material = volume.and_then(|v| match g.volumes[v as usize].kind {
            VolumeKind::Solid { material, .. } => Some(material),
            VolumeKind::Assembly => None,
        });
        let (t0, t1) = (tr.t0[k], tr.t1[k]);
        match stretches.last_mut() {
            Some(last) if last.volume == volume && last.status == label.status => {
                last.to = t1;
            }
            _ => stretches.push(Stretch {
                from: t0,
                to: t1,
                volume,
                material,
                status: label.status,
            }),
        }
    }
    Some(Ruler {
        a,
        b,
        mode,
        stretches,
    })
}

/// Trace from `p` along `inward_normal` through solid layers, stopping at `Outside` or
/// the next air/vacuum/gas volume after crossing at least one solid volume.
pub fn through_layers(g: &Geometry, p: Vec3, inward_normal: Vec3, depth: Depth) -> Option<Ruler> {
    let nlen = norm(inward_normal);
    if !(nlen > 0.0) || !nlen.is_finite() {
        return None;
    }
    let n = scale(inward_normal, 1.0 / nlen);
    let b = g.bounds();
    let reach = if b.is_finite() && !b.is_empty() {
        norm(sub(b.hi, b.lo)).max(1.0)
    } else {
        1e6
    };
    // Start a hair before the surface so the first layer is the solid behind it.
    let a = add(p, scale(n, -1e-4));
    let end_pt = add(p, scale(n, reach));
    let mut r = measure(g, a, end_pt, RulerMode::Layers, depth)?;
    let first = r
        .stretches
        .iter()
        .position(|s| !is_empty_stretch(g, s) && s.length() > 1e-6)?;
    let end = r.stretches[first..]
        .iter()
        .position(|s| is_empty_stretch(g, s))
        .map_or(r.stretches.len(), |k| first + k);
    let (from, to) = (r.stretches[first].from, r.stretches[end - 1].to);
    let (a, b) = (r.at(from), r.at(to));
    r.stretches = r.stretches[first..end]
        .iter()
        .filter(|s| s.length() > 0.0)
        .map(|s| Stretch {
            from: s.from - from,
            to: s.to - from,
            ..s.clone()
        })
        .collect();
    r.a = a;
    r.b = b;
    Some(r)
}

/// "Through the layers" from a 3D click at pixel `(i, j)`: uses the exact hit point and
/// surface normal from [`Geometry::pixel_hits`].
pub fn through_layers_3d(
    g: &Geometry,
    camera: &Camera,
    hiding: &CompiledHiding,
    i: usize,
    j: usize,
) -> Option<Ruler> {
    if i >= camera.width || j >= camera.height {
        return None;
    }
    let hits = hiding
        .with_visibility(g, |vis| g.pixel_hits(camera, &[(i, j)], vis))
        .ok()?;
    let _ = hits.label(0)?;
    let point = camera.point(i, j, hits.t[0]);
    let n = hits.normal[0];
    // `hits.normal` faces the ray, so `-n` points into the solid behind the face.
    let inward = if norm(n) > 0.5 {
        scale(n, -1.0)
    } else {
        camera.direction(i, j)
    };
    through_layers(g, point, inward, hiding.depth())
}

/// "Through the layers" from a slice click at `p`: probes 16 short rays in the slice
/// plane (length `radius` mm) to find the nearest boundary crossing and its exact 3D
/// surface normal.
pub fn through_layers_slice(
    g: &Geometry,
    frame: &Frame,
    p: Vec3,
    radius: f64,
    depth: Depth,
) -> Option<Ruler> {
    if !(radius > 0.0) || !radius.is_finite() {
        return None;
    }
    const PROBES: usize = 16;
    let mut lines = Vec::with_capacity(PROBES);
    for k in 0..PROBES {
        let ang = (k as f64) * std::f64::consts::TAU / (PROBES as f64);
        let (s, c) = ang.sin_cos();
        let dir = add(scale(frame.u, c), scale(frame.v, s));
        lines.push(Line::new(p, dir, 0.0, radius));
    }
    let tr = g.trace_to(&lines, depth).ok()?;

    // Find the nearest crossing where the volume/status changes.
    struct Crossing {
        t: f64,
        point: Vec3,
        dir: Vec3,
        shape: u32,
        before: Label,
        after: Label,
    }
    let mut best: Option<Crossing> = None;
    for (k, line) in lines.iter().enumerate() {
        let segs = tr.segments(k);
        let Some(first_idx) = segs
            .clone()
            .find(|&s| tr.labels[tr.ids[s] as usize].status != Status::OnSurface)
        else {
            continue;
        };
        let l0 = &tr.labels[tr.ids[first_idx] as usize];
        let v0 = l0.volume(g);
        let first_t0 = tr.t0[first_idx];
        let first_sout = tr.surface_out[first_idx];
        for s in segs {
            if tr.t0[s] <= first_t0 {
                continue;
            }
            let l1 = &tr.labels[tr.ids[s] as usize];
            if l1.status == Status::OnSurface {
                continue;
            }
            let v1 = l1.volume(g);
            if v1 != v0 || l1.status != l0.status {
                let t = tr.t0[s];
                if best.as_ref().is_none_or(|b| t < b.t) {
                    let shape = if tr.surface_in[s] != NO_SURFACE {
                        tr.surface_in[s]
                    } else {
                        first_sout
                    };
                    best = Some(Crossing {
                        t,
                        point: line.at(t),
                        dir: line.dir,
                        shape,
                        before: l0.clone(),
                        after: l1.clone(),
                    });
                }
                break;
            }
        }
    }
    let c = best?;
    let mut n = g
        .crossing_normal(c.point, c.dir, c.shape, &c.before, &c.after)
        .unwrap_or(c.dir);
    let before_empty = is_empty_label(g, &c.before);
    let after_empty = is_empty_label(g, &c.after);
    // Orient normal into the solid side: if clicked inside a solid near its outer edge,
    // shoot back into the solid (`-dir`); otherwise shoot forward across the boundary (`+dir`).
    let want_same_as_dir = before_empty || !after_empty;
    let same = dot(n, c.dir) >= 0.0;
    if same != want_same_as_dir {
        n = scale(n, -1.0);
    }
    through_layers(g, c.point, n, depth)
}

/// Colour of the ruler line and ticks.
const RULER_COLOR: egui::Color32 = egui::Color32::from_rgb(70, 215, 255);
const RULER_HALO: egui::Color32 = egui::Color32::from_rgba_premultiplied(0, 0, 0, 210);

fn draw_segment_with_halo(
    painter: &egui::Painter,
    a: egui::Pos2,
    b: egui::Pos2,
    color: egui::Color32,
    halo: egui::Color32,
) {
    painter.line_segment([a, b], egui::Stroke::new(4.0, halo));
    painter.line_segment([a, b], egui::Stroke::new(2.0, color));
}

fn draw_dot_with_halo(
    painter: &egui::Painter,
    p: egui::Pos2,
    color: egui::Color32,
    halo: egui::Color32,
) {
    painter.circle_filled(p, 5.0, halo);
    painter.circle_filled(p, 3.2, color);
}

fn draw_tick_with_halo(
    painter: &egui::Painter,
    p: egui::Pos2,
    perp: egui::Vec2,
    color: egui::Color32,
    halo: egui::Color32,
) {
    let a = p - perp * 5.0;
    let b = p + perp * 5.0;
    painter.line_segment([a, b], egui::Stroke::new(3.0, halo));
    painter.line_segment([a, b], egui::Stroke::new(1.5, color));
}

/// Draw the ruler and any in-progress first point / live preview in the 3D view.
pub fn draw_3d(
    proj: &Proj<'_>,
    ruler: Option<&Ruler>,
    pending: Option<(Vec3, Option<Vec3>)>,
    painter: &egui::Painter,
) {
    if let Some(r) = ruler
        && let (Some(pa), Some(pb)) = (proj.to_screen(r.a), proj.to_screen(r.b))
    {
        draw_segment_with_halo(painter, pa, pb, RULER_COLOR, RULER_HALO);
        let d = pb - pa;
        let len = d.length();
        let perp = if len > 1e-3 {
            egui::vec2(-d.y / len, d.x / len)
        } else {
            egui::vec2(0.0, 1.0)
        };
        for s in r.stretches.iter().take(r.stretches.len().saturating_sub(1)) {
            if let Some(pt) = proj.to_screen(r.at(s.to)) {
                draw_tick_with_halo(painter, pt, perp, RULER_COLOR, RULER_HALO);
            }
        }
        draw_dot_with_halo(painter, pa, RULER_COLOR, RULER_HALO);
        draw_dot_with_halo(painter, pb, RULER_COLOR, RULER_HALO);
    }
    if let Some((a, b)) = pending {
        let preview_col = RULER_COLOR.gamma_multiply(0.8);
        if let Some(pa) = proj.to_screen(a) {
            if let Some(pb) = b.and_then(|q| proj.to_screen(q)) {
                draw_segment_with_halo(painter, pa, pb, preview_col, RULER_HALO);
                draw_dot_with_halo(painter, pb, preview_col, RULER_HALO);
            }
            draw_dot_with_halo(painter, pa, preview_col, RULER_HALO);
        }
    }
}

/// Draw the ruler and any in-progress first point / live preview in the 2D slice.
/// Lines or endpoints off the slice plane are drawn faded.
pub fn draw_slice(
    state: &SliceState,
    rect: egui::Rect,
    ruler: Option<&Ruler>,
    pending: Option<(Vec3, Option<Vec3>)>,
    painter: &egui::Painter,
) {
    let frame = state.frame();
    let mpp = state.width / rect.width().max(1.0) as f64;
    let c = rect.center();
    let to_screen = |p: Vec3| -> (egui::Pos2, f64) {
        let ([u, v], off) = frame.coords(p);
        let pos = egui::pos2(
            c.x + ((u - state.centre[0]) / mpp) as f32,
            c.y - ((v - state.centre[1]) / mpp) as f32,
        );
        (pos, off.abs())
    };
    let on_plane_tol = (mpp * 2.0).max(1e-3);

    if let Some(r) = ruler {
        let (pa, off_a) = to_screen(r.a);
        let (pb, off_b) = to_screen(r.b);
        let alpha = if off_a <= on_plane_tol && off_b <= on_plane_tol {
            1.0
        } else {
            0.4
        };
        let col = RULER_COLOR.gamma_multiply(alpha);
        let halo = RULER_HALO.gamma_multiply(alpha);
        draw_segment_with_halo(painter, pa, pb, col, halo);
        let d = pb - pa;
        let len = d.length();
        let perp = if len > 1e-3 {
            egui::vec2(-d.y / len, d.x / len)
        } else {
            egui::vec2(0.0, 1.0)
        };
        for s in r.stretches.iter().take(r.stretches.len().saturating_sub(1)) {
            let (pt, _) = to_screen(r.at(s.to));
            draw_tick_with_halo(painter, pt, perp, col, halo);
        }
        draw_dot_with_halo(painter, pa, col, halo);
        draw_dot_with_halo(painter, pb, col, halo);
    }
    if let Some((a, b)) = pending {
        let (pa, off_a) = to_screen(a);
        let alpha = if off_a <= on_plane_tol { 0.8 } else { 0.35 };
        let col = RULER_COLOR.gamma_multiply(alpha);
        let halo = RULER_HALO.gamma_multiply(alpha);
        if let Some(q) = b {
            let (pb, _) = to_screen(q);
            draw_segment_with_halo(painter, pa, pb, col, halo);
            draw_dot_with_halo(painter, pb, col, halo);
        }
        draw_dot_with_halo(painter, pa, col, halo);
    }
}

/// Floating Ruler window: mode toggle, total length, Copy (CSV), Clear, and table of
/// crossed volumes. Open while the Ruler tool is active or a ruler is laid.
pub fn window(ctx: &egui::Context, doc: &mut Document) {
    if doc.tool != Tool::Ruler && doc.ruler.is_none() {
        return;
    }
    let mut select_vol: Option<String> = None;
    let mut clear_ruler = false;
    let mut next_mode = doc.ruler_mode;

    egui::Window::new("Ruler")
        .id(egui::Id::new("ruler_window"))
        .default_width(340.0)
        .default_pos(ctx.content_rect().right_bottom() + egui::vec2(-680.0, -240.0))
        .resizable(true)
        .collapsible(true)
        .show(ctx, |ui| {
            ui.horizontal(|ui| {
                ui.selectable_value(&mut next_mode, RulerMode::TwoPoints, "Two points")
                    .on_hover_text("Click one point then the other, or drag between them");
                ui.selectable_value(&mut next_mode, RulerMode::Layers, "Through the layers")
                    .on_hover_text(
                        "Click a face in 3D (or near a boundary in the slice): along the \
                         surface normal through solid layers until outside or air/gas",
                    );
            });
            ui.add_space(4.0);
            let Some(r) = &doc.ruler else {
                let hint = match next_mode {
                    RulerMode::TwoPoints => {
                        if doc.ruler_anchor.is_some() {
                            "Click the second point (Esc to cancel)."
                        } else {
                            "Click two points or drag in 3D or the slice (M for Ruler, Esc for Select)."
                        }
                    }
                    RulerMode::Layers => {
                        "Click a face in 3D or near a boundary in the slice."
                    }
                };
                ui.weak(hint);
                return;
            };
            let g = &doc.g;
            ui.horizontal(|ui| {
                ui.label(
                    egui::RichText::new(format!("{:.3} mm", r.length()))
                        .monospace()
                        .strong(),
                );
                ui.label(
                    egui::RichText::new(format!(
                        "from ({:.2}, {:.2}, {:.2})",
                        r.a[0], r.a[1], r.a[2]
                    ))
                    .monospace()
                    .weak(),
                );
            });
            ui.horizontal(|ui| {
                if ui.small_button("Copy (CSV)").clicked() {
                    ui.ctx().copy_text(r.csv(g));
                }
                if ui.small_button("Clear").clicked() {
                    clear_ruler = true;
                }
            });
            ui.add_space(4.0);
            egui::ScrollArea::vertical()
                .max_height(200.0)
                .show(ui, |ui| {
                    egui::Grid::new("ruler_stretches")
                        .num_columns(4)
                        .striped(true)
                        .spacing([10.0, 2.0])
                        .show(ui, |ui| {
                            for h in ["volume", "material", "from", "length"] {
                                ui.weak(h);
                            }
                            ui.end_row();
                            for s in &r.stretches {
                                match s.volume {
                                    Some(v) => {
                                        let full = &g.volumes[v as usize].name;
                                        let short = short_name(full);
                                        if ui
                                            .link(short)
                                            .on_hover_text(format!("{full} — click to select"))
                                            .clicked()
                                        {
                                            select_vol = Some(full.clone());
                                        }
                                        let mat = s
                                            .material
                                            .map(|m| short_name(&g.materials[m as usize].name))
                                            .unwrap_or("—");
                                        ui.weak(mat);
                                    }
                                    None => {
                                        let col = if s.status == Status::Outside {
                                            ui.visuals().weak_text_color()
                                        } else {
                                            ui.visuals().warn_fg_color
                                        };
                                        ui.colored_label(col, status_name(s.status));
                                        ui.label("");
                                    }
                                }
                                ui.label(
                                    egui::RichText::new(format!("{:.2}", s.from))
                                        .monospace()
                                        .weak(),
                                );
                                ui.label(
                                    egui::RichText::new(format!("{:.3} mm", s.length()))
                                        .monospace(),
                                );
                                ui.end_row();
                            }
                        });
                });
        });

    if next_mode != doc.ruler_mode {
        doc.ruler_mode = next_mode;
        doc.ruler_anchor = None;
    }
    if clear_ruler {
        doc.clear_ruler();
    }
    if let Some(name) = select_vol {
        let _ = doc.select_rule(Rule::Volumes(vec![name]));
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use talaia::testkit;

    #[test]
    fn two_points_covers_line_and_merges_stretches() {
        let g = testkit::scene(7);
        let b = g.bounds();
        let c = b.center();
        let a = [b.lo[0] + 1e-2, c[1], c[2]];
        let e = [b.hi[0] - 1e-2, c[1], c[2]];
        let r = measure(&g, a, e, RulerMode::TwoPoints, Depth::All).expect("ruler");
        assert!(!r.stretches.is_empty());
        assert!(r.stretches[0].from.abs() < 1e-9);
        assert!((r.stretches.last().unwrap().to - r.length()).abs() < 1e-6);
        for w in r.stretches.windows(2) {
            assert!((w[0].to - w[1].from).abs() < 1e-9, "contiguous");
            assert!(
                w[0].volume != w[1].volume || w[0].status != w[1].status,
                "adjacent stretches of the same volume/status must merge"
            );
        }
        for s in &r.stretches {
            if let Some(v) = s.volume {
                let mid = r.at(0.5 * (s.from + s.to));
                let l = g.locate_point(mid);
                assert_eq!(l.volume(&g), Some(v));
            }
        }
        let csv = r.csv(&g);
        assert_eq!(csv.lines().count(), r.stretches.len() + 1);
        assert!(csv.starts_with("volume,material,from_mm,to_mm,length_mm\n"));
    }

    #[test]
    fn through_layers_stops_at_outside_or_gas() {
        let g = testkit::scene(3);
        let b = g.bounds();
        let c = b.center();
        // Shoot from just outside the -x face in +x direction.
        let p = [b.lo[0], c[1], c[2]];
        let r = through_layers(&g, p, [1.0, 0.0, 0.0], Depth::All).expect("layers");
        assert_eq!(r.mode, RulerMode::Layers);
        assert!(!r.stretches.is_empty());
        assert!(r.stretches[0].from.abs() < 1e-9);
        assert!(
            r.stretches.iter().all(|s| !is_empty_stretch(&g, s)),
            "layers must not contain empty/gas/outside stretches"
        );
    }

    #[test]
    fn through_layers_slice_finds_nearby_boundary() {
        let g = testkit::scene(3);
        let b = g.bounds();
        let c = b.center();
        let frame = Frame::axis(talaia::Axis::Z, c[2]);
        // Click 1 mm outside the -x face of the world box.
        let p = [b.lo[0] - 1.0, c[1], c[2]];
        let r = through_layers_slice(&g, &frame, p, 5.0, Depth::All)
            .expect("should find -x boundary within 5 mm");
        assert_eq!(r.mode, RulerMode::Layers);
        assert!(!r.stretches.is_empty());
        assert!(r.length() > 0.0);
    }
}
