//! Interactive 3D handles for cutaways and the 2D slice plane (ported from llevant's
//! `tools/handles.rs` and `tools/section.rs`).
//!
//! No tool switch is needed: handles hear primary pointer events in the 3D view before
//! volume picking. Dragging a dot moves a plane along its normal, a wedge's side around
//! its axis, or a box's face; clicking an outline or handle selects the cut (showing 3
//! coloured rotation rings for planes and the slice plane, snapping in 15° steps or
//! turning freely with Shift/Alt). Dragging a cut previews live and commits one undo step
//! on release.

use talaia::vec3::{add, cross, dot, norm, normalize, scale, sub};
use talaia::{Axis, Camera, Vec3};

use crate::cuts::{self, CutState};
use crate::document::Document;
use crate::scene::Scene;
use crate::slice::{Radial, SliceState};
use crate::view3d::{PICKED, project};

/// Pick distance of a handle or outline (screen points).
const GRAB: f32 = 9.0;

/// Length of a plane's normal arrow and radius of rings/wedge handles on screen (points).
const HANDLE_POINTS: f64 = 70.0;

/// Granularity of a ring turn in degrees (Shift or Alt turns freely).
const STEP_DEG: f64 = 15.0;

/// The colours of the x, y and z rotation rings (matching the axes gizmo).
const AXIS_COLOURS: [egui::Color32; 3] = [
    egui::Color32::from_rgb(230, 80, 80),
    egui::Color32::from_rgb(110, 200, 90),
    egui::Color32::from_rgb(90, 150, 255),
];

const COLOUR_SELECTION: egui::Color32 = egui::Color32::from_rgb(PICKED[0], PICKED[1], PICKED[2]);
const COLOUR_PIVOT: egui::Color32 = egui::Color32::from_rgb(90, 150, 255);
const COLOUR_SLICE: egui::Color32 = egui::Color32::from_rgb(64, 200, 185);

/// Sentinel cut index for the slice plane's handles.
const SLICE: usize = usize::MAX;

/// Projection helper for the 3D viewport.
pub struct Proj<'a> {
    pub cam: &'a Camera,
    pub rect: egui::Rect,
    pub ppp: f32,
}

impl<'a> Proj<'a> {
    pub fn to_screen(&self, p: Vec3) -> Option<egui::Pos2> {
        project(self.cam, p).map(|[x, y]| {
            egui::pos2(
                self.rect.min.x + x as f32 / self.ppp,
                self.rect.min.y + y as f32 / self.ppp,
            )
        })
    }

    pub fn pixel(&self, pos: egui::Pos2) -> Option<(usize, usize)> {
        let x = ((pos.x - self.rect.min.x) * self.ppp).floor();
        let y = ((pos.y - self.rect.min.y) * self.ppp).floor();
        (x >= 0.0 && y >= 0.0 && (x as usize) < self.cam.width && (y as usize) < self.cam.height)
            .then_some((x as usize, y as usize))
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
enum Grip {
    Plane,
    Slice,
    SliceRing(usize),
    Ring(usize),
    Side(bool),
    WedgeCenter,
    Face(usize, bool),
    BoxCenter,
}

#[derive(Clone, Copy, Debug)]
struct Handle {
    cut: usize,
    grip: Grip,
    at: Vec3,
    base: Vec3,
}

struct Drag {
    handle: Handle,
    start: CutState,
    /// Snapshot of the scene before the drag started, for single-step undo on release.
    before_scene: Option<Scene>,
    /// Slice plane state + centre when dragging a slice handle.
    slice: Option<(SliceState, Vec3)>,
    from: egui::Pos2,
    pressed: Vec3,
}

#[derive(Default)]
pub struct CutHandles {
    drag: Option<Drag>,
}

/// Characteristic world-space scale of an `Aabb` (geometric mean of positive extents,
/// falling back to max extent for flat/degenerate boxes).
pub(crate) fn box_scale(b: &talaia::Aabb) -> Option<f64> {
    if b.is_empty() || !b.is_finite() {
        return None;
    }
    let dx = (b.hi[0] - b.lo[0]).max(0.0);
    let dy = (b.hi[1] - b.lo[1]).max(0.0);
    let dz = (b.hi[2] - b.lo[2]).max(0.0);
    let prod = dx * dy * dz;
    let s = if prod > 0.0 {
        prod.cbrt()
    } else {
        dx.max(dy).max(dz)
    };
    (s > 0.0 && s.is_finite()).then_some(s)
}

fn handle_size_for(
    orbit: &crate::camera::Orbit,
    view_height: f32,
    at: Vec3,
    max_world: Option<f64>,
) -> f64 {
    let s = orbit.state;
    let depth = if s.ortho {
        s.distance
    } else {
        let d = dot(sub(at, orbit.eye()), orbit.forward());
        if d > NEAR_EPS { d } else { s.distance }
    };
    let half = depth * (0.5 * s.fov_deg).to_radians().tan();
    let screen_r = HANDLE_POINTS * 2.0 * half / view_height.max(1.0) as f64;
    match max_world {
        Some(cap) if cap > 0.0 && cap.is_finite() => screen_r.min(cap),
        _ => screen_r,
    }
}

/// World-space radius (mm) matching [`HANDLE_POINTS`] screen points at `at`, optionally
/// capped to `max_world` so gizmos shrink naturally with the geometry when zooming out.
pub fn handle_size_capped(doc: &Document, at: Vec3, max_world: Option<f64>) -> f64 {
    handle_size_for(&doc.orbit, doc.view3d_height, at, max_world)
}

/// World-space radius (mm) for cut gizmos at `at`: steady screen size when zoomed in,
/// capped relative to the active region when no per-cut `max_radius` is set.
pub fn handle_size_at(doc: &Document, at: Vec3) -> f64 {
    let cap = box_scale(&doc.active_region()).map(|s| 0.16 * s);
    handle_size_capped(doc, at, cap)
}

/// `(handle_radius, surface_half_extent)` for a plane (`surface_mult = 1.5`) or wedge
/// (`surface_mult = 1.25`) cut at `at`. Keeps a steady screen size when zoomed in, and
/// locks the entire gizmo inside `max_radius` (the cut zone's bounding box half-extent)
/// when zoomed out.
fn cut_radii(
    doc: &Document,
    at: Vec3,
    max_radius: Option<f64>,
    surface_mult: f64,
) -> (f64, f64) {
    let screen_r = handle_size_capped(doc, at, None);
    let surface_cap = max_radius
        .filter(|x| *x > 0.0 && x.is_finite())
        .or_else(|| cuts::box_half_extent(&doc.active_region()));
    let surface_r = match surface_cap {
        Some(cap) => (surface_mult * screen_r).min(cap),
        None => surface_mult * screen_r,
    };
    let handle_r = (surface_r / surface_mult).min(screen_r);
    (handle_r, surface_r)
}

fn slice_geometry(doc: &Document) -> (Vec3, Vec3, Vec3) {
    let c = doc.slice.corners();
    let mid = [0, 1, 2].map(|k| 0.25 * (c[0][k] + c[1][k] + c[2][k] + c[3][k]));
    let f = doc.slice.frame();
    let off = (3.0 * handle_size_at(doc, mid)).min(0.3 * doc.slice.state.width);
    (add(mid, scale(normalize(f.u), off)), mid, normalize(f.n))
}

fn along(proj: &Proj<'_>, at: Vec3, dir: Vec3, from: egui::Pos2, pos: egui::Pos2) -> Option<f64> {
    let a = proj.to_screen(at)?;
    let b = proj.to_screen(add(at, dir))?;
    let s = b - a;
    let len2 = s.length_sq();
    (len2 > 1e-6).then(|| ((pos - from).dot(s) / len2) as f64)
}

fn turn(v: Vec3, axis: Vec3, angle: f64) -> Vec3 {
    let (s, c) = angle.sin_cos();
    add(
        add(scale(v, c), scale(cross(axis, v), s)),
        scale(axis, dot(axis, v) * (1.0 - c)),
    )
}

fn ring_points(c: Vec3, k: usize, r: f64) -> Vec<Vec3> {
    const N: usize = 48;
    let (u, v) = ((k + 1) % 3, (k + 2) % 3);
    (0..=N)
        .map(|i| {
            let (s, co) = (std::f64::consts::TAU * i as f64 / N as f64).sin_cos();
            let mut p = c;
            p[u] += r * co;
            p[v] += r * s;
            p
        })
        .collect()
}

fn nearest_on_ring(proj: &Proj<'_>, c: Vec3, k: usize, r: f64, pos: egui::Pos2) -> Option<(Vec3, f32)> {
    ring_points(c, k, r)
        .into_iter()
        .filter_map(|p| Some((p, (proj.to_screen(p)? - pos).length())))
        .min_by(|a, b| a.1.total_cmp(&b.1))
}

fn ring_distance(proj: &Proj<'_>, c: Vec3, k: usize, r: f64, pos: egui::Pos2) -> Option<f32> {
    let pts: Vec<egui::Pos2> = ring_points(c, k, r)
        .into_iter()
        .filter_map(|p| proj.to_screen(p))
        .collect();
    pts.windows(2)
        .map(|w| segment_distance(pos, w[0], w[1]))
        .min_by(|a, b| a.total_cmp(b))
}

fn ring_angle(
    proj: &Proj<'_>,
    c: Vec3,
    k: usize,
    rho: f64,
    pressed: Vec3,
    from: egui::Pos2,
    pos: egui::Pos2,
) -> Option<f64> {
    let mut axis = [0.0; 3];
    axis[k] = 1.0;
    let tangent = normalize(cross(axis, sub(pressed, c)));
    let eps = 0.1 * rho;
    let run = proj.to_screen(add(pressed, scale(tangent, eps)))? - proj.to_screen(pressed)?;
    let per_unit = run.length() as f64 / eps;
    if per_unit < 1e-6 || !(norm(sub(pressed, c)) > 0.0) {
        return None;
    }
    let dir = run / run.length();
    Some((pos - from).dot(dir) as f64 / (per_unit * rho))
}

/// Near-plane distance (mm) used to clip 3D cut overlays in perspective mode so polygons
/// and edges stay visible when corners pass behind the camera eye.
const NEAR_EPS: f64 = 1e-3;

fn near_depth(cam: &Camera, p: Vec3) -> f64 {
    let [f, _, _] = cam.basis();
    dot(sub(p, cam.eye), f)
}

fn clip_segment_near(cam: &Camera, a: Vec3, b: Vec3) -> Option<(Vec3, Vec3)> {
    if cam.ortho.is_some() {
        return Some((a, b));
    }
    let da = near_depth(cam, a) - NEAR_EPS;
    let db = near_depth(cam, b) - NEAR_EPS;
    match (da >= 0.0, db >= 0.0) {
        (true, true) => Some((a, b)),
        (false, false) => None,
        (true, false) => {
            let t = da / (da - db);
            Some((a, add(a, scale(sub(b, a), t))))
        }
        (false, true) => {
            let t = da / (da - db);
            Some((add(a, scale(sub(b, a), t)), b))
        }
    }
}

fn clip_polygon_near(cam: &Camera, poly: &[Vec3]) -> Vec<Vec3> {
    if cam.ortho.is_some() || poly.is_empty() {
        return poly.to_vec();
    }
    let mut out = Vec::with_capacity(poly.len() + 1);
    let n = poly.len();
    for i in 0..n {
        let a = poly[i];
        let b = poly[(i + 1) % n];
        let da = near_depth(cam, a) - NEAR_EPS;
        let db = near_depth(cam, b) - NEAR_EPS;
        if da >= 0.0 {
            out.push(a);
            if db < 0.0 {
                let t = da / (da - db);
                out.push(add(a, scale(sub(b, a), t)));
            }
        } else if db >= 0.0 {
            let t = da / (da - db);
            out.push(add(a, scale(sub(b, a), t)));
        }
    }
    out
}

fn seg(proj: &Proj<'_>, painter: &egui::Painter, a: Vec3, b: Vec3, stroke: egui::Stroke) {
    if let Some((ca, cb)) = clip_segment_near(proj.cam, a, b)
        && let (Some(p), Some(q)) = (proj.to_screen(ca), proj.to_screen(cb))
    {
        painter.line_segment([p, q], stroke);
    }
}

fn segment_distance(p: egui::Pos2, a: egui::Pos2, b: egui::Pos2) -> f32 {
    let ab = b - a;
    let t = ((p - a).dot(ab) / ab.length_sq().max(1e-6)).clamp(0.0, 1.0);
    (a + t * ab - p).length()
}

fn rings(out: &mut Vec<Handle>, cut: usize, slice: bool, centre: Vec3, r: f64) {
    for k in 0..3 {
        let mut at = centre;
        at[(k + 1) % 3] += r;
        out.push(Handle {
            cut,
            grip: if slice {
                Grip::SliceRing(k)
            } else {
                Grip::Ring(k)
            },
            at,
            base: centre,
        });
    }
}

fn shown(doc: &Document, k: usize) -> bool {
    doc.scene.cut_on(k) && (doc.show_cuts || doc.cut_selected == Some(k))
}

fn wedge_centre(c: &CutState) -> Vec3 {
    let CutState::Wedge { point, .. } = *c else {
        unreachable!("a wedge")
    };
    point
}

fn wedge_basis(c: &CutState) -> (Vec3, Vec3, Vec3) {
    let CutState::Wedge { axis, zero, .. } = *c else {
        unreachable!("a wedge")
    };
    let a = normalize(axis);
    let e0 = normalize(sub(zero, scale(a, dot(zero, a))));
    (a, e0, cross(a, e0))
}

fn wedge_handle(c: &CutState, base: Vec3, r: f64, to_side: bool) -> Vec3 {
    let CutState::Wedge { from, to, .. } = *c else {
        unreachable!("a wedge")
    };
    let (_, e0, e90) = wedge_basis(c);
    let deg = if to_side { to } else { from };
    let (s, co) = deg.to_radians().sin_cos();
    add(base, scale(add(scale(e0, co), scale(e90, s)), r))
}

fn handles(doc: &Document) -> Vec<Handle> {
    let mut out = Vec::new();
    for (k, c) in doc.scene.cuts.iter().enumerate() {
        if !shown(doc, k) {
            continue;
        }
        match *c {
            CutState::Plane {
                point, max_radius, ..
            } => {
                let (r, _) = cut_radii(doc, point, max_radius, 1.5);
                if doc.cut_selected == Some(k) {
                    rings(&mut out, k, false, point, r);
                }
                out.push(Handle {
                    cut: k,
                    grip: Grip::Plane,
                    at: point,
                    base: point,
                });
            }
            CutState::Wedge { max_radius, .. } => {
                let base = wedge_centre(c);
                let (r, _) = cut_radii(doc, base, max_radius, 1.25);
                if doc.cut_selected == Some(k) {
                    rings(&mut out, k, false, base, r);
                }
                out.push(Handle {
                    cut: k,
                    grip: Grip::WedgeCenter,
                    at: base,
                    base,
                });
                for side in [false, true] {
                    out.push(Handle {
                        cut: k,
                        grip: Grip::Side(side),
                        at: wedge_handle(c, base, r, side),
                        base,
                    });
                }
            }
            CutState::Box { lo, hi, .. } => {
                let c = [0, 1, 2].map(|d| 0.5 * (lo[d] + hi[d]));
                out.push(Handle {
                    cut: k,
                    grip: Grip::BoxCenter,
                    at: c,
                    base: c,
                });
                for d in 0..3 {
                    for high in [false, true] {
                        let mut at = c;
                        at[d] = if high { hi[d] } else { lo[d] };
                        out.push(Handle {
                            cut: k,
                            grip: Grip::Face(d, high),
                            at,
                            base: c,
                        });
                    }
                }
            }
        }
    }
    if doc.slice_shown_in_3d() {
        let (edge, _, _) = slice_geometry(doc);
        let r = handle_size_at(doc, edge);
        if doc.slice_selected {
            rings(&mut out, SLICE, true, edge, r);
        }
        out.push(Handle {
            cut: SLICE,
            grip: Grip::Slice,
            at: edge,
            base: edge,
        });
    }
    out
}

fn snap_direction(d: Vec3) -> Vec3 {
    let d = normalize(d);
    let round = |deg: f64| (deg / STEP_DEG).round() * STEP_DEG;
    let el = round(d[2].clamp(-1.0, 1.0).asin().to_degrees());
    let az = round(d[1].atan2(d[0]).to_degrees());
    let ((se, ce), (sa, ca)) = (el.to_radians().sin_cos(), az.to_radians().sin_cos());
    [ce * ca, ce * sa, se].map(|x| {
        if x.abs() < 1e-9 {
            0.0
        } else if (x.abs() - 1.0).abs() < 1e-9 {
            x.signum()
        } else {
            x
        }
    })
}

fn ring_turned(
    proj: &Proj<'_>,
    d: &Drag,
    k: usize,
    n0: Vec3,
    pos: egui::Pos2,
    free: bool,
) -> Option<Vec3> {
    let c = d.handle.base;
    let rho = norm(sub(d.handle.at, c));
    let angle = ring_angle(proj, c, k, rho, d.pressed, d.from, pos)?;
    let mut axis = [0.0; 3];
    axis[k] = 1.0;
    let n = turn(normalize(n0), axis, angle);
    Some(if free {
        normalize(n)
    } else {
        snap_direction(n)
    })
}

fn dragged(proj: &Proj<'_>, d: &Drag, pos: egui::Pos2, free: bool) -> Option<CutState> {
    let h = &d.handle;
    let move_along = |dir: Vec3| along(proj, h.at, dir, d.from, pos);
    Some(match (d.start, h.grip) {
        (
            CutState::Plane {
                point,
                normal,
                max_radius,
            },
            Grip::Plane | Grip::Slice,
        ) => {
            let n = normalize(normal);
            let t = move_along(n)?;
            CutState::Plane {
                point: add(point, scale(n, t)),
                normal,
                max_radius,
            }
        }
        (
            CutState::Plane {
                point,
                normal,
                max_radius,
            },
            Grip::Ring(k),
        ) => {
            let n = ring_turned(proj, d, k, normal, pos, free)?;
            CutState::Plane {
                point,
                normal: n,
                max_radius,
            }
        }
        (c @ CutState::Wedge { .. }, Grip::Side(to_side)) => {
            let (i, j) = proj.pixel(pos)?;
            let (o, dir) = (proj.cam.origin(i, j), proj.cam.direction(i, j));
            let (a, e0, e90) = wedge_basis(&c);
            let ds = dot(dir, a);
            if ds.abs() < 1e-9 {
                return None;
            }
            let t = dot(sub(h.base, o), a) / ds;
            let q = sub(add(o, scale(dir, t)), h.base);
            let deg = dot(q, e90).atan2(dot(q, e0)).to_degrees();
            let CutState::Wedge {
                point,
                axis,
                zero,
                from,
                to,
                max_radius,
            } = c
            else {
                unreachable!()
            };
            let near = |old: f64| old + (deg - old + 180.0).rem_euclid(360.0) - 180.0;
            let (from, to) = if to_side {
                (from, near(to))
            } else {
                (near(from), to)
            };
            CutState::Wedge {
                point,
                axis,
                zero,
                from,
                to,
                max_radius,
            }
        }
        (
            CutState::Wedge {
                point,
                axis,
                zero,
                from,
                to,
                max_radius,
            },
            Grip::WedgeCenter,
        ) => {
            // Move `point` freely in the view plane passing through `h.base`, so dragging
            // can both translate the wedge axis and slide the gizmo anchor along the axis.
            let [view_n, _, _] = proj.cam.basis();
            let (i0, j0) = proj.pixel(d.from)?;
            let (i1, j1) = proj.pixel(pos)?;
            let (o0, dir0) = (proj.cam.origin(i0, j0), proj.cam.direction(i0, j0));
            let (o1, dir1) = (proj.cam.origin(i1, j1), proj.cam.direction(i1, j1));
            let ds0 = dot(dir0, view_n);
            let ds1 = dot(dir1, view_n);
            if ds0.abs() < 1e-9 || ds1.abs() < 1e-9 {
                return None;
            }
            let p0 = add(o0, scale(dir0, dot(sub(h.base, o0), view_n) / ds0));
            let p1 = add(o1, scale(dir1, dot(sub(h.base, o1), view_n) / ds1));
            let shift = sub(p1, p0);
            CutState::Wedge {
                point: add(point, shift),
                axis,
                zero,
                from,
                to,
                max_radius,
            }
        }
        (
            CutState::Wedge {
                point,
                axis,
                zero,
                from,
                to,
                max_radius,
            },
            Grip::Ring(k),
        ) => {
            let c = d.handle.base;
            let rho = norm(sub(d.handle.at, c));
            let mut angle = ring_angle(proj, c, k, rho, d.pressed, d.from, pos)?;
            if !free {
                let step = STEP_DEG.to_radians();
                angle = (angle / step).round() * step;
            }
            let mut rot_ax = [0.0; 3];
            rot_ax[k] = 1.0;
            let new_axis = normalize(turn(normalize(axis), rot_ax, angle));
            let raw_zero = turn(normalize(zero), rot_ax, angle);
            let new_zero = normalize(sub(raw_zero, scale(new_axis, dot(raw_zero, new_axis))));
            CutState::Wedge {
                point,
                axis: new_axis,
                zero: new_zero,
                from,
                to,
                max_radius,
            }
        }
        (
            CutState::Box {
                mut lo,
                mut hi,
                keep,
            },
            Grip::Face(k, high),
        ) => {
            let mut e = [0.0; 3];
            e[k] = 1.0;
            let t = move_along(e)?;
            if high {
                hi[k] = (hi[k] + t).max(lo[k] + 1e-3);
            } else {
                lo[k] = (lo[k] + t).min(hi[k] - 1e-3);
            }
            CutState::Box { lo, hi, keep }
        }
        (CutState::Box { lo, hi, keep }, Grip::BoxCenter) => {
            let [_, right, up] = proj.cam.basis();
            let tx = move_along(right).unwrap_or(0.0);
            let ty = move_along(up).unwrap_or(0.0);
            let shift = add(scale(right, tx), scale(up, ty));
            CutState::Box {
                lo: add(lo, shift),
                hi: add(hi, shift),
                keep,
            }
        }
        _ => return None,
    })
}

fn slice_turned(d: Vec3, mid: Vec3, now: SliceState) -> SliceState {
    if let Some(k) = cuts::along_axis(d) {
        return SliceState {
            axis: [Axis::X, Axis::Y, Axis::Z][k],
            radial: None,
            at: mid[k],
            ..now
        };
    }
    let k = (0..3)
        .min_by(|&a, &b| d[a].abs().total_cmp(&d[b].abs()))
        .unwrap_or(2);
    let (axis, zero) = cuts::RADIAL[k];
    let mut n = d;
    n[k] = 0.0;
    let angle = cuts::radial_angle(k, normalize(n)).unwrap_or(0.0);
    let (point, at) = match now.radial {
        Some(r) if r.axis == axis => (r.point, now.at),
        _ => (mid, 0.0),
    };
    SliceState {
        axis: now.axis,
        radial: Some(Radial {
            point,
            axis,
            zero,
            phi: angle,
        }),
        at,
        ..now
    }
}

fn slice_dragged(proj: &Proj<'_>, d: &Drag, pos: egui::Pos2, free: bool) -> Option<SliceState> {
    let (now, mid) = d.slice?;
    let CutState::Plane {
        point: edge,
        normal: n,
        ..
    } = d.start
    else {
        return None;
    };
    match d.handle.grip {
        Grip::Slice => {
            let CutState::Plane { point, .. } = dragged(proj, d, pos, free)? else {
                return None;
            };
            Some(SliceState {
                at: now.at + dot(sub(point, edge), n),
                ..now
            })
        }
        Grip::SliceRing(k) => Some(slice_turned(
            ring_turned(proj, d, k, n, pos, free)?,
            mid,
            now,
        )),
        _ => None,
    }
}

fn surfaces(doc: &Document, k: usize) -> Vec<(Vec<Vec3>, bool)> {
    let c = &doc.scene.cuts[k];
    match *c {
        CutState::Plane {
            point,
            normal,
            max_radius,
        } => {
            let (_, h) = cut_radii(doc, point, max_radius, 1.5);
            let n = normalize(normal);
            let helper = if n[2].abs() < 0.9 {
                [0.0, 0.0, 1.0]
            } else {
                [1.0, 0.0, 0.0]
            };
            let u = normalize(cross(n, helper));
            let v = cross(n, u);
            let at = |a: f64, b: f64| add(point, add(scale(u, a * h), scale(v, b * h)));
            vec![(
                vec![at(-1.0, -1.0), at(1.0, -1.0), at(1.0, 1.0), at(-1.0, 1.0)],
                true,
            )]
        }
        CutState::Wedge {
            from,
            to,
            max_radius,
            ..
        } => {
            let base = wedge_centre(c);
            let (_, rad) = cut_radii(doc, base, max_radius, 1.25);
            let (a, e0, e90) = wedge_basis(c);
            let on = |deg: f64, rad: f64| {
                let (s, co) = deg.to_radians().sin_cos();
                add(base, scale(add(scale(e0, co), scale(e90, s)), rad))
            };
            let steps = (((to - from).abs() / 6.0).ceil() as usize).clamp(2, 60);
            let mut sector = vec![base];
            for i in 0..=steps {
                sector.push(on(from + (to - from) * i as f64 / steps as f64, rad));
            }
            let side = |deg: f64| {
                vec![
                    add(base, scale(a, -rad)),
                    add(on(deg, rad), scale(a, -rad)),
                    add(on(deg, rad), scale(a, rad)),
                    add(base, scale(a, rad)),
                ]
            };
            vec![(sector, false), (side(from), true), (side(to), true)]
        }
        CutState::Box { lo, hi, .. } => {
            let mut faces = Vec::new();
            for d in 0..3 {
                let (e1, e2) = ((d + 1) % 3, (d + 2) % 3);
                for high in [false, true] {
                    let corner = |s1: bool, s2: bool| {
                        let mut p = lo;
                        p[d] = if high { hi[d] } else { lo[d] };
                        p[e1] = if s1 { hi[e1] } else { lo[e1] };
                        p[e2] = if s2 { hi[e2] } else { lo[e2] };
                        p
                    };
                    faces.push((
                        vec![
                            corner(false, false),
                            corner(true, false),
                            corner(true, true),
                            corner(false, true),
                        ],
                        false,
                    ));
                }
            }
            faces
        }
    }
}

fn outline(doc: &Document, k: usize) -> Vec<(Vec3, Vec3)> {
    let mut segs = Vec::new();
    for (poly, outlined) in surfaces(doc, k) {
        if outlined {
            for i in 0..poly.len() {
                segs.push((poly[i], poly[(i + 1) % poly.len()]));
            }
        }
    }
    if let CutState::Box { lo, hi, .. } = doc.scene.cuts[k] {
        for d in 0..3 {
            let (e1, e2) = ((d + 1) % 3, (d + 2) % 3);
            for (s1, s2) in [(false, false), (false, true), (true, false), (true, true)] {
                let mut p = lo;
                p[e1] = if s1 { hi[e1] } else { lo[e1] };
                p[e2] = if s2 { hi[e2] } else { lo[e2] };
                let mut q = p;
                p[d] = lo[d];
                q[d] = hi[d];
                segs.push((p, q));
            }
        }
    }
    segs
}

fn on_screen(proj: &Proj<'_>, poly: &[Vec3]) -> Option<Vec<egui::Pos2>> {
    let clipped = clip_polygon_near(proj.cam, poly);
    if clipped.len() < 3 {
        return None;
    }
    clipped.iter().map(|&p| proj.to_screen(p)).collect()
}

impl CutHandles {
    fn under(proj: &Proj<'_>, doc: &Document, pos: egui::Pos2) -> Option<Handle> {
        handles(doc)
            .into_iter()
            .filter_map(|h| {
                let d = match h.grip {
                    Grip::Ring(k) | Grip::SliceRing(k) => {
                        ring_distance(proj, h.base, k, norm(sub(h.at, h.base)), pos)?
                    }
                    _ => (proj.to_screen(h.at)? - pos).length(),
                };
                (d < GRAB).then_some((h, d))
            })
            .min_by(|a, b| a.1.total_cmp(&b.1))
            .map(|(h, _)| h)
    }

    fn outline_under(proj: &Proj<'_>, doc: &Document, pos: egui::Pos2) -> Option<usize> {
        let near = |segs: &[(Vec3, Vec3)]| {
            segs.iter().any(|&(a, b)| {
                let (Some(a), Some(b)) = (proj.to_screen(a), proj.to_screen(b)) else {
                    return false;
                };
                segment_distance(pos, a, b) < GRAB
            })
        };
        (0..doc.scene.cuts.len())
            .rev()
            .find(|&k| shown(doc, k) && near(&outline(doc, k)))
    }

    fn cut_under(proj: &Proj<'_>, doc: &Document, pos: egui::Pos2) -> Option<usize> {
        Self::under(proj, doc, pos)
            .map(|h| h.cut)
            .or_else(|| Self::outline_under(proj, doc, pos))
    }

    /// Process primary pointer events on the 3D view. Returns `true` if a handle or cut
    /// outline consumed this frame's interaction (so volume picking should not run).
    pub fn input(&mut self, proj: &Proj<'_>, r: &egui::Response, doc: &mut Document) -> bool {
        if r.drag_started_by(egui::PointerButton::Primary) {
            let origin = r.ctx.input(|i| i.pointer.press_origin());
            self.drag = origin.and_then(|from| {
                let handle = Self::under(proj, doc, from)?;
                let is_slice = matches!(handle.grip, Grip::Slice | Grip::SliceRing(_));
                let (edge, mid, n) = slice_geometry(doc);
                let start = if is_slice {
                    CutState::Plane {
                        point: edge,
                        normal: n,
                        max_radius: None,
                    }
                } else {
                    *doc.scene.cuts.get(handle.cut)?
                };
                let pressed = match handle.grip {
                    Grip::Ring(k) | Grip::SliceRing(k) => {
                        let rho = norm(sub(handle.at, handle.base));
                        nearest_on_ring(proj, handle.base, k, rho, from)?.0
                    }
                    _ => handle.at,
                };
                Some(Drag {
                    handle,
                    start,
                    before_scene: (!is_slice).then(|| doc.scene.clone()),
                    slice: is_slice.then_some((doc.slice.state, mid)),
                    from,
                    pressed,
                })
            });
            if let Some(d) = &self.drag {
                if d.handle.cut == SLICE {
                    doc.select_slice(true);
                } else {
                    doc.select_cut(Some(d.handle.cut));
                }
            }
        }
        if r.clicked_by(egui::PointerButton::Primary)
            && let Some(pos) = r.interact_pointer_pos()
        {
            match Self::cut_under(proj, doc, pos) {
                Some(SLICE) => {
                    doc.select_slice(true);
                    return true;
                }
                Some(k) => {
                    doc.select_cut(Some(k));
                    return true;
                }
                None => {
                    if doc.cut_selected.is_some() || doc.slice_selected {
                        doc.select_cut(None);
                        doc.select_slice(false);
                    }
                    return false;
                }
            }
        }
        let Some(d) = &self.drag else {
            return false;
        };
        if r.dragged_by(egui::PointerButton::Primary) {
            let free = r.ctx.input(|i| i.modifiers.shift || i.modifiers.alt);
            if let Some(pos) = r.interact_pointer_pos() {
                if d.slice.is_some() {
                    if let Some(next_slice) = slice_dragged(proj, d, pos, free) {
                        doc.slice.state = next_slice;
                    }
                } else if let Some(c) = dragged(proj, d, pos, free) {
                    doc.set_cut_live(d.handle.cut, c);
                }
            }
            return true;
        }
        if let Some(finished) = self.drag.take()
            && let Some(before) = finished.before_scene
        {
            let name = doc
                .scene
                .cuts
                .get(finished.handle.cut)
                .map_or_else(|| "move cut".into(), |c| format!("move {}", c.describe()));
            doc.commit_cut_drag(before, name);
        }
        false
    }

    /// Draw cut outlines, the 3D slice plane rectangle (when shown), and all handles.
    pub fn overlay(
        &self,
        proj: &Proj<'_>,
        r: &egui::Response,
        doc: &Document,
        painter: &egui::Painter,
    ) {
        let pointer = r.hover_pos();
        let hover = pointer.and_then(|p| Self::under(proj, doc, p));
        let hot_cut = match &self.drag {
            Some(d) => Some(d.handle.cut),
            None => pointer.and_then(|p| Self::cut_under(proj, doc, p)),
        };

        // Slice plane rectangle in 3D.
        if doc.slice_shown_in_3d() {
            let corners = doc.slice.corners();
            if let Some(pts) = on_screen(proj, &corners) {
                let width = if doc.slice_selected {
                    2.5
                } else if hot_cut == Some(SLICE) {
                    2.0
                } else {
                    1.5
                };
                let fill = COLOUR_SLICE.gamma_multiply(if doc.slice_selected { 0.14 } else { 0.08 });
                painter.add(egui::Shape::convex_polygon(
                    pts,
                    fill,
                    egui::Stroke::new(width, COLOUR_SLICE.gamma_multiply(0.85)),
                ));
            }
        }

        // Cut outlines and fills.
        for (k, c) in doc.scene.cuts.iter().enumerate() {
            if !shown(doc, k) {
                continue;
            }
            let selected = doc.cut_selected == Some(k);
            let hot = hot_cut == Some(k);
            let colour = if selected {
                COLOUR_SELECTION
            } else {
                COLOUR_PIVOT
            };
            let line = match (selected, hot) {
                (true, _) => egui::Stroke::new(2.5, colour),
                (false, true) => egui::Stroke::new(2.0, colour),
                (false, false) => egui::Stroke::new(1.0, colour.gamma_multiply(0.6)),
            };
            let fill = if selected {
                colour.gamma_multiply(0.20)
            } else {
                egui::Color32::TRANSPARENT
            };
            for (poly, outlined) in surfaces(doc, k) {
                if !selected && !outlined {
                    continue;
                }
                if let Some(pts) = on_screen(proj, &poly) {
                    let stroke = if outlined { line } else { egui::Stroke::NONE };
                    painter.add(egui::Shape::convex_polygon(pts, fill, stroke));
                }
            }
            match *c {
                CutState::Wedge {
                    axis, max_radius, ..
                } => {
                    let base = wedge_centre(c);
                    let (rad, _) = cut_radii(doc, base, max_radius, 1.25);
                    let a = normalize(axis);
                    seg(proj, painter, sub(base, scale(a, rad)), add(base, scale(a, rad)), line);
                }
                CutState::Box { lo, hi, .. } => {
                    for d in 0..3 {
                        let (e1, e2) = ((d + 1) % 3, (d + 2) % 3);
                        for (s1, s2) in [(false, false), (false, true), (true, false), (true, true)]
                        {
                            let mut p = lo;
                            p[e1] = if s1 { hi[e1] } else { lo[e1] };
                            p[e2] = if s2 { hi[e2] } else { lo[e2] };
                            let mut q = p;
                            p[d] = lo[d];
                            q[d] = hi[d];
                            seg(proj, painter, p, q, line);
                        }
                    }
                }
                CutState::Plane { .. } => {}
            }
        }

        // Normal arrows for selected plane and for the slice plane.
        let mut arrows = Vec::new();
        if let Some(CutState::Plane {
            point,
            normal,
            max_radius,
        }) = doc
            .cut_selected
            .filter(|&k| shown(doc, k))
            .and_then(|k| doc.scene.cuts.get(k))
            .copied()
        {
            let (rad, _) = cut_radii(doc, point, max_radius, 1.5);
            arrows.push((point, normalize(normal), rad, COLOUR_SELECTION));
        }
        if doc.slice_shown_in_3d() {
            let (edge, _, n) = slice_geometry(doc);
            arrows.push((edge, n, handle_size_at(doc, edge), COLOUR_SLICE));
        }
        for (from, n, rad, colour) in arrows {
            seg(
                proj,
                painter,
                from,
                add(from, scale(n, rad)),
                egui::Stroke::new(2.0, colour),
            );
        }

        // Handle dots and rotation rings.
        for h in handles(doc) {
            let hot = hover.is_some_and(|x| x.cut == h.cut && x.grip == h.grip)
                || self
                    .drag
                    .as_ref()
                    .is_some_and(|d| d.handle.cut == h.cut && d.handle.grip == h.grip);
            if let Grip::Ring(k) | Grip::SliceRing(k) = h.grip {
                let width = if hot { 4.0 } else { 2.0 };
                let colour = AXIS_COLOURS[k].gamma_multiply(if hot { 1.0 } else { 0.8 });
                let ring = ring_points(h.base, k, norm(sub(h.at, h.base)));
                let stroke = egui::Stroke::new(width, colour);
                for w in ring.windows(2) {
                    seg(proj, painter, w[0], w[1], stroke);
                }
                continue;
            }
            let ink = if h.cut == SLICE {
                COLOUR_SLICE
            } else {
                COLOUR_PIVOT
            };
            let line = egui::Stroke::new(2.0, ink);
            if matches!(h.grip, Grip::Side(_)) {
                seg(proj, painter, h.base, h.at, line);
            }
            if let Some(s) = proj.to_screen(h.at) {
                let colour = if hot { COLOUR_SELECTION } else { ink };
                let radius = match (h.grip, hot) {
                    (Grip::BoxCenter | Grip::WedgeCenter, true) => 8.0,
                    (Grip::BoxCenter | Grip::WedgeCenter, false) => 6.5,
                    (_, true) => 7.0,
                    (_, false) => 5.5,
                };
                painter.circle(
                    s,
                    radius,
                    colour,
                    egui::Stroke::new(1.5, egui::Color32::from_black_alpha(160)),
                );
                if matches!(h.grip, Grip::BoxCenter | Grip::WedgeCenter) {
                    painter.circle_filled(s, 2.2, egui::Color32::WHITE);
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn test_cam() -> Camera {
        Camera {
            eye: [0.0, 0.0, 0.0],
            target: [100.0, 0.0, 0.0],
            up: [0.0, 0.0, 1.0],
            fov_deg: 45.0,
            ortho: None,
            width: 800,
            height: 600,
            reach: 1000.0,
            cut: talaia::Cutaway::default(),
        }
    }

    #[test]
    fn polygon_with_corners_behind_eye_clips_instead_of_disappearing() {
        let cam = test_cam();
        let proj = Proj {
            cam: &cam,
            rect: egui::Rect::from_min_size(egui::Pos2::ZERO, egui::vec2(800.0, 600.0)),
            ppp: 1.0,
        };
        // Quad straddling the camera eye at x = 0: two corners behind (x = -50), two in front (x = +50).
        let quad = [
            [-50.0, -50.0, 0.0],
            [50.0, -50.0, 0.0],
            [50.0, 50.0, 0.0],
            [-50.0, 50.0, 0.0],
        ];
        let pts = on_screen(&proj, &quad).expect("clipped quad should stay visible");
        assert_eq!(pts.len(), 4);
        assert!(pts.iter().all(|p| p.x.is_finite() && p.y.is_finite()));

        // Segment crossing the eye clips to [NEAR_EPS, 50].
        let (ca, cb) = clip_segment_near(&cam, [-50.0, 0.0, 0.0], [50.0, 0.0, 0.0]).unwrap();
        assert!((ca[0] - NEAR_EPS).abs() < 1e-9);
        assert!((cb[0] - 50.0).abs() < 1e-9);
    }

    #[test]
    fn handle_size_for_tracks_gizmo_depth_in_perspective() {
        let mut orbit = crate::camera::Orbit {
            state: crate::camera::CameraState {
                target: [0.0, 0.0, 0.0],
                distance: 100.0,
                yaw_deg: 0.0,
                pitch_deg: 0.0,
                fov_deg: 45.0,
                ortho: false,
            },
            radius: 100.0,
        };
        let at = [0.0, 0.0, 0.0];
        let r0 = handle_size_for(&orbit, 600.0, at, None);
        // Shift target far behind `at` while keeping the eye at the same position:
        // `at` is still 100 mm in front of the eye, so its world-space handle radius must
        // stay identical in perspective mode.
        let eye = orbit.eye();
        let fw = orbit.forward();
        orbit.state.distance = 1000.0;
        orbit.state.target = add(eye, scale(fw, 1000.0));
        let r1 = handle_size_for(&orbit, 600.0, at, None);
        assert!((r0 - r1).abs() < 1e-9, "r0={r0} r1={r1}");

        // In ortho mode, handle size scales with orbit.state.distance (the ortho frustum).
        orbit.state.ortho = true;
        let r_ortho = handle_size_for(&orbit, 600.0, at, None);
        assert!((r_ortho - 10.0 * r0).abs() < 1e-9);

        // When zoomed far out, max_world caps the gizmo so it shrinks with the geometry.
        let r_capped = handle_size_for(&orbit, 600.0, at, Some(5.0));
        assert!((r_capped - 5.0).abs() < 1e-9);
    }

    #[test]
    fn wedge_center_drag_moves_freely_in_view_plane() {
        let cam = test_cam();
        let proj = Proj {
            cam: &cam,
            rect: egui::Rect::from_min_size(egui::Pos2::ZERO, egui::vec2(800.0, 600.0)),
            ppp: 1.0,
        };
        let start = CutState::Wedge {
            point: [100.0, 0.0, 0.0],
            axis: [0.0, 0.0, 1.0],
            zero: [1.0, 0.0, 0.0],
            from: 0.0,
            to: 90.0,
            max_radius: None,
        };
        assert_eq!(wedge_centre(&start), [100.0, 0.0, 0.0]);
        let drag = Drag {
            handle: Handle {
                cut: 0,
                grip: Grip::WedgeCenter,
                at: [100.0, 0.0, 0.0],
                base: [100.0, 0.0, 0.0],
            },
            start,
            before_scene: None,
            slice: None,
            from: egui::pos2(400.0, 300.0),
            pressed: [100.0, 0.0, 0.0],
        };
        // Drag upward on screen (+Z in world space, along the wedge axis) and right (-Y).
        let next = dragged(&proj, &drag, egui::pos2(450.0, 200.0), false).unwrap();
        let CutState::Wedge { point, .. } = next else {
            unreachable!()
        };
        assert!((point[0] - 100.0).abs() < 1e-6, "stays in view plane x=100");
        assert!(point[2] > 1.0, "moves along wedge axis (+Z): {point:?}");
        assert!(point[1].abs() > 1.0, "moves perpendicular to axis (Y): {point:?}");
    }
}
