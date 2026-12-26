//! The 2D slice (llevant `slice/`): a plane `x`, `y` or `z = at`, traced exactly, row by
//! row ([`Geometry::slice`]), on a worker of its own. Panning and zooming move the last
//! image at once; the new trace replaces it, at half the resolution while the view
//! moves and in full once it has been still for a frame. Each pixel keeps its label,
//! so the picked instance is outlined exactly without tracing again.

use std::sync::Arc;

use serde::{Deserialize, Serialize};
use talaia::vec3::{add, cross, dot, normalize, scale, sub};
use talaia::{Aabb, Axis, Depth, Geometry, Label, Slice, Status, Vec3};
use talaia_render::colours::{ColourBy, Outlines, Paint, slice_rgb};
use talaia_render::looks::Looks;
use talaia_scene::rule::Matcher;

use crate::cuts;
use crate::tasks::Latest;
use crate::view3d::{BACKGROUND, PICKED};

/// A radial slice plane: through the axis through `point` along `axis`, turned by `phi`
/// degrees (right-handed about `axis`, from `zero`).
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct Radial {
    pub point: Vec3,
    pub axis: Vec3,
    pub zero: Vec3,
    pub phi: f64,
}

impl Radial {
    pub fn about_axis(k: usize, point: Vec3, phi: f64) -> Radial {
        let (axis, zero) = cuts::RADIAL[k];
        Radial {
            point,
            axis,
            zero,
            phi,
        }
    }

    pub fn about_z(point: Vec3, phi: f64) -> Radial {
        Radial::about_axis(2, point, phi)
    }

    /// Which coordinate axis (`0..3`) this radial plane revolves around, if axis-aligned.
    pub fn axis_index(&self) -> Option<usize> {
        cuts::along_axis(normalize(self.axis))
    }
}

/// An orthonormal frame of a slice plane: points `origin + a·u + b·v`, `n` its unit normal.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Frame {
    pub origin: Vec3,
    pub u: Vec3,
    pub v: Vec3,
    pub n: Vec3,
}

impl Frame {
    pub fn axis(axis: Axis, at: f64) -> Frame {
        let (a, b) = plane_axes(axis);
        let e = |k: usize| {
            let mut v = [0.0; 3];
            v[k] = 1.0;
            v
        };
        let n = e(axis.index());
        Frame {
            origin: scale(n, at),
            u: e(a),
            v: e(b),
            n,
        }
    }

    pub fn radial(r: &Radial, at: f64) -> Frame {
        let a = normalize(r.axis);
        let e0 = normalize(sub(r.zero, scale(a, dot(r.zero, a))));
        let e90 = cross(a, e0);
        let (s, c) = r.phi.to_radians().sin_cos();
        let u = add(scale(e0, c), scale(e90, s));
        let n = cross(u, a);
        Frame {
            origin: add(r.point, scale(n, at)),
            u,
            v: a,
            n,
        }
    }

    /// Plane coordinates `[a, b]` of `p` and signed distance off the plane along `n`.
    pub fn coords(&self, p: Vec3) -> ([f64; 2], f64) {
        let q = sub(p, self.origin);
        ([dot(q, self.u), dot(q, self.v)], dot(q, self.n))
    }

    pub fn point(&self, c: [f64; 2]) -> Vec3 {
        add(self.origin, add(scale(self.u, c[0]), scale(self.v, c[1])))
    }
}

/// Which plane the slice shows and what part of it.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SliceState {
    pub axis: Axis,
    /// When set, the slice is a radial plane instead of `axis = at`.
    pub radial: Option<Radial>,
    /// The plane's position along its normal (mm): coordinate along `axis`, or offset
    /// off the radial axis.
    pub at: f64,
    /// The centre of the view in the plane's two coordinates (mm).
    pub centre: [f64; 2],
    /// Width of the view, mm.
    pub width: f64,
}

/// The plane's two coordinates for `axis`, as [`Slice::axis`] orders them.
pub fn plane_axes(axis: Axis) -> (usize, usize) {
    match axis {
        Axis::X => (1, 2),
        Axis::Y => (0, 2),
        Axis::Z => (0, 1),
    }
}

pub fn axis_name(i: usize) -> &'static str {
    ["x", "y", "z"][i]
}

impl SliceState {
    /// Through the middle of `region`, across `axis`, all of it in view.
    pub fn fit(region: &Aabb, axis: Axis, aspect: f64) -> SliceState {
        let (a, b) = plane_axes(axis);
        let c = region.center();
        let (wa, wb) = (region.hi[a] - region.lo[a], region.hi[b] - region.lo[b]);
        SliceState {
            axis,
            radial: None,
            at: c[axis.index()],
            centre: [c[a], c[b]],
            width: 1.05 * wa.max(wb * aspect).max(1e-3),
        }
    }

    /// Frame `region` on the radial plane `r` (with `at = 0`).
    pub fn fit_radial(region: &Aabb, axis: Axis, r: Radial, aspect: f64) -> SliceState {
        let frame = Frame::radial(&r, 0.0);
        let (mut lo_u, mut hi_u) = (f64::INFINITY, f64::NEG_INFINITY);
        let (mut lo_v, mut hi_v) = (f64::INFINITY, f64::NEG_INFINITY);
        for k in 0..8 {
            let corner = [
                if k & 1 == 0 { region.lo[0] } else { region.hi[0] },
                if k & 2 == 0 { region.lo[1] } else { region.hi[1] },
                if k & 4 == 0 { region.lo[2] } else { region.hi[2] },
            ];
            let ([u, v], _) = frame.coords(corner);
            lo_u = lo_u.min(u);
            hi_u = hi_u.max(u);
            lo_v = lo_v.min(v);
            hi_v = hi_v.max(v);
        }
        let (wu, wv) = (hi_u - lo_u, hi_v - lo_v);
        SliceState {
            axis,
            radial: Some(r),
            at: 0.0,
            centre: [0.5 * (lo_u + hi_u), 0.5 * (lo_v + hi_v)],
            width: 1.05 * wu.max(wv * aspect).max(1e-3),
        }
    }

    pub fn frame(&self) -> Frame {
        match &self.radial {
            Some(r) => Frame::radial(r, self.at),
            None => Frame::axis(self.axis, self.at),
        }
    }

    /// The point of the plane at its coordinates `c`.
    pub fn point(&self, c: [f64; 2]) -> Vec3 {
        self.frame().point(c)
    }

    /// The 4 corners of the slice view in 3D, clockwise from top-left, for a view of
    /// `aspect` = width / height.
    pub fn corners(&self, aspect: f64) -> [Vec3; 4] {
        let f = self.frame();
        let hw = 0.5 * self.width;
        let hh = 0.5 * self.width / aspect.max(1e-6);
        let c = self.centre;
        [
            f.point([c[0] - hw, c[1] + hh]),
            f.point([c[0] + hw, c[1] + hh]),
            f.point([c[0] + hw, c[1] - hh]),
            f.point([c[0] - hw, c[1] - hh]),
        ]
    }

    /// The slice of a view `nx × ny` pixels.
    pub fn slice(&self, nx: usize, ny: usize) -> Slice {
        let f = self.frame();
        let height = self.width * ny as f64 / nx as f64;
        let mut s = Slice::plane(f.point(self.centre), f.u, f.v, self.width, height, nx)
            .expect("orthonormal slice frame");
        s.ny = ny;
        s
    }
}

/// A traced slice: each pixel's label.
pub struct SliceShot {
    pub state: SliceState,
    pub slice: Slice,
    pub labels: Vec<Label>,
    pub ids: Vec<u32>,
    pub seconds: f64,
}

impl SliceShot {
    /// The label at point `p` of the plane, if the shot covers it.
    pub fn label_at(&self, p: Vec3) -> Option<&Label> {
        let s = &self.slice;
        let d = [0, 1, 2].map(|i| p[i] - s.origin[i]);
        let a = d[0] * s.u[0] + d[1] * s.u[1] + d[2] * s.u[2];
        let b = d[0] * s.v[0] + d[1] * s.v[1] + d[2] * s.v[2];
        if !(0.0..s.width).contains(&a) || !(0.0..s.height).contains(&b) {
            return None;
        }
        let i = ((a / s.width) * s.nx as f64) as usize;
        let j = (((s.height - b) / s.height) * s.ny as f64) as usize;
        let id = *self.ids.get(j.min(s.ny - 1) * s.nx + i.min(s.nx - 1))?;
        self.labels.get(id as usize)
    }
}

/// What the slice image shows besides the labels.
#[derive(Clone, Debug)]
pub struct SliceLook {
    pub by: ColourBy,
    pub outlines: Option<Outlines>,
    pub picked: Option<Label>,
    pub hovered: Option<Label>,
    /// Monotonic generation of `selection` (0 when none), for O(1) equality.
    pub selection_gen: u64,
    pub selection: Option<Arc<Matcher>>,
}

impl PartialEq for SliceLook {
    fn eq(&self, other: &Self) -> bool {
        self.by == other.by
            && self.outlines == other.outlines
            && self.picked == other.picked
            && self.hovered == other.hovered
            && self.selection_gen == other.selection_gen
    }
}

/// What a frame of the slice reports.
#[derive(Default)]
pub struct SliceEvents {
    /// The point of the plane under the pointer.
    pub hovered: Option<Vec3>,
    /// A left click there.
    pub clicked: Option<Vec3>,
    /// A left drag started there.
    pub drag_started: Option<Vec3>,
    /// A left drag is currently at this point.
    pub dragged: Option<Vec3>,
    /// A left drag ended there.
    pub drag_stopped: Option<Vec3>,
    /// A right click there (for the context menu).
    pub right_clicked: Option<Vec3>,
}

pub struct SliceView {
    g: Arc<Geometry>,
    looks: Arc<Looks>,
    pub state: SliceState,
    depth: Depth,
    region: Aabb,
    tracer: Latest<SliceShot>,
    composer: Latest<(usize, SliceLook, egui::ColorImage)>,
    asked: Option<(SliceState, Depth, usize, usize)>,
    full_sent: bool,
    shot: Option<Arc<SliceShot>>,
    /// Shots landed, to tell which one an image was composed from.
    shots: usize,
    composed: Option<(usize, SliceLook)>,
    composing: Option<(usize, SliceLook)>,
    texture: Option<egui::TextureHandle>,
    /// The state of the shot the texture shows.
    texture_state: Option<(SliceState, f64)>,
    ctx: egui::Context,
    fitted: bool,
    /// Last rendered width / height of the slice pane (for 3D outline corners).
    pub last_aspect: f64,
    /// Boundary outlines drawn on the slice (`None` hides edges).
    pub outlines: Option<Outlines>,
    /// Overlaps and unsupported regions encountered while browsing slices.
    pub seen: Vec<(Label, Vec3)>,
}

/// Maximum number of distinct slice-seen problems kept per open geometry.
const MAX_SEEN: usize = 200;

fn record_seen(seen: &mut Vec<(Label, Vec3)>, shot: &SliceShot) {
    if seen.len() >= MAX_SEEN || shot.slice.nx == 0 || shot.slice.ny == 0 {
        return;
    }
    for (lid, label) in shot.labels.iter().enumerate() {
        if !matches!(label.status, Status::Overlap | Status::Unsupported) {
            continue;
        }
        if seen.iter().any(|(prev, _)| prev == label) {
            continue;
        }
        let target = lid as u32;
        if let Some(idx) = shot.ids.iter().position(|&id| id == target) {
            let ix = idx % shot.slice.nx;
            let iy = idx / shot.slice.nx;
            let u_pos = (ix as f64 + 0.5) / shot.slice.nx as f64 * shot.slice.width;
            let v_pos = (1.0 - (iy as f64 + 0.5) / shot.slice.ny as f64) * shot.slice.height;
            let p = add(
                shot.slice.origin,
                add(scale(shot.slice.u, u_pos), scale(shot.slice.v, v_pos)),
            );
            seen.push((label.clone(), p));
            if seen.len() >= MAX_SEEN {
                break;
            }
        }
    }
}

impl SliceView {
    pub fn new(g: Arc<Geometry>, looks: Arc<Looks>, region: Aabb, ctx: egui::Context) -> SliceView {
        SliceView {
            looks,
            state: SliceState::fit(&region, Axis::Z, 1.0),
            depth: Depth::All,
            g,
            region,
            tracer: Latest::new("slice", Some(ctx.clone())),
            composer: Latest::new("compose-slice", Some(ctx.clone())),
            asked: None,
            full_sent: false,
            shot: None,
            shots: 0,
            composed: None,
            composing: None,
            texture: None,
            texture_state: None,
            ctx,
            fitted: false,
            last_aspect: 1.0,
            outlines: Some(Outlines::Volume),
            seen: Vec::new(),
        }
    }

    /// Replace the slice state directly (e.g. from a view file or saved view).
    pub fn set_state(&mut self, state: SliceState, fitted: bool) {
        self.state = state;
        self.fitted = fitted;
    }

    /// Frame the region on the current axis or radial plane.
    pub fn fit(&mut self, aspect: f64) {
        let at = self.state.at;
        let axis = self.state.axis;
        if let Some(r) = self.state.radial {
            self.state = SliceState::fit_radial(&self.region, axis, r, aspect);
            if self.fitted {
                self.state.at = at;
            }
        } else {
            self.state = SliceState::fit(&self.region, axis, aspect);
            if self.fitted {
                self.state.at = at;
            }
        }
        self.fitted = true;
    }

    pub fn set_axis(&mut self, axis: Axis, aspect: f64) {
        self.state.axis = axis;
        self.state.radial = None;
        self.fitted = false;
        self.fit(aspect);
    }

    pub fn set_radial(&mut self, r: Radial, aspect: f64) {
        self.state.radial = Some(r);
        self.state.at = 0.0;
        self.fitted = false;
        self.fit(aspect);
    }

    /// Move the current slice plane so it passes through `p`, keeping the current view width.
    pub fn slice_through(&mut self, p: Vec3) {
        let f = self.state.frame();
        let (c, off) = f.coords(p);
        self.state.at += off;
        self.state.centre = c;
        self.fitted = true;
    }

    /// Switch to a radial slice about z through `axis_point` turned to pass through `p`.
    pub fn radial_through(&mut self, p: Vec3, axis_point: Vec3, aspect: f64) {
        let phi = (p[1] - axis_point[1])
            .atan2(p[0] - axis_point[0])
            .to_degrees();
        let r = Radial::about_z(axis_point, phi);
        self.set_radial(r, aspect);
    }

    pub fn frame(&self) -> Frame {
        self.state.frame()
    }

    pub fn corners(&self) -> [Vec3; 4] {
        self.state.corners(self.last_aspect)
    }

    pub fn set_depth(&mut self, depth: Depth) {
        if self.depth != depth {
            self.depth = depth;
            self.asked = None;
        }
    }

    /// Update the geometry traced by the slice view (after a draft step, commit, undo,
    /// or Make unique).
    pub fn set_geometry(&mut self, g: Arc<Geometry>) {
        self.g = g;
        self.asked = None;
        self.full_sent = false;
        self.ctx.request_repaint();
    }

    /// Centre the slice on `b` (keeping the current plane orientation).
    pub fn frame_box(&mut self, b: &Aabb, aspect: f64) {
        let f = self.state.frame();
        let (mut lo_u, mut hi_u) = (f64::INFINITY, f64::NEG_INFINITY);
        let (mut lo_v, mut hi_v) = (f64::INFINITY, f64::NEG_INFINITY);
        let (_, off) = f.coords(b.center());
        for k in 0..8 {
            let corner = [
                if k & 1 == 0 { b.lo[0] } else { b.hi[0] },
                if k & 2 == 0 { b.lo[1] } else { b.hi[1] },
                if k & 4 == 0 { b.lo[2] } else { b.hi[2] },
            ];
            let ([u, v], _) = f.coords(corner);
            lo_u = lo_u.min(u);
            hi_u = hi_u.max(u);
            lo_v = lo_v.min(v);
            hi_v = hi_v.max(v);
        }
        let (wu, wv) = (hi_u - lo_u, hi_v - lo_v);
        self.state.at += off;
        self.state.centre = [0.5 * (lo_u + hi_u), 0.5 * (lo_v + hi_v)];
        self.state.width = 1.15 * wu.max(wv * aspect).max(1e-3);
        self.fitted = true;
    }

    /// The range the plane's position can take: the region along its normal.
    pub fn at_range(&self) -> (f64, f64) {
        if self.state.radial.is_some() {
            let d = [0, 1, 2].map(|i| self.region.hi[i] - self.region.lo[i]);
            let r = 0.5 * (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt();
            (-r, r)
        } else {
            let k = self.state.axis.index();
            (self.region.lo[k], self.region.hi[k])
        }
    }

    pub fn shot(&self) -> Option<&Arc<SliceShot>> {
        self.shot.as_ref()
    }

    pub fn busy(&self) -> bool {
        !self.full_sent || self.composed.as_ref().map(|c| c.0) != Some(self.shots)
    }

    /// Lay the slice out over the rest of `ui`, handle panning, zooming and stepping the
    /// plane, and draw it.
    pub fn ui(&mut self, ui: &mut egui::Ui, look: SliceLook) -> (SliceEvents, egui::Response) {
        let rect = ui.available_rect_before_wrap();
        let response = ui.allocate_rect(rect, egui::Sense::click_and_drag());
        response.widget_info(|| {
            egui::WidgetInfo::labeled(egui::WidgetType::Other, true, "slice view")
        });
        if rect.width() > 1.0 && rect.height() > 1.0 {
            self.last_aspect = (rect.width() / rect.height()) as f64;
        }
        if !self.fitted && rect.width() > 1.0 {
            self.fit(self.last_aspect);
        }
        let mm_per_point = self.state.width / rect.width().max(1.0) as f64;
        let to_plane = |pos: egui::Pos2, s: &SliceState| -> [f64; 2] {
            let c = rect.center();
            [
                s.centre[0] + (pos.x - c.x) as f64 * mm_per_point,
                s.centre[1] - (pos.y - c.y) as f64 * mm_per_point,
            ]
        };
        // Pan with the middle or right button.
        if response.dragged_by(egui::PointerButton::Middle)
            || response.dragged_by(egui::PointerButton::Secondary)
        {
            let d = response.drag_delta();
            self.state.centre[0] -= d.x as f64 * mm_per_point;
            self.state.centre[1] += d.y as f64 * mm_per_point;
        }
        let mut events = SliceEvents::default();
        if let Some(pos) = response.hover_pos() {
            // Zoom about the cursor.
            let scroll = ui.input(|i| i.smooth_scroll_delta.y) as f64;
            if scroll != 0.0 {
                let before = to_plane(pos, &self.state);
                let f = (-0.002 * scroll).exp();
                self.state.width = (self.state.width * f).clamp(1e-3, 1e9);
                let mpp = self.state.width / rect.width().max(1.0) as f64;
                let c = rect.center();
                self.state.centre = [
                    before[0] - (pos.x - c.x) as f64 * mpp,
                    before[1] + (pos.y - c.y) as f64 * mpp,
                ];
            }
            // Step the plane: a hundredth of the view (or 1° for radial), Shift 10×.
            let (up, down, shift) = ui.input(|i| {
                (
                    i.key_pressed(egui::Key::PageUp),
                    i.key_pressed(egui::Key::PageDown),
                    i.modifiers.shift,
                )
            });
            let mult = if shift { 10.0 } else { 1.0 };
            if let Some(r) = &mut self.state.radial {
                if up {
                    r.phi = ((r.phi + mult + 180.0).rem_euclid(360.0)) - 180.0;
                }
                if down {
                    r.phi = ((r.phi - mult + 180.0).rem_euclid(360.0)) - 180.0;
                }
            } else {
                let step = self.state.width / 100.0 * mult;
                if up {
                    self.state.at += step;
                }
                if down {
                    self.state.at -= step;
                }
            }
            let p = self.state.point(to_plane(pos, &self.state));
            events.hovered = Some(p);
            if response.clicked_by(egui::PointerButton::Primary) {
                events.clicked = Some(p);
            }
            if response.clicked_by(egui::PointerButton::Secondary) {
                events.right_clicked = Some(p);
            }
        }
        if response.drag_started_by(egui::PointerButton::Primary)
            && let Some(pos) = response.interact_pointer_pos()
        {
            events.drag_started = Some(self.state.point(to_plane(pos, &self.state)));
        }
        if response.dragged_by(egui::PointerButton::Primary)
            && let Some(pos) = response.interact_pointer_pos()
        {
            events.dragged = Some(self.state.point(to_plane(pos, &self.state)));
        }
        if response.drag_stopped_by(egui::PointerButton::Primary)
            && let Some(pos) = response.interact_pointer_pos()
        {
            events.drag_stopped = Some(self.state.point(to_plane(pos, &self.state)));
        }
        let ppp = ui.ctx().pixels_per_point();
        let (nx, ny) = (
            ((rect.width() * ppp).round() as usize).max(1),
            ((rect.height() * ppp).round() as usize).max(1),
        );
        self.ask(nx, ny);
        self.land();
        self.compose(&look);
        self.draw(ui.painter_at(rect), rect);
        (events, response)
    }

    fn ask(&mut self, nx: usize, ny: usize) {
        let want = (self.state, self.depth, nx, ny);
        let send = |this: &mut SliceView, nx: usize, ny: usize| {
            let g = this.g.clone();
            let state = this.state;
            let depth = this.depth;
            this.tracer.send(move || {
                let t = std::time::Instant::now();
                let slice = state.slice(nx, ny);
                let (labels, ids) = match g.slice_to(&slice, depth) {
                    Ok(tr) => {
                        let ids = slice.pixels(&tr);
                        (tr.labels, ids)
                    }
                    Err(_) => (
                        vec![Label {
                            status: Status::Outside,
                            path: Vec::new(),
                            involved: Vec::new(),
                        }],
                        vec![0; nx * ny],
                    ),
                };
                SliceShot {
                    state,
                    slice,
                    labels,
                    ids,
                    seconds: t.elapsed().as_secs_f64(),
                }
            });
        };
        if self.asked != Some(want) {
            // Moving: half the resolution.
            send(self, nx.div_ceil(2), ny.div_ceil(2));
            self.asked = Some(want);
            self.full_sent = false;
        } else if !self.full_sent {
            send(self, nx, ny);
            self.full_sent = true;
        }
    }

    fn land(&mut self) {
        if let Some(s) = self.tracer.latest() {
            record_seen(&mut self.seen, &s);
            self.shot = Some(Arc::new(s));
            self.shots += 1;
        }
    }

    fn compose(&mut self, look: &SliceLook) {
        if let Some((n, l, image)) = self.composer.latest() {
            match &mut self.texture {
                Some(t) => t.set(image, egui::TextureOptions::NEAREST),
                None => {
                    self.texture =
                        Some(self.ctx.load_texture("slice", image, egui::TextureOptions::NEAREST));
                }
            }
            self.composed = Some((n, l));
            if let Some(s) = &self.shot {
                self.texture_state = Some((s.state, s.slice.height));
            }
        }
        let Some(shot) = self.shot.clone() else {
            return;
        };
        let key = (self.shots, look.clone());
        if self.composed.as_ref() == Some(&key) || self.composing.as_ref() == Some(&key) {
            return;
        }
        self.composing = Some(key.clone());
        let g = self.g.clone();
        let looks = self.looks.clone();
        let look = look.clone();
        self.composer.send(move || {
            let image = compose(&g, &looks, &shot, &look);
            (key.0, look, image)
        });
    }

    /// The last image, where its plane rectangle falls in the current view.
    fn draw(&self, painter: egui::Painter, rect: egui::Rect) {
        painter.rect_filled(
            rect,
            0.0,
            egui::Color32::from_rgb(BACKGROUND[0], BACKGROUND[1], BACKGROUND[2]),
        );
        let (Some(t), Some((s, height))) = (&self.texture, self.texture_state) else {
            return;
        };
        if s.axis != self.state.axis || s.radial != self.state.radial {
            return;
        }
        let mpp = self.state.width / rect.width().max(1.0) as f64;
        let c = rect.center();
        let screen = |p: [f64; 2]| {
            egui::pos2(
                c.x + ((p[0] - self.state.centre[0]) / mpp) as f32,
                c.y - ((p[1] - self.state.centre[1]) / mpp) as f32,
            )
        };
        let lo = screen([s.centre[0] - 0.5 * s.width, s.centre[1] + 0.5 * height]);
        let hi = screen([s.centre[0] + 0.5 * s.width, s.centre[1] - 0.5 * height]);
        painter.image(
            t.id(),
            egui::Rect::from_min_max(lo, hi),
            egui::Rect::from_min_max(egui::pos2(0.0, 0.0), egui::pos2(1.0, 1.0)),
            egui::Color32::WHITE,
        );
    }
}

/// The slice image: `talaia slice`'s colours and outlines between volumes, the picked
/// instance tinted and outlined in yellow, the hovered one outlined in white.
pub fn compose(g: &Geometry, looks: &Looks, shot: &SliceShot, look: &SliceLook) -> egui::ColorImage {
    let paint = Paint::new(g, look.by).with_looks(looks);
    let s = &shot.slice;
    let mut rgb = slice_rgb(&paint, s, &shot.labels, &shot.ids, look.outlines);
    // Outside the world: the window's background (an outline stays where it is).
    let white = talaia_render::colours::BACKGROUND;
    for (k, &id) in shot.ids.iter().enumerate() {
        let px = &mut rgb[3 * k..3 * k + 3];
        if shot.labels[id as usize].status == Status::Outside && px == white {
            px.copy_from_slice(&BACKGROUND);
        }
    }
    // Group each shot label for picked / hovered highlighting:
    // - Inside target: group 1 for the exact instance.
    // - Overlap target: group 1 for the overlap zone itself, and 2 + idx for each
    //   overlapping daughter instance (so hovering an overlap outlines every volume
    //   involved individually).
    let label_groups = |target: &Option<Label>| -> Option<Vec<u32>> {
        let t = target.as_ref()?;
        let mut groups = vec![0u32; shot.labels.len()];
        let mut any = false;
        match t.status {
            Status::Inside => {
                for (k, x) in shot.labels.iter().enumerate() {
                    if x == t {
                        groups[k] = 1;
                        any = true;
                    }
                }
            }
            Status::Overlap => {
                for (k, x) in shot.labels.iter().enumerate() {
                    if x == t {
                        groups[k] = 1;
                        any = true;
                    } else if x.status == Status::Inside
                        && let Some(idx) = t
                            .involved
                            .iter()
                            .position(|inv| !inv.is_empty() && x.path.starts_with(inv))
                    {
                        groups[k] = 2 + idx as u32;
                        any = true;
                    }
                }
            }
            _ => return None,
        }
        any.then_some(groups)
    };
    let picked_groups = label_groups(&look.picked);
    let hovered_groups = label_groups(&look.hovered);
    let selected_ids: Option<Vec<bool>> = look.selection.as_ref().map(|m| {
        shot.labels
            .iter()
            .map(|l| l.status == Status::Inside && m.selects_path(g, &l.path))
            .collect()
    });
    let has_sel = picked_groups.is_some()
        || selected_ids
            .as_ref()
            .is_some_and(|v| v.iter().any(|&b| b));
    let has_hov = hovered_groups.is_some();
    if has_sel || has_hov {
        let (w, h) = (s.nx, s.ny);
        let ids = &shot.ids;
        let is_sel = |id: u32| -> bool {
            picked_groups
                .as_ref()
                .is_some_and(|v| v.get(id as usize).copied().unwrap_or(0) != 0)
                || selected_ids
                    .as_ref()
                    .is_some_and(|v| v.get(id as usize).copied().unwrap_or(false))
        };
        let hov_group = |id: u32| -> u32 {
            hovered_groups
                .as_ref()
                .and_then(|v| v.get(id as usize).copied())
                .unwrap_or(0)
        };
        let base = rgb.clone();
        for j in 0..h {
            for i in 0..w {
                let k = j * w + i;
                let edge_sel = || {
                    let here = is_sel(ids[k]);
                    let differs = |q: usize| is_sel(ids[q]) != here;
                    (i + 1 < w && differs(k + 1))
                        || (i > 0 && differs(k - 1))
                        || (j + 1 < h && differs(k + w))
                        || (j > 0 && differs(k - w))
                };
                let edge_hov = || {
                    let here = hov_group(ids[k]);
                    let differs = |q: usize| {
                        let other = hov_group(ids[q]);
                        other != here && (here != 0 || other != 0)
                    };
                    (i + 1 < w && differs(k + 1))
                        || (i > 0 && differs(k - 1))
                        || (j + 1 < h && differs(k + w))
                        || (j > 0 && differs(k - w))
                };
                let px = &mut rgb[3 * k..3 * k + 3];
                if has_sel && is_sel(ids[k]) {
                    for c in 0..3 {
                        px[c] = ((u16::from(base[3 * k + c]) + u16::from(PICKED[c])) / 2) as u8;
                    }
                }
                if has_sel && edge_sel() {
                    px.copy_from_slice(&PICKED);
                } else if has_hov && !is_sel(ids[k]) && edge_hov() {
                    px.copy_from_slice(&[255, 255, 255]);
                }
            }
        }
    }
    egui::ColorImage::from_rgb([s.nx, s.ny], &rgb)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn slice_covers_the_view_and_points_map_back() {
        let st = SliceState {
            axis: Axis::Y,
            radial: None,
            at: 3.0,
            centre: [10.0, -5.0],
            width: 40.0,
        };
        let s = st.slice(400, 200);
        assert_eq!((s.nx, s.ny), (400, 200));
        assert!((s.height - 20.0).abs() < 1e-12);
        let c = st.point(st.centre);
        assert_eq!(c, [10.0, 3.0, -5.0]);
        // The middle of the slice is the centre of the view.
        let mid = [0, 1, 2].map(|i| s.origin[i] + 0.5 * s.width * s.u[i] + 0.5 * s.height * s.v[i]);
        for i in 0..3 {
            assert!((mid[i] - c[i]).abs() < 1e-12);
        }
    }

    #[test]
    fn radial_slice_frame_and_corners_round_trip() {
        let region = Aabb {
            lo: [-100.0, -80.0, -200.0],
            hi: [100.0, 80.0, 200.0],
        };
        let r = Radial::about_z([0.0, 0.0, 0.0], 35.0);
        let st = SliceState::fit_radial(&region, Axis::Z, r, 1.5);
        let f = st.frame();
        assert!(dot(f.u, f.v).abs() < 1e-12);
        assert!(dot(f.u, f.n).abs() < 1e-12);
        assert!(dot(f.v, f.n).abs() < 1e-12);
        for corner in st.corners(1.5) {
            let (uv, off) = f.coords(corner);
            assert!(off.abs() < 1e-9);
            let back = f.point(uv);
            for i in 0..3 {
                assert!((back[i] - corner[i]).abs() < 1e-9);
            }
        }
        let sl = st.slice(240, 160);
        assert_eq!((sl.nx, sl.ny), (240, 160));
    }
}
