//! The 2D slice (llevant `slice/`): a plane `x`, `y` or `z = at`, traced exactly, row by
//! row ([`Geometry::slice`]), on a worker of its own. Panning and zooming move the last
//! image at once; the new trace replaces it, at half the resolution while the view
//! moves and in full once it has been still for a frame. Each pixel keeps its label,
//! so the picked instance is outlined exactly without tracing again.

use std::sync::Arc;

use talaia::{Aabb, Axis, Depth, Geometry, Label, Slice, Status, Vec3};
use talaia_render::colours::{ColourBy, Outlines, Paint, slice_rgb};
use talaia_render::looks::Looks;
use talaia_scene::rule::Matcher;

use crate::tasks::Latest;
use crate::view3d::{BACKGROUND, PICKED};

/// Which plane the slice shows and what part of it.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SliceState {
    pub axis: Axis,
    /// The plane's position along its axis, mm.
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
            at: c[axis.index()],
            centre: [c[a], c[b]],
            width: 1.05 * wa.max(wb * aspect).max(1e-3),
        }
    }

    /// The point of the plane at its coordinates `c`.
    pub fn point(&self, c: [f64; 2]) -> Vec3 {
        let (a, b) = plane_axes(self.axis);
        let mut p = [0.0; 3];
        p[self.axis.index()] = self.at;
        p[a] = c[0];
        p[b] = c[1];
        p
    }

    /// The slice of a view `nx × ny` pixels.
    pub fn slice(&self, nx: usize, ny: usize) -> Slice {
        let (a, b) = plane_axes(self.axis);
        let (mut u, mut v) = ([0.0; 3], [0.0; 3]);
        u[a] = 1.0;
        v[b] = 1.0;
        let height = self.width * ny as f64 / nx as f64;
        let mut s = Slice::plane(self.point(self.centre), u, v, self.width, height, nx)
            .expect("axis-aligned plane");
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
    pub picked: Option<Label>,
    pub hovered: Option<Label>,
    /// Monotonic generation of `selection` (0 when none), for O(1) equality.
    pub selection_gen: u64,
    pub selection: Option<Arc<Matcher>>,
}

impl PartialEq for SliceLook {
    fn eq(&self, other: &Self) -> bool {
        self.by == other.by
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
        }
    }

    /// Frame the region on the current axis.
    pub fn fit(&mut self, aspect: f64) {
        let at = self.state.at;
        let axis = self.state.axis;
        self.state = SliceState::fit(&self.region, axis, aspect);
        if self.fitted {
            self.state.at = at;
        }
        self.fitted = true;
    }

    pub fn set_axis(&mut self, axis: Axis, aspect: f64) {
        self.state.axis = axis;
        self.fitted = false;
        self.fit(aspect);
    }

    pub fn set_depth(&mut self, depth: Depth) {
        if self.depth != depth {
            self.depth = depth;
            self.asked = None;
        }
    }

    /// Centre the slice on `b` (keeping the current axis).
    pub fn frame_box(&mut self, b: &Aabb, aspect: f64) {
        let (a, c_ax) = plane_axes(self.state.axis);
        let c = b.center();
        let (wa, wb) = (b.hi[a] - b.lo[a], b.hi[c_ax] - b.lo[c_ax]);
        self.state.at = c[self.state.axis.index()];
        self.state.centre = [c[a], c[c_ax]];
        self.state.width = 1.15 * wa.max(wb * aspect).max(1e-3);
        self.fitted = true;
    }

    /// The range the plane's position can take: the region along its axis.
    pub fn at_range(&self) -> (f64, f64) {
        let k = self.state.axis.index();
        (self.region.lo[k], self.region.hi[k])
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
        if !self.fitted && rect.width() > 1.0 {
            self.fit((rect.width() / rect.height().max(1.0)) as f64);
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
            // Step the plane: a hundredth of the view, Shift ten times that.
            let (up, down, shift) = ui.input(|i| {
                (
                    i.key_pressed(egui::Key::PageUp),
                    i.key_pressed(egui::Key::PageDown),
                    i.modifiers.shift,
                )
            });
            let step = self.state.width / 100.0 * if shift { 10.0 } else { 1.0 };
            if up {
                self.state.at += step;
            }
            if down {
                self.state.at -= step;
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
        if s.axis != self.state.axis {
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
    let mut rgb = slice_rgb(&paint, s, &shot.labels, &shot.ids, Some(Outlines::Volume));
    // Outside the world: the window's background (an outline stays where it is).
    let white = talaia_render::colours::BACKGROUND;
    for (k, &id) in shot.ids.iter().enumerate() {
        let px = &mut rgb[3 * k..3 * k + 3];
        if shot.labels[id as usize].status == Status::Outside && px == white {
            px.copy_from_slice(&BACKGROUND);
        }
    }
    let id_of = |l: &Option<Label>| -> Option<u32> {
        let l = l.as_ref().filter(|l| l.status == Status::Inside)?;
        shot.labels.iter().position(|x| x == l).map(|k| k as u32)
    };
    let (picked, hovered) = (id_of(&look.picked), id_of(&look.hovered));
    let selected_ids: Option<Vec<bool>> = look.selection.as_ref().map(|m| {
        shot.labels
            .iter()
            .map(|l| l.status == Status::Inside && m.selects_path(g, &l.path))
            .collect()
    });
    let has_sel = picked.is_some()
        || selected_ids
            .as_ref()
            .is_some_and(|v| v.iter().any(|&b| b));
    if has_sel || hovered.is_some() {
        let (w, h) = (s.nx, s.ny);
        let ids = &shot.ids;
        let is_sel = |id: u32| -> bool {
            picked == Some(id)
                || selected_ids
                    .as_ref()
                    .is_some_and(|v| v.get(id as usize).copied().unwrap_or(false))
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
                let edge_hov = |v: Option<u32>| {
                    let Some(v) = v else { return false };
                    let here = ids[k] == v;
                    let differs = |q: usize| (ids[q] == v) != here;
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
                } else if hovered.is_some() && !is_sel(ids[k]) && edge_hov(hovered) {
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
}
