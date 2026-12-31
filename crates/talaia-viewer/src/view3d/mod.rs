//! The 3D view (llevant `view3d/`): a camera's first hits traced by a backend in
//! batches, a reduced-scale preview while the camera moves and the whole view at full
//! resolution once it stops, composed into an image with the pick highlighted.
//!
//! First version (design note 2026-11-25): a fixed preview scale (no scheduler, no
//! reprojection), and the image composed on the CPU from the hits (`talaia-render`'s
//! flat shading, as `talaia render`); the G-buffer and its GPU passes come later.

pub mod backend;
pub mod passes;
pub mod reproject;

use std::sync::Arc;
use std::time::{Duration, Instant};

/// How long the camera must stay still before starting a full-resolution trace, so
/// scrolling and brief pauses while panning stay on fast previews.
const STILL_DELAY: Duration = Duration::from_millis(150);

/// Target time for a preview trace (seconds): adaptive preview scale shrinks on heavy
/// views and grows on light ones to stay near 60 FPS while orbiting.
const PREVIEW_BUDGET_S: f64 = 0.018;
const PREVIEW_SCALE_GPU_RANGE: (f64, f64) = (0.20, 0.60);
const PREVIEW_SCALE_CPU_RANGE: (f64, f64) = (0.15, 0.40);

fn adapt_preview_scale(current: f64, measured_s: f64, range: (f64, f64)) -> f64 {
    let dt = measured_s.max(0.002);
    let ideal = (current * (PREVIEW_BUDGET_S / dt).sqrt()).clamp(range.0, range.1);
    (0.65 * current + 0.35 * ideal).clamp(range.0, range.1)
}

use talaia::hit::NO_HIT;
use talaia::{Camera, Geometry, Hits, Vec3};
use talaia_render::colours::{ColourBy, Paint};
use talaia_render::looks::Looks;
use talaia_render::render::render_rgb;
use talaia_scene::CompiledHiding;

use crate::tasks::Latest;
use backend::{Batch, Landed, ShotPayload, TraceBackend};
use passes::GpuDisplay;

/// Yellow of the selection, as llevant's.
pub const PICKED: [u8; 3] = [255, 214, 10];
const HOVERED: [u8; 3] = [255, 255, 255];
/// The views' background, dark as the window (`talaia render` draws on white).
pub const BACKGROUND: [u8; 3] = [24, 24, 27];

/// What the composed image shows besides the hits.
#[derive(Clone, Debug)]
pub struct Look {
    pub by: ColourBy,
    /// Every copy of these volumes tinted (the GPU's hits hold no paths, so not one
    /// instance alone; its box is drawn over the image instead). Multiple entries when
    /// clicking an overlap.
    pub picked_volumes: Vec<u32>,
    /// Volumes under the pointer (multiple entries when hovering an overlap).
    pub hovered_volumes: Vec<u32>,
    /// Monotonic generation of `selected_volumes` (0 when none), for O(1) equality.
    pub selection_gen: u64,
    /// Volumes selected by a rule (tinted and outlined in yellow alongside `picked_volumes`).
    pub selected_volumes: Option<Arc<Vec<bool>>>,
}

impl PartialEq for Look {
    fn eq(&self, other: &Self) -> bool {
        self.by == other.by
            && self.picked_volumes == other.picked_volumes
            && self.hovered_volumes == other.hovered_volumes
            && self.selection_gen == other.selection_gen
    }
}

impl Eq for Look {}

/// A traced camera: its hits, kept to compose again without tracing.
pub struct Shot {
    pub generation: u64,
    /// Monotonic version of this shot (increments on each partial block update).
    pub version: u64,
    pub camera: Camera,
    pub preview: bool,
    /// `true` once every pixel of this shot has landed.
    pub complete: bool,
    /// CPU-side hits (populated only when the CPU display composer needs them).
    pub hits: Option<Hits>,
    /// Present only while `!complete` and `hits.is_some()`: which pixels have landed so far.
    pub filled: Option<Vec<bool>>,
    /// The volume each label is in (`u32::MAX`: none).
    volumes: Vec<u32>,
}

impl Shot {
    pub fn new(g: &Geometry, generation: u64, camera: Camera, preview: bool, hits: Hits) -> Shot {
        Shot::with_progress(g, generation, 0, camera, preview, true, Some(hits), None)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn with_progress(
        g: &Geometry,
        generation: u64,
        version: u64,
        camera: Camera,
        preview: bool,
        complete: bool,
        hits: Option<Hits>,
        filled: Option<Vec<bool>>,
    ) -> Shot {
        let volumes = hits
            .as_ref()
            .map(|h| {
                h.labels
                    .iter()
                    .map(|l| l.volume(g).unwrap_or(u32::MAX))
                    .collect()
            })
            .unwrap_or_default();
        Shot {
            generation,
            version,
            camera,
            preview,
            complete,
            hits,
            filled,
            volumes,
        }
    }
}

/// Timings of the last batches, for the backend chip.
#[derive(Clone, Copy, Debug, Default)]
pub struct Stats {
    pub preview_s: f64,
    pub full_s: f64,
    pub previews: u64,
    pub fulls: u64,
    pub compose_s: f64,
}

pub struct View3d {
    g: Arc<Geometry>,
    looks: Arc<Looks>,
    hiding: Arc<CompiledHiding>,
    backend: Box<dyn TraceBackend>,
    generation: u64,
    shot_version: u64,
    /// The full-resolution camera last asked for, when it changed, and whether its full
    /// batch was sent.
    asked: Option<Camera>,
    /// Stay in preview until still (set by live-drag `set_geometry(..., true)`).
    preview_only: bool,
    last_move: Instant,
    full_sent: bool,
    shot: Option<Arc<Shot>>,
    look: Option<Look>,
    composed_for: Option<(u64, Look)>,
    composing: Option<(u64, Look)>,
    composer: Latest<(u64, bool, Look, egui::ColorImage, f64)>,
    /// Last completed image, used as backdrop under incoming full-res blocks (CPU display fallback).
    last_complete: Option<Arc<egui::ColorImage>>,
    texture: Option<egui::TextureHandle>,
    /// GPU display pipeline (resolve, reproject, colour/outline/highlight passes) on
    /// eframe's wgpu device, when available.
    display: Option<GpuDisplay>,
    /// Whether to draw outlines on the GPU display pipeline.
    pub outlines: bool,
    /// Whether to reproject the last traced G-buffer while the camera moves.
    pub reproject: bool,
    /// Scale of previews on the GPU and the CPU.
    pub preview_scale_gpu: f64,
    pub preview_scale_cpu: f64,
    pub stats: Stats,
    notices: Vec<String>,
    repaint: Option<egui::Context>,
}

impl View3d {
    pub fn new(
        g: Arc<Geometry>,
        looks: Arc<Looks>,
        backend: Box<dyn TraceBackend>,
        repaint: Option<egui::Context>,
        render_state: Option<egui_wgpu::RenderState>,
        backend_choice: crate::document::BackendChoice,
    ) -> View3d {
        let hiding = Arc::new(CompiledHiding::solid(&g));
        let display = render_state
            .filter(|rs| GpuDisplay::is_supported(rs, backend_choice))
            .map(|rs| GpuDisplay::new(rs, g.depth() as u32));
        View3d {
            g,
            looks,
            hiding,
            backend,
            generation: 0,
            shot_version: 0,
            asked: None,
            preview_only: false,
            last_move: Instant::now() - STILL_DELAY,
            full_sent: false,
            shot: None,
            look: None,
            composed_for: None,
            composing: None,
            composer: Latest::new("compose-3d", repaint.clone()),
            last_complete: None,
            texture: None,
            display,
            outlines: true,
            reproject: true,
            preview_scale_gpu: 0.5,
            preview_scale_cpu: 0.25,
            stats: Stats::default(),
            notices: Vec::new(),
            repaint,
        }
    }

    pub fn backend_name(&self) -> String {
        self.backend.name()
    }

    pub fn on_gpu(&self) -> bool {
        self.backend.is_gpu()
    }

    pub fn has_gpu_display(&self) -> bool {
        self.display.is_some()
    }

    /// Trace with `b` from now on (the GPU, once its shader is compiled); the view is
    /// traced again.
    pub fn set_backend(&mut self, b: Box<dyn TraceBackend>) {
        self.backend = b;
        self.asked = None;
        self.full_sent = false;
        if let Some(r) = &self.repaint {
            r.request_repaint();
        }
    }

    /// Update the visibility used for subsequent traces; triggers a re-trace.
    pub fn set_hiding(&mut self, hiding: Arc<CompiledHiding>) {
        self.hiding = hiding;
        self.asked = None;
    }

    /// Update the geometry shown (after a draft step, commit, undo, or Make unique).
    /// When `patch` is `Some` and the GPU backend is active, patches the GPU buffers in
    /// place without re-uploading; otherwise swaps the CPU backend's geometry.
    pub fn set_geometry(
        &mut self,
        g: Arc<Geometry>,
        patch: Option<backend::GpuPatch>,
        preview_only: bool,
    ) {
        self.g = g.clone();
        if let Some(p) = patch {
            self.backend.apply_patch(p);
        }
        self.backend.set_geometry(g);
        self.asked = None;
        self.preview_only = preview_only;
        self.full_sent = false;
        self.last_move = if preview_only {
            Instant::now()
        } else {
            Instant::now() - STILL_DELAY
        };
        if let Some(r) = &self.repaint {
            r.request_repaint();
        }
    }

    /// Notices to show (a backend that failed), taken.
    pub fn take_notices(&mut self) -> Vec<String> {
        std::mem::take(&mut self.notices)
    }

    /// Working: a batch in flight or waiting, partial blocks still landing, or an image
    /// not composed yet.
    pub fn busy(&self) -> bool {
        let compose_pending = if self.display.is_some() {
            false
        } else {
            self.composed_for.as_ref().map(|c| c.0) != self.shot.as_ref().map(|s| s.version)
        };
        self.backend.busy()
            || !self.full_sent
            || self.shot.as_ref().is_none_or(|s| !s.complete)
            || compose_pending
    }

    /// The last shot landed.
    pub fn shot(&self) -> Option<&Arc<Shot>> {
        self.shot.as_ref()
    }

    /// One frame: ask for what `camera` (at the view's full size in pixels) needs, take
    /// what landed, compose (on the GPU display pipeline when available, else CPU), and
    /// draw the image over `rect`.
    pub fn frame(&mut self, painter: &egui::Painter, rect: egui::Rect, camera: Camera, look: Look) {
        self.look = Some(look.clone());
        self.land(&camera);
        self.ask(camera.clone());
        if let Some(disp) = &mut self.display {
            let t = Instant::now();
            let id = disp.render(
                &self.g,
                &self.looks,
                &camera,
                look.by,
                &look.picked_volumes,
                &look.hovered_volumes,
                look.selection_gen,
                look.selected_volumes.as_deref().map(Vec::as_slice),
                self.outlines,
                self.reproject,
            );
            self.stats.compose_s = t.elapsed().as_secs_f64();
            if let Some(id) = id {
                painter.image(
                    id,
                    rect,
                    egui::Rect::from_min_max(egui::pos2(0.0, 0.0), egui::pos2(1.0, 1.0)),
                    egui::Color32::WHITE,
                );
            }
            return;
        }
        self.compose();
        if let Some(t) = &self.texture {
            painter.image(
                t.id(),
                rect,
                egui::Rect::from_min_max(egui::pos2(0.0, 0.0), egui::pos2(1.0, 1.0)),
                egui::Color32::WHITE,
            );
        }
    }

    fn ask(&mut self, camera: Camera) {
        if self.asked.as_ref() != Some(&camera) {
            // Moving (or a first view): a preview of the whole view.
            self.generation += 1;
            let first = self.asked.is_none();
            let s = if self.backend.is_gpu() {
                self.preview_scale_gpu
            } else {
                self.preview_scale_cpu
            };
            let mut low = camera.clone();
            low.width = ((camera.width as f64 * s).round() as usize).max(1);
            low.height = ((camera.height as f64 * s).round() as usize).max(1);
            self.backend.cancel_full_before(self.generation);
            self.backend.start(Batch {
                generation: self.generation,
                camera: low,
                preview: true,
                hiding: self.hiding.clone(),
            });
            self.asked = Some(camera);
            self.last_move = if first && !self.preview_only {
                Instant::now() - STILL_DELAY
            } else {
                Instant::now()
            };
            self.preview_only = false;
            self.full_sent = false;
        } else if !self.full_sent {
            let preview_landed = self
                .shot
                .as_ref()
                .is_some_and(|s| s.generation == self.generation);
            let elapsed = self.last_move.elapsed();
            if preview_landed && elapsed >= STILL_DELAY {
                // Still long enough and this camera's preview is in `low_buf`: trace full.
                self.backend.start(Batch {
                    generation: self.generation,
                    camera,
                    preview: false,
                    hiding: self.hiding.clone(),
                });
                self.full_sent = true;
            } else if elapsed < STILL_DELAY
                && let Some(ctx) = &self.repaint
            {
                ctx.request_repaint_after(STILL_DELAY - elapsed);
            }
        }
    }

    fn land(&mut self, full_camera: &Camera) {
        for l in self.backend.poll() {
            match l {
                Landed::Done(f) => {
                    if f.preview {
                        self.stats.preview_s = f.seconds;
                        self.stats.previews += 1;
                        if self.backend.is_gpu() {
                            self.preview_scale_gpu = adapt_preview_scale(
                                self.preview_scale_gpu,
                                f.seconds,
                                PREVIEW_SCALE_GPU_RANGE,
                            );
                        } else {
                            self.preview_scale_cpu = adapt_preview_scale(
                                self.preview_scale_cpu,
                                f.seconds,
                                PREVIEW_SCALE_CPU_RANGE,
                            );
                        }
                    } else if f.complete {
                        self.stats.full_s = f.seconds;
                        self.stats.fulls += 1;
                    }
                    // An older preview is still worth showing over nothing newer; a
                    // preview never replaces the full image of its own camera, and a
                    // partial chunk never replaces a completed full image.
                    let keep = self.shot.as_ref().is_some_and(|s| {
                        s.generation > f.generation
                            || (s.generation == f.generation
                                && !s.preview
                                && (f.preview || (s.complete && !f.complete)))
                    });
                    if keep {
                        continue;
                    }
                    self.shot_version += 1;
                    log::debug!(
                        "{} {}×{} ({}) traced in {:.1} ms",
                        if f.preview { "preview" } else { "full" },
                        f.camera.width,
                        f.camera.height,
                        if f.complete { "complete" } else { "partial" },
                        1e3 * f.seconds
                    );
                    if let Some(disp) = &mut self.display {
                        match &f.payload {
                            ShotPayload::Full(packed) => disp.upload_shot(
                                packed,
                                f.camera.width as u32,
                                f.camera.height as u32,
                                full_camera.width as u32,
                                full_camera.height as u32,
                                f.preview,
                                f.has_ghosts,
                                f.filled.as_deref(),
                                &f.camera,
                            ),
                            ShotPayload::Blocks { blocks, reset_mask } => disp.upload_blocks(
                                blocks,
                                *reset_mask,
                                full_camera.width as u32,
                                full_camera.height as u32,
                                f.has_ghosts,
                                &f.camera,
                            ),
                            ShotPayload::GpuBuffer { buffer, entry_vol } => disp.set_gpu_preview(
                                buffer.clone(),
                                entry_vol.clone(),
                                f.camera.width as u32,
                                f.camera.height as u32,
                                full_camera.width as u32,
                                full_camera.height as u32,
                                f.has_ghosts,
                                &f.camera,
                            ),
                            ShotPayload::GpuBlocks {
                                buffer,
                                entry_vol,
                                mask,
                            } => disp.set_gpu_blocks(
                                buffer.clone(),
                                entry_vol.clone(),
                                mask,
                                full_camera.width as u32,
                                full_camera.height as u32,
                                f.has_ghosts,
                                &f.camera,
                            ),
                        }
                    }
                    self.shot = Some(Arc::new(Shot::with_progress(
                        &self.g,
                        f.generation,
                        self.shot_version,
                        f.camera,
                        f.preview,
                        f.complete,
                        f.hits,
                        f.filled,
                    )));
                }
                Landed::Failed(why) => {
                    self.notices
                        .push(format!("{} failed, tracing on the CPU: {why}", self.backend.name()));
                    self.backend = Box::new(backend::CpuBackend::new(
                        self.g.clone(),
                        self.repaint.clone(),
                    ));
                    self.asked = None;
                }
            }
        }
    }

    fn compose(&mut self) {
        if let Some((version, complete, look, image, secs)) = self.composer.latest() {
            self.stats.compose_s = secs;
            if complete {
                self.last_complete = Some(Arc::new(image.clone()));
            }
            match &mut self.texture {
                Some(t) => t.set(image, egui::TextureOptions::LINEAR),
                None => {
                    if let Some(ctx) = &self.repaint {
                        self.texture =
                            Some(ctx.load_texture("view3d", image, egui::TextureOptions::LINEAR));
                    }
                }
            }
            self.composed_for = Some((version, look));
        }
        let (Some(shot), Some(look)) = (self.shot.clone(), self.look.clone()) else {
            return;
        };
        let key = (shot.version, look.clone());
        if self.composed_for.as_ref() == Some(&key) || self.composing.as_ref() == Some(&key) {
            return;
        }
        self.composing = Some(key.clone());
        let g = self.g.clone();
        let looks = self.looks.clone();
        let backdrop = (!shot.complete).then(|| self.last_complete.clone()).flatten();
        let complete = shot.complete;
        self.composer.send(move || {
            let t = Instant::now();
            let image = compose_with_backdrop(&g, &looks, &shot, &look, backdrop.as_deref());
            (key.0, complete, key.1, image, t.elapsed().as_secs_f64())
        });
    }
}

/// The image of `shot`: shaded as `talaia render` (flat, or realistic with `looks`), the
/// picked volume and selected volumes tinted and outlined in yellow, the hovered one
/// outlined in white.
pub fn compose(g: &Geometry, looks: &Looks, shot: &Shot, look: &Look) -> egui::ColorImage {
    compose_with_backdrop(g, looks, shot, look, None)
}

fn compose_with_backdrop(
    g: &Geometry,
    looks: &Looks,
    shot: &Shot,
    look: &Look,
    backdrop: Option<&egui::ColorImage>,
) -> egui::ColorImage {
    let paint = Paint::new(g, look.by).with_looks(looks);
    let cam = &shot.camera;
    let (w, h) = (cam.width, cam.height);
    let Some(hits) = &shot.hits else {
        return egui::ColorImage::from_rgb([w.max(1), h.max(1)], &vec![0u8; 3 * w.max(1) * h.max(1)]);
    };
    let mut rgb = render_rgb(&paint, hits, cam);
    // Flat colours sit on the window's background; realistic ones keep their sky.
    // Re-composite ghosts over the dark background on miss pixels.
    let has_ghosts = hits.ghosts.len() == w * h;
    for (k, &id) in hits.ids.iter().enumerate() {
        if id == NO_HIT && look.by != ColourBy::Realistic {
            let bg = if has_ghosts && hits.ghosts[k].count > 0 {
                let dir = cam.direction(k % w, k / w);
                talaia_render::ghost::over(&paint, &hits.ghosts[k], dir, BACKGROUND)
            } else {
                BACKGROUND
            };
            rgb[3 * k..3 * k + 3].copy_from_slice(&bg);
        }
    }
    let vol = |k: usize| -> u32 {
        let id = hits.ids[k];
        if id == NO_HIT {
            u32::MAX
        } else {
            shot.volumes[id as usize]
        }
    };
    let is_selected = |k: usize| -> bool {
        let v = vol(k);
        if v == u32::MAX {
            return false;
        }
        look.picked_volumes.contains(&v)
            || look
                .selected_volumes
                .as_ref()
                .is_some_and(|s| s.get(v as usize).copied().unwrap_or(false))
    };
    let hov_group = |k: usize| -> u32 {
        let v = vol(k);
        if v != u32::MAX && look.hovered_volumes.contains(&v) {
            v
        } else {
            u32::MAX
        }
    };
    let has_sel = !look.picked_volumes.is_empty() || look.selected_volumes.is_some();
    let has_hov = !look.hovered_volumes.is_empty();
    if has_sel || has_hov {
        let mut out = rgb.clone();
        for j in 0..h {
            for i in 0..w {
                let k = j * w + i;
                let edge_sel = || {
                    let here = is_selected(k);
                    let differs = |q: usize| is_selected(q) != here;
                    (i + 1 < w && differs(k + 1))
                        || (i > 0 && differs(k - 1))
                        || (j + 1 < h && differs(k + w))
                        || (j > 0 && differs(k - w))
                };
                let edge_hov = || {
                    let here = hov_group(k);
                    let differs = |q: usize| {
                        let other = hov_group(q);
                        other != here && (here != u32::MAX || other != u32::MAX)
                    };
                    (i + 1 < w && differs(k + 1))
                        || (i > 0 && differs(k - 1))
                        || (j + 1 < h && differs(k + w))
                        || (j > 0 && differs(k - w))
                };
                let px = &mut out[3 * k..3 * k + 3];
                if has_sel && is_selected(k) {
                    for c in 0..3 {
                        px[c] = ((u16::from(rgb[3 * k + c]) + u16::from(PICKED[c])) / 2) as u8;
                    }
                }
                if has_sel && edge_sel() {
                    px.copy_from_slice(&PICKED);
                } else if has_hov && !is_selected(k) && edge_hov() {
                    px.copy_from_slice(&HOVERED);
                }
            }
        }
        rgb = out;
    }
    if let (Some(mask), Some(bg)) = (&shot.filled, backdrop) {
        let [bw, bh] = bg.size;
        if bw > 0 && bh > 0 && w > 0 && h > 0 {
            for j in 0..h {
                let bj = (j * bh / h).min(bh - 1);
                for i in 0..w {
                    let k = j * w + i;
                    if !mask[k] {
                        let bi = (i * bw / w).min(bw - 1);
                        let c = bg.pixels[bj * bw + bi];
                        rgb[3 * k..3 * k + 3].copy_from_slice(&[c.r(), c.g(), c.b()]);
                    }
                }
            }
        }
    }
    egui::ColorImage::from_rgb([w, h], &rgb)
}

/// Where `p` is in an image of `camera`, in pixels (x right, y down), if in front of
/// the eye.
pub fn project(camera: &Camera, p: Vec3) -> Option<[f64; 2]> {
    let [f, r, u] = camera.basis();
    let d = [0, 1, 2].map(|i| p[i] - camera.eye[i]);
    let dot = |a: Vec3, b: Vec3| a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
    let z = dot(d, f);
    let aspect = camera.width as f64 / camera.height as f64;
    let (x, y) = match camera.ortho {
        Some(hh) => (dot(d, r) / (0.5 * hh), dot(d, u) / (0.5 * hh)),
        None => {
            if z <= 0.0 {
                return None;
            }
            let h = (0.5 * camera.fov_deg).to_radians().tan();
            (dot(d, r) / (z * h), dot(d, u) / (z * h))
        }
    };
    Some([
        (x / aspect + 1.0) * 0.5 * camera.width as f64,
        (1.0 - y) * 0.5 * camera.height as f64,
    ])
}

#[cfg(test)]
mod tests {
    use super::*;
    use talaia::{Aabb, Cutaway};

    #[test]
    fn project_inverts_pixel_rays() {
        let b = Aabb {
            lo: [-10.0; 3],
            hi: [10.0; 3],
        };
        let o = crate::camera::Orbit::fit(&b, 1.5);
        for ortho in [false, true] {
            let mut o = o;
            o.state.ortho = ortho;
            let cam = o.camera(300, 200, Cutaway::none());
            for &(i, j) in &[(0usize, 0usize), (150, 100), (299, 17), (40, 199)] {
                let p = cam.point(i, j, 0.7 * o.state.distance);
                let [x, y] = project(&cam, p).expect("in front");
                assert!((x - (i as f64 + 0.5)).abs() < 1e-6, "{x} {i}");
                assert!((y - (j as f64 + 0.5)).abs() < 1e-6, "{y} {j}");
            }
        }
    }

    #[test]
    fn adaptive_preview_scale_shrinks_when_slow_and_grows_when_fast() {
        let slow = adapt_preview_scale(0.5, 0.120, PREVIEW_SCALE_GPU_RANGE);
        assert!(slow < 0.5 && slow >= PREVIEW_SCALE_GPU_RANGE.0);
        let fast = adapt_preview_scale(0.25, 0.004, PREVIEW_SCALE_GPU_RANGE);
        assert!(fast > 0.25 && fast <= PREVIEW_SCALE_GPU_RANGE.1);
    }
}
