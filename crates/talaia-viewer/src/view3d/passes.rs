//! GPU display pipeline for the 3D view on eframe's wgpu device (ported from llevant
//! `view3d/passes.rs` and `view3d/mod.rs`): resolve `low` + `full` into `gbuf`, optional
//! camera reprojection, then compute passes (`colour` → `outline` → `highlight`) writing
//! ping-pong `rgba8unorm` textures registered directly with `egui_wgpu::Renderer`.

use std::sync::Arc;

use talaia::geometry::VolumeKind;
use talaia::hit::NO_HIT;
use talaia::{Camera, Geometry, Ghost, Hits, Status as CpuStatus};
use talaia_gpu::{GpuGeometry, Hit as GpuHit, NONE, Status as GpuStatus, ghost_to_words};
use talaia_render::colours::{ColourBy, material_colour, volume_colour};
use talaia_render::ghost::{ALPHA as GHOST_ALPHA, MAX_ALPHA as GHOST_MAX_ALPHA, RIM as GHOST_RIM};
use talaia_render::looks::{Looks, linear_to_srgb};
use wgpu::util::DeviceExt;

use super::reproject::{Cam, Reprojector};
use super::{BACKGROUND, PICKED};

/// Words per pixel of the unified G-buffer (`prelude.wgsl`, `resolve.wgsl`, `reproject.wgsl`).
pub const G_WORDS: usize = 8;

/// Words per pixel of the ghost record appended after hits when ghosts are active.
pub const GHOST_WORDS: usize = talaia_gpu::GHOST_WORDS;

const PRELUDE: &str = include_str!("shaders/prelude.wgsl");

pub(super) fn storage_buf(device: &wgpu::Device, label: &str, words: usize) -> wgpu::Buffer {
    device.create_buffer(&wgpu::BufferDescriptor {
        label: Some(label),
        size: (4 * words.max(1)) as u64,
        usage: wgpu::BufferUsages::STORAGE
            | wgpu::BufferUsages::COPY_DST
            | wgpu::BufferUsages::COPY_SRC,
        mapped_at_creation: false,
    })
}

/// Pack CPU [`Hits`] into `G_WORDS * n` `u32` words for upload to the display G-buffer.
pub fn pack_cpu_hits(g: &Geometry, hits: &Hits) -> Vec<u32> {
    let n = hits.ids.len();
    let label_vol: Vec<u32> = hits
        .labels
        .iter()
        .map(|l| l.volume(g).unwrap_or(NONE))
        .collect();
    let has_ghosts = hits.ghosts.len() == n;
    let total = G_WORDS * n + if has_ghosts { GHOST_WORDS * n } else { 0 };
    let mut out = vec![0u32; total];
    for (k, &id) in hits.ids.iter().enumerate() {
        let dst = &mut out[G_WORDS * k..G_WORDS * (k + 1)];
        if id == NO_HIT {
            dst[0] = f32::INFINITY.to_bits();
            dst[1] = NONE;
            dst[2] = NONE;
            dst[3] = 3; // ST_MISS
            continue;
        }
        let l = &hits.labels[id as usize];
        let st = match l.status {
            CpuStatus::Inside => 0u32,
            CpuStatus::Overlap | CpuStatus::Unsupported => 2,
            CpuStatus::TooDeep => 5,
            CpuStatus::Outside | CpuStatus::OnSurface => 3,
        };
        dst[0] = (hits.t[k] as f32).to_bits();
        dst[1] = label_vol[id as usize];
        dst[2] = hits.surface[k];
        dst[3] = st;
        dst[4] = (hits.normal[k][0] as f32).to_bits();
        dst[5] = (hits.normal[k][1] as f32).to_bits();
        dst[6] = (hits.normal[k][2] as f32).to_bits();
        dst[7] = l.path.len() as u32;
    }
    if has_ghosts {
        for (k, g) in hits.ghosts.iter().enumerate() {
            let dst = &mut out[G_WORDS * n + GHOST_WORDS * k..G_WORDS * n + GHOST_WORDS * (k + 1)];
            dst.copy_from_slice(&ghost_to_words(g));
        }
    }
    out
}

/// One 8 × 8 (or edge-clipped) block of packed G-buffer words and optional ghost words.
pub struct PackedBlock {
    pub bx: u32,
    pub by: u32,
    pub w: u32,
    pub h: u32,
    /// `G_WORDS * w * h` words, row-major inside the block.
    pub hits: Vec<u32>,
    /// `GHOST_WORDS * w * h` words when ghosts are active, else empty.
    pub ghosts: Vec<u32>,
}

/// Pack a single 8 × 8 (or edge-clipped) block of GPU hits and optional ghosts into
/// G-buffer words for incremental upload.
pub fn pack_gpu_block(
    gg: &GpuGeometry,
    bx: u32,
    by: u32,
    w: u32,
    h: u32,
    hits: &[GpuHit],
    ghosts: &[Ghost],
) -> PackedBlock {
    let n = hits.len();
    let mut packed_hits = vec![0u32; G_WORDS * n];
    for (k, hit) in hits.iter().enumerate() {
        let dst = &mut packed_hits[G_WORDS * k..G_WORDS * (k + 1)];
        let st = match hit.status {
            GpuStatus::Inside => 0u32,
            GpuStatus::Problem => 2,
            GpuStatus::Miss => 3,
            GpuStatus::Steps => 4,
            GpuStatus::TooDeep => 5,
        };
        dst[0] = hit.t.to_bits();
        dst[1] = gg.hit_volume(hit).unwrap_or(NONE);
        dst[2] = hit.surface;
        dst[3] = st;
        dst[4] = hit.normal[0].to_bits();
        dst[5] = hit.normal[1].to_bits();
        dst[6] = hit.normal[2].to_bits();
        dst[7] = hit.path_len;
    }
    let packed_ghosts = if ghosts.len() == n {
        let mut out = vec![0u32; GHOST_WORDS * n];
        for (k, g) in ghosts.iter().enumerate() {
            out[GHOST_WORDS * k..GHOST_WORDS * (k + 1)].copy_from_slice(&ghost_to_words(g));
        }
        out
    } else {
        Vec::new()
    };
    PackedBlock {
        bx,
        by,
        w,
        h,
        hits: packed_hits,
        ghosts: packed_ghosts,
    }
}

/// Pack raw GPU [`GpuHit`]s (and optional [`Ghost`]s) into G-buffer words for upload.
pub fn pack_gpu_hits(gg: &GpuGeometry, hits: &[GpuHit], ghosts: &[Ghost]) -> Vec<u32> {
    let n = hits.len();
    let has_ghosts = ghosts.len() == n;
    let total = G_WORDS * n + if has_ghosts { GHOST_WORDS * n } else { 0 };
    let mut out = vec![0u32; total];
    for (k, h) in hits.iter().enumerate() {
        let dst = &mut out[G_WORDS * k..G_WORDS * (k + 1)];
        let st = match h.status {
            GpuStatus::Inside => 0u32,
            GpuStatus::Problem => 2,
            GpuStatus::Miss => 3,
            GpuStatus::Steps => 4,
            GpuStatus::TooDeep => 5,
        };
        dst[0] = h.t.to_bits();
        dst[1] = gg.hit_volume(h).unwrap_or(NONE);
        dst[2] = h.surface;
        dst[3] = st;
        dst[4] = h.normal[0].to_bits();
        dst[5] = h.normal[1].to_bits();
        dst[6] = h.normal[2].to_bits();
        dst[7] = h.path_len;
    }
    if has_ghosts {
        for (k, g) in ghosts.iter().enumerate() {
            let dst = &mut out[G_WORDS * n + GHOST_WORDS * k..G_WORDS * n + GHOST_WORDS * (k + 1)];
            dst.copy_from_slice(&ghost_to_words(g));
        }
    }
    out
}

/// Build the per-volume palette buffer (2 `u32` words per volume: sRGB `0xAABBGGRR`,
/// then roughness/metalness/clarity bytes).
pub fn build_palette(g: &Geometry, looks: &Looks, by: ColourBy) -> Vec<u32> {
    let mut out = Vec::with_capacity(2 * g.volumes.len().max(1));
    for v in &g.volumes {
        let (rgb, rough, metal, clarity) = match (by, &v.kind) {
            (ColourBy::Volume, _) => (volume_colour(&v.name), 0.5f32, 0.0f32, 0.0f32),
            (ColourBy::Material, &VolumeKind::Solid { material, .. }) => (
                material_colour(&g.materials[material as usize].name),
                0.5,
                0.0,
                0.0,
            ),
            (ColourBy::Realistic, &VolumeKind::Solid { material, .. }) => {
                let a = looks.material(material);
                let srgb = a
                    .albedo
                    .map(|x| (linear_to_srgb(x) * 255.0 + 0.5).clamp(0.0, 255.0) as u8);
                (srgb, a.roughness, a.metalness, a.clarity)
            }
            _ => ([180, 180, 180], 0.5, 0.0, 0.0),
        };
        let col = u32::from(rgb[0])
            | (u32::from(rgb[1]) << 8)
            | (u32::from(rgb[2]) << 16)
            | (0xffu32 << 24);
        let byte = |x: f32| (x.clamp(0.0, 1.0) * 255.0 + 0.5) as u32;
        let mat = byte(rough) | (byte(metal) << 8) | (byte(clarity) << 16);
        out.push(col);
        out.push(mat);
    }
    if out.is_empty() {
        out.extend([0, 0]);
    }
    out
}

/// Build the selection bitmask (`marks`, 1 bit per volume).
pub fn build_marks(
    n_volumes: usize,
    picked_volumes: &[u32],
    selected_volumes: Option<&[bool]>,
) -> Vec<u32> {
    let words = n_volumes.div_ceil(32).max(1);
    let mut out = vec![0u32; words];
    for &v in picked_volumes {
        if (v as usize) < n_volumes {
            out[v as usize / 32] |= 1 << (v % 32);
        }
    }
    if let Some(sel) = selected_volumes {
        for (i, &b) in sel.iter().enumerate().take(n_volumes) {
            if b {
                out[i / 32] |= 1 << (i % 32);
            }
        }
    }
    out
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct ResolveUniform {
    size: [u32; 4],
    blocks: [u32; 4],
    cam: Cam,
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct FrameUniform {
    size: [u32; 4],
    hovered: [u32; 4],
    eye: [f32; 4],
    fwd: [f32; 4],
    right: [f32; 4],
    up: [f32; 4],
    background: [f32; 4],
    params: [[f32; 4]; 3],
}

impl FrameUniform {
    fn new(
        c: &Camera,
        w: u32,
        h: u32,
        hovered: [u32; 4],
        params: [[f32; 4]; 3],
    ) -> FrameUniform {
        let cam = Cam::new(c);
        FrameUniform {
            size: [w, h, 0, 0],
            hovered,
            eye: cam.eye,
            fwd: cam.fwd,
            right: cam.right,
            up: cam.up,
            background: [
                f32::from(BACKGROUND[0]) / 255.0,
                f32::from(BACKGROUND[1]) / 255.0,
                f32::from(BACKGROUND[2]) / 255.0,
                1.0,
            ],
            params,
        }
    }
}

struct Targets {
    views: [wgpu::TextureView; 2],
    textures: [egui::TextureId; 2],
    /// Keep textures alive while their views are registered with egui.
    _tex: [wgpu::Texture; 2],
}

impl Targets {
    fn new(
        device: &wgpu::Device,
        egui_renderer: &mut egui_wgpu::Renderer,
        width: u32,
        height: u32,
    ) -> Targets {
        let mut make = |label: &str| {
            let tex = device.create_texture(&wgpu::TextureDescriptor {
                label: Some(label),
                size: wgpu::Extent3d {
                    width: width.max(1),
                    height: height.max(1),
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: wgpu::TextureFormat::Rgba8Unorm,
                usage: wgpu::TextureUsages::STORAGE_BINDING
                    | wgpu::TextureUsages::TEXTURE_BINDING,
                view_formats: &[],
            });
            let view = tex.create_view(&Default::default());
            let id = egui_renderer.register_native_texture(
                device,
                &view,
                wgpu::FilterMode::Linear,
            );
            (tex, view, id)
        };
        let (t0, v0, id0) = make("view3d-0");
        let (t1, v1, id1) = make("view3d-1");
        Targets {
            views: [v0, v1],
            textures: [id0, id1],
            _tex: [t0, t1],
        }
    }

    fn free(self, egui_renderer: &mut egui_wgpu::Renderer) {
        for id in self.textures {
            egui_renderer.free_texture(&id);
        }
    }
}

#[derive(Clone, PartialEq)]
struct ShadeKey {
    camera: Camera,
    by: ColourBy,
    picked: Vec<u32>,
    hovered: [u32; 4],
    selection_gen: u64,
    outlines: bool,
    reproject: bool,
}

/// All GPU display state on eframe's wgpu device: resolve, reprojection, and the
/// `colour` → `outline` → `highlight` compute pass chain.
pub struct GpuDisplay {
    render_state: egui_wgpu::RenderState,
    resolve_layout: wgpu::BindGroupLayout,
    resolve_pipeline: wgpu::ComputePipeline,
    pass_layout: wgpu::BindGroupLayout,
    colour_pipeline: wgpu::ComputePipeline,
    outline_pipeline: wgpu::ComputePipeline,
    ghost_pipeline: wgpu::ComputePipeline,
    highlight_pipeline: wgpu::ComputePipeline,
    reprojector: Reprojector,
    /// Low-resolution hit buffer (`low_w × low_h × (G_WORDS [+ GHOST_WORDS])`).
    low_buf: Arc<wgpu::Buffer>,
    low_size: (u32, u32, bool),
    /// Whether `low_buf` holds raw `talaia-gpu` hits (word 1 = entry index).
    low_is_entry: bool,
    /// Full-resolution hit buffer (`full_w × full_h × (G_WORDS [+ GHOST_WORDS])`).
    full_buf: Arc<wgpu::Buffer>,
    /// Capacity of CPU-owned `full_buf` (`(0, 0, false)` when borrowing a GPU trace buffer).
    full_buf_cap: (u32, u32, bool),
    /// Whether `full_buf` holds raw `talaia-gpu` hits (word 1 = entry index).
    full_is_entry: bool,
    /// Whether `full_buf` + `mask_buf` hold refined blocks for the current generation.
    has_full: bool,
    /// GPU-side `entry -> volume` lookup table for zero-copy `talaia-gpu` buffers.
    entry_vol_buf: Arc<wgpu::Buffer>,
    /// Per 8×8 block of `full_buf`: 1 if refined, 0 if not.
    mask_buf: wgpu::Buffer,
    /// Resolved full-resolution G-buffer.
    gbuf: wgpu::Buffer,
    full_size: (u32, u32),
    gbuf_ghosts: bool,
    /// Per-volume palette and selection bitmask.
    palette_buf: wgpu::Buffer,
    palette_by: Option<(ColourBy, usize)>,
    marks_buf: wgpu::Buffer,
    marks_key: (Vec<u32>, u64),
    targets: Option<Targets>,
    /// Index of the output texture in `targets` holding the latest finished frame.
    pub output_id: Option<egui::TextureId>,
    /// Whether `gbuf` holds resolved hits for `shown_camera`.
    pub shown_camera: Option<Camera>,
    /// Last camera we shaded for (avoids redundant pass dispatches when idle).
    last_shaded: Option<ShadeKey>,
    /// Monotonic counter incremented whenever `gbuf` is resolved again.
    gbuf_gen: u64,
    last_gbuf_gen: u64,
    max_depth: f32,
}

impl GpuDisplay {
    /// Whether `render_state` can (and should) run the GPU display compute pipeline.
    ///
    /// Requires compute shaders, at least 5 storage buffers per stage (`resolve.wgsl`),
    /// at least 1 storage texture per stage (`pass_layout`), and non-zero compute
    /// dispatch dimensions. Also returns `false` on software adapters
    /// (`DeviceType::Cpu`, e.g. llvmpipe/lavapipe) unless `--backend gpu` was requested
    /// explicitly, so software windows use the native CPU display composer.
    pub fn is_supported(
        render_state: &egui_wgpu::RenderState,
        backend: crate::document::BackendChoice,
    ) -> bool {
        let info = render_state.adapter.get_info();
        if info.device_type == wgpu::DeviceType::Cpu
            && backend != crate::document::BackendChoice::Gpu
        {
            return false;
        }
        let downlevel = render_state.adapter.get_downlevel_capabilities();
        if !downlevel
            .flags
            .contains(wgpu::DownlevelFlags::COMPUTE_SHADERS)
        {
            return false;
        }
        let limits = render_state.device.limits();
        limits.max_storage_buffers_per_shader_stage >= 5
            && limits.max_storage_textures_per_shader_stage >= 1
            && limits.max_compute_workgroups_per_dimension > 0
    }

    pub fn new(render_state: egui_wgpu::RenderState, max_depth: u32) -> GpuDisplay {
        let device = &render_state.device;
        let resolve_mod = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("resolve.wgsl"),
            source: wgpu::ShaderSource::Wgsl(include_str!("shaders/resolve.wgsl").into()),
        });
        let buf_entry = |binding, ty| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::Buffer {
                ty,
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        };
        let ro = wgpu::BufferBindingType::Storage { read_only: true };
        let rw = wgpu::BufferBindingType::Storage { read_only: false };
        let resolve_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("resolve"),
            entries: &[
                buf_entry(0, wgpu::BufferBindingType::Uniform),
                buf_entry(1, ro),
                buf_entry(2, ro),
                buf_entry(3, ro),
                buf_entry(4, rw),
                buf_entry(5, ro),
            ],
        });
        let resolve_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("resolve"),
            bind_group_layouts: &[Some(&resolve_layout)],
            immediate_size: 0,
        });
        let resolve_pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("resolve"),
            layout: Some(&resolve_pl),
            module: &resolve_mod,
            entry_point: Some("main"),
            compilation_options: Default::default(),
            cache: None,
        });

        let pass_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("pass"),
            entries: &[
                buf_entry(0, wgpu::BufferBindingType::Uniform),
                buf_entry(1, ro),
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: false },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 3,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::StorageTexture {
                        access: wgpu::StorageTextureAccess::WriteOnly,
                        format: wgpu::TextureFormat::Rgba8Unorm,
                        view_dimension: wgpu::TextureViewDimension::D2,
                    },
                    count: None,
                },
                buf_entry(4, ro),
                buf_entry(5, ro),
            ],
        });
        let pass_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("pass"),
            bind_group_layouts: &[Some(&pass_layout)],
            immediate_size: 0,
        });
        let compile_pass = |label: &str, body: &str| {
            let src = format!("{PRELUDE}\n{body}");
            let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some(label),
                source: wgpu::ShaderSource::Wgsl(src.into()),
            });
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(label),
                layout: Some(&pass_pl),
                module: &module,
                entry_point: Some("main"),
                compilation_options: Default::default(),
                cache: None,
            })
        };
        let colour_pipeline = compile_pass("colour", include_str!("shaders/colour.wgsl"));
        let outline_pipeline = compile_pass("outline", include_str!("shaders/outline.wgsl"));
        let ghost_pipeline = compile_pass("ghost", include_str!("shaders/ghost.wgsl"));
        let highlight_pipeline = compile_pass("highlight", include_str!("shaders/highlight.wgsl"));
        let reprojector = Reprojector::new(device);

        let entry_vol_buf = Arc::new(device.create_buffer_init(
            &wgpu::util::BufferInitDescriptor {
                label: Some("entry-vol-dummy"),
                contents: bytemuck::bytes_of(&NONE),
                usage: wgpu::BufferUsages::STORAGE,
            },
        ));
        GpuDisplay {
            low_buf: Arc::new(storage_buf(device, "low-hits", G_WORDS)),
            low_size: (1, 1, false),
            low_is_entry: false,
            full_buf: Arc::new(storage_buf(device, "full-hits", G_WORDS)),
            full_buf_cap: (0, 0, false),
            full_is_entry: false,
            has_full: false,
            entry_vol_buf,
            mask_buf: storage_buf(device, "block-mask", 1),
            gbuf: storage_buf(device, "gbuf", G_WORDS),
            full_size: (0, 0),
            gbuf_ghosts: false,
            palette_buf: storage_buf(device, "palette", 2),
            palette_by: None,
            marks_buf: storage_buf(device, "marks", 1),
            marks_key: (Vec::new(), u64::MAX),
            targets: None,
            output_id: None,
            shown_camera: None,
            last_shaded: None,
            gbuf_gen: 0,
            last_gbuf_gen: 0,
            max_depth: max_depth.max(1) as f32,
            render_state,
            resolve_layout,
            resolve_pipeline,
            pass_layout,
            colour_pipeline,
            outline_pipeline,
            ghost_pipeline,
            highlight_pipeline,
            reprojector,
        }
    }

    fn ensure_full(&mut self, w: u32, h: u32, ghosts: bool) {
        let size_changed = self.full_size != (w, h);
        if !size_changed && self.gbuf_ghosts == ghosts {
            return;
        }
        let device = &self.render_state.device;
        let n = (w * h) as usize;
        let bx = w.div_ceil(8) as usize;
        let by = h.div_ceil(8) as usize;
        let words_per = G_WORDS + if ghosts { GHOST_WORDS } else { 0 };
        self.gbuf = storage_buf(device, "gbuf", words_per * n);
        self.gbuf_ghosts = ghosts;
        if size_changed {
            self.mask_buf = storage_buf(device, "block-mask", (bx * by).max(1));
            self.full_size = (w, h);
            let mut renderer = self.render_state.renderer.write();
            if let Some(old) = self.targets.take() {
                old.free(&mut renderer);
            }
            self.targets = Some(Targets::new(device, &mut renderer, w, h));
        }
    }

    fn ensure_cpu_full_buf(&mut self, w: u32, h: u32, ghosts: bool) {
        if !self.full_is_entry && self.full_buf_cap == (w, h, ghosts) {
            return;
        }
        let device = &self.render_state.device;
        let n = (w * h) as usize;
        let words_per = G_WORDS + if ghosts { GHOST_WORDS } else { 0 };
        self.full_buf = Arc::new(storage_buf(device, "full-hits", words_per * n));
        self.full_buf_cap = (w, h, ghosts);
        self.full_is_entry = false;
    }

    /// Zero-copy preview shot: bind `talaia-gpu`'s hit buffer directly as `low_buf`
    /// without reading back to CPU or re-uploading, and resolve into `gbuf`.
    #[allow(clippy::too_many_arguments)]
    pub fn set_gpu_preview(
        &mut self,
        buffer: Arc<wgpu::Buffer>,
        entry_vol: Arc<wgpu::Buffer>,
        shot_w: u32,
        shot_h: u32,
        full_w: u32,
        full_h: u32,
        has_ghosts: bool,
        camera: &Camera,
    ) {
        self.ensure_full(full_w, full_h, has_ghosts);
        self.low_buf = buffer;
        self.low_size = (shot_w, shot_h, has_ghosts);
        self.low_is_entry = true;
        self.has_full = false;
        self.entry_vol_buf = entry_vol;
        self.run_resolve(full_w, full_h, has_ghosts, camera);
    }

    /// Zero-copy full-resolution update: bind `talaia-gpu`'s hit buffer directly as
    /// `full_buf`, upload only the per-8×8-block completion mask in one `write_buffer`,
    /// and resolve into `gbuf`.
    #[allow(clippy::too_many_arguments)]
    pub fn set_gpu_blocks(
        &mut self,
        buffer: Arc<wgpu::Buffer>,
        entry_vol: Arc<wgpu::Buffer>,
        mask: &[u32],
        full_w: u32,
        full_h: u32,
        has_ghosts: bool,
        camera: &Camera,
    ) {
        self.ensure_full(full_w, full_h, has_ghosts);
        let device = &self.render_state.device;
        let queue = &self.render_state.queue;
        let words_per = G_WORDS + if has_ghosts { GHOST_WORDS } else { 0 };
        if self.low_size.2 != has_ghosts {
            self.low_buf = Arc::new(storage_buf(
                device,
                "low-hits",
                words_per * (self.low_size.0 * self.low_size.1) as usize,
            ));
            self.low_size.2 = has_ghosts;
            self.low_is_entry = false;
        }
        self.full_buf = buffer;
        self.full_buf_cap = (0, 0, false);
        self.full_is_entry = true;
        self.has_full = true;
        self.entry_vol_buf = entry_vol;
        if !mask.is_empty() {
            queue.write_buffer(&self.mask_buf, 0, bytemuck::cast_slice(mask));
        }
        self.run_resolve(full_w, full_h, has_ghosts, camera);
    }

    /// Upload a traced shot (either a low-res preview or a full-res / partial-block shot)
    /// and resolve it into `gbuf` at `(full_w, full_h)`.
    #[allow(clippy::too_many_arguments)]
    pub fn upload_shot(
        &mut self,
        packed: &[u32],
        shot_w: u32,
        shot_h: u32,
        full_w: u32,
        full_h: u32,
        preview: bool,
        has_ghosts: bool,
        filled: Option<&[bool]>,
        camera: &Camera,
    ) {
        self.ensure_full(full_w, full_h, has_ghosts);
        let device = &self.render_state.device;
        let queue = &self.render_state.queue;
        let bx = full_w.div_ceil(8) as usize;
        let by = full_h.div_ceil(8) as usize;
        let words_per = G_WORDS + if has_ghosts { GHOST_WORDS } else { 0 };

        if preview {
            if self.low_is_entry || self.low_size != (shot_w, shot_h, has_ghosts) {
                self.low_buf = Arc::new(storage_buf(
                    device,
                    "low-hits",
                    words_per * (shot_w * shot_h) as usize,
                ));
                self.low_size = (shot_w, shot_h, has_ghosts);
                self.low_is_entry = false;
            }
            queue.write_buffer(&self.low_buf, 0, bytemuck::cast_slice(packed));
            self.has_full = false;
        } else {
            // Ensure `low_buf` also has room for ghosts if a partial full-res chunk
            // resolves unrefined blocks from `low_buf`.
            if self.low_size.2 != has_ghosts {
                self.low_buf = Arc::new(storage_buf(
                    device,
                    "low-hits",
                    words_per * (self.low_size.0 * self.low_size.1) as usize,
                ));
                self.low_size.2 = has_ghosts;
                self.low_is_entry = false;
            }
            // Full-res shot (complete or partial 8×8 blocks).
            if shot_w == full_w && shot_h == full_h {
                self.ensure_cpu_full_buf(full_w, full_h, has_ghosts);
                let queue = &self.render_state.queue;
                queue.write_buffer(&self.full_buf, 0, bytemuck::cast_slice(packed));
                let mask: Vec<u32> = match filled {
                    None => vec![1u32; (bx * by).max(1)],
                    Some(f) => {
                        let mut m = vec![0u32; (bx * by).max(1)];
                        for bj in 0..by {
                            let y = bj * 8;
                            for bi in 0..bx {
                                let x = bi * 8;
                                if f.get(y * full_w as usize + x).copied().unwrap_or(false) {
                                    m[bj * bx + bi] = 1;
                                }
                            }
                        }
                        m
                    }
                };
                queue.write_buffer(&self.mask_buf, 0, bytemuck::cast_slice(&mask));
                self.has_full = true;
            }
        }

        // Run resolve.wgsl into `gbuf`.
        self.run_resolve(full_w, full_h, has_ghosts, camera);
    }

    /// Incrementally upload only newly finished 8 × 8 blocks into `full_buf` and
    /// `mask_buf`, then run `resolve.wgsl` into `gbuf`.
    pub fn upload_blocks(
        &mut self,
        blocks: &[PackedBlock],
        reset_mask: bool,
        full_w: u32,
        full_h: u32,
        has_ghosts: bool,
        camera: &Camera,
    ) {
        self.ensure_full(full_w, full_h, has_ghosts);
        self.ensure_cpu_full_buf(full_w, full_h, has_ghosts);
        let device = &self.render_state.device;
        let queue = &self.render_state.queue;
        let bx = full_w.div_ceil(8) as usize;
        let by = full_h.div_ceil(8) as usize;
        let words_per = G_WORDS + if has_ghosts { GHOST_WORDS } else { 0 };
        if self.low_size.2 != has_ghosts {
            self.low_buf = Arc::new(storage_buf(
                device,
                "low-hits",
                words_per * (self.low_size.0 * self.low_size.1) as usize,
            ));
            self.low_size.2 = has_ghosts;
            self.low_is_entry = false;
        }
        if reset_mask {
            let zeros = vec![0u32; (bx * by).max(1)];
            queue.write_buffer(&self.mask_buf, 0, bytemuck::cast_slice(&zeros));
        }
        self.has_full = true;
        if blocks.is_empty() && !reset_mask {
            return;
        }
        let hit_stride = (G_WORDS * 4) as u64;
        let ghost_stride = (GHOST_WORDS * 4) as u64;
        let ghost_base = (full_w * full_h) as u64 * hit_stride;
        let one = 1u32;
        for b in blocks {
            let x0 = b.bx * 8;
            let y0 = b.by * 8;
            if x0 >= full_w || y0 >= full_h {
                continue;
            }
            let bw = b.w.min(full_w - x0);
            let bh = b.h.min(full_h - y0);
            for dy in 0..bh {
                let dst = ((y0 + dy) * full_w + x0) as u64 * hit_stride;
                let src0 = (dy * b.w) as usize * G_WORDS;
                let src1 = src0 + bw as usize * G_WORDS;
                queue.write_buffer(
                    &self.full_buf,
                    dst,
                    bytemuck::cast_slice(&b.hits[src0..src1]),
                );
            }
            if has_ghosts && !b.ghosts.is_empty() {
                for dy in 0..bh {
                    let dst = ghost_base + ((y0 + dy) * full_w + x0) as u64 * ghost_stride;
                    let src0 = (dy * b.w) as usize * GHOST_WORDS;
                    let src1 = src0 + bw as usize * GHOST_WORDS;
                    queue.write_buffer(
                        &self.full_buf,
                        dst,
                        bytemuck::cast_slice(&b.ghosts[src0..src1]),
                    );
                }
            }
            let midx = b.by as usize * bx + b.bx as usize;
            if midx < bx * by {
                queue.write_buffer(&self.mask_buf, (midx * 4) as u64, bytemuck::bytes_of(&one));
            }
        }
        self.run_resolve(full_w, full_h, has_ghosts, camera);
    }

    /// Read back the current resolved `gbuf` words (for tests verifying zero-copy
    /// resolve matches CPU-packed uploads bit-for-bit).
    pub fn read_gbuf_words(&self) -> Vec<u32> {
        let device = &self.render_state.device;
        let queue = &self.render_state.queue;
        let size = self.gbuf.size();
        let staging = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("gbuf-readback"),
            size,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let mut enc = device.create_command_encoder(&Default::default());
        enc.copy_buffer_to_buffer(&self.gbuf, 0, &staging, 0, size);
        queue.submit([enc.finish()]);
        talaia_gpu::map_for_reading(device, &staging).expect("map gbuf");
        let words = {
            let view = staging.get_mapped_range(..).expect("mapped gbuf");
            bytemuck::cast_slice(&view).to_vec()
        };
        staging.unmap();
        words
    }

    fn run_resolve(&mut self, full_w: u32, full_h: u32, has_ghosts: bool, camera: &Camera) {
        let device = &self.render_state.device;
        let queue = &self.render_state.queue;
        let bx = full_w.div_ceil(8) as usize;
        let mut cam_full = camera.clone();
        cam_full.width = full_w as usize;
        cam_full.height = full_h as usize;
        let flags = u32::from(self.low_is_entry)
            | (u32::from(self.full_is_entry) << 1)
            | (u32::from(self.has_full) << 2);
        let u = ResolveUniform {
            size: [full_w, full_h, self.low_size.0, self.low_size.1],
            blocks: [bx as u32, has_ghosts as u32, flags, 0],
            cam: Cam::new(&cam_full),
        };
        let uniform = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("resolve-u"),
            contents: bytemuck::bytes_of(&u),
            usage: wgpu::BufferUsages::UNIFORM,
        });
        let bind = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("resolve"),
            layout: &self.resolve_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: uniform.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: self.low_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: self.full_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: self.mask_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: self.gbuf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 5,
                    resource: self.entry_vol_buf.as_entire_binding(),
                },
            ],
        });
        let mut enc = device.create_command_encoder(&Default::default());
        {
            let mut pass = enc.begin_compute_pass(&Default::default());
            pass.set_pipeline(&self.resolve_pipeline);
            pass.set_bind_group(0, &bind, &[]);
            pass.dispatch_workgroups(full_w.div_ceil(8), full_h.div_ceil(8), 1);
        }
        queue.submit([enc.finish()]);
        self.shown_camera = Some(cam_full);
        self.gbuf_gen += 1;
    }

    /// Reproject (if `desired` differs from `shown_camera` and `reproject` is enabled)
    /// and run the `colour` → `outline` → `highlight` passes into the registered egui
    /// texture. Returns the `egui::TextureId` ready to draw.
    #[allow(clippy::too_many_arguments)]
    pub fn render(
        &mut self,
        g: &Geometry,
        looks: &Looks,
        desired: &Camera,
        by: ColourBy,
        picked_volumes: &[u32],
        hovered_volumes: &[u32],
        selection_gen: u64,
        selected_volumes: Option<&[bool]>,
        outlines: bool,
        reproject: bool,
    ) -> Option<egui::TextureId> {
        let shown = self.shown_camera.clone()?;
        let (w, h) = self.full_size;
        if w == 0 || h == 0 {
            return None;
        }
        let mut hovered = [NONE; 4];
        for (dst, &v) in hovered.iter_mut().zip(hovered_volumes.iter()) {
            *dst = v;
        }
        let key = ShadeKey {
            camera: desired.clone(),
            by,
            picked: picked_volumes.to_vec(),
            hovered,
            selection_gen,
            outlines,
            reproject,
        };
        if self.last_gbuf_gen == self.gbuf_gen
            && self.last_shaded.as_ref() == Some(&key)
            && self.output_id.is_some()
        {
            return self.output_id;
        }

        let device = &self.render_state.device;
        let queue = &self.render_state.queue;

        // Upload palette when colouring mode or volume count changes (e.g. Make unique).
        let pkey = (by, g.volumes.len());
        if self.palette_by != Some(pkey) {
            let pal = build_palette(g, looks, by);
            self.palette_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("palette"),
                contents: bytemuck::cast_slice(&pal),
                usage: wgpu::BufferUsages::STORAGE,
            });
            self.palette_by = Some(pkey);
        }

        // Upload selection bitmask only when pick/selection changes.
        let mkey = (picked_volumes.to_vec(), selection_gen);
        if self.marks_key != mkey {
            let marks = build_marks(g.volumes.len(), picked_volumes, selected_volumes);
            self.marks_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("marks"),
                contents: bytemuck::cast_slice(&marks),
                usage: wgpu::BufferUsages::STORAGE,
            });
            self.marks_key = mkey;
        }

        let mut enc = device.create_command_encoder(&Default::default());

        // Reproject when the camera pose changed and the viewport size matches.
        let mut desired_sized = desired.clone();
        desired_sized.width = w as usize;
        desired_sized.height = h as usize;
        let do_reproject = reproject && !same_pose(&shown, &desired_sized);
        if do_reproject {
            self.reprojector.encode(
                device,
                &mut enc,
                &self.gbuf,
                w,
                h,
                self.gbuf_ghosts,
                &shown,
                &desired_sized,
            );
        }
        let active_gbuf = if do_reproject {
            &self.reprojector.out
        } else {
            &self.gbuf
        };
        let shade_cam = if do_reproject { &desired_sized } else { &shown };

        let targets = self.targets.as_ref()?;

        // Pass 1: colour -> target 0.
        let colour_params = [
            [
                if by == ColourBy::Realistic { 1.0 } else { 0.0 },
                if by == ColourBy::Depth { 1.0 } else { 0.0 },
                self.max_depth,
                0.0,
            ],
            [0.0; 4],
            [0.0; 4],
        ];
        let mut cur = 0usize;
        dispatch_pass(
            device,
            &mut enc,
            &self.pass_layout,
            &self.colour_pipeline,
            &FrameUniform::new(shade_cam, w, h, hovered, colour_params),
            active_gbuf,
            &targets.views[1],
            &targets.views[0],
            &self.palette_buf,
            &self.marks_buf,
            w,
            h,
        );

        // Pass 2: outline (optional).
        if outlines {
            let next = 1 - cur;
            let outline_params = [
                [0.55, 0.02, 0.8, 0.0],
                [0.0, 0.0, 0.0, 0.0],
                [0.0; 4],
            ];
            dispatch_pass(
                device,
                &mut enc,
                &self.pass_layout,
                &self.outline_pipeline,
                &FrameUniform::new(shade_cam, w, h, hovered, outline_params),
                active_gbuf,
                &targets.views[cur],
                &targets.views[next],
                &self.palette_buf,
                &self.marks_buf,
                w,
                h,
            );
            cur = next;
        }

        // Pass 3: ghost shells (when active, after outlines and before highlight).
        if self.gbuf_ghosts {
            let next = 1 - cur;
            let ghost_params = [
                [GHOST_ALPHA, GHOST_RIM, GHOST_MAX_ALPHA, 0.0],
                [0.0; 4],
                [0.0; 4],
            ];
            dispatch_pass(
                device,
                &mut enc,
                &self.pass_layout,
                &self.ghost_pipeline,
                &FrameUniform::new(shade_cam, w, h, hovered, ghost_params),
                active_gbuf,
                &targets.views[cur],
                &targets.views[next],
                &self.palette_buf,
                &self.marks_buf,
                w,
                h,
            );
            cur = next;
        }

        // Pass 4: highlight (if anything is picked, selected, or hovered).
        let has_sel = !picked_volumes.is_empty() || selected_volumes.is_some();
        if has_sel || hovered[0] != NONE {
            let next = 1 - cur;
            let hl_params = [
                [
                    f32::from(PICKED[0]) / 255.0,
                    f32::from(PICKED[1]) / 255.0,
                    f32::from(PICKED[2]) / 255.0,
                    0.45,
                ],
                [1.0, 1.0, 1.0, if has_sel { 1.0 } else { 0.0 }],
                [0.0; 4],
            ];
            dispatch_pass(
                device,
                &mut enc,
                &self.pass_layout,
                &self.highlight_pipeline,
                &FrameUniform::new(shade_cam, w, h, hovered, hl_params),
                active_gbuf,
                &targets.views[cur],
                &targets.views[next],
                &self.palette_buf,
                &self.marks_buf,
                w,
                h,
            );
            cur = next;
        }

        queue.submit([enc.finish()]);
        let id = targets.textures[cur];
        self.output_id = Some(id);
        self.last_shaded = Some(key);
        self.last_gbuf_gen = self.gbuf_gen;
        Some(id)
    }
}

impl Drop for GpuDisplay {
    fn drop(&mut self) {
        if let Some(t) = self.targets.take() {
            let mut renderer = self.render_state.renderer.write();
            t.free(&mut renderer);
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn dispatch_pass(
    device: &wgpu::Device,
    enc: &mut wgpu::CommandEncoder,
    layout: &wgpu::BindGroupLayout,
    pipeline: &wgpu::ComputePipeline,
    uniform_data: &FrameUniform,
    gbuf: &wgpu::Buffer,
    src_view: &wgpu::TextureView,
    dst_view: &wgpu::TextureView,
    palette: &wgpu::Buffer,
    marks: &wgpu::Buffer,
    w: u32,
    h: u32,
) {
    let uniform = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("frame-u"),
        contents: bytemuck::bytes_of(uniform_data),
        usage: wgpu::BufferUsages::UNIFORM,
    });
    let bind = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("pass"),
        layout,
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: uniform.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: gbuf.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 2,
                resource: wgpu::BindingResource::TextureView(src_view),
            },
            wgpu::BindGroupEntry {
                binding: 3,
                resource: wgpu::BindingResource::TextureView(dst_view),
            },
            wgpu::BindGroupEntry {
                binding: 4,
                resource: palette.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 5,
                resource: marks.as_entire_binding(),
            },
        ],
    });
    let mut pass = enc.begin_compute_pass(&Default::default());
    pass.set_pipeline(pipeline);
    pass.set_bind_group(0, &bind, &[]);
    pass.dispatch_workgroups(w.div_ceil(8), h.div_ceil(8), 1);
}

fn same_pose(a: &Camera, b: &Camera) -> bool {
    (a.eye, a.target, a.up, a.fov_deg, a.ortho, a.width, a.height)
        == (b.eye, b.target, b.up, b.fov_deg, b.ortho, b.width, b.height)
}

/// Helper to share `RenderState` cleanly into `Document` / `View3d`.
pub type SharedRenderState = Arc<egui_wgpu::RenderState>;
