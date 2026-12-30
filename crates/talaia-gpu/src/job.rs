//! Tracing work on the GPU: the shader's parameters, jobs traced a slice at a time,
//! explicit rays and camera images (after llevant-gpu's `job.rs`).

use std::time::Instant;

use talaia::{Camera, Line};
use wgpu::util::DeviceExt;

use crate::device::{output_buffer, read_buffer, read_mapped};
use crate::hits::{Frame, GHOST_WORDS, HIT_WORDS, Hit, decode_all, decode_ghosts};
use crate::visibility::Vis;
use crate::{Error, Gpu, GpuGeometry, MAX_CUT_PLANES, MAX_CUT_REGIONS, NONE, Result, STATE_WORDS};

/// Uniform block, as `Params` in the shader.
#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct Params {
    offsets: [u32; 11],
    n_rays: u32,
    max_steps: u32,
    cut_regions: u32,
    eps_abs: f32,
    eps_rel: f32,
    width: u32,
    height: u32,
    capacity: u32,
    slice_work: u32,
    n_blocks: u32,
    tail_work: u32,
    max_work: u32,
    vis_flags: u32,
    ghost_out: u32,
    _pad: [u32; 3],
    world_lo: [f32; 4],
    world_hi: [f32; 4],
    eye: [f32; 4],
    fwd: [f32; 4],
    right: [f32; 4],
    up: [f32; 4],
    cut: [[f32; 4]; MAX_CUT_PLANES],
    cut_ends: [u32; MAX_CUT_REGIONS],
}

/// Control words of a [`Job`] before its blocks, as `C_*` in the shader.
const CTL_WORDS: usize = 12;

/// A workgroup's block starts in the next slice (as in the shader).
const FRESH: u32 = 0x8000_0000;

impl GpuGeometry {
    fn params(&self, n_rays: u32) -> Params {
        let b = *self.world_box.lock().expect("world_box");
        let corner = |v: [f64; 3], down: bool| {
            let c = v.map(|x| crate::pack::round_out(x, down));
            [c[0], c[1], c[2], 0.0]
        };
        let (lo, hi) = if b.is_empty() {
            ([1e30, 1e30, 1e30, 0.0], [-1e30, -1e30, -1e30, 0.0])
        } else {
            (corner(b.lo, true), corner(b.hi, false))
        };
        Params {
            offsets: self.offsets,
            n_rays,
            max_steps: self.max_steps,
            cut_regions: 0,
            eps_abs: self.eps_abs,
            eps_rel: self.eps_rel,
            width: 0,
            height: 0,
            capacity: 0,
            slice_work: u32::MAX,
            n_blocks: 0,
            tail_work: u32::MAX,
            max_work: self.max_work,
            vis_flags: self.vis_flags(),
            ghost_out: NONE,
            _pad: [0; 3],
            world_lo: lo,
            world_hi: hi,
            eye: [0.0; 4],
            fwd: [0.0; 4],
            right: [0.0; 4],
            up: [0.0; 4],
            cut: [[0.0; 4]; MAX_CUT_PLANES],
            cut_ends: [0; MAX_CUT_REGIONS],
        }
    }

    /// A job of `total` rays through `pipeline` with `params`, writing into `hits` and
    /// seeing `vis`; `blocks` (camera mode) the 8 × 8 blocks of its image in the order
    /// traced. Rays pause after [`GpuGeometry::slice_work`] words, at most
    /// [`GpuGeometry::capacity`] in flight.
    #[allow(clippy::too_many_arguments)]
    fn job(
        &self,
        gpu: &Gpu,
        mut params: Params,
        rays: &wgpu::Buffer,
        hits: &wgpu::Buffer,
        vis: &wgpu::Buffer,
        pipeline: &wgpu::ComputePipeline,
        total: u32,
        blocks: &[[u32; 2]],
    ) -> Job {
        let device = &gpu.device;
        let all = total.next_multiple_of(64).max(64);
        let capacity = self.capacity.next_multiple_of(64).clamp(64, all);
        params.capacity = capacity;
        params.slice_work = self.slice_work.max(1);
        params.tail_work = self.tail_work;
        params.n_blocks = blocks.len() as u32;
        let groups = capacity as usize / 64;
        let first = groups.min(total.div_ceil(64) as usize);
        let lists = CTL_WORDS + 2 * blocks.len();
        let mut ctl = vec![0u32; lists + 3 * groups];
        // The indirect dispatch's y and z; `plan` takes list 0 first.
        ctl[1] = 1;
        ctl[2] = 1;
        ctl[3] = first as u32;
        ctl[5] = 1;
        ctl[6] = first as u32;
        ctl[7] = total;
        for (k, &[bx, by]) in blocks.iter().enumerate() {
            ctl[CTL_WORDS + k] = 64;
            ctl[CTL_WORDS + blocks.len() + k] = bx | (by << 16);
        }
        for g in 0..first {
            ctl[lists + g] = g as u32;
            ctl[lists + 2 * groups + g] = g as u32 | FRESH;
        }
        let ctl = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("job control"),
            contents: bytemuck::cast_slice(&ctl),
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
        });
        let args = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("job dispatch"),
            size: 12,
            usage: wgpu::BufferUsages::INDIRECT | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let states = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("paused rays"),
            size: 4 * capacity as u64 * STATE_WORDS as u64,
            usage: wgpu::BufferUsages::STORAGE,
            mapped_at_creation: false,
        });
        let uniform = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("params"),
            contents: bytemuck::bytes_of(&params),
            usage: wgpu::BufferUsages::UNIFORM,
        });
        let mut buffers = vec![&uniform, vis, rays, hits, &ctl, &states];
        buffers.extend(&self.pool);
        buffers.extend(&self.spare);
        let entries: Vec<wgpu::BindGroupEntry> = buffers
            .iter()
            .enumerate()
            .map(|(i, b)| wgpu::BindGroupEntry {
                binding: i as u32,
                resource: b.as_entire_binding(),
            })
            .collect();
        let bind = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("talaia"),
            layout: &self.layout,
            entries: &entries,
        });
        Job {
            bind,
            pipeline: pipeline.clone(),
            plan: self.plan.clone(),
            ctl,
            args,
            n_blocks: blocks.len(),
            rays: total,
        }
    }

    /// Run `job` to its end, a few slices per submission; the wall time from the first
    /// submission to the end.
    fn run_job(&self, gpu: &Gpu, job: &Job) -> Result<f64> {
        let device = &gpu.device;
        let readback = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("job progress"),
            size: 4 * CTL_WORDS as u64,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let start = Instant::now();
        let mut slices = 4;
        loop {
            let mut enc = device.create_command_encoder(&Default::default());
            job.encode_slices(&mut enc, slices);
            enc.copy_buffer_to_buffer(&job.ctl, 0, &readback, 0, 4 * CTL_WORDS as u64);
            gpu.queue.submit([enc.finish()]);
            let words = read_mapped(gpu, &readback)?;
            if Progress::from_words(&words).done {
                return Ok(start.elapsed().as_secs_f64());
            }
            slices = (2 * slices).min(64);
        }
    }

    /// First hits of explicit rays (lines in the world frame), seeing the current
    /// visibility ([`GpuGeometry::set_visibility`]).
    pub fn trace_rays(&self, gpu: &Gpu, rays: &[Line]) -> Result<Vec<Hit>> {
        Ok(self.trace_rays_ghosts(gpu, rays)?.0)
    }

    /// [`GpuGeometry::trace_rays`], also returning each ray's ghost record (empty when
    /// the current visibility has no ghosts).
    pub fn trace_rays_ghosts(
        &self,
        gpu: &Gpu,
        rays: &[Line],
    ) -> Result<(Vec<Hit>, Vec<talaia::Ghost>)> {
        let mut data = Vec::with_capacity(8 * rays.len().max(1));
        for r in rays {
            data.extend(r.origin.iter().map(|&x| x as f32));
            data.push(r.t_min as f32);
            data.extend(r.dir.iter().map(|&x| x as f32));
            data.push(r.t_max.min(1e30) as f32);
        }
        if data.is_empty() {
            data.resize(8, 0.0);
        }
        let device = &gpu.device;
        let buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("rays"),
            contents: bytemuck::cast_slice(&data),
            usage: wgpu::BufferUsages::STORAGE,
        });
        let vis = self.current_vis();
        let n = rays.len().max(1);
        let words_per = HIT_WORDS + if vis.ghosts { GHOST_WORDS } else { 0 };
        let hits = output_buffer(gpu, (words_per * n) as u64);
        let mut params = self.params(rays.len() as u32);
        if vis.ghosts {
            params.ghost_out = (HIT_WORDS * rays.len()) as u32;
        }
        let job = self.job(
            gpu,
            params,
            &buf,
            &hits,
            &vis.buffer,
            &self.trace_rays,
            rays.len() as u32,
            &[],
        );
        self.run_job(gpu, &job)?;
        let raw = read_buffer(gpu, &hits)?;
        let ghosts = if vis.ghosts {
            decode_ghosts(&raw[HIT_WORDS * rays.len()..], rays.len())
        } else {
            Vec::new()
        };
        Ok((decode_all(&raw, rays.len()), ghosts))
    }

    /// One frame through `camera`, with the rays [`Camera`] gives (a hit at the start of
    /// a part a cut keeps takes the cut's normal, as on the CPU).
    pub fn render(&self, gpu: &Gpu, camera: &Camera) -> Result<Frame> {
        let (out, has_ghosts, gpu_seconds) = self.trace_frame(gpu, camera)?;
        let n = camera.width * camera.height;
        let words = read_buffer(gpu, &out)?;
        let ghosts = if has_ghosts {
            decode_ghosts(&words[HIT_WORDS * n..], n)
        } else {
            Vec::new()
        };
        Ok(Frame {
            width: camera.width,
            height: camera.height,
            hits: decode_all(&words, n),
            ghosts,
            gpu_seconds,
        })
    }

    /// [`GpuGeometry::render`]'s tracing without reading its hits back: the seconds the
    /// frame took. Frames timed one after another keep the GPU busy, where `render`'s
    /// readback leaves it idle between them (llevant decision 0015).
    pub fn render_seconds(&self, gpu: &Gpu, camera: &Camera) -> Result<f64> {
        Ok(self.trace_frame(gpu, camera)?.2)
    }

    /// Start an incremental camera trace (`max_work`: `None` uses [`GpuGeometry::max_work`],
    /// `Some(w)` caps each ray's program words, e.g. for previews). Blocks are ordered from
    /// the centre out ([`image_blocks`]).
    pub fn start_camera(
        &self,
        gpu: &Gpu,
        camera: &Camera,
        max_work: Option<u32>,
    ) -> Result<CameraJob> {
        let mut params = self.camera_params(camera)?;
        if let Some(w) = max_work {
            params.max_work = w;
        }
        let (width, height) = (params.width, params.height);
        let vis: std::sync::Arc<Vis> = self.current_vis();
        let n = (width * height).max(1) as usize;
        let words_per = HIT_WORDS + if vis.ghosts { GHOST_WORDS } else { 0 };
        if vis.ghosts {
            params.ghost_out = (HIT_WORDS * (width * height) as usize) as u32;
        }
        let hits = std::sync::Arc::new(output_buffer(gpu, (words_per * n) as u64));
        let blocks = image_blocks(width, height);
        let rays = 64 * blocks.len() as u32;
        let job = self.job(
            gpu,
            params,
            &self.no_rays,
            &hits,
            &vis.buffer,
            &self.render,
            rays,
            &blocks,
        );
        let progress = gpu.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("camera job progress"),
            size: job.progress_bytes(),
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        Ok(CameraJob {
            job,
            hits,
            progress,
            blocks,
            width: width as usize,
            height: height as usize,
            ghosts: vis.ghosts,
        })
    }

    fn trace_frame(&self, gpu: &Gpu, camera: &Camera) -> Result<(wgpu::Buffer, bool, f64)> {
        let mut params = self.camera_params(camera)?;
        let (width, height) = (params.width, params.height);
        let vis: std::sync::Arc<Vis> = self.current_vis();
        let n = (width * height).max(1) as usize;
        let words_per = HIT_WORDS + if vis.ghosts { GHOST_WORDS } else { 0 };
        if vis.ghosts {
            params.ghost_out = (HIT_WORDS * (width * height) as usize) as u32;
        }
        let out = output_buffer(gpu, (words_per * n) as u64);
        let blocks = image_blocks(width, height);
        let rays = 64 * blocks.len() as u32;
        let job = self.job(
            gpu,
            params,
            &self.no_rays,
            &out,
            &vis.buffer,
            &self.render,
            rays,
            &blocks,
        );
        let seconds = self.run_job(gpu, &job)?;
        Ok((out, vis.ghosts, seconds))
    }

    /// Uniforms for rendering through `camera`.
    fn camera_params(&self, camera: &Camera) -> Result<Params> {
        let side = |n: usize| u32::try_from(n).ok().filter(|&n| n > 0 && n <= 65535);
        let (Some(width), Some(height)) = (side(camera.width), side(camera.height)) else {
            return Err(Error::Invalid(format!(
                "image size not drawn by the GPU renderer: {}×{}",
                camera.width, camera.height
            )));
        };
        let [f, r, u] = camera.basis();
        let v4 = |v: [f64; 3], w: f64| [v[0] as f32, v[1] as f32, v[2] as f32, w as f32];
        let mut params = self.params(width * height);
        params.width = width;
        params.height = height;
        params.eye = v4(camera.eye, camera.reach.min(1e30));
        params.fwd = v4(f, (0.5 * camera.fov_deg.to_radians()).tan());
        params.right = v4(r, camera.ortho.map_or(0.0, |h| 0.5 * h));
        params.up = v4(u, 0.0);
        // The eye's distance from each plane in f64 (llevant's).
        let mut planes = 0;
        let mut regions = 0;
        for region in &camera.cut.regions {
            let unit: Option<Vec<[f64; 3]>> = region
                .iter()
                .map(|c| {
                    let len = c.normal.iter().map(|x| x * x).sum::<f64>().sqrt();
                    (len > 0.0 && len.is_finite()).then(|| c.normal.map(|x| x / len))
                })
                .collect();
            let Some(normals) = unit.filter(|n| !n.is_empty()) else {
                continue;
            };
            if regions == MAX_CUT_REGIONS || planes + region.len() > MAX_CUT_PLANES {
                return Err(Error::Unsupported(format!(
                    "the GPU renderer cuts away at most {MAX_CUT_REGIONS} regions of \
                     {MAX_CUT_PLANES} planes in all"
                )));
            }
            for (c, n) in region.iter().zip(normals) {
                let s0: f64 = (0..3).map(|i| (camera.eye[i] - c.point[i]) * n[i]).sum();
                params.cut[planes] = v4(n, s0);
                planes += 1;
            }
            params.cut_ends[regions] = planes as u32;
            regions += 1;
        }
        params.cut_regions = regions as u32;
        Ok(params)
    }
}

/// The 8 × 8 blocks of a `width × height` image, from the centre out (decision 0013: a
/// view fills in from where one looks).
pub fn image_blocks(width: u32, height: u32) -> Vec<[u32; 2]> {
    let (bw, bh) = (width.div_ceil(8), height.div_ceil(8));
    let mut b: Vec<[u32; 2]> = (0..bh).flat_map(|y| (0..bw).map(move |x| [x, y])).collect();
    let (cx, cy) = (bw as i64 - 1, bh as i64 - 1);
    b.sort_by_key(|&[x, y]| {
        let (dx, dy) = (2 * x as i64 - cx, 2 * y as i64 - cy);
        (dx * dx + dy * dy, y, x)
    });
    b
}

/// Rays traced a slice at a time (decision 0005): in each slice every ray in flight
/// walks at most [`GpuGeometry::slice_work`] program words, then pauses, so no dispatch
/// runs long whatever the rays.
pub struct Job {
    bind: wgpu::BindGroup,
    pipeline: wgpu::ComputePipeline,
    plan: wgpu::ComputePipeline,
    ctl: wgpu::Buffer,
    args: wgpu::Buffer,
    n_blocks: usize,
    rays: u32,
}

impl Job {
    /// Record `n` slices into `enc`. Once every ray is done they dispatch nothing.
    pub fn encode_slices(&self, enc: &mut wgpu::CommandEncoder, n: usize) {
        for _ in 0..n {
            {
                let mut pass = enc.begin_compute_pass(&Default::default());
                pass.set_pipeline(&self.plan);
                pass.set_bind_group(0, &self.bind, &[]);
                pass.dispatch_workgroups(1, 1, 1);
            }
            enc.copy_buffer_to_buffer(&self.ctl, 0, &self.args, 0, 12);
            let mut pass = enc.begin_compute_pass(&Default::default());
            pass.set_pipeline(&self.pipeline);
            pass.set_bind_group(0, &self.bind, &[]);
            pass.dispatch_workgroups_indirect(&self.args, 0);
        }
    }

    /// Record a copy of the job's progress into `to` at byte `offset`:
    /// [`Job::progress_bytes`] bytes, for [`Progress::from_words`].
    pub fn encode_progress(&self, enc: &mut wgpu::CommandEncoder, to: &wgpu::Buffer, offset: u64) {
        enc.copy_buffer_to_buffer(&self.ctl, 0, to, offset, self.progress_bytes());
    }

    pub fn progress_bytes(&self) -> u64 {
        4 * (CTL_WORDS + self.n_blocks) as u64
    }

    pub fn rays(&self) -> u32 {
        self.rays
    }
}

/// Where a [`Job`] is, from the words of [`Job::encode_progress`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Progress {
    pub done: bool,
    pub rays_done: u32,
    /// Workgroups of 64 rays the next slice runs.
    pub groups: u32,
    /// Per block of a camera job, in its order, the rays left (of 64).
    pub blocks_left: Vec<u32>,
}

impl Progress {
    pub fn from_words(w: &[u32]) -> Progress {
        let groups = w[3 + 1 - w[5] as usize];
        Progress {
            done: groups == 0,
            rays_done: w[11],
            groups,
            blocks_left: w[CTL_WORDS..].to_vec(),
        }
    }
}

/// An incremental camera trace: advance a few slices at a time with [`CameraJob::step`],
/// check which centre-out 8 × 8 blocks finished, and read only those blocks back with
/// [`CameraJob::read_blocks`] (or the whole image with [`CameraJob::read_hits`]).
pub struct CameraJob {
    job: Job,
    hits: std::sync::Arc<wgpu::Buffer>,
    progress: wgpu::Buffer,
    blocks: Vec<[u32; 2]>,
    width: usize,
    height: usize,
    ghosts: bool,
}

impl CameraJob {
    pub fn width(&self) -> usize {
        self.width
    }

    pub fn height(&self) -> usize {
        self.height
    }

    /// The GPU storage buffer holding the traced hits (and optional ghost records)
    /// directly on the trace device, for zero-copy display when sharing a `wgpu::Device`.
    pub fn hits_buffer(&self) -> std::sync::Arc<wgpu::Buffer> {
        self.hits.clone()
    }

    /// Whether this job's visibility has ghosts (and records them after hits).
    pub fn has_ghosts(&self) -> bool {
        self.ghosts
    }

    /// The 8 × 8 blocks in centre-out order.
    pub fn blocks(&self) -> &[[u32; 2]] {
        &self.blocks
    }

    /// Run `slices` slices and read back progress (including per-block remaining rays).
    pub fn step(&self, gpu: &Gpu, slices: usize) -> Result<Progress> {
        let mut enc = gpu.device.create_command_encoder(&Default::default());
        self.job.encode_slices(&mut enc, slices);
        self.job.encode_progress(&mut enc, &self.progress, 0);
        gpu.queue.submit([enc.finish()]);
        let words = read_mapped(gpu, &self.progress)?;
        Ok(Progress::from_words(&words))
    }

    /// Read back the hits (and ghosts, when [`CameraJob::has_ghosts`]) of the listed
    /// block indices.
    #[allow(clippy::type_complexity)]
    pub fn read_blocks_and_ghosts(
        &self,
        gpu: &Gpu,
        indices: &[usize],
    ) -> Result<Vec<(usize, Vec<Hit>, Vec<talaia::Ghost>)>> {
        if indices.is_empty() {
            return Ok(Vec::new());
        }
        let hit_bytes = (HIT_WORDS * 4) as u64;
        let ghost_bytes = (GHOST_WORDS * 4) as u64;
        let mut layout = Vec::with_capacity(indices.len());
        let mut total_hits = 0usize;
        for &idx in indices {
            let [bx, by] = self.blocks[idx];
            let x0 = (bx * 8) as usize;
            let y0 = (by * 8) as usize;
            let bw = (self.width - x0).min(8);
            let bh = (self.height - y0).min(8);
            layout.push((idx, x0, y0, bw, bh, total_hits));
            total_hits += bw * bh;
        }
        let hits_total_bytes = (total_hits as u64) * hit_bytes;
        let staging_bytes = if self.ghosts {
            hits_total_bytes + (total_hits as u64) * ghost_bytes
        } else {
            hits_total_bytes
        };
        let staging = gpu.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("camera blocks readback"),
            size: staging_bytes,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let ghost_src_base = ((self.width * self.height) as u64) * hit_bytes;
        let mut enc = gpu.device.create_command_encoder(&Default::default());
        for &(_, x0, y0, bw, bh, base) in &layout {
            let row_bytes = (bw as u64) * hit_bytes;
            for dy in 0..bh {
                let src = (((y0 + dy) * self.width + x0) as u64) * hit_bytes;
                let dst = ((base + dy * bw) as u64) * hit_bytes;
                enc.copy_buffer_to_buffer(&self.hits, src, &staging, dst, row_bytes);
            }
            if self.ghosts {
                let g_row_bytes = (bw as u64) * ghost_bytes;
                for dy in 0..bh {
                    let src = ghost_src_base
                        + (((y0 + dy) * self.width + x0) as u64) * ghost_bytes;
                    let dst = hits_total_bytes + ((base + dy * bw) as u64) * ghost_bytes;
                    enc.copy_buffer_to_buffer(&self.hits, src, &staging, dst, g_row_bytes);
                }
            }
        }
        gpu.queue.submit([enc.finish()]);
        let words = read_mapped(gpu, &staging)?;
        let all_hits = decode_all(&words, total_hits);
        let all_ghosts = if self.ghosts {
            decode_ghosts(&words[HIT_WORDS * total_hits..], total_hits)
        } else {
            Vec::new()
        };
        let mut out = Vec::with_capacity(layout.len());
        for (idx, _, _, bw, bh, base) in layout {
            let g = if self.ghosts {
                all_ghosts[base..base + bw * bh].to_vec()
            } else {
                Vec::new()
            };
            out.push((idx, all_hits[base..base + bw * bh].to_vec(), g));
        }
        Ok(out)
    }

    /// Read back the hits of the listed block indices (indices into [`CameraJob::blocks`]).
    /// Each returned `(block_idx, hits)` holds `bw * bh` hits in row-major order inside that
    /// block.
    pub fn read_blocks(&self, gpu: &Gpu, indices: &[usize]) -> Result<Vec<(usize, Vec<Hit>)>> {
        Ok(self
            .read_blocks_and_ghosts(gpu, indices)?
            .into_iter()
            .map(|(idx, h, _)| (idx, h))
            .collect())
    }

    /// Read back all `width × height` hits (and ghosts, when [`CameraJob::has_ghosts`]).
    pub fn read_hits_and_ghosts(&self, gpu: &Gpu) -> Result<(Vec<Hit>, Vec<talaia::Ghost>)> {
        let n = self.width * self.height;
        let words = read_buffer(gpu, &self.hits)?;
        let ghosts = if self.ghosts {
            decode_ghosts(&words[HIT_WORDS * n..], n)
        } else {
            Vec::new()
        };
        Ok((decode_all(&words, n), ghosts))
    }

    /// Read back all `width × height` hits.
    pub fn read_hits(&self, gpu: &Gpu) -> Result<Vec<Hit>> {
        Ok(self.read_hits_and_ghosts(gpu)?.0)
    }
}
