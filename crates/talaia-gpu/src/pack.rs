//! Uploading a geometry: the export packed into pool buffers (records, shapes recentred
//! for f32, programs, octrees), streamed in pieces (after llevant-gpu's `pack.rs`).

use talaia::Aabb;
use talaia::export::{Export, GRID_INNER, SHAPE_CONE, SHAPE_QUADRIC};
use wgpu::util::DeviceExt;

use crate::visibility::{Vis, VisLayout};
use crate::{Error, Gpu, GpuGeometry, MAX_LEVELS, NONE, Result};

/// The renderer's WGSL, its parts joined in order: each part uses what those before it
/// define.
const SHADER: &str = concat!(
    include_str!("shader/prelude.wgsl"),
    "\n",
    include_str!("shader/visibility.wgsl"),
    "\n",
    include_str!("shader/surfaces.wgsl"),
    "\n",
    include_str!("shader/programs.wgsl"),
    "\n",
    include_str!("shader/levels.wgsl"),
    "\n",
    include_str!("shader/tracking.wgsl"),
    "\n",
    include_str!("shader/slices.wgsl"),
    "\n",
    include_str!("shader/camera.wgsl"),
);

// Record sizes in words, as in the shader.
const SOLID_WORDS: usize = 9;
const VOLUME_WORDS: usize = 4;
const LEVEL_WORDS: usize = 12;
const ENTRY_WORDS: usize = 24;
const BVH_NODE_WORDS: usize = 8;
const BVH_ITEM_WORDS: usize = 8;

/// Reserved pool slack for live solid-parameter patching (`design.md` §8.3):
/// ~336 KB total so structural solid edits (rmin 0↔>0, deltaphi crossing 180°/360°)
/// patch in place with zero re-upload and zero shader recompile.
const SLACK_SHAPE_META: u32 = 4096;
const SLACK_SHAPE_DATA: u32 = 65536;
const SLACK_CODE: u32 = 16384;

/// High-water marks into the reserved pool slack regions (relative to each section's
/// offset). Repeated steps of an active drag overwrite at `*_committed`; committing
/// advances `*_committed`.
#[derive(Clone, Copy, Debug)]
pub(crate) struct SlackState {
    pub meta_committed: u32,
    pub meta_cap: u32,
    pub data_committed: u32,
    pub data_cap: u32,
    pub code_committed: u32,
    pub code_cap: u32,
}

/// The f32 next to `x` on the side of `-∞` (`down`) or `+∞`, finite.
pub(crate) fn round_out(x: f64, down: bool) -> f32 {
    const BIG: f32 = 1e30;
    let f = x as f32;
    let f = if down && f as f64 > x {
        f.next_down()
    } else if !down && (f as f64) < x {
        f.next_up()
    } else {
        f
    };
    f.clamp(-BIG, BIG)
}

fn push_box(out: &mut Vec<u32>, b: &Aabb) {
    if b.is_empty() {
        // Empty for the shader too: lo above hi.
        out.extend([1e30f32; 3].map(f32::to_bits));
        out.extend([-1e30f32; 3].map(f32::to_bits));
        return;
    }
    for i in 0..3 {
        out.push(round_out(b.lo[i], true).to_bits());
    }
    for i in 0..3 {
        out.push(round_out(b.hi[i], false).to_bits());
    }
}

fn push_f32(out: &mut Vec<u32>, v: &[f64]) {
    out.extend(v.iter().map(|&x| (x as f32).to_bits()));
}

/// Words written in order into the pool's buffers (chunks of 2^shift words) through the
/// queue, a piece at a time (llevant's `PoolWriter`).
struct PoolWriter<'a> {
    gpu: &'a Gpu,
    pool: &'a [wgpu::Buffer],
    shift: u32,
    at: usize,
    piece: Vec<u32>,
    queued: u64,
}

const PIECE_WORDS: usize = 1 << 22;
const QUEUED_BYTES: u64 = 1 << 28;

impl<'a> PoolWriter<'a> {
    fn new(gpu: &'a Gpu, pool: &'a [wgpu::Buffer], shift: u32) -> PoolWriter<'a> {
        PoolWriter {
            gpu,
            pool,
            shift,
            at: 0,
            piece: Vec::with_capacity(PIECE_WORDS),
            queued: 0,
        }
    }

    fn extend(&mut self, words: &[u32]) {
        let mut rest = words;
        while !rest.is_empty() {
            let n = (PIECE_WORDS - self.piece.len()).min(rest.len());
            self.piece.extend_from_slice(&rest[..n]);
            rest = &rest[n..];
            if self.piece.len() == PIECE_WORDS {
                self.flush();
            }
        }
    }

    fn flush(&mut self) {
        let mut done = 0;
        while done < self.piece.len() {
            let i = self.at + done;
            let (chunk, off) = (i >> self.shift, i & ((1 << self.shift) - 1));
            let n = ((1 << self.shift) - off).min(self.piece.len() - done);
            self.gpu.queue.write_buffer(
                &self.pool[chunk],
                4 * off as u64,
                bytemuck::cast_slice(&self.piece[done..done + n]),
            );
            done += n;
        }
        self.at += self.piece.len();
        self.queued += 4 * self.piece.len() as u64;
        self.piece.clear();
        if self.queued >= QUEUED_BYTES {
            self.gpu.queue.submit([]);
            let _ = self.gpu.device.poll(wgpu::PollType::wait_indefinitely());
            self.queued = 0;
        }
    }

    fn finish(&mut self) -> Result<()> {
        self.flush();
        self.gpu.queue.submit([]);
        self.gpu
            .device
            .poll(wgpu::PollType::wait_indefinitely())
            .map_err(|e| Error::Gpu(format!("GPU upload: {e}")))?;
        Ok(())
    }
}

/// The pool's words: records, then shapes, programs and the octrees.
pub(crate) struct Packed {
    pub words: Vec<u32>,
    /// Where each part starts, as `Params` lists them (the last is the world's index).
    pub offsets: [u32; 11],
    pub slack: SlackState,
}

/// Placements a path takes at most below each level's volume (its entries' chains,
/// assemblies included), the world's level included.
fn level_depths(e: &Export) -> Vec<u32> {
    fn depth(e: &Export, l: usize, memo: &mut [Option<u32>]) -> u32 {
        if let Some(d) = memo[l] {
            return d;
        }
        let mut d = 0;
        for en in &e.entries[e.levels[l].entries.range()] {
            let below = match e.volumes[en.volume as usize].level {
                NONE => 0,
                k => depth(e, k as usize, memo),
            };
            d = d.max(en.chain.len + below);
        }
        memo[l] = Some(d);
        d
    }
    let mut memo = vec![None; e.levels.len()];
    (0..e.levels.len())
        .map(|l| depth(e, l, &mut memo))
        .collect()
}

/// Each entry's rank among its level's entries for the GPU's MANY choice
/// (`MANY_DEEPEST`): the entry whose subtree reaches deepest first (its chain plus the
/// deepest path below its volume), the first defined on a tie. Measured against rule 4
/// on ATLAS (design.md, section 6): a guess, since how deep a point goes depends on the
/// point, but closer than the first defined.
fn many_ranks(e: &Export) -> Vec<u32> {
    let depths = level_depths(e);
    let mut rank = vec![0u32; e.entries.len()];
    for l in &e.levels {
        let reach = |i: usize| {
            let en = &e.entries[i];
            en.chain.len
                + match e.volumes[en.volume as usize].level {
                    NONE => 0,
                    k => depths[k as usize],
                }
        };
        let mut order: Vec<usize> = l.entries.range().collect();
        order.sort_by_key(|&i| (std::cmp::Reverse(reach(i)), i));
        for (k, i) in order.into_iter().enumerate() {
            rank[i] = k as u32;
        }
    }
    rank
}

/// Pack `e` (see the record layouts in `shader/prelude.wgsl`).
pub(crate) fn pack(e: &Export) -> Result<Packed> {
    let mut m: Vec<u32> = Vec::new();
    let mut offsets = [0u32; 11];
    let big = |_| Error::Gpu("geometry too large for 32-bit indices".into());

    offsets[0] = m.len() as u32;
    for (k, &s) in e.shape_kind.iter().zip(&e.shape_start) {
        if s >= 1 << 30 {
            return Err(Error::Gpu(
                "too much surface data for 30-bit offsets".into(),
            ));
        }
        m.push(k << 30 | s);
    }
    let meta_committed = e.shape_kind.len() as u32;
    let meta_cap = meta_committed + SLACK_SHAPE_META;
    m.resize(m.len() + SLACK_SHAPE_META as usize, 0);

    offsets[1] = m.len() as u32;
    for s in &e.solids {
        push_box(&mut m, &s.bbox);
        m.extend_from_slice(&[s.code.start, s.code.len, s.unsupported as u32]);
    }

    offsets[2] = m.len() as u32;
    for v in &e.volumes {
        m.extend_from_slice(&[v.solid, v.material, v.level, 0]);
    }

    // The levels refer to the always lists, so those go first.
    let always = m.len() as u32;
    m.extend_from_slice(&e.always);

    offsets[3] = m.len() as u32;
    for l in &e.levels {
        push_box(&mut m, &l.grid_box);
        m.extend_from_slice(&[
            l.entries.start,
            l.entries.len,
            l.bvh_root,
            l.grid_root,
            always + l.always.start,
            l.always.len,
        ]);
    }

    offsets[4] = m.len() as u32;
    let rank = many_ranks(e);
    for (en, rank) in e.entries.iter().zip(rank) {
        push_box(&mut m, &en.bbox);
        let last = e.chains[en.chain.range()].last().copied().unwrap_or(NONE);
        m.extend_from_slice(&[
            en.solid,
            en.volume,
            en.many as u32 | en.chain.len << 1,
            last,
        ]);
        for row in en.transform.lin() {
            push_f32(&mut m, row);
        }
        push_f32(&mut m, &en.transform.disp());
        m.extend_from_slice(&[rank, 0]);
    }

    offsets[5] = m.len() as u32;
    for n in &e.bvh_nodes {
        push_box(&mut m, &n.bbox);
        m.extend_from_slice(&[n.start, n.count]);
    }

    offsets[6] = m.len() as u32;
    for (c, b) in e.bvh_items.iter().zip(&e.bvh_boxes) {
        m.push(*c);
        push_box(&mut m, b);
        m.push(0);
    }

    for (k, n) in [
        (1, SOLID_WORDS * e.solids.len()),
        (2, VOLUME_WORDS * e.volumes.len()),
        (4, ENTRY_WORDS * e.entries.len()),
        (5, BVH_NODE_WORDS * e.bvh_nodes.len()),
    ] {
        let end = if k == 2 { always } else { offsets[k + 1] };
        assert_eq!((end - offsets[k]) as usize, n, "section {k}");
    }
    assert_eq!(
        (offsets[3] as usize) + LEVEL_WORDS * e.levels.len(),
        offsets[4] as usize
    );
    assert_eq!(
        m.len() - offsets[6] as usize,
        BVH_ITEM_WORDS * e.bvh_items.len()
    );

    offsets[7] = u32::try_from(m.len()).map_err(big)?;
    let rshapes = recentred_shapes(e);
    let data_committed = u32::try_from(rshapes.len()).map_err(big)?;
    let data_cap = data_committed
        .checked_add(SLACK_SHAPE_DATA)
        .filter(|&c| c < (1 << 30))
        .ok_or_else(|| Error::Gpu("too much surface data for 30-bit offsets".into()))?;
    m.extend(rshapes.iter().map(|&x| (x as f32).to_bits()));
    m.resize(m.len() + SLACK_SHAPE_DATA as usize, 0);

    offsets[8] = u32::try_from(m.len()).map_err(big)?;
    let code_committed = u32::try_from(e.code.len()).map_err(big)?;
    let code_cap = code_committed
        .checked_add(SLACK_CODE)
        .ok_or_else(|| Error::Gpu("geometry too large for 32-bit indices".into()))?;
    m.extend_from_slice(&e.code);
    m.resize(m.len() + SLACK_CODE as usize, 0);
    // Octree nodes as (first, len) pairs, leaves pointing past the nodes into the items.
    offsets[9] = u32::try_from(m.len()).map_err(big)?;
    let n_nodes = e.grid_nodes.len() as u32;
    for n in &e.grid_nodes {
        let leaf = n.len != GRID_INNER;
        m.extend_from_slice(&[if leaf { n.first + 2 * n_nodes } else { n.first }, n.len]);
    }
    m.extend_from_slice(&e.grid_items);
    u32::try_from(m.len()).map_err(big)?;
    offsets[10] = e.world;
    Ok(Packed {
        words: m,
        offsets,
        slack: SlackState {
            meta_committed,
            meta_cap,
            data_committed,
            data_cap,
            code_committed,
            code_cap,
        },
    })
}

/// What sizes the shader's private arrays: levels of a path (the world's included),
/// open program nodes, BVH nodes to visit.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Sizes {
    pub levels: u32,
    pub code_stack: u32,
    pub bvh_stack: u32,
}

impl Sizes {
    /// The sizes `e` needs.
    pub fn of(e: &Export) -> Sizes {
        Sizes {
            levels: e.path_levels.clamp(1, MAX_LEVELS),
            code_stack: e.max_code_depth.max(4) + 1,
            bvh_stack: e.max_bvh_depth + 2,
        }
    }

    pub fn max(self, o: Sizes) -> Sizes {
        Sizes {
            levels: self.levels.max(o.levels).min(MAX_LEVELS),
            code_stack: self.code_stack.max(o.code_stack),
            bvh_stack: self.bvh_stack.max(o.bvh_stack),
        }
    }
}

impl GpuGeometry {
    /// Upload `e` (a [`talaia::Geometry::export`]). [`Error::Unsupported`] when its paths
    /// are deeper than [`MAX_LEVELS`].
    pub fn new(gpu: &Gpu, e: &Export) -> Result<GpuGeometry> {
        GpuGeometry::with_sizes(gpu, e, Sizes::default())
    }

    /// [`GpuGeometry::new`] with the shader's sizes at least `min` (each is the
    /// geometry's own otherwise): geometries uploaded with the same sizes share one
    /// shader, which the driver compiles once (tens of seconds) and then caches. Larger
    /// sizes cost every ray private memory, so only tests should round them up.
    pub fn with_sizes(gpu: &Gpu, e: &Export, min: Sizes) -> Result<GpuGeometry> {
        if e.path_levels == NONE || e.path_levels > MAX_LEVELS {
            return Err(Error::Unsupported(format!(
                "the geometry nests {} levels deep; the GPU renderer follows {MAX_LEVELS}",
                if e.path_levels == NONE {
                    "too many".to_string()
                } else {
                    e.path_levels.to_string()
                }
            )));
        }
        let packed = pack(e)?;
        let total = packed.words.len().max(1);
        let device = &gpu.device;
        let limits = device.limits();
        let max_bytes = limits
            .max_storage_buffer_binding_size
            .min(limits.max_buffer_size)
            .min(1 << 32);
        let shift = (max_bytes / 4).ilog2().min(30);
        let n_chunks = total.div_ceil(1 << shift).max(1);
        let max_chunks = limits.max_storage_buffers_per_shader_stage as usize - 6;
        if n_chunks > max_chunks {
            return Err(Error::Gpu(format!(
                "the geometry needs {} MB in {} storage buffers of {} MB; the device allows {}",
                total >> 18,
                n_chunks,
                1u64 << (shift - 18),
                max_chunks
            )));
        }
        let invalid = device.push_error_scope(wgpu::ErrorFilter::Validation);
        let oom = device.push_error_scope(wgpu::ErrorFilter::OutOfMemory);
        let mut bytes = 0u64;
        let pool: Vec<wgpu::Buffer> = (0..n_chunks)
            .map(|k| {
                let words = (total - (k << shift)).min(1 << shift).max(1);
                bytes += 4 * words as u64;
                device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("pool"),
                    size: 4 * words as u64,
                    usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                    mapped_at_creation: false,
                })
            })
            .collect();
        let errors = [oom.pop(), invalid.pop()].map(pollster::block_on);
        if let Some(err) = errors.into_iter().flatten().next() {
            return Err(Error::Gpu(format!(
                "the GPU could not hold the geometry ({} MB): {err}",
                bytes >> 20
            )));
        }
        let mut w = PoolWriter::new(gpu, &pool, shift);
        w.extend(&packed.words);
        w.finish()?;
        let storage = |name: &str, data: &[u32]| {
            let data = if data.is_empty() { &[0u32][..] } else { data };
            device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some(name),
                contents: bytemuck::cast_slice(data),
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            })
        };
        let vis_layout = VisLayout::new(e.entries.len());
        let vis = storage("visibility", &vis_layout.everything());
        let no_rays = storage("no rays", &[0; 8]);
        let slots = n_chunks.next_power_of_two().min(max_chunks).max(n_chunks);
        let spare: Vec<wgpu::Buffer> = (n_chunks..slots)
            .map(|_| storage("pool (unused)", &[0]))
            .collect();

        let bindings: String = (0..slots)
            .map(|k| {
                format!(
                    "@group(0) @binding({}) var<storage, read> pool{k}: array<u32>;\n",
                    6 + k
                )
            })
            .collect();
        let body = if slots == 1 {
            "    return pool0[i];".to_string()
        } else {
            let mut b = format!(
                "    let j = i & {}u;\n    switch i >> {shift}u {{\n",
                (1u32 << shift) - 1
            );
            for k in 0..slots - 1 {
                b +=
                    &format!("        case {k}u: {{\n            return pool{k}[j];\n        }}\n");
            }
            b += &format!(
                "        default: {{\n            return pool{}[j];\n        }}\n    }}",
                slots - 1
            );
            b
        };
        let sizes = Sizes::of(e).max(min);
        let source = SHADER
            .replace("{{MAXL}}", &sizes.levels.to_string())
            .replace("{{CODE_STACK}}", &sizes.code_stack.to_string())
            .replace("{{BVH_STACK}}", &sizes.bvh_stack.to_string())
            .replace("{{POOL_BINDINGS}}", &bindings)
            .replace("{{POOL_BODY}}", &body);
        let shader_id = crate::device::shader_hash(&source);
        let pipeline_cache = crate::device::load_pipeline_cache(gpu, shader_id);
        let scope = device.push_error_scope(wgpu::ErrorFilter::Validation);
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("talaia-gpu"),
            source: wgpu::ShaderSource::Wgsl(source.into()),
        });
        let entry = |binding: u32, ty: wgpu::BufferBindingType| wgpu::BindGroupLayoutEntry {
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
        let mut entries = vec![
            entry(0, wgpu::BufferBindingType::Uniform),
            entry(1, ro),
            entry(2, ro),
            entry(3, rw),
            entry(4, rw),
            entry(5, rw),
        ];
        entries.extend((0..slots as u32).map(|k| entry(6 + k, ro)));
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("talaia"),
            entries: &entries,
        });
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("talaia"),
            bind_group_layouts: &[Some(&layout)],
            immediate_size: 0,
        });
        let pipeline = |entry: &str| {
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(entry),
                layout: Some(&pipeline_layout),
                module: &module,
                entry_point: Some(entry),
                compilation_options: Default::default(),
                cache: pipeline_cache.as_ref().map(|(c, _)| c),
            })
        };
        let trace_rays = pipeline("trace_rays");
        let render = pipeline("render");
        let plan = pipeline("plan");
        if let Some(e) = pollster::block_on(scope.pop()) {
            return Err(Error::Gpu(format!(
                "the GPU cannot compile the renderer: {e}"
            )));
        }
        if let Some((cache, path)) = &pipeline_cache {
            crate::device::save_pipeline_cache(cache, path);
        }
        let level_entries_start: Vec<u32> = e.levels.iter().map(|l| l.entries.start).collect();
        let level_bvh_nodes_start: Vec<u32> = e.levels.iter().map(|l| l.bvh_root).collect();
        let level_grid_root: Vec<u32> = e.levels.iter().map(|l| l.grid_root).collect();
        let mut level_bvh_items_start = vec![NONE; e.levels.len()];
        for (li, l) in e.levels.iter().enumerate() {
            if l.bvh_root == NONE {
                continue;
            }
            let end = e.levels[li + 1..]
                .iter()
                .find_map(|nxt| (nxt.bvh_root != NONE).then_some(nxt.bvh_root))
                .unwrap_or(e.bvh_nodes.len() as u32);
            if let Some(min_start) = e.bvh_nodes[l.bvh_root as usize..end as usize]
                .iter()
                .filter(|n| n.count > 0)
                .map(|n| n.start)
                .min()
            {
                level_bvh_items_start[li] = min_start;
            }
        }
        let entry_volume: Vec<u32> = e.entries.iter().map(|en| en.volume).collect();
        let entry_vol_words: &[u32] = if entry_volume.is_empty() {
            &[NONE]
        } else {
            &entry_volume
        };
        let entry_volume_buf = std::sync::Arc::new(device.create_buffer_init(
            &wgpu::util::BufferInitDescriptor {
                label: Some("entry_volume"),
                contents: bytemuck::cast_slice(entry_vol_words),
                usage: wgpu::BufferUsages::STORAGE,
            },
        ));
        Ok(GpuGeometry {
            n_entries: e.entries.len(),
            n_volumes: e.volumes.len(),
            offsets: packed.offsets,
            pool_shift: shift,
            level_entries_start,
            level_bvh_nodes_start,
            level_bvh_items_start,
            level_grid_root,
            slack: std::sync::Mutex::new(packed.slack),
            world_box: std::sync::Mutex::new(e.world_box),
            pool,
            spare,
            vis: std::sync::Mutex::new(std::sync::Arc::new(Vis {
                buffer: vis,
                ghosts: false,
            })),
            no_rays,
            layout,
            trace_rays,
            render,
            plan,
            module,
            pipeline_layout,
            pipeline_cache,
            entry_volume,
            entry_volume_buf,
            entry_last: e
                .entries
                .iter()
                .map(|en| e.chains[en.chain.range()].last().copied().unwrap_or(NONE))
                .collect(),
            levels: e.path_levels,
            bytes,
            eps_abs: 1e-3,
            eps_rel: 1e-6,
            max_steps: 4096,
            max_work: crate::MAX_WORK,
            slice_work: crate::SLICE_WORK,
            tail_work: crate::TAIL_WORK,
            capacity: crate::CAPACITY,
        })
    }

    /// Write a [`talaia::draft::DraftPatch`] into the uploaded pool buffers in place:
    /// no full re-upload and no shader recompile (`llevant` decision 0011).
    pub fn patch(&self, gpu: &Gpu, patch: &talaia::draft::DraftPatch) {
        self.patch_levels(gpu, &patch.levels, patch.restore_grid);
        if let Some(wb) = patch.world_box {
            *self.world_box.lock().expect("world_box") = wb;
        }
    }

    /// Write a [`talaia::draft::SolidPatch`] into the uploaded pool's reserved slack
    /// regions and patch affected solid records, level entries, and BVH nodes in place.
    ///
    /// When `commit` is false (interactive drag), writes at the current committed slack
    /// base so repeated drag steps never consume additional slack. When `commit` is true,
    /// advances the committed high-water marks past the written slice.
    /// Returns [`Error::SlackFull`] if the reserved slack cannot fit the patch.
    pub fn patch_solid(
        &self,
        gpu: &Gpu,
        patch: &talaia::draft::SolidPatch,
        commit: bool,
    ) -> Result<()> {
        // 1. Encode new shapes and recentre quadrics/cones against the affected solids' boxes.
        let mut shape_kind = Vec::with_capacity(patch.shapes.len());
        let mut shape_start = Vec::with_capacity(patch.shapes.len());
        let mut shape_data: Vec<f64> = Vec::new();
        for s in &patch.shapes {
            shape_start.push(shape_data.len() as u32);
            let (kind, data) = talaia::export::shape_data(s);
            shape_data.extend_from_slice(&data);
            shape_kind.push(kind);
        }
        // Compute usage boxes per relative shape index from `patch.solids` and `patch.code`.
        let mut usage = vec![Aabb::EMPTY; patch.shapes.len()];
        for sr in &patch.solids {
            if !sr.bbox.is_finite() || (0..3).any(|i| sr.bbox.hi[i] - sr.bbox.lo[i] > 1e6) {
                continue;
            }
            let slice = &patch.code[sr.code_rel.start as usize..sr.code_rel.end as usize];
            for &w in slice {
                if w & talaia::export::CODE_NODE == 0 {
                    let k = (w & talaia::export::CODE_MASK) as usize;
                    if k < usage.len() {
                        usage[k] = usage[k].union(&sr.bbox);
                    }
                }
            }
        }
        for (s, &kind) in shape_kind.iter().enumerate() {
            if (kind != SHAPE_QUADRIC && kind != SHAPE_CONE) || usage[s].is_empty() {
                continue;
            }
            recentre(&mut shape_data[shape_start[s] as usize..][..13], &usage[s]);
        }

        // 2. Reserve slack slot under lock.
        let (meta_base, data_base, code_base) = {
            let mut sl = self.slack.lock().expect("slack");
            let n_meta = shape_kind.len() as u32;
            let n_data = shape_data.len() as u32;
            let n_code = patch.code.len() as u32;
            if sl.meta_committed + n_meta > sl.meta_cap
                || sl.data_committed + n_data > sl.data_cap
                || sl.code_committed + n_code > sl.code_cap
            {
                return Err(Error::SlackFull);
            }
            let bases = (sl.meta_committed, sl.data_committed, sl.code_committed);
            if commit {
                sl.meta_committed += n_meta;
                sl.data_committed += n_data;
                sl.code_committed += n_code;
            }
            bases
        };

        // 3. Write shape_meta, shape_data, and relocated code into the pool slack.
        if !shape_kind.is_empty() {
            let meta_words: Vec<u32> = shape_kind
                .iter()
                .zip(&shape_start)
                .map(|(&k, &s)| (k << 30) | (data_base + s))
                .collect();
            self.write_pool_words(gpu, self.offsets[0] as usize + meta_base as usize, &meta_words);
        }
        if !shape_data.is_empty() {
            let data_words: Vec<u32> = shape_data.iter().map(|&x| (x as f32).to_bits()).collect();
            self.write_pool_words(gpu, self.offsets[7] as usize + data_base as usize, &data_words);
        }
        if !patch.code.is_empty() {
            let mut code_words = patch.code.clone();
            talaia::expr::offset_shapes(&mut code_words, meta_base as i64)
                .map_err(Error::Gpu)?;
            self.write_pool_words(gpu, self.offsets[8] as usize + code_base as usize, &code_words);
        }

        // 4. Patch updated solid records (9 words each: bbox[6], code_start, code_len, unsup).
        let mut sbuf = Vec::with_capacity(SOLID_WORDS);
        for sr in &patch.solids {
            sbuf.clear();
            push_box(&mut sbuf, &sr.bbox);
            sbuf.push(code_base + sr.code_rel.start);
            sbuf.push(sr.code_rel.end - sr.code_rel.start);
            sbuf.push(sr.unsupported as u32);
            let at = self.offsets[1] as usize + sr.solid as usize * SOLID_WORDS;
            self.write_pool_words(gpu, at, &sbuf);
        }

        // 5. Patch affected level entries, BVH items/nodes, and octree flags.
        self.patch_levels(gpu, &patch.levels, patch.restore_grid);
        if let Some(wb) = patch.world_box {
            *self.world_box.lock().expect("world_box") = wb;
        }
        Ok(())
    }

    fn write_pool_words(&self, gpu: &Gpu, at: usize, words: &[u32]) {
        let mut done = 0;
        while done < words.len() {
            let idx = at + done;
            let chunk = idx >> self.pool_shift;
            let off = idx & ((1usize << self.pool_shift) - 1);
            let n = ((1usize << self.pool_shift) - off).min(words.len() - done);
            gpu.queue.write_buffer(
                &self.pool[chunk],
                4 * off as u64,
                bytemuck::cast_slice(&words[done..done + n]),
            );
            done += n;
        }
    }

    fn patch_levels(
        &self,
        gpu: &Gpu,
        levels: &[talaia::draft::LevelPatch],
        restore_grid: bool,
    ) {
        let mut buf = Vec::with_capacity(24);
        for lp in levels {
            let li = lp.level as usize;
            // 1. Level `grid_root` (word +9 of the level record).
            let grid_root = if restore_grid {
                self.level_grid_root[li]
            } else {
                NONE
            };
            let lvl_grid_at = self.offsets[3] as usize + li * LEVEL_WORDS + 9;
            self.write_pool_words(gpu, lvl_grid_at, &[grid_root]);

            // 2. Affected entries: bbox (+0..6) and transform (+10..22).
            let e_base = self.level_entries_start[li] as usize;
            for &(local_idx, bbox, tf) in &lp.entries {
                let base = self.offsets[4] as usize + (e_base + local_idx as usize) * ENTRY_WORDS;
                buf.clear();
                push_box(&mut buf, &bbox);
                self.write_pool_words(gpu, base, &buf);
                buf.clear();
                for row in tf.lin() {
                    push_f32(&mut buf, row);
                }
                push_f32(&mut buf, &tf.disp());
                self.write_pool_words(gpu, base + 10, &buf);
            }

            // 3. Affected BVH items: bbox (+1..7 of each 8-word item).
            let items_start = self.level_bvh_items_start[li];
            if items_start != NONE {
                for &(item_idx, bbox) in &lp.bvh_items {
                    let base = self.offsets[6] as usize
                        + (items_start as usize + item_idx as usize) * BVH_ITEM_WORDS
                        + 1;
                    buf.clear();
                    push_box(&mut buf, &bbox);
                    self.write_pool_words(gpu, base, &buf);
                }
            }

            // 4. Refitted BVH nodes: bbox (+0..6 of each 8-word node).
            let nodes_start = self.level_bvh_nodes_start[li];
            if nodes_start != NONE {
                for &(node_idx, bbox) in &lp.bvh_nodes {
                    let base = self.offsets[5] as usize
                        + (nodes_start as usize + node_idx as usize) * BVH_NODE_WORDS;
                    buf.clear();
                    push_box(&mut buf, &bbox);
                    self.write_pool_words(gpu, base, &buf);
                }
            }
        }
    }

    /// Rebuild the tracing pipelines with these values of the shader's override
    /// constants (`CACHE_EXITS`, `ENTRY_BOUND`, `EXIT_BOUND`, `USE_OCTREE`, `MAX_LEAVES`,
    /// `MANY_DEEPEST`), for A/B runs in one process.
    pub fn set_constants(&mut self, gpu: &Gpu, constants: &[(&str, f64)]) {
        let cache = self.pipeline_cache.as_ref().map(|(c, _)| c);
        let pipeline = |entry: &str| {
            gpu.device
                .create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                    label: Some(entry),
                    layout: Some(&self.pipeline_layout),
                    module: &self.module,
                    entry_point: Some(entry),
                    compilation_options: wgpu::PipelineCompilationOptions {
                        constants,
                        ..Default::default()
                    },
                    cache,
                })
        };
        self.trace_rays = pipeline("trace_rays");
        self.render = pipeline("render");
        if let Some((cache, path)) = &self.pipeline_cache {
            crate::device::save_pipeline_cache(cache, path);
        }
    }
}

/// Shape data with every quadric (and cone) written about its origin clamped into the
/// box of the solids that use it (in their frame), so that f32 values near them do not
/// cancel. Exact in f64: `f = d'ᵀAd' + (b + 2Aδ)·d' + f(o + δ)` with `d' = p - o - δ`.
/// Simpler than llevant's (which moves the origin along soft axes first): talaia's
/// shapes already live in their solid's frame.
pub fn recentred_shapes(e: &Export) -> Vec<f64> {
    let mut usage = vec![Aabb::EMPTY; e.shape_kind.len()];
    for s in &e.solids {
        if !s.bbox.is_finite() || (0..3).any(|i| s.bbox.hi[i] - s.bbox.lo[i] > 1e6) {
            continue;
        }
        for &w in &e.code[s.code.range()] {
            // Leaves only (nodes and their box words have the top bit set).
            if w & talaia::export::CODE_NODE == 0 {
                let k = (w & talaia::export::CODE_MASK) as usize;
                usage[k] = usage[k].union(&s.bbox);
            }
        }
    }
    let mut data = e.shape_data.clone();
    for (s, &kind) in e.shape_kind.iter().enumerate() {
        if (kind != SHAPE_QUADRIC && kind != SHAPE_CONE) || usage[s].is_empty() {
            continue;
        }
        recentre(&mut data[e.shape_start[s] as usize..][..13], &usage[s]);
    }
    data
}

/// Write the quadric `q` (13 values) about its origin clamped into `u`.
fn recentre(q: &mut [f64], u: &Aabb) {
    let target = [0, 1, 2].map(|i| q[i].clamp(u.lo[i], u.hi[i]));
    let delta = [0, 1, 2].map(|i| target[i] - q[i]);
    let (a, b) = ([q[3], q[4], q[5], q[6], q[7], q[8]], [q[9], q[10], q[11]]);
    // a: [axx, ayy, azz, axy, ayz, azx].
    let ad = [
        a[0] * delta[0] + a[3] * delta[1] + a[5] * delta[2],
        a[3] * delta[0] + a[1] * delta[1] + a[4] * delta[2],
        a[5] * delta[0] + a[4] * delta[1] + a[2] * delta[2],
    ];
    let dot = |u: [f64; 3], v: [f64; 3]| u[0] * v[0] + u[1] * v[1] + u[2] * v[2];
    q[12] += dot(delta, ad) + dot(b, delta);
    for i in 0..3 {
        q[i] = target[i];
        q[9 + i] = b[i] + 2.0 * ad[i];
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn recentring_keeps_the_quadric() {
        // A sphere of radius 2 about (100, 0, 0), written about the origin, used
        // in a box around its centre.
        let mut q = [
            0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 0.0, 0.0, 0.0, -200.0, 0.0, 0.0, 9996.0,
        ];
        let f = |q: &[f64], p: [f64; 3]| {
            let d = [p[0] - q[0], p[1] - q[1], p[2] - q[2]];
            q[3] * d[0] * d[0]
                + q[4] * d[1] * d[1]
                + q[5] * d[2] * d[2]
                + 2.0 * (q[6] * d[0] * d[1] + q[7] * d[1] * d[2] + q[8] * d[2] * d[0])
                + q[9] * d[0]
                + q[10] * d[1]
                + q[11] * d[2]
                + q[12]
        };
        let before = q;
        let u = Aabb {
            lo: [98.0, -2.0, -2.0],
            hi: [102.0, 2.0, 2.0],
        };
        recentre(&mut q, &u);
        assert_eq!(&q[..3], &[98.0, 0.0, 0.0]);
        for p in [[100.0, 2.0, 0.0], [99.0, 0.5, -1.0], [0.0, 0.0, 0.0]] {
            assert!((f(&q, p) - f(&before, p)).abs() < 1e-6, "{p:?}");
        }
    }
}
