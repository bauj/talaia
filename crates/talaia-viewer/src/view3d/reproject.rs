//! The hits shown, moved to the camera wanted now (`shaders/reproject.wgsl`), ported
//! from llevant `view3d/reproject.rs`: while the camera moves, the 3D view shades the
//! hits it has as seen from where the camera is, every frame, instead of waiting for a
//! new trace to land.

use talaia::Camera;
use wgpu::util::DeviceExt;

use super::passes::{G_WORDS, GHOST_WORDS, storage_buf};

/// A camera as the display shaders take it (`reproject.wgsl` and `resolve.wgsl`).
#[repr(C)]
#[derive(Clone, Copy, Debug, bytemuck::Pod, bytemuck::Zeroable)]
pub struct Cam {
    pub eye: [f32; 4],
    pub fwd: [f32; 4],
    pub right: [f32; 4],
    pub up: [f32; 4],
}

impl Cam {
    pub fn new(c: &Camera) -> Cam {
        let [f, r, u] = c.basis();
        let v4 = |v: [f64; 3], w: f64| [v[0] as f32, v[1] as f32, v[2] as f32, w as f32];
        Cam {
            eye: v4(c.eye, c.reach),
            fwd: v4(f, (0.5 * c.fov_deg.to_radians()).tan()),
            right: v4(r, c.ortho.map_or(0.0, |h| 0.5 * h)),
            up: v4(u, 0.0),
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy, Debug, bytemuck::Pod, bytemuck::Zeroable)]
struct Uniform {
    size: [u32; 4],
    a: Cam,
    b: Cam,
}

/// Pipelines and scratch buffers for GPU camera reprojection of one image size.
pub struct Reprojector {
    layout: wgpu::BindGroupLayout,
    clear: wgpu::ComputePipeline,
    scatter_depth: wgpu::ComputePipeline,
    scatter_owner: wgpu::ComputePipeline,
    gather: wgpu::ComputePipeline,
    depth: wgpu::Buffer,
    owner: wgpu::Buffer,
    /// The reprojected G-buffer, laid out as the input G-buffer (`G_WORDS` per pixel, plus
    /// `GHOST_WORDS` per pixel when ghosts are active).
    pub out: wgpu::Buffer,
    size: (u32, u32, bool),
}

impl Reprojector {
    pub fn new(device: &wgpu::Device) -> Reprojector {
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("reproject.wgsl"),
            source: wgpu::ShaderSource::Wgsl(include_str!("shaders/reproject.wgsl").into()),
        });
        let entry = |binding, ty| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::Buffer {
                ty,
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        };
        let rw = wgpu::BufferBindingType::Storage { read_only: false };
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("reproject"),
            entries: &[
                entry(0, wgpu::BufferBindingType::Uniform),
                entry(1, wgpu::BufferBindingType::Storage { read_only: true }),
                entry(2, rw),
                entry(3, rw),
                entry(4, rw),
            ],
        });
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("reproject"),
            bind_group_layouts: &[Some(&layout)],
            immediate_size: 0,
        });
        let pipeline = |name: &str| {
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(name),
                layout: Some(&pipeline_layout),
                module: &module,
                entry_point: Some(name),
                compilation_options: Default::default(),
                cache: None,
            })
        };
        Reprojector {
            clear: pipeline("clear"),
            scatter_depth: pipeline("scatter_depth"),
            scatter_owner: pipeline("scatter_owner"),
            gather: pipeline("gather"),
            layout,
            depth: storage_buf(device, "reproject depth", 1),
            owner: storage_buf(device, "reproject owner", 1),
            out: storage_buf(device, "reprojected gbuf", G_WORDS),
            size: (0, 0, false),
        }
    }

    /// Record moving `gbuf` (`width × height` hits of camera `from`) to camera `to` into
    /// [`Reprojector::out`].
    #[allow(clippy::too_many_arguments)]
    pub fn encode(
        &mut self,
        device: &wgpu::Device,
        enc: &mut wgpu::CommandEncoder,
        gbuf: &wgpu::Buffer,
        width: u32,
        height: u32,
        ghosts: bool,
        from: &Camera,
        to: &Camera,
    ) {
        let n = (width * height) as usize;
        if self.size != (width, height, ghosts) {
            self.depth = storage_buf(device, "reproject depth", n);
            self.owner = storage_buf(device, "reproject owner", n);
            let words_per = G_WORDS + if ghosts { GHOST_WORDS } else { 0 };
            self.out = storage_buf(device, "reprojected gbuf", words_per * n);
            self.size = (width, height, ghosts);
        }
        let u = Uniform {
            size: [width, height, ghosts as u32, 0],
            a: Cam::new(from),
            b: Cam::new(to),
        };
        let uniform = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("reproject"),
            contents: bytemuck::bytes_of(&u),
            usage: wgpu::BufferUsages::UNIFORM,
        });
        let buffers = [&uniform, gbuf, &self.depth, &self.owner, &self.out];
        let entries: Vec<wgpu::BindGroupEntry> = buffers
            .iter()
            .enumerate()
            .map(|(i, b)| wgpu::BindGroupEntry {
                binding: i as u32,
                resource: b.as_entire_binding(),
            })
            .collect();
        let bind = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("reproject"),
            layout: &self.layout,
            entries: &entries,
        });
        let mut pass = enc.begin_compute_pass(&Default::default());
        pass.set_bind_group(0, &bind, &[]);
        for p in [
            &self.clear,
            &self.scatter_depth,
            &self.scatter_owner,
            &self.gather,
        ] {
            pass.set_pipeline(p);
            pass.dispatch_workgroups(width.div_ceil(8), height.div_ceil(8), 1);
        }
    }
}
