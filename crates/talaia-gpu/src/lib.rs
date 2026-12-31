//! GPU renderer for talaia geometries: first hits of camera rays (3D views), in a wgpu
//! compute shader, after llevant-gpu (design.md, sections 7.2 and 9 "GPU";
//! docs/superpowers/specs/2026-11-23-gpu-port-design.md).
//!
//! Approximate by design: f32 throughout, and steps of `eps` past each crossing, so a
//! pixel may be wrong at an edge or in a sliver thinner than `eps`. Exact answers come
//! from the CPU engine, which tests this one ray by ray. The renderer reads
//! [`talaia::export::Export`], never GDML or ROOT.
//!
//! Overlaps are not detected: the lowest-numbered ONLY daughter holding a point wins,
//! else the MANY one whose subtree reaches deepest, a stand-in for the CPU's rule 4
//! (design.md, section 6; `MANY_DEEPEST`).
//! Unsupported solids stop a ray where their box is entered, as a problem.

mod device;
mod hits;
mod job;
mod pack;
mod visibility;

pub use device::*;
pub use hits::*;
pub use job::*;
pub use pack::Sizes;
pub use visibility::{GpuVisibility, InstanceRules, Unsupported};

pub use talaia::export::NONE;

// The export format this renderer reads; update the packing (and the shaders) to a new
// version before changing this number.
const _: () = assert!(
    talaia::export::EXPORT_VERSION == 1,
    "talaia-gpu reads export format 1"
);

/// Deepest path (in levels, the world's included) the shader follows; deeper geometries
/// are traced on the CPU (design: "Depth"). A geometry's shader keeps per-level state for
/// its own levels only.
pub const MAX_LEVELS: u32 = 32;

/// Planes and regions of a camera's cut the renderer takes at most
/// ([`talaia::Cutaway`]).
pub const MAX_CUT_PLANES: usize = 16;
pub const MAX_CUT_REGIONS: usize = 8;

/// Default [`GpuGeometry::max_work`] (llevant's).
pub const MAX_WORK: u32 = 1 << 16;

/// Default [`GpuGeometry::slice_work`] (llevant's, decision 0005).
pub const SLICE_WORK: u32 = 256;

/// Default [`GpuGeometry::tail_work`].
pub const TAIL_WORK: u32 = 64 * SLICE_WORK;

/// Default [`GpuGeometry::capacity`].
pub const CAPACITY: u32 = 1 << 17;

/// Words of a paused ray's state, as in the shader.
pub const STATE_WORDS: usize = 17;

/// What went wrong on the GPU side.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Error {
    /// The device, the upload or a dispatch failed.
    Gpu(String),
    /// The request cannot be traced on the GPU (it should be on the CPU).
    Unsupported(String),
    /// A bad argument.
    Invalid(String),
    /// Reserved pool slack for live solid patching is full; caller should re-upload.
    SlackFull,
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Error::Gpu(m) | Error::Unsupported(m) | Error::Invalid(m) => f.write_str(m),
            Error::SlackFull => f.write_str("GPU solid-edit slack is full"),
        }
    }
}

impl std::error::Error for Error {}

pub type Result<T> = std::result::Result<T, Error>;

/// A geometry on the GPU, ready to render.
pub struct GpuGeometry {
    pub(crate) n_entries: usize,
    pub(crate) n_volumes: usize,
    /// Where each part of the pool starts (`Params`, in its order).
    pub(crate) offsets: [u32; 11],
    pub(crate) pool_shift: u32,
    pub(crate) level_entries_start: Vec<u32>,
    pub(crate) level_bvh_nodes_start: Vec<u32>,
    pub(crate) level_bvh_items_start: Vec<u32>,
    pub(crate) level_grid_root: Vec<u32>,
    pub(crate) slack: std::sync::Mutex<pack::SlackState>,
    pub(crate) world_box: std::sync::Mutex<talaia::Aabb>,
    pub(crate) pool: Vec<wgpu::Buffer>,
    /// A word bound to each pool binding the geometry leaves unused.
    pub(crate) spare: Vec<wgpu::Buffer>,
    /// The current visibility: a new one per [`GpuGeometry::set_visibility`], so a job
    /// keeps the one it was made with.
    pub(crate) vis: std::sync::Mutex<std::sync::Arc<visibility::Vis>>,
    /// Bound as the rays when rendering (the camera makes them).
    pub(crate) no_rays: wgpu::Buffer,
    pub(crate) layout: wgpu::BindGroupLayout,
    pub(crate) trace_rays: wgpu::ComputePipeline,
    pub(crate) render: wgpu::ComputePipeline,
    /// Sizes each slice of a [`Job`].
    pub(crate) plan: wgpu::ComputePipeline,
    /// Kept to rebuild the pipelines ([`GpuGeometry::set_constants`]).
    pub(crate) module: wgpu::ShaderModule,
    pub(crate) pipeline_layout: wgpu::PipelineLayout,
    pub(crate) pipeline_cache: Option<(wgpu::PipelineCache, std::path::PathBuf)>,
    /// The export's per-entry data the decoding needs: volume, last placement and the
    /// length of each entry's chain.
    pub(crate) entry_volume: Vec<u32>,
    /// GPU-side copy of [`Self::entry_volume`] for zero-copy display resolve passes.
    pub(crate) entry_volume_buf: std::sync::Arc<wgpu::Buffer>,
    pub(crate) entry_last: Vec<u32>,
    /// Levels a path goes through at most (the world's included).
    pub levels: u32,
    /// Bytes uploaded.
    pub bytes: u64,
    /// Steps past each crossing: `eps_abs + eps_rel · t` (mm).
    pub eps_abs: f32,
    pub eps_rel: f32,
    /// Locate steps before a ray gives up.
    pub max_steps: u32,
    /// Program words a ray may walk before it gives up ([`Status::Steps`]).
    pub max_work: u32,
    /// Program words each ray walks in one slice of a [`Job`] before it pauses.
    pub slice_work: u32,
    /// Most words each ray walks in one slice when few rays are in flight.
    pub tail_work: u32,
    /// Rays in flight at most in a [`Job`] (rounded up to a multiple of 64).
    pub capacity: u32,
}

#[cfg(test)]
mod tests {
    use crate::pack::round_out;

    #[test]
    fn outward_rounding() {
        let x = 0.1f64;
        assert!((round_out(x, true) as f64) <= x);
        assert!((round_out(x, false) as f64) >= x);
        assert_eq!(round_out(f64::INFINITY, false), 1e30);
        assert_eq!(round_out(f64::NEG_INFINITY, true), -1e30);
        assert_eq!(round_out(1.0, true), 1.0);
    }
}
