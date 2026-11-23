//! What a view shows, as the shader reads it (`shader/visibility.wgsl`): per entry, its
//! volume's own material drawn outside and inside the set X an `in` rule names, whether
//! entering it enters X, and whether it is worth entering in either state; then the level
//! shown and whether problems show.

use talaia::Geometry;
use talaia::export::Export;
use wgpu::util::DeviceExt;

use crate::{Error, Gpu, GpuGeometry, NONE, Result};

/// Bit arrays per entry, as `VIS_ARRAYS` in the shader.
const ARRAYS: usize = 5;
const DRAWN_OUT: usize = 0;
const DRAWN_IN: usize = 1;
const ENTERS_X: usize = 2;
const WORTH_OUT: usize = 3;
const WORTH_IN: usize = 4;

/// Where the parts of the visibility buffer start.
pub(crate) struct VisLayout {
    /// Words per bit array.
    pub words: usize,
}

impl VisLayout {
    pub fn new(n_entries: usize) -> VisLayout {
        VisLayout {
            words: n_entries.div_ceil(32).max(1),
        }
    }

    /// Where the flags start (`P.vis_flags`).
    pub fn flags(&self) -> usize {
        ARRAYS * self.words
    }

    /// Every entry drawn and worth entering, every level, problems shown.
    pub fn everything(&self) -> Vec<u32> {
        let mut v = vec![u32::MAX; self.flags()];
        v[ENTERS_X * self.words..(ENTERS_X + 1) * self.words].fill(0);
        v.extend([NONE, 1]);
        v
    }
}

/// A visibility uploaded (one buffer per [`GpuGeometry::set_visibility`]).
pub(crate) struct Vis {
    pub buffer: wgpu::Buffer,
}

/// Why a visibility cannot be drawn on the GPU.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Unsupported(pub String);

/// A visibility in the shader's terms, built on the CPU from volumes and placements only.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct GpuVisibility {
    /// Per entry: [`ARRAYS`] bit arrays.
    drawn_out: Vec<bool>,
    drawn_in: Vec<bool>,
    enters_x: Vec<bool>,
    pub level: Option<u32>,
    pub problems: bool,
}

impl GpuVisibility {
    /// `vis` for the GPU, or why it cannot be: a filter on paths (`instances`,
    /// `problems_of`) is not expressed by volumes and placements.
    pub fn new(
        g: &Geometry,
        e: &Export,
        vis: &talaia::Visibility<'_>,
    ) -> std::result::Result<GpuVisibility, Unsupported> {
        if vis.instances.is_some() {
            return Err(Unsupported(
                "a rule on paths (in, isolate) is not drawn on the GPU yet".into(),
            ));
        }
        if vis.drawn.len() != g.volumes.len() {
            return Err(Unsupported(format!(
                "visibility has {} volume flags for a geometry of {} volumes",
                vis.drawn.len(),
                g.volumes.len()
            )));
        }
        let drawn: Vec<bool> = e
            .entries
            .iter()
            .map(|en| vis.drawn[en.volume as usize])
            .collect();
        Ok(GpuVisibility {
            drawn_in: drawn.clone(),
            drawn_out: drawn,
            enters_x: vec![false; e.entries.len()],
            level: vis.level,
            problems: vis.problems,
        })
    }

    /// Whether something drawn may lie in each entry (its volume's own material, or
    /// below it), in either state of X, from the export's levels.
    fn worth(&self, e: &Export) -> (Vec<bool>, Vec<bool>) {
        let n = e.entries.len();
        // Per entry and state: 0 unknown, 1 in progress (a cycle: worth it), 2 no, 3 yes.
        let mut memo = vec![[0u8; 2]; n];
        fn go(
            v: &GpuVisibility,
            e: &Export,
            k: usize,
            inside: bool,
            depth: u32,
            memo: &mut [[u8; 2]],
        ) -> bool {
            let inside = inside || v.enters_x[k];
            let s = inside as usize;
            match memo[k][s] {
                1 | 3 => return true,
                2 => return false,
                _ => {}
            }
            // Below the level shown nothing is seen, but the entry itself may be at it.
            let drawn = if inside {
                v.drawn_in[k]
            } else {
                v.drawn_out[k]
            };
            if drawn || v.level.is_some() || depth > 64 {
                memo[k][s] = 3;
                return true;
            }
            memo[k][s] = 1;
            let lvl = e.volumes[e.entries[k].volume as usize].level;
            let mut any = false;
            if lvl != NONE {
                let r = e.levels[lvl as usize].entries.range();
                any = r.into_iter().any(|c| go(v, e, c, inside, depth + 1, memo));
            }
            memo[k][s] = if any { 3 } else { 2 };
            any
        }
        let mut out = vec![false; n];
        let mut inn = vec![false; n];
        for k in 0..n {
            out[k] = go(self, e, k, false, 0, &mut memo);
            inn[k] = go(self, e, k, true, 0, &mut memo);
        }
        (out, inn)
    }

    /// The buffer's words.
    fn words(&self, e: &Export) -> Vec<u32> {
        let layout = VisLayout::new(e.entries.len());
        let (worth_out, worth_in) = self.worth(e);
        let mut w = vec![0u32; layout.flags()];
        for (a, bits) in [
            (DRAWN_OUT, &self.drawn_out),
            (DRAWN_IN, &self.drawn_in),
            (ENTERS_X, &self.enters_x),
            (WORTH_OUT, &worth_out),
            (WORTH_IN, &worth_in),
        ] {
            for (k, &b) in bits.iter().enumerate() {
                if b {
                    w[a * layout.words + k / 32] |= 1 << (k % 32);
                }
            }
        }
        w.extend([self.level.unwrap_or(NONE), self.problems as u32]);
        w
    }
}

impl GpuGeometry {
    /// Draw `vis` from now on (jobs made before keep the visibility they were made
    /// with). `e` is the export this geometry was uploaded from.
    pub fn set_visibility(&self, gpu: &Gpu, e: &Export, vis: &GpuVisibility) -> Result<()> {
        if e.entries.len() != self.n_entries || e.volumes.len() != self.n_volumes {
            return Err(Error::Invalid("visibility of another geometry".into()));
        }
        let buffer = gpu
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("visibility"),
                contents: bytemuck::cast_slice(&vis.words(e)),
                usage: wgpu::BufferUsages::STORAGE,
            });
        *self.vis.lock().expect("visibility lock") = std::sync::Arc::new(Vis { buffer });
        Ok(())
    }

    pub(crate) fn current_vis(&self) -> std::sync::Arc<Vis> {
        self.vis.lock().expect("visibility lock").clone()
    }

    /// Where the visibility's flags start (`P.vis_flags`).
    pub(crate) fn vis_flags(&self) -> u32 {
        VisLayout::new(self.n_entries).flags() as u32
    }
}
