//! What the shader writes per ray (`write_hit`) and its decoding.

use std::collections::HashMap;

use talaia::hit::{Ghost, Hits, NO_HIT, NO_VOLUME};
use talaia::trace::NO_SURFACE;
use talaia::{Label, Status as CpuStatus};

use crate::{GpuGeometry, NONE};

/// Words per hit, as in the shader.
pub const HIT_WORDS: usize = 8;

/// Words per ghost record (`count`, `volume`, `t`, octahedral snorm16 normal), appended
/// after the hits when ghosts are active.
pub const GHOST_WORDS: usize = 4;

/// How a GPU ray ended.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Status {
    /// In a drawn volume's own material.
    Inside,
    /// At an unsupported solid (problems shown).
    Problem,
    /// Nothing drawn before the ray's end.
    Miss,
    /// Gave up after `max_steps` steps or `max_work` program words (drawn grey).
    Steps,
    /// Deeper than the shader's levels.
    TooDeep,
}

/// One ray's hit.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Hit {
    pub t: f32,
    pub status: Status,
    /// The export entry it is in (its volume and last placement), or a problem's
    /// unsupported daughter; [`NONE`] for none.
    pub entry: u32,
    /// The shape crossed into it ([`NONE`]: none, the ray started in it or entered
    /// through a box face or a cut).
    pub surface: u32,
    /// Levels of its path (the world's included).
    pub levels: u32,
    /// Placements of its path, as [`Label::path`] counts them.
    pub path_len: u32,
    pub steps: u32,
    /// Unit normal in the world frame, facing the ray (zero without a surface).
    pub normal: [f32; 3],
}

pub(crate) fn decode(w: &[u32]) -> Hit {
    let st = w[3] & 0xff;
    Hit {
        t: f32::from_bits(w[0]),
        status: match st {
            0 => Status::Inside,
            2 => Status::Problem,
            3 => Status::Miss,
            4 => Status::Steps,
            _ => Status::TooDeep,
        },
        entry: w[1],
        surface: w[2],
        levels: (w[3] >> 8) & 0xff,
        path_len: w[7],
        steps: w[3] >> 16,
        normal: [w[4], w[5], w[6]].map(f32::from_bits),
    }
}

pub(crate) fn decode_all(words: &[u32], n: usize) -> Vec<Hit> {
    words[..HIT_WORDS * n]
        .chunks_exact(HIT_WORDS)
        .map(decode)
        .collect()
}

/// Unpack a unit vector from octahedral snorm16 (as `write_ghost` packs it).
pub fn unpack_normal(w: u32) -> [f32; 3] {
    let snorm = |u: u16| (i16::from_ne_bytes(u.to_ne_bytes()) as f32 / 32767.0).clamp(-1.0, 1.0);
    let x = snorm((w & 0xffff) as u16);
    let y = snorm((w >> 16) as u16);
    let z = 1.0 - x.abs() - y.abs();
    let (nx, ny) = if z < 0.0 {
        (
            (1.0 - y.abs()) * if x >= 0.0 { 1.0 } else { -1.0 },
            (1.0 - x.abs()) * if y >= 0.0 { 1.0 } else { -1.0 },
        )
    } else {
        (x, y)
    };
    let len = (nx * nx + ny * ny + z * z).sqrt();
    if len > 0.0 {
        [nx / len, ny / len, z / len]
    } else {
        [0.0; 3]
    }
}

/// Pack a unit vector as octahedral snorm16 (matching `write_ghost` in WGSL).
pub fn pack_normal(n: [f32; 3]) -> u32 {
    let sum = (n[0].abs() + n[1].abs() + n[2].abs()).max(1e-20);
    let (mut x, mut y, z) = (n[0] / sum, n[1] / sum, n[2] / sum);
    if z < 0.0 {
        let ox = (1.0 - y.abs()) * if x >= 0.0 { 1.0 } else { -1.0 };
        let oy = (1.0 - x.abs()) * if y >= 0.0 { 1.0 } else { -1.0 };
        x = ox;
        y = oy;
    }
    let to_snorm = |v: f32| (v.clamp(-1.0, 1.0) * 32767.0).round() as i16 as u16;
    u32::from(to_snorm(x)) | (u32::from(to_snorm(y)) << 16)
}

/// Decode one [`GHOST_WORDS`] ghost record.
pub fn ghost_from_words(w: &[u32]) -> Ghost {
    let count = w[0];
    if count == 0 || w[1] == NONE {
        return Ghost::default();
    }
    let n = unpack_normal(w[3]);
    Ghost {
        count,
        volume: w[1],
        t: f32::from_bits(w[2]) as f64,
        normal: n.map(f64::from),
    }
}

/// Encode one [`Ghost`] into [`GHOST_WORDS`] words for the GPU display G-buffer.
pub fn ghost_to_words(g: &Ghost) -> [u32; GHOST_WORDS] {
    if g.count == 0 || g.volume == NO_VOLUME {
        return [0, NONE, f32::INFINITY.to_bits(), 0];
    }
    let n = g.normal.map(|x| x as f32);
    [g.count, g.volume, (g.t as f32).to_bits(), pack_normal(n)]
}

pub(crate) fn decode_ghosts(words: &[u32], n: usize) -> Vec<Ghost> {
    words[..GHOST_WORDS * n]
        .chunks_exact(GHOST_WORDS)
        .map(ghost_from_words)
        .collect()
}

/// A traced camera image: one hit per pixel, rows from the top.
#[derive(Clone, Debug)]
pub struct Frame {
    pub width: usize,
    pub height: usize,
    pub hits: Vec<Hit>,
    /// Per pixel, ghost boundaries crossed before the hit; empty when no ghosts.
    pub ghosts: Vec<Ghost>,
    /// GPU time from the first submission to the end, seconds.
    pub gpu_seconds: f64,
}

impl GpuGeometry {
    /// The volume of `h`'s entry (`None` without one).
    pub fn hit_volume(&self, h: &Hit) -> Option<u32> {
        (h.entry != NONE).then(|| self.entry_volume[h.entry as usize])
    }

    /// GPU storage buffer mapping each export entry index to its logical volume index,
    /// for zero-copy display resolve passes sharing this [`crate::Gpu`]'s device.
    pub fn entry_volume_buffer(&self) -> std::sync::Arc<wgpu::Buffer> {
        self.entry_volume_buf.clone()
    }

    /// The last placement of `h`'s path (`None` for none).
    pub fn hit_placement(&self, h: &Hit) -> Option<u32> {
        (h.entry != NONE).then(|| self.entry_last[h.entry as usize])
    }

    /// `hits` as the CPU's [`Hits`], for `talaia-render` to draw.
    ///
    /// The GPU does not keep paths, only each hit's last placement and its path's
    /// length, which is what colouring reads ([`Label::volume`], the path's length for
    /// depth). So each label's `path` has the right length and ends at the right
    /// placement, **but the placements before the last are that one repeated**: do not
    /// show these paths or walk them. Problems become [`CpuStatus::Unsupported`] with an
    /// empty path; rays that gave up, and paths too deep, [`CpuStatus::TooDeep`] (both
    /// drawn as problems).
    pub fn to_hits(&self, hits: &[Hit]) -> Hits {
        self.to_hits_with_ghosts(hits, Vec::new())
    }

    /// Like [`GpuGeometry::to_hits`], attaching `ghosts`.
    pub fn to_hits_with_ghosts(&self, hits: &[Hit], ghosts: Vec<Ghost>) -> Hits {
        let n = hits.len();
        let mut out = Hits {
            t: vec![f64::INFINITY; n],
            ids: vec![NO_HIT; n],
            surface: vec![NO_SURFACE; n],
            normal: vec![[0.0; 3]; n],
            labels: Vec::new(),
            ghosts,
        };
        let mut ids: HashMap<(u8, u32, u32), u32> = HashMap::new();
        for (k, h) in hits.iter().enumerate() {
            let (status, path) = match h.status {
                Status::Miss => continue,
                Status::Inside => {
                    let Some(p) = self.hit_placement(h) else {
                        continue;
                    };
                    (CpuStatus::Inside, vec![p; h.path_len.max(1) as usize])
                }
                Status::Problem => (CpuStatus::Unsupported, Vec::new()),
                Status::Steps | Status::TooDeep => (CpuStatus::TooDeep, Vec::new()),
            };
            let key = (status as u8, h.entry, h.path_len);
            let id = *ids.entry(key).or_insert_with(|| {
                out.labels.push(Label {
                    status,
                    path,
                    involved: Vec::new(),
                });
                out.labels.len() as u32 - 1
            });
            out.ids[k] = id;
            out.t[k] = h.t as f64;
            out.surface[k] = if h.surface == NONE {
                NO_SURFACE
            } else {
                h.surface
            };
            out.normal[k] = h.normal.map(f64::from);
        }
        out
    }
}
