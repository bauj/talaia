//! Exact picks on the CPU (llevant `pick.rs`): what is at a pixel of the 3D view (its
//! first visible hit) or at a point of the slice (located). A pick is one **instance**:
//! the full path from the world (design note 2026-11-25).

use talaia::geometry::VolumeKind;
use talaia::vec3::norm;
use talaia::{Aabb, Affine, Camera, Depth, Geometry, Label, Status, Vec3};
use talaia_scene::CompiledHiding;

/// What is at a place, exactly.
#[derive(Clone, Debug, PartialEq)]
pub struct Picked {
    pub label: Label,
    /// The point picked: the hit in 3D, the point of the plane in the slice.
    pub point: Vec3,
    /// Outward unit surface normal at `point` (facing the ray) for 3D hits.
    pub normal: Option<Vec3>,
    /// The instance's box in the world frame (for an inside label).
    pub world_box: Option<Aabb>,
}

impl Picked {
    fn new(g: &Geometry, label: Label, point: Vec3, normal: Option<Vec3>) -> Picked {
        let ep = edit_path_of(&label);
        let world_box = (!ep.is_empty() || label.status == Status::Inside)
            .then(|| instance_box(g, &ep))
            .flatten();
        Picked {
            label,
            point,
            normal,
            world_box,
        }
    }

    /// Full placement path from the world to the instance being inspected or edited:
    /// `label.path` when `Status::Inside`, or `label.path + label.involved[0]` when
    /// `Status::Overlap` (so clicking an overlap targets the overlapping daughter, not
    /// its mother envelope).
    pub fn edit_path(&self) -> Vec<u32> {
        edit_path_of(&self.label)
    }

    /// The volume holding the point, when inside one (or the first overlapping daughter
    /// when `Status::Overlap`, so overlapping volumes can still be highlighted, hidden
    /// and inspected).
    pub fn volume(&self, g: &Geometry) -> Option<u32> {
        self.volumes(g).into_iter().next()
    }

    /// Every volume involved at this pick: the single volume when `Status::Inside`, or
    /// every distinct overlapping daughter volume when `Status::Overlap`.
    pub fn volumes(&self, g: &Geometry) -> Vec<u32> {
        if let Some(v) = self.label.volume(g) {
            return vec![v];
        }
        let mut out = Vec::new();
        if self.label.status == Status::Overlap {
            for p in &self.label.involved {
                if let Some(&pl) = p.last() {
                    let v = g.placements[pl as usize].volume;
                    if !out.contains(&v) {
                        out.push(v);
                    }
                }
            }
        }
        out
    }
}

fn edit_path_of(label: &Label) -> Vec<u32> {
    if label.status == Status::Overlap
        && let Some(first) = label.involved.first()
    {
        let mut full = label.path.clone();
        full.extend_from_slice(first);
        return full;
    }
    label.path.clone()
}

/// The first visible hit through pixel `(i, j)` of `camera`, with what the 3D view
/// shows: `None` over the background.
pub fn pick_pixel(
    g: &Geometry,
    camera: &Camera,
    hiding: &CompiledHiding,
    i: usize,
    j: usize,
) -> Option<Picked> {
    if i >= camera.width || j >= camera.height {
        return None;
    }
    let hits = hiding.with_visibility(g, |vis| g.pixel_hits(camera, &[(i, j)], vis)).ok()?;
    let label = hits.label(0)?.clone();
    let point = camera.point(i, j, hits.t[0]);
    let n = hits.normal[0];
    let normal = (norm(n) > 0.5).then_some(n);
    Some(Picked::new(g, label, point, normal))
}

/// What is at `p` (a point of the slice) down to `depth`.
pub fn pick_point(g: &Geometry, p: Vec3, depth: Depth) -> Picked {
    let l = g.locate_point(p);
    let label = match depth {
        Depth::All => l,
        Depth::Level(n) => l.at_level(g, n),
    };
    Picked::new(g, label, p, None)
}

/// World → local of the instance at `path`.
pub fn world_to_local(g: &Geometry, path: &[u32]) -> Affine {
    let mut t = Affine::IDENTITY;
    for &p in path {
        t = g.placements[p as usize].transform.compose(&t);
    }
    t
}

/// The box of the instance at `path` in the world frame: its solid bounded where it is
/// placed, within the boxes of what holds it.
pub fn instance_box(g: &Geometry, path: &[u32]) -> Option<Aabb> {
    let mut t = Affine::IDENTITY;
    let mut clip = Aabb::INFINITE;
    let mut b = g.placed_volume_box(g.world, &t, &clip).global;
    for &p in path {
        if !matches!(g.volumes[parent_volume(g, p)].kind, VolumeKind::Assembly) {
            clip = b;
        }
        let pl = &g.placements[p as usize];
        t = pl.transform.compose(&t);
        b = g.placed_volume_box(pl.volume, &t, &clip).global;
    }
    (!b.is_empty() && b.is_finite()).then_some(b)
}

/// The volume that holds placement `p` (its mother): found from the placement ranges.
fn parent_volume(g: &Geometry, p: u32) -> usize {
    g.volumes
        .iter()
        .position(|v| v.placements.contains(&p))
        .unwrap_or(g.world as usize)
}

/// How many placements in the whole geometry place volume `v`.
pub fn placements_of(g: &Geometry, v: u32) -> usize {
    g.placements.iter().filter(|p| p.volume == v).count()
}

#[cfg(test)]
mod tests {
    use super::*;
    use talaia::testkit;

    #[test]
    fn a_located_point_is_inside_its_instance_box() {
        for seed in 0..30 {
            let g = testkit::scene(seed);
            for p in testkit::points(&g, seed, 200) {
                let pk = pick_point(&g, p, Depth::All);
                if pk.label.status != Status::Inside {
                    continue;
                }
                let bx = pk.world_box.expect("an inside instance has a box");
                assert!(
                    (0..3).all(|i| bx.lo[i] - 1e-6 <= p[i] && p[i] <= bx.hi[i] + 1e-6),
                    "seed {seed}: {p:?} outside {bx:?} of {:?}",
                    pk.label
                );
            }
        }
    }
}
