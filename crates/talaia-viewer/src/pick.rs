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
    let mut label = hits.label(0)?.clone();
    if label.status == Status::Overlap && label.involved.len() > 1 {
        let base = &label.path;
        let mut full = Vec::new();
        label.involved.sort_by_key(|rel| {
            full.clear();
            full.extend_from_slice(base);
            full.extend_from_slice(rel);
            !hiding.is_path_visible(g, &full)
        });
    }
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

    #[test]
    fn pick_pixel_prefers_visible_overlapping_daughter_over_hidden_or_ghost() {
        use talaia::geometry::{Builder, Placement, Volume};
        use talaia::solid::Solid;
        use talaia_scene::{Hiding, Rule};

        let mut b = Builder::new();
        let air = b.add_material("G4_AIR");
        let iron = b.add_material("Iron");
        let s_world = b.add_solid("World", &Solid::Box { dx: 200.0, dy: 200.0, dz: 200.0 });
        let s_blk = b.add_solid("Block", &Solid::Box { dx: 40.0, dy: 40.0, dz: 40.0 });
        let v_first = b.add_volume(Volume {
            name: "First".into(),
            kind: VolumeKind::Solid { solid: s_blk, material: iron },
            placements: 0..0,
        });
        let v_second = b.add_volume(Volume {
            name: "Second".into(),
            kind: VolumeKind::Solid { solid: s_blk, material: iron },
            placements: 0..0,
        });
        let r = b.add_placements([
            Placement { name: "First_0".into(), copy_number: 0, volume: v_first, transform: Affine::IDENTITY, many: false },
            Placement { name: "Second_0".into(), copy_number: 0, volume: v_second, transform: Affine::IDENTITY, many: false },
        ]);
        let v_world = b.add_volume(Volume {
            name: "World".into(),
            kind: VolumeKind::Solid { solid: s_world, material: air },
            placements: r,
        });
        let g = b.build(v_world).unwrap();
        let cam = Camera::fit(&g.solids[s_blk as usize].bbox, [-0.6, -0.7, 0.4], 32, 32);

        // Hide First -> clicking center picks Second as primary volume.
        let mut h = Hiding::default();
        h.hide.push(Rule::Volumes(vec!["First".into()]));
        let ch = h.compile(&g).unwrap();
        let pk = pick_pixel(&g, &cam, &ch, 16, 16).expect("hit");
        assert_eq!(pk.volume(&g), Some(v_second));

        // Ghost First -> clicking center picks Second as primary volume.
        let mut hg = Hiding::default();
        hg.ghost.push(Rule::Volumes(vec!["First".into()]));
        let chg = hg.compile(&g).unwrap();
        let pkg = pick_pixel(&g, &cam, &chg, 16, 16).expect("hit");
        assert_eq!(pkg.volume(&g), Some(v_second));
    }
}
