//! Live editing drafts and "make unique along this path" (design.md §8.2, §8.3;
//! `docs/superpowers/specs/2026-12-26-placement-editing-design.md`).
//!
//! - [`PlacementDraft`] holds a mutable copy of a [`Geometry`] and moves or rotates one
//!   placement in place, refitting only the affected mothers' BVHs and disabling their
//!   octrees. Each step returns a cumulative [`DraftPatch`] that `talaia-gpu` writes
//!   directly into the uploaded pool buffers without re-uploading or recompiling shaders.
//! - [`Geometry::make_unique_along`] clones the minimal chain of shared mother volumes
//!   along a placement path so editing the target placement affects only that single
//!   physical instance.

use std::collections::HashSet;
use std::sync::OnceLock;

use crate::bbox::Aabb;
use crate::geometry::{Geometry, Volume, VolumeKind};
use crate::locate::{GridMode, Level};
use crate::transform::Affine;

const NONE: u32 = u32::MAX;

/// Updates to one [`Level`] in a [`DraftPatch`].
#[derive(Clone, Debug)]
pub struct LevelPatch {
    /// Index into `Geometry::search.levels` (and `Export::levels`).
    pub level: u32,
    /// `(local_entry_idx, new_bbox, new_composed_transform)` for every entry whose chain
    /// contains the moved placement.
    pub entries: Vec<(u32, Aabb, Affine)>,
    /// `(bvh_item_idx, new_bbox)` for every finite affected entry in the level's BVH.
    pub bvh_items: Vec<(u32, Aabb)>,
    /// `(bvh_node_idx, new_bbox)` for every BVH node in the level whose box changed.
    pub bvh_nodes: Vec<(u32, Aabb)>,
}

/// Cumulative GPU-ready patch emitted by [`PlacementDraft::set`] and
/// [`PlacementDraft::revert`].
#[derive(Clone, Debug)]
pub struct DraftPatch {
    pub levels: Vec<LevelPatch>,
    /// When true, restore each touched level's original GPU octree instead of disabling it.
    pub restore_grid: bool,
    /// Updated world box when the world is an assembly and level 0 was touched.
    pub world_box: Option<Aabb>,
}

struct AffectedEntry {
    level: u32,
    entry: u32,
    solid: u32,
    /// Index in `level.bvh.items` if this entry is in the BVH (finite & non-empty).
    bvh_item: Option<u32>,
}

/// Live-drag draft moving or rotating one placement in place.
pub struct PlacementDraft {
    geom: Geometry,
    placement: u32,
    original: Affine,
    affected: Vec<AffectedEntry>,
    /// Distinct touched level indices, sorted ascending.
    levels: Vec<u32>,
    assembly_world: bool,
}

impl PlacementDraft {
    /// Begin a live draft moving placement `placement` in `g`.
    pub fn begin(g: &Geometry, placement: u32) -> PlacementDraft {
        let mut geom = g.clone();
        // `Geometry::clone` preserves `ids`, which stays valid for placement moves.
        let original = geom.placements[placement as usize].transform;
        let mut affected = Vec::new();
        let mut levels = Vec::new();

        for (li, lvl) in geom.search.levels.iter().enumerate() {
            let mut touched = false;
            // Map local entry index -> index in `lvl.bvh.items` lazily if touched.
            let mut bvh_pos: Option<Vec<u32>> = None;
            for (ei, e) in lvl.entries.iter().enumerate() {
                if !lvl.chain(e).contains(&placement) {
                    continue;
                }
                touched = true;
                let pos = bvh_pos.get_or_insert_with(|| {
                    let mut m = vec![NONE; lvl.entries.len()];
                    for (bi, &item) in lvl.bvh.items.iter().enumerate() {
                        m[item as usize] = bi as u32;
                    }
                    m
                });
                let bvh_item = (pos[ei] != NONE).then_some(pos[ei]);
                affected.push(AffectedEntry {
                    level: li as u32,
                    entry: ei as u32,
                    solid: e.solid,
                    bvh_item,
                });
            }
            if touched {
                levels.push(li as u32);
            }
        }

        // Disable CPU octrees on every touched level so queries stay exact via BVH.
        for &li in &levels {
            geom.search.levels[li as usize].grid = None;
        }

        let assembly_world = matches!(geom.volumes[geom.world as usize].kind, VolumeKind::Assembly)
            && geom
                .search
                .level_index(geom.world)
                .is_some_and(|wl| levels.contains(&wl));

        PlacementDraft {
            geom,
            placement,
            original,
            affected,
            levels,
            assembly_world,
        }
    }

    pub fn placement(&self) -> u32 {
        self.placement
    }

    pub fn original(&self) -> Affine {
        self.original
    }

    pub fn geometry(&self) -> &Geometry {
        &self.geom
    }

    pub fn into_geometry(self) -> Geometry {
        self.geom
    }

    /// Move the placement to `transform`, refit affected BVHs, and emit a cumulative
    /// [`DraftPatch`].
    pub fn set(&mut self, transform: Affine) -> DraftPatch {
        self.geom.placements[self.placement as usize].transform = transform;

        let mut level_patches: Vec<LevelPatch> = self
            .levels
            .iter()
            .map(|&level| LevelPatch {
                level,
                entries: Vec::new(),
                bvh_items: Vec::new(),
                bvh_nodes: Vec::new(),
            })
            .collect();

        for a in &self.affected {
            let lp_idx = self
                .levels
                .binary_search(&a.level)
                .expect("affected level in levels");
            let lvl = &mut self.geom.search.levels[a.level as usize];
            let e = lvl.entries[a.entry as usize];
            let mut to_local = Affine::IDENTITY;
            for &p in lvl.chain(&e) {
                to_local = self.geom.placements[p as usize].transform.compose(&to_local);
            }
            let solid_box = self.geom.solids[a.solid as usize].bbox;
            let new_box = solid_box.transformed(&to_local.inverse());
            lvl.boxes[a.entry as usize] = new_box;
            level_patches[lp_idx]
                .entries
                .push((a.entry, new_box, to_local));
            if let Some(bi) = a.bvh_item {
                lvl.bvh.boxes[bi as usize] = new_box;
                level_patches[lp_idx].bvh_items.push((bi, new_box));
            }
        }

        for lp in &mut level_patches {
            let lvl = &mut self.geom.search.levels[lp.level as usize];
            if lvl.bvh.nodes.is_empty() {
                continue;
            }
            lvl.bvh.refit();
            lp.bvh_nodes.reserve(lvl.bvh.nodes.len());
            for (ni, node) in lvl.bvh.nodes.iter().enumerate() {
                lp.bvh_nodes.push((ni as u32, node.bbox));
            }
        }

        let world_box = if self.assembly_world {
            let wl = self.geom.search.level_index(self.geom.world).unwrap();
            let mut b = Aabb::EMPTY;
            for bx in &self.geom.search.levels[wl as usize].boxes {
                b = b.union(bx);
            }
            Some(b)
        } else {
            None
        };

        DraftPatch {
            levels: level_patches,
            restore_grid: false,
            world_box,
        }
    }

    /// Revert to the original transform and request GPU octree restoration.
    pub fn revert(&mut self) -> DraftPatch {
        let mut patch = self.set(self.original);
        patch.restore_grid = true;
        patch
    }
}

/// Result of [`Geometry::make_unique_along`].
#[derive(Clone, Debug)]
pub struct MakeUnique {
    pub geometry: Geometry,
    /// Updated placement path pointing to the same physical instance, now unique.
    pub new_path: Vec<u32>,
    /// `(original_volume_name, cloned_volume_name)` for each cloned volume.
    pub cloned: Vec<(String, String)>,
}

fn fresh_unique_name(used: &mut HashSet<String>, base: &str) -> String {
    let mut n = 1u32;
    loop {
        let candidate = format!("{base}_u{n}");
        if used.insert(candidate.clone()) {
            return candidate;
        }
        n += 1;
    }
}

impl Geometry {
    /// Clone the minimal chain of shared mother volumes along `path` so that the final
    /// placement `*path.last()` belongs to a mother placed once (and not sharing its
    /// placement range with another volume).
    ///
    /// Returns `Ok(None)` if editing the final placement already affects only 1 instance.
    pub fn make_unique_along(&self, path: &[u32]) -> Result<Option<MakeUnique>, String> {
        let Some(&target_p) = path.last() else {
            return Err("cannot make the world volume unique".into());
        };
        if self.placement_instance_count(target_p) <= 1 {
            return Ok(None);
        }

        // Validate path and collect mother chain:
        // `mothers[i]` is the mother volume containing `path[i]`.
        let mut mothers = Vec::with_capacity(path.len());
        let mut cur = self.world;
        for &p in path {
            let r = &self.volumes[cur as usize].placements;
            if !(r.start <= p && p < r.end) {
                return Err(format!("placement {p} is not a daughter of volume {cur}"));
            }
            mothers.push(cur);
            cur = self.placements[p as usize].volume;
        }

        // Check whether a volume shares its `placements` range with any other volume
        // (division cells).
        let shares_range = |g: &Geometry, v: u32| -> bool {
            let r = &g.volumes[v as usize].placements;
            if r.is_empty() {
                return false;
            }
            g.volumes
                .iter()
                .enumerate()
                .any(|(i, vol)| i as u32 != v && vol.placements == *r)
        };

        // Find the lowest index `top` in `1..path.len()` where `mothers[top]` needs to be
        // cloned (placed > 1 time), while `mothers[top - 1]` is placed once.
        // If `mothers.last()` itself is placed once (only shared via division-cell range),
        // `top = path.len()` and we only decouple its placement range.
        let mut top = path.len();
        for i in (1..path.len()).rev() {
            if self.instance_count(mothers[i]) > 1 {
                top = i;
            } else {
                break;
            }
        }

        let mut geom = self.clone();
        geom.ids = OnceLock::new();
        let mut used_names: HashSet<String> =
            geom.volumes.iter().map(|v| v.name.clone()).collect();
        let mut new_path = path.to_vec();
        let mut cloned = Vec::new();
        let mut new_volumes: Vec<u32> = Vec::new();

        // Anchor volume whose placement range is edited in place (always placed once).
        let anchor_idx = top - 1;
        let anchor_vol = mothers[anchor_idx];
        let mut decoupled_anchor = false;
        if shares_range(&geom, anchor_vol) {
            // Give `anchor_vol` its own independent copy of its placements so editing it
            // does not affect sibling division cells.
            let old_r = geom.volumes[anchor_vol as usize].placements.clone();
            let offset = new_path[anchor_idx] - old_r.start;
            let new_start = geom.placements.len() as u32;
            let copied: Vec<_> = geom.placements[old_r.start as usize..old_r.end as usize].to_vec();
            let new_end = new_start + copied.len() as u32;
            geom.placements.extend(copied);
            geom.volumes[anchor_vol as usize].placements = new_start..new_end;
            new_path[anchor_idx] = new_start + offset;
            decoupled_anchor = true;
        }

        // Clone `mothers[top .. path.len()]` top-down.
        for i in top..path.len() {
            let orig_v = mothers[i];
            let orig_name = geom.volumes[orig_v as usize].name.clone();
            let new_name = fresh_unique_name(&mut used_names, &orig_name);
            let old_r = geom.volumes[orig_v as usize].placements.clone();
            let offset = new_path[i] - old_r.start;
            let new_start = geom.placements.len() as u32;
            let copied: Vec<_> = geom.placements[old_r.start as usize..old_r.end as usize].to_vec();
            let new_end = new_start + copied.len() as u32;
            geom.placements.extend(copied);

            let new_v = geom.volumes.len() as u32;
            geom.volumes.push(Volume {
                name: new_name.clone(),
                kind: geom.volumes[orig_v as usize].kind.clone(),
                placements: new_start..new_end,
            });
            geom.search.of_volume.push(NONE);

            // Repoint the parent placement along `new_path` to the cloned volume.
            geom.placements[new_path[i - 1] as usize].volume = new_v;
            new_path[i] = new_start + offset;
            cloned.push((orig_name, new_name));
            new_volumes.push(new_v);
        }

        // Build `Level` for each newly cloned non-assembly volume.
        for &nv in &new_volumes {
            if !matches!(geom.volumes[nv as usize].kind, VolumeKind::Assembly) {
                let lvl = Level::build(&geom, nv, GridMode::Auto);
                let li = geom.search.levels.len() as u32;
                geom.search.levels.push(lvl);
                geom.search.of_volume[nv as usize] = li;
            }
        }

        // Rebuild the level of the nearest non-assembly ancestor at or above `anchor_vol`.
        let mut anc_idx = anchor_idx;
        while anc_idx > 0
            && matches!(
                geom.volumes[mothers[anc_idx] as usize].kind,
                VolumeKind::Assembly
            )
        {
            anc_idx -= 1;
        }
        let anc_v = mothers[anc_idx];
        let rebuilt = Level::build(&geom, anc_v, GridMode::Auto);
        if decoupled_anchor && anc_v == anchor_vol {
            // `anchor_vol` previously shared a level with other division cells; give it
            // its own level so the other cells keep theirs untouched.
            let li = geom.search.levels.len() as u32;
            geom.search.levels.push(rebuilt);
            geom.search.of_volume[anc_v as usize] = li;
        } else {
            let li = geom.search.of_volume[anc_v as usize];
            debug_assert_ne!(li, NONE);
            geom.search.levels[li as usize] = rebuilt;
        }

        Ok(Some(MakeUnique {
            geometry: geom,
            new_path,
            cloned,
        }))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::geometry::{Builder, Placement};
    use crate::reference::{self, Depth};
    use crate::solid::Solid;
    use crate::testkit::{self, Rng};
    use crate::trace::Line;
    use crate::transform::euler_xyz_matrix;

    #[test]
    fn euler_round_trips_and_preserves_origin() {
        let cases = [
            [0.0, 0.0, 0.0],
            [30.0, -45.0, 60.0],
            [-120.0, 15.0, 170.0],
            [25.0, 90.0, 0.0],
            [-40.0, -90.0, 0.0],
        ];
        for deg in cases {
            let tf = Affine::IDENTITY
                .with_mother_translation([12.5, -34.0, 56.25])
                .with_xyz_euler_deg(deg);
            let orig = tf.local_to_parent_origin();
            assert!((orig[0] - 12.5).abs() < 1e-12);
            assert!((orig[1] + 34.0).abs() < 1e-12);
            assert!((orig[2] - 56.25).abs() < 1e-12);
            let got = tf.to_xyz_euler_deg();
            let m1 = euler_xyz_matrix(deg);
            let m2 = euler_xyz_matrix(got);
            for i in 0..3 {
                for j in 0..3 {
                    assert!(
                        (m1[i][j] - m2[i][j]).abs() < 1e-11,
                        "deg={deg:?} got={got:?}"
                    );
                }
            }
        }
    }

    #[test]
    fn draft_matches_fresh_build_and_reverts_on_random_scenes() {
        for seed in 0..15u64 {
            let mut g = testkit::scene(seed);
            g.set_grid_mode(GridMode::Always);
            if g.placements.is_empty() {
                continue;
            }
            let mut rng = Rng(seed.wrapping_mul(0x9e3779b97f4a7c15) ^ 0x12345);
            let p = rng.below(g.placements.len()) as u32;
            let orig_tf = g.placements[p as usize].transform;
            let orig_pos = orig_tf.local_to_parent_origin();
            let new_tf = orig_tf
                .with_mother_translation([
                    orig_pos[0] + rng.f(-15.0, 15.0),
                    orig_pos[1] + rng.f(-15.0, 15.0),
                    orig_pos[2] + rng.f(-15.0, 15.0),
                ])
                .rotate_around_axis([0.3, -0.7, 0.6], 0.45);

            // Sample points and lines in the world box.
            let wb = g.bounds();
            let pts = testkit::points(&g, seed + 100, 400);
            let lines: Vec<Line> = (0..60)
                .map(|_| {
                    let a = [
                        rng.f(wb.lo[0], wb.hi[0]),
                        rng.f(wb.lo[1], wb.hi[1]),
                        rng.f(wb.lo[2], wb.hi[2]),
                    ];
                    let b = [
                        rng.f(wb.lo[0], wb.hi[0]),
                        rng.f(wb.lo[1], wb.hi[1]),
                        rng.f(wb.lo[2], wb.hi[2]),
                    ];
                    Line::between(a, b)
                })
                .collect();

            // Fresh reference geometry with `new_tf`.
            let mut fresh = g.clone();
            fresh.placements[p as usize].transform = new_tf;
            fresh.set_grid_mode(GridMode::Auto);

            let mut draft = PlacementDraft::begin(&g, p);
            let patch = draft.set(new_tf);
            assert!(
                !patch.levels.is_empty() || g.placement_instance_count(p) == 0,
                "seed={seed} p={p}"
            );

            // Fast locate on draft == brute-force locate on fresh.
            let draft_loc = draft.geometry().locate(&pts);
            for (i, &pt) in pts.iter().enumerate() {
                let bf = reference::locate(&fresh, pt);
                assert_eq!(
                    draft_loc.label(i),
                    &bf,
                    "seed={seed} p={p} point {i} mismatch"
                );
            }

            // Fast trace on draft agrees with brute-force locate at segment midpoints.
            let draft_tr = draft.geometry().trace_to(&lines, Depth::All).unwrap();
            for (i, line) in lines.iter().enumerate() {
                for seg in draft_tr.line(i) {
                    let mid = line.at(0.5 * (seg.t0 + seg.t1));
                    let expected = reference::locate(&fresh, mid);
                    if expected.status != reference::Status::OnSurface {
                        assert_eq!(seg.label, expected, "seed={seed} line {i}");
                    }
                }
            }

            // Revert matches original brute force.
            let rev = draft.revert();
            assert!(rev.restore_grid);
            let rev_loc = draft.geometry().locate(&pts);
            for (i, &pt) in pts.iter().enumerate() {
                let bf = reference::locate(&g, pt);
                assert_eq!(rev_loc.label(i), &bf, "seed={seed} revert point {i}");
            }
        }
    }

    #[test]
    fn make_unique_clones_only_target_instance_and_moves_it_alone() {
        // World -> 2 copies of Module (at x = -50 and x = +50) -> 1 Crystal at x = 0.
        let mut b = Builder::new();
        let air = b.add_material("Air");
        let lead = b.add_material("Lead");
        let s_world = b.add_solid(
            "WorldBox",
            &Solid::Box {
                dx: 200.0,
                dy: 100.0,
                dz: 100.0,
            },
        );
        let s_mod = b.add_solid(
            "ModBox",
            &Solid::Box {
                dx: 40.0,
                dy: 40.0,
                dz: 40.0,
            },
        );
        let s_crys = b.add_solid(
            "CrysBox",
            &Solid::Box {
                dx: 10.0,
                dy: 10.0,
                dz: 10.0,
            },
        );

        let v_crys = b.add_volume(Volume {
            name: "Crystal".into(),
            kind: VolumeKind::Solid {
                solid: s_crys,
                material: lead,
            },
            placements: 0..0,
        });
        let r_mod = b.add_placements([Placement {
            name: "Crys_0".into(),
            copy_number: 0,
            volume: v_crys,
            transform: Affine::IDENTITY,
            many: false,
        }]);
        let p_crys = r_mod.start;
        let v_mod = b.add_volume(Volume {
            name: "Module".into(),
            kind: VolumeKind::Solid {
                solid: s_mod,
                material: air,
            },
            placements: r_mod,
        });
        let r_world = b.add_placements([
            Placement {
                name: "Mod_0".into(),
                copy_number: 0,
                volume: v_mod,
                transform: Affine::IDENTITY.with_mother_translation([-50.0, 0.0, 0.0]),
                many: false,
            },
            Placement {
                name: "Mod_1".into(),
                copy_number: 1,
                volume: v_mod,
                transform: Affine::IDENTITY.with_mother_translation([50.0, 0.0, 0.0]),
                many: false,
            },
        ]);
        let p_m0 = r_world.start;
        let p_m1 = r_world.start + 1;
        let v_world = b.add_volume(Volume {
            name: "World".into(),
            kind: VolumeKind::Solid {
                solid: s_world,
                material: air,
            },
            placements: r_world,
        });
        let g = b.build(v_world).unwrap();

        assert_eq!(g.placement_instance_count(p_crys), 2);
        assert_eq!(g.placement_instance_count(p_m0), 1);

        // Make Mod_1's Crystal unique.
        let mu = g.make_unique_along(&[p_m1, p_crys]).unwrap().unwrap();
        assert_eq!(mu.cloned, vec![("Module".into(), "Module_u1".into())]);
        let g2 = mu.geometry;
        let new_p_crys = *mu.new_path.last().unwrap();
        assert_eq!(g2.placement_instance_count(new_p_crys), 1);
        assert_eq!(g2.placement_instance_count(p_crys), 1);

        // Before moving, both crystals are still at x = -50 and x = +50.
        assert_eq!(reference::locate(&g2, [-50.0, 0.0, 0.0]).volume(&g2), Some(v_crys));
        assert_eq!(reference::locate(&g2, [50.0, 0.0, 0.0]).volume(&g2), Some(v_crys));

        // Move ONLY the cloned crystal by +20 mm in Y.
        let mut draft = PlacementDraft::begin(&g2, new_p_crys);
        draft.set(Affine::IDENTITY.with_mother_translation([0.0, 20.0, 0.0]));
        let g3 = draft.into_geometry();

        // Left crystal untouched at (-50, 0, 0); right crystal moved to (50, 20, 0).
        assert_eq!(reference::locate(&g3, [-50.0, 0.0, 0.0]).volume(&g3), Some(v_crys));
        assert_eq!(reference::locate(&g3, [-50.0, 20.0, 0.0]).volume(&g3), Some(v_mod));
        assert_ne!(reference::locate(&g3, [50.0, 0.0, 0.0]).volume(&g3), Some(v_crys));
        assert_eq!(reference::locate(&g3, [50.0, 20.0, 0.0]).volume(&g3), Some(v_crys));
    }
}
