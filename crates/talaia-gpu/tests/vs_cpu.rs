//! The GPU against the CPU, ray by ray, on random scenes (design: "Testing"). Skipped
//! without a GPU adapter; `WGPU_ADAPTER_NAME=llvmpipe` runs it on Mesa's software one.

use std::sync::OnceLock;

use talaia::testkit::{Rng, points, scene};
use talaia::{Geometry, GridMode, Line, Status as CpuStatus, Visibility};
use talaia_gpu::{Gpu, GpuGeometry, GpuVisibility, Hit, Sizes, Status};

fn gpu() -> Option<&'static Gpu> {
    static GPU: OnceLock<Option<Gpu>> = OnceLock::new();
    GPU.get_or_init(|| match Gpu::new() {
        Ok(g) => {
            eprintln!("GPU tests on {} ({:?})", g.info.name, g.info.backend);
            Some(g)
        }
        Err(e) => {
            eprintln!("GPU tests skipped: {e}");
            None
        }
    })
    .as_ref()
}

/// Rays from outside the scene towards its points.
fn rays(g: &Geometry, seed: u64, n: usize) -> Vec<Line> {
    let mut r = Rng(seed.wrapping_mul(0x2545f4914f6cdd1d) | 1);
    points(g, seed ^ 0x55, n)
        .into_iter()
        .map(|p| {
            let d = loop {
                let v = [0, 1, 2].map(|_| r.f(-1.0, 1.0));
                let l = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
                if l > 0.1 && l <= 1.0 {
                    break v.map(|x| x / l);
                }
            };
            let o = [0, 1, 2].map(|i| p[i] - 60.0 * d[i]);
            Line::new(o, d, 0.0, 200.0)
        })
        .collect()
}

#[derive(Default, Debug)]
struct Tally {
    rays: usize,
    /// Left out: the CPU's hit is an overlap, or its path holds a MANY placement.
    excluded: usize,
    same: usize,
    /// Same hit with its normal more than ~8° off.
    normals_off: usize,
    differ: Vec<String>,
}

fn compare(g: &Geometry, gg: &GpuGeometry, rays: &[Line], vis: &Visibility<'_>, t: &mut Tally) {
    let cpu = g.first_hits(rays, vis).expect("CPU first hits");
    let gpu_hits: Vec<Hit> = gg.trace_rays(gpu().unwrap(), rays).expect("GPU trace");
    for (k, h) in gpu_hits.iter().enumerate() {
        t.rays += 1;
        let label = cpu.label(k);
        if let Some(l) = label {
            let many = l.path.iter().any(|&p| g.placements[p as usize].many)
                || l.involved
                    .iter()
                    .flatten()
                    .any(|&p| g.placements[p as usize].many);
            if l.status == CpuStatus::Overlap || many {
                t.excluded += 1;
                continue;
            }
        }
        let same = match (label, h.status) {
            (None, Status::Miss) => true,
            (Some(l), Status::Inside) => {
                l.status == CpuStatus::Inside
                    && l.path.last().copied() == gg.hit_placement(h)
                    && l.path.len() as u32 == h.path_len
                    && (cpu.t[k] - h.t as f64).abs() < 1e-2 + 1e-5 * cpu.t[k].abs()
            }
            (Some(l), Status::Problem) => l.status == CpuStatus::Unsupported,
            _ => false,
        };
        if same {
            t.same += 1;
            let n = cpu.normal[k];
            let m = h.normal.map(f64::from);
            let dot: f64 = (0..3).map(|i| n[i] * m[i]).sum();
            let has = |v: [f64; 3]| v != [0.0; 3];
            if (has(n) || has(m)) && dot < 0.99 {
                t.normals_off += 1;
            }
        } else if t.differ.len() < 12 {
            t.differ.push(format!(
                "ray {k} {:?}: CPU {:?} t {:.4}, GPU {:?} t {:.4} placement {:?} len {}",
                rays[k],
                label.map(|l| (l.status, l.path.clone())),
                cpu.t[k],
                h.status,
                h.t,
                gg.hit_placement(h),
                h.path_len
            ));
        }
    }
}

fn check(t: &Tally, what: &str) {
    let compared = t.rays - t.excluded;
    eprintln!(
        "{what}: {} rays, {} excluded, {} of {compared} the same, {} normals off",
        t.rays, t.excluded, t.same, t.normals_off
    );
    for d in &t.differ {
        eprintln!("  {d}");
    }
    assert!(compared > t.rays / 2, "too many excluded");
    assert!(
        t.same as f64 >= 0.995 * compared as f64,
        "{what}: {} of {compared} the same",
        t.same
    );
    assert!(
        t.normals_off as f64 <= 0.005 * t.same as f64,
        "{what}: {} normals off",
        t.normals_off
    );
}

const SCENES: u64 = 30;

/// Sizes every test's shader has at least, so that all tests share it.
const SHARED: Sizes = Sizes {
    levels: 8,
    code_stack: 8,
    bvh_stack: 16,
};

fn run(mode: GridMode, what: &str, vis_of: impl Fn(&Geometry) -> Visibility<'static>) {
    let Some(gpu) = gpu() else { return };
    let mut t = Tally::default();
    let scenes: Vec<Geometry> = (0..SCENES)
        .map(|seed| {
            let mut g = scene(seed);
            g.set_grid_mode(mode);
            g
        })
        .collect();
    // One shader for every scene: compiled once (tens of seconds), then cached.
    let sizes = scenes
        .iter()
        .map(|g| Sizes::of(&g.export()))
        .fold(SHARED, Sizes::max);
    for (seed, g) in scenes.iter().enumerate() {
        let (g, seed) = (g, seed as u64);
        let e = g.export();
        let gg = GpuGeometry::with_sizes(gpu, &e, sizes).expect("upload");
        let vis = vis_of(g);
        gg.set_visibility(
            gpu,
            &e,
            &GpuVisibility::new(g, &e, &vis).expect("visibility"),
        )
        .expect("set visibility");
        compare(g, &gg, &rays(g, seed, 400), &vis, &mut t);
    }
    check(&t, what);
}

/// Rules a test draws instances by: `(hide, isolate)` as rule texts, the isolated rule
/// taken as `in R`, as `talaia render` does.
type RuleTexts = (Vec<String>, Option<String>);

/// As [`run`], with instances drawn by rules (`--hide`, `--isolate`) and maybe a level
/// shown: the CPU through its instance filter, the GPU through per-entry bits.
fn run_rules(what: &str, level: Option<u32>, rules_of: impl Fn(&Geometry, u64) -> RuleTexts) {
    use talaia_gpu::InstanceRules;
    use talaia_scene::Rule;
    let Some(gpu) = gpu() else { return };
    let mut t = Tally::default();
    let scenes: Vec<Geometry> = (0..SCENES).map(scene).collect();
    let sizes = scenes
        .iter()
        .map(|g| Sizes::of(&g.export()))
        .fold(SHARED, Sizes::max);
    for (seed, g) in scenes.iter().enumerate() {
        let (hide, isolate) = rules_of(g, seed as u64);
        let compile = |text: &str| -> talaia_scene::rule::Matcher {
            let r: Rule = text.parse().expect("rule");
            r.compile(g).expect("compile")
        };
        let hide: Vec<_> = hide.iter().map(|r| compile(r)).collect();
        let only = isolate.map(|r| compile(&format!("in ({r})")));
        let filter = |path: &[u32]| {
            !hide.iter().any(|m| m.selects_path(g, path))
                && only.as_ref().is_none_or(|m| m.selects_path(g, path))
        };
        let mut vis = Visibility::all(g);
        vis.level = level;
        vis.instances = Some(&filter);
        let e = g.export();
        let gg = GpuGeometry::with_sizes(gpu, &e, sizes).expect("upload");
        let rules = InstanceRules {
            hide: &hide,
            only: only.as_ref(),
        };
        gg.set_visibility(
            gpu,
            &e,
            &GpuVisibility::with_rules(g, &e, &vis, &rules).expect("visibility"),
        )
        .expect("set visibility");
        compare(g, &gg, &rays(g, seed as u64, 400), &vis, &mut t);
    }
    check(&t, what);
}

/// A volume of `g` (not the world) picked by `seed`.
fn some_volume(g: &Geometry, seed: u64) -> String {
    let names: Vec<&str> = g
        .volumes
        .iter()
        .enumerate()
        .filter(|&(i, _)| i as u32 != g.world)
        .map(|(_, v)| v.name.as_str())
        .collect();
    names[(seed as usize * 7 + 3) % names.len()].to_string()
}

#[test]
fn random_scenes_isolated() {
    run_rules("isolated", None, |g, seed| {
        (vec![], Some(format!("lv {}", some_volume(g, seed))))
    });
}

#[test]
fn random_scenes_hiding_subtrees() {
    run_rules("in hidden", None, |g, seed| {
        (
            vec![
                format!("in lv {}", some_volume(g, seed)),
                format!("lv {}", some_volume(g, seed + 1)),
            ],
            None,
        )
    });
}

#[test]
fn random_scenes_isolated_at_a_level() {
    run_rules("isolated, level 1", Some(1), |g, seed| {
        (vec![], Some(format!("lv {}", some_volume(g, seed))))
    });
}

#[test]
fn random_scenes_every_volume() {
    run(GridMode::Off, "BVH, all", Visibility::all);
}

#[test]
fn random_scenes_with_octrees() {
    run(GridMode::Always, "octrees, all", Visibility::all);
}

#[test]
fn random_scenes_solid_volumes_only() {
    // Half the volumes hidden, so rays step through hidden ones.
    run(GridMode::Off, "BVH, half hidden", |g| {
        let mut v = Visibility::all(g);
        for (i, d) in v.drawn.iter_mut().enumerate() {
            if i % 2 == 1 {
                *d = false;
            }
        }
        v
    });
}

/// A wall 0.2 mm thick around a core, seen from 150 m at a slant: the GPU steps past
/// each crossing by a length that grows with t, so t must be counted from where the ray
/// enters the world's box, not from the eye, or the rays step through the wall into the
/// core.
#[test]
fn thin_wall_seen_from_far() {
    use talaia::geometry::{Builder, Placement, Volume, VolumeKind};
    use talaia::solid::Solid;
    use talaia::{Affine, Camera, Cutaway};
    let Some(gpu) = gpu() else { return };
    let mut b = Builder::new();
    b.add_material("m");
    let cube = |b: &mut Builder, name: &str, h: f64| {
        b.add_solid(
            name,
            &Solid::Box {
                dx: h,
                dy: h,
                dz: h,
            },
        )
    };
    let (s_world, s_wall, s_core) = (
        cube(&mut b, "world", 2000.0),
        cube(&mut b, "wall", 500.0),
        cube(&mut b, "core", 499.8),
    );
    let vol = |b: &mut Builder, name: &str, solid: u32, pl: Vec<Placement>| {
        let placements = b.add_placements(pl);
        b.add_volume(Volume {
            name: name.into(),
            kind: VolumeKind::Solid { solid, material: 0 },
            placements,
        })
    };
    let placed = |volume: u32| Placement {
        name: format!("p{volume}"),
        copy_number: 0,
        volume,
        transform: Affine::IDENTITY,
        many: false,
    };
    let core = vol(&mut b, "core", s_core, vec![]);
    let wall = vol(&mut b, "wall", s_wall, vec![placed(core)]);
    let world = vol(&mut b, "world", s_world, vec![placed(wall)]);
    let g = b.build(world).unwrap();
    let mut vis = Visibility::all(&g);
    vis.drawn[g.world as usize] = false;

    let d = [1.0f64, 0.35, -0.25];
    let l = (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt();
    let cam = Camera {
        eye: d.map(|x| -150_000.0 * x / l),
        target: [0.0; 3],
        up: [0.0, 0.0, 1.0],
        fov_deg: 0.6,
        width: 64,
        height: 64,
        reach: 300_000.0,
        cut: Cutaway::none(),
        ortho: None,
    };
    let cpu = g.render(&cam, &vis).expect("CPU render");
    let e = g.export();
    let gg = GpuGeometry::new(gpu, &e).expect("upload");
    gg.set_visibility(gpu, &e, &GpuVisibility::new(&g, &e, &vis).expect("vis"))
        .expect("set visibility");
    let frame = gg.render(gpu, &cam).expect("GPU render");
    let (mut walls, mut wrong) = (0, 0);
    for (k, h) in frame.hits.iter().enumerate() {
        let cpu_volume = cpu.label(k).and_then(|l| l.volume(&g));
        if cpu_volume == Some(wall) {
            walls += 1;
            if gg.hit_volume(h) != Some(wall) {
                wrong += 1;
            }
        }
    }
    eprintln!("thin wall: {walls} pixels on the wall, {wrong} not on the GPU");
    assert!(walls > 1000, "the wall fills the view");
    assert_eq!(wrong, 0, "the GPU stepped through the wall");
}

/// Two MANY boxes over the same space, the first defined empty, the second holding a
/// visible box: the CPU takes the deepest path (rule 4), and so does the GPU's choice of
/// the MANY daughter whose subtree reaches deepest; the first defined (rule 3) would
/// see nothing.
#[test]
fn many_choice_takes_the_deeper_subtree() {
    use talaia::geometry::{Builder, Placement, Volume, VolumeKind};
    use talaia::solid::Solid;
    use talaia::{Affine, Line};
    let Some(gpu) = gpu() else { return };
    let mut b = Builder::new();
    b.add_material("m");
    let cube = |b: &mut Builder, name: &str, h: f64| {
        b.add_solid(
            name,
            &Solid::Box {
                dx: h,
                dy: h,
                dz: h,
            },
        )
    };
    let (s_world, s_many, s_inner) = (
        cube(&mut b, "world", 100.0),
        cube(&mut b, "many", 50.0),
        cube(&mut b, "inner", 20.0),
    );
    let vol = |b: &mut Builder, name: &str, solid: u32, pl: Vec<Placement>| {
        let placements = b.add_placements(pl);
        b.add_volume(Volume {
            name: name.into(),
            kind: VolumeKind::Solid { solid, material: 0 },
            placements,
        })
    };
    let placed = |volume: u32, many: bool| Placement {
        name: format!("p{volume}"),
        copy_number: 0,
        volume,
        transform: Affine::IDENTITY,
        many,
    };
    let inner = vol(&mut b, "inner", s_inner, vec![]);
    let empty = vol(&mut b, "empty", s_many, vec![]);
    let holder = vol(&mut b, "holder", s_many, vec![placed(inner, false)]);
    let world = vol(
        &mut b,
        "world",
        s_world,
        vec![placed(empty, true), placed(holder, true)],
    );
    let g = b.build(world).unwrap();
    let mut vis = Visibility::all(&g);
    for v in [world, empty, holder] {
        vis.drawn[v as usize] = false;
    }
    let rays: Vec<Line> = [-10.0, 0.0, 10.0]
        .iter()
        .map(|&y| Line::new([-90.0, y, 3.0], [1.0, 0.0, 0.0], 0.0, 180.0))
        .collect();
    let cpu = g.first_hits(&rays, &vis).expect("CPU first hits");
    let e = g.export();
    let gg = GpuGeometry::new(gpu, &e).expect("upload");
    gg.set_visibility(gpu, &e, &GpuVisibility::new(&g, &e, &vis).expect("vis"))
        .expect("set visibility");
    let hits = gg.trace_rays(gpu, &rays).expect("GPU trace");
    for (k, h) in hits.iter().enumerate() {
        assert_eq!(cpu.label(k).and_then(|l| l.volume(&g)), Some(inner), "CPU");
        assert_eq!(h.status, Status::Inside, "ray {k}");
        assert_eq!(gg.hit_volume(h), Some(inner), "ray {k}");
        assert!((h.t - 70.0).abs() < 1e-2, "ray {k}: t {}", h.t);
    }
}

/// Ghost volumes are stepped through on the GPU and record the same first ghost
/// boundary and boundary count as the CPU, both for `trace_rays_ghosts` and `render`.
#[test]
fn ghost_volumes_match_cpu() {
    use talaia::geometry::{Builder, Placement, Volume, VolumeKind};
    use talaia::solid::Solid;
    use talaia::{Aabb, Affine, Camera};
    let Some(gpu) = gpu() else { return };
    let mut b = Builder::new();
    b.add_material("m");
    let cube = |b: &mut Builder, name: &str, h: f64| {
        b.add_solid(
            name,
            &Solid::Box {
                dx: h,
                dy: h,
                dz: h,
            },
        )
    };
    let (s_world, s_outer, s_inner) = (
        cube(&mut b, "world", 100.0),
        cube(&mut b, "outer", 30.0),
        cube(&mut b, "inner", 12.0),
    );
    let vol = |b: &mut Builder, name: &str, solid: u32, pl: Vec<Placement>| {
        let placements = b.add_placements(pl);
        b.add_volume(Volume {
            name: name.into(),
            kind: VolumeKind::Solid { solid, material: 0 },
            placements,
        })
    };
    let placed = |volume: u32| Placement {
        name: format!("p{volume}"),
        copy_number: 0,
        volume,
        transform: Affine::IDENTITY,
        many: false,
    };
    let inner = vol(&mut b, "inner", s_inner, vec![]);
    let outer = vol(&mut b, "outer", s_outer, vec![placed(inner)]);
    let world = vol(&mut b, "world", s_world, vec![placed(outer)]);
    let g = b.build(world).unwrap();

    let mut vis = Visibility::all(&g);
    vis.ghosts = vec![false; g.volumes.len()];
    vis.ghosts[outer as usize] = true;

    let region = Aabb {
        lo: [-35.0; 3],
        hi: [35.0; 3],
    };
    let cam = Camera::fit(&region, [-0.6, -0.7, 0.4], 64, 64);
    let cpu = g.render(&cam, &vis).expect("CPU render");
    let e = g.export();
    let gg = GpuGeometry::new(gpu, &e).expect("upload");
    gg.set_visibility(gpu, &e, &GpuVisibility::new(&g, &e, &vis).expect("vis"))
        .expect("set visibility");
    assert!(gg.has_ghosts());
    let frame = gg.render(gpu, &cam).expect("GPU render");
    assert_eq!(frame.ghosts.len(), cpu.ghosts.len());

    let (mut ghosted, mut wrong, mut hit_inner, mut pass_through) = (0, 0, 0, 0);
    for (k, (cg, gg_g)) in cpu.ghosts.iter().zip(&frame.ghosts).enumerate() {
        if cg.count > 0 {
            ghosted += 1;
            if cpu.label(k).and_then(|l| l.volume(&g)) == Some(inner) {
                hit_inner += 1;
            } else {
                pass_through += 1;
            }
        }
        let same_count = cg.count == gg_g.count;
        let same_vol = cg.volume == gg_g.volume;
        let same_t = cg.count == 0 || (cg.t - gg_g.t).abs() < 0.05;
        let dot_n = cg.normal[0] * gg_g.normal[0]
            + cg.normal[1] * gg_g.normal[1]
            + cg.normal[2] * gg_g.normal[2];
        let same_n = cg.count == 0 || dot_n > 0.98;
        if !(same_count && same_vol && same_t && same_n) {
            wrong += 1;
        }
    }
    eprintln!(
        "ghosts: {ghosted} ghosted ({hit_inner} over inner, {pass_through} pass-through), {wrong} off"
    );
    assert!(hit_inner > 100 && pass_through > 100);
    assert!(wrong <= 20, "too many ghost mismatches: {wrong}");
}

#[test]
fn draft_patch_matches_fresh_upload() {
    let Some(gpu) = gpu() else {
        return;
    };
    let mut g = talaia::testkit::scene(7);
    g.set_grid_mode(GridMode::Always);
    assert!(!g.placements.is_empty());
    let p = 0u32;
    let orig_tf = g.placements[p as usize].transform;
    let orig_pos = orig_tf.local_to_parent_origin();
    let new_tf = orig_tf
        .with_mother_translation([orig_pos[0] + 12.0, orig_pos[1] - 8.0, orig_pos[2] + 5.0])
        .rotate_around_axis([0.0, 0.0, 1.0], 0.35);

    let cam = talaia::Camera::fit(&g.bounds(), [-0.6, -0.7, 0.4], 64, 64);

    // Upload original and render baseline.
    let e_orig = g.export();
    let gg = GpuGeometry::new(gpu, &e_orig).expect("upload orig");
    let frame_orig = gg.render(gpu, &cam).expect("render orig");

    // Apply draft patch in place.
    let mut draft = talaia::draft::PlacementDraft::begin(&g, p);
    let patch = draft.set(new_tf);
    gg.patch(gpu, &patch);
    let frame_patched = gg.render(gpu, &cam).expect("render patched");

    // Fresh upload of moved geometry (with same BVH/no octree on touched level).
    let e_moved = draft.geometry().export();
    let gg_fresh = GpuGeometry::new(gpu, &e_moved).expect("upload moved");
    let frame_fresh = gg_fresh.render(gpu, &cam).expect("render fresh");

    // Patched GPU render must match fresh upload pixel-for-pixel.
    assert_eq!(frame_patched.hits.len(), frame_fresh.hits.len());
    for (k, (a, b)) in frame_patched.hits.iter().zip(&frame_fresh.hits).enumerate() {
        assert_eq!(a.status, b.status, "pixel {k} status");
        assert_eq!(a.entry, b.entry, "pixel {k} entry");
        assert!((a.t - b.t).abs() < 1e-4, "pixel {k} t: {} vs {}", a.t, b.t);
    }

    // Revert patch must restore original render pixel-for-pixel.
    let rev = draft.revert();
    gg.patch(gpu, &rev);
    let frame_reverted = gg.render(gpu, &cam).expect("render reverted");
    for (k, (a, b)) in frame_reverted.hits.iter().zip(&frame_orig.hits).enumerate() {
        assert_eq!(a.status, b.status, "revert pixel {k} status");
        assert_eq!(a.entry, b.entry, "revert pixel {k} entry");
        assert!(
            (a.t - b.t).abs() < 1e-4,
            "revert pixel {k} t: {} vs {}",
            a.t,
            b.t
        );
    }
}

#[test]
fn solid_patch_matches_fresh_upload() {
    use std::f64::consts::PI;
    use talaia::geometry::{Builder, Placement, Volume, VolumeKind};
    use talaia::solid::{BoolOp, Phi, Solid};
    use talaia::Affine;

    let Some(gpu) = gpu() else {
        return;
    };

    let mut b = Builder::new();
    let air = b.add_material("Air");
    let steel = b.add_material("Steel");
    let s_world = b.add_solid(
        "World",
        &Solid::Box {
            dx: 200.0,
            dy: 200.0,
            dz: 200.0,
        },
    );
    let s_tube = b.add_solid(
        "Tube",
        &Solid::Tube {
            rmin: 0.0,
            rmax: 40.0,
            dz: 50.0,
            phi: Phi::FULL,
        },
    );
    let s_hole = b.add_solid(
        "Hole",
        &Solid::Box {
            dx: 12.0,
            dy: 12.0,
            dz: 60.0,
        },
    );
    let s_sub = b.add_solid(
        "Sub",
        &Solid::Boolean {
            op: BoolOp::Subtraction,
            a: s_tube,
            b: s_hole,
            ta: Affine::IDENTITY,
            tb: Affine::IDENTITY.with_mother_translation([18.0, 0.0, 0.0]),
        },
    );
    let v_sub = b.add_volume(Volume {
        name: "Part".into(),
        kind: VolumeKind::Solid {
            solid: s_sub,
            material: steel,
        },
        placements: 0..0,
    });
    let r = b.add_placements([Placement {
        name: "Part_0".into(),
        copy_number: 0,
        volume: v_sub,
        transform: Affine::IDENTITY,
        many: false,
    }]);
    let v_world = b.add_volume(Volume {
        name: "World".into(),
        kind: VolumeKind::Solid {
            solid: s_world,
            material: air,
        },
        placements: r,
    });
    let g = b.build(v_world).unwrap();
    let mut vis = Visibility::all(&g);
    vis.drawn[v_world as usize] = false;

    let cam = talaia::Camera::fit(&g.solids[s_sub as usize].bbox, [-0.6, -0.7, 0.5], 64, 64);

    let e_orig = g.export();
    let gg = GpuGeometry::new(gpu, &e_orig).expect("upload orig");
    gg.set_visibility(gpu, &e_orig, &GpuVisibility::new(&g, &e_orig, &vis).expect("vis"))
        .expect("set vis");
    let frame_orig = gg.render(gpu, &cam).expect("render orig");

    // Edit `s_tube` across structural boundaries (rmin 0 -> 14, deltaphi 360° -> 210°).
    let mut draft = talaia::draft::SolidDraft::begin(&g, s_tube);
    let patch = draft
        .set(Solid::Tube {
            rmin: 14.0,
            rmax: 48.0,
            dz: 42.0,
            phi: Phi {
                start: 0.3,
                delta: 7.0 * PI / 6.0,
            },
        })
        .expect("solid draft set");
    gg.patch_solid(gpu, &patch, false).expect("patch_solid");
    let frame_patched = gg.render(gpu, &cam).expect("render patched");

    let e_fresh = draft.geometry().export();
    let gg_fresh = GpuGeometry::new(gpu, &e_fresh).expect("upload fresh");
    gg_fresh
        .set_visibility(
            gpu,
            &e_fresh,
            &GpuVisibility::new(draft.geometry(), &e_fresh, &vis).expect("vis fresh"),
        )
        .expect("set vis fresh");
    let frame_fresh = gg_fresh.render(gpu, &cam).expect("render fresh");

    let mut hits = 0;
    for (k, (a, b)) in frame_patched.hits.iter().zip(&frame_fresh.hits).enumerate() {
        assert_eq!(a.status, b.status, "pixel {k} status");
        assert_eq!(a.entry, b.entry, "pixel {k} entry");
        if a.status == Status::Inside {
            hits += 1;
            assert!((a.t - b.t).abs() < 1e-3, "pixel {k} t: {} vs {}", a.t, b.t);
        }
    }
    assert!(hits > 500, "expected solid hits, got {hits}");

    // Revert restores original render.
    let rev = draft.revert().expect("revert");
    gg.patch_solid(gpu, &rev, false).expect("patch revert");
    let frame_rev = gg.render(gpu, &cam).expect("render rev");
    for (k, (a, b)) in frame_rev.hits.iter().zip(&frame_orig.hits).enumerate() {
        assert_eq!(a.status, b.status, "rev pixel {k} status");
        assert_eq!(a.entry, b.entry, "rev pixel {k} entry");
        if a.status == Status::Inside {
            assert!((a.t - b.t).abs() < 1e-3, "rev pixel {k} t: {} vs {}", a.t, b.t);
        }
    }
}

#[test]
fn hidden_overlapping_sibling_does_not_mask_isolated_volume() {
    use talaia::geometry::{Builder, Placement, Volume, VolumeKind};
    use talaia::solid::Solid;
    use talaia::Affine;

    let Some(gpu) = gpu() else {
        return;
    };
    let mut b = Builder::new();
    let air = b.add_material("Air");
    let iron = b.add_material("Iron");
    let s_world = b.add_solid(
        "World",
        &Solid::Box {
            dx: 200.0,
            dy: 200.0,
            dz: 200.0,
        },
    );
    let s_cone = b.add_solid(
        "Block",
        &Solid::Box {
            dx: 40.0,
            dy: 40.0,
            dz: 40.0,
        },
    );
    let v_first = b.add_volume(Volume {
        name: "First".into(),
        kind: VolumeKind::Solid {
            solid: s_cone,
            material: iron,
        },
        placements: 0..0,
    });
    let v_second = b.add_volume(Volume {
        name: "Second".into(),
        kind: VolumeKind::Solid {
            solid: s_cone,
            material: iron,
        },
        placements: 0..0,
    });
    // Coincident ONLY siblings: First is defined before Second.
    let r = b.add_placements([
        Placement {
            name: "First_0".into(),
            copy_number: 0,
            volume: v_first,
            transform: Affine::IDENTITY,
            many: false,
        },
        Placement {
            name: "Second_0".into(),
            copy_number: 0,
            volume: v_second,
            transform: Affine::IDENTITY,
            many: false,
        },
    ]);
    let v_world = b.add_volume(Volume {
        name: "World".into(),
        kind: VolumeKind::Solid {
            solid: s_world,
            material: air,
        },
        placements: r,
    });
    let g = b.build(v_world).unwrap();

    // Hide World and First, isolate Second.
    let mut vis = Visibility::all(&g);
    vis.drawn[v_world as usize] = false;
    vis.drawn[v_first as usize] = false;
    vis.drawn[v_second as usize] = true;

    let cam = talaia::Camera::fit(&g.solids[s_cone as usize].bbox, [-0.6, -0.7, 0.4], 64, 64);
    let e = g.export();
    let gg = GpuGeometry::new(gpu, &e).expect("upload");
    gg.set_visibility(gpu, &e, &GpuVisibility::new(&g, &e, &vis).expect("vis"))
        .expect("set vis");
    let frame = gg.render(gpu, &cam).expect("render");
    let hits_second = frame
        .hits
        .iter()
        .filter(|h| gg.hit_volume(h) == Some(v_second))
        .count();
    assert!(
        hits_second > 500,
        "expected Second to be visible when First is hidden, got {hits_second} hits"
    );

    // Ghost First (drawn=true, ghost=true) -> Second must still be visible underneath!
    vis.drawn[v_first as usize] = true;
    vis.ghosts = vec![false; g.volumes.len()];
    vis.ghosts[v_first as usize] = true;
    gg.set_visibility(gpu, &e, &GpuVisibility::new(&g, &e, &vis).expect("vis ghost"))
        .expect("set vis ghost");
    let frame_g = gg.render(gpu, &cam).expect("render ghost");
    let hits_second_g = frame_g
        .hits
        .iter()
        .filter(|h| gg.hit_volume(h) == Some(v_second))
        .count();
    assert!(
        hits_second_g > 500,
        "expected Second to be visible when First is ghosted, got {hits_second_g} hits"
    );

    // Hide `in lv First` AND Isolate `in lv Second` together must fit on the GPU (no CPU fallback)!
    let hide_m = talaia_scene::Rule::Inside(Box::new(talaia_scene::Rule::Volumes(vec![
        "First".into(),
    ])))
    .compile(&g)
    .unwrap();
    let iso_m = talaia_scene::Rule::Inside(Box::new(talaia_scene::Rule::Volumes(vec![
        "Second".into(),
    ])))
    .compile(&g)
    .unwrap();
    let mut vis_both = Visibility::all(&g);
    vis_both.drawn[v_world as usize] = false;
    let rules = talaia_gpu::InstanceRules {
        hide: &[hide_m],
        only: Some(&iso_m),
    };
    let gvis = GpuVisibility::with_rules(&g, &e, &vis_both, &rules)
        .expect("hide + isolate together must fit on GPU");
    gg.set_visibility(gpu, &e, &gvis).expect("set vis both");
    let frame_b = gg.render(gpu, &cam).expect("render both");
    let hits_second_b = frame_b
        .hits
        .iter()
        .filter(|h| gg.hit_volume(h) == Some(v_second))
        .count();
    assert!(
        hits_second_b > 500,
        "expected Second visible under hide First + isolate Second on GPU, got {hits_second_b}"
    );

    // Hide First + Ghost Second -> Second's ghost shell must still render!
    let mut vis_hg = Visibility::all(&g);
    vis_hg.drawn[v_world as usize] = false;
    vis_hg.drawn[v_first as usize] = false;
    vis_hg.ghosts = vec![false; g.volumes.len()];
    vis_hg.ghosts[v_second as usize] = true;
    gg.set_visibility(gpu, &e, &GpuVisibility::new(&g, &e, &vis_hg).expect("vis hg"))
        .expect("set vis hg");
    let frame_hg = gg.render(gpu, &cam).expect("render hg");
    let ghost_second = frame_hg
        .ghosts
        .iter()
        .filter(|gh| gh.count > 0 && gh.volume == v_second)
        .count();
    assert!(
        ghost_second > 500,
        "expected Second ghost shell visible when First is hidden, got {ghost_second} pixels"
    );
}

#[test]
fn face_draft_patch_matches_fresh_upload() {
    let Some(gpu) = gpu() else {
        return;
    };
    use talaia::draft::{FaceDraft, placement_with_local_shift};
    use talaia::geometry::{Builder, Placement, Volume, VolumeKind};
    use talaia::solid::{Solid, apply_face_drag};
    use talaia::Affine;

    let mut b = Builder::new();
    let air = b.add_material("G4_AIR");
    let iron = b.add_material("Iron");
    let s_world = b.add_solid("World", &Solid::Box { dx: 150.0, dy: 150.0, dz: 150.0 });
    let s_blk = b.add_solid("Blk", &Solid::Box { dx: 20.0, dy: 20.0, dz: 20.0 });
    let v_blk = b.add_volume(Volume {
        name: "BlkV".into(),
        kind: VolumeKind::Solid { solid: s_blk, material: iron },
        placements: 0..0,
    });
    let r = b.add_placements([Placement {
        name: "Blk_0".into(),
        copy_number: 0,
        volume: v_blk,
        transform: Affine::IDENTITY,
        many: false,
    }]);
    let p_blk = r.start;
    let v_world = b.add_volume(Volume {
        name: "World".into(),
        kind: VolumeKind::Solid { solid: s_world, material: air },
        placements: r,
    });
    let g0 = b.build(v_world).unwrap();

    let cam = talaia::Camera::fit(&g0.solids[s_world as usize].bbox, [-0.6, -0.7, 0.4], 48, 48);
    let mut vis = Visibility::all(&g0);
    vis.drawn[v_world as usize] = false;

    let e0 = g0.export();
    let gg = GpuGeometry::new(gpu, &e0).expect("upload");
    gg.set_visibility(gpu, &e0, &GpuVisibility::new(&g0, &e0, &vis).expect("vis"))
        .expect("set vis");

    // Drag +X face by +25 mm (solid resize + compensating placement shift in one patch).
    let fe = apply_face_drag(&g0.solids[s_blk as usize].solid, 1, [20.0, 0.0, 0.0], [1.0, 0.0, 0.0], 25.0).unwrap();
    let new_tf = placement_with_local_shift(&Affine::IDENTITY, fe.local_shift);
    let mut draft = FaceDraft::begin(&g0, s_blk, Some(p_blk));
    let patch = draft.set(fe.solid, Some(new_tf)).unwrap();
    gg.patch_solid(gpu, &patch, true).expect("patch_solid");
    let frame_patched = gg.render(gpu, &cam).expect("render patched");

    let g1 = draft.into_geometry();
    let e1 = g1.export();
    let gg_fresh = GpuGeometry::new(gpu, &e1).expect("upload fresh");
    gg_fresh
        .set_visibility(gpu, &e1, &GpuVisibility::new(&g1, &e1, &vis).expect("vis fresh"))
        .expect("set vis fresh");
    let frame_fresh = gg_fresh.render(gpu, &cam).expect("render fresh");

    let diff = frame_patched
        .hits
        .iter()
        .zip(&frame_fresh.hits)
        .filter(|(a, b)| gg.hit_volume(a) != gg_fresh.hit_volume(b))
        .count();
    assert_eq!(diff, 0, "patched FaceDraft frame differs from fresh GPU upload by {diff} px");
}
