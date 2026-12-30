//! The fast path against brute force on random scenes (llevant's contract: exactly the
//! labels of the reference), and the same results for any thread count.

use super::*;
use crate::geometry::{Builder, Placement, Volume, VolumeKind};
use crate::reference;
use crate::solid::{Phi, Solid};
use crate::testkit::{Rng, points, scene};
use crate::transform::rotation;

const MODES: [GridMode; 3] = [GridMode::Auto, GridMode::Always, GridMode::Off];

#[test]
fn fast_locate_is_brute_force() {
    let mut tally = HashMap::new();
    for seed in 0..60 {
        let mut g = scene(seed);
        let pts = points(&g, seed, 3000);
        let want: Vec<Label> = pts.iter().map(|&p| reference::locate(&g, p)).collect();
        for w in &want {
            *tally.entry(w.status).or_insert(0usize) += 1;
        }
        for mode in MODES {
            g.set_grid_mode(mode);
            let loc = g.locate(&pts);
            for (i, &p) in pts.iter().enumerate() {
                assert_eq!(
                    loc.label(i),
                    &want[i],
                    "{mode:?}, seed {seed}, point {i} {p:?}"
                );
                assert_eq!(g.locate_point(p), want[i]);
            }
        }
    }
    // Every status but too-deep is exercised.
    for s in [
        Status::Inside,
        Status::Overlap,
        Status::OnSurface,
        Status::Outside,
        Status::Unsupported,
    ] {
        assert!(tally.get(&s).copied().unwrap_or(0) > 20, "{s:?}: {tally:?}");
    }
}

/// `--level`: at each level, fast and brute force give the full label cut there.
#[test]
fn levels_cut_full_labels() {
    let mut cut = 0;
    for seed in 0..60 {
        let mut g = scene(seed);
        let pts = points(&g, seed + 500, 1500);
        let full: Vec<Label> = pts.iter().map(|&p| reference::locate(&g, p)).collect();
        let deepest = full.iter().map(|l| l.path.len()).max().unwrap_or(0) as u32;
        for n in 0..=deepest {
            let depth = Depth::Level(n);
            let want: Vec<Label> = full.iter().map(|l| l.at_level(&g, n)).collect();
            cut += want.iter().zip(&full).filter(|(w, f)| w != f).count();
            for (i, &p) in pts.iter().enumerate() {
                assert_eq!(
                    reference::locate_to(&g, p, depth),
                    want[i],
                    "brute force, seed {seed}, level {n}, point {i} {p:?}"
                );
            }
            for mode in MODES {
                g.set_grid_mode(mode);
                let loc = g.locate_to(&pts, depth);
                for i in 0..pts.len() {
                    assert_eq!(loc.label(i), &want[i], "{mode:?}, seed {seed}, level {n}");
                }
            }
        }
    }
    assert!(cut > 3000, "{cut} labels cut");
}

/// A cut never ends in an assembly, and keeps short paths as they are.
#[test]
fn cuts_pass_through_assemblies() {
    for seed in 0..60 {
        let g = scene(seed);
        for p in points(&g, seed, 500) {
            let full = reference::locate(&g, p);
            for n in 0..6 {
                let l = full.at_level(&g, n);
                if full.path.len() <= n as usize {
                    assert_eq!(l, full);
                    continue;
                }
                assert_eq!(l.status, Status::Inside);
                assert!(l.path.len() > n as usize && full.path.starts_with(&l.path));
                let v = g.placements[*l.path.last().unwrap() as usize].volume;
                assert_ne!(g.volumes[v as usize].kind, VolumeKind::Assembly);
            }
        }
    }
}

#[test]
fn many_placements_through_the_fast_path() {
    // The MANY scene of the reference's tests: first defined on a tie, deepest wins.
    let mut found = 0;
    for seed in 0..60 {
        let mut g = scene(seed);
        let pts = points(&g, seed + 1000, 2000);
        for mode in MODES {
            g.set_grid_mode(mode);
            let loc = g.locate(&pts);
            for (i, &p) in pts.iter().enumerate() {
                let l = loc.label(i);
                let many = l.path.iter().any(|&pl| g.placements[pl as usize].many);
                found += usize::from(many && l.status == Status::Inside && mode == GridMode::Off);
                assert_eq!(l, &reference::locate(&g, p), "{mode:?}");
            }
        }
    }
    assert!(found > 100, "{found} points in MANY placements");
}

#[test]
fn results_do_not_depend_on_thread_count() {
    let g = scene(7);
    let pts = points(&g, 7, 20_000);
    // Octrees built on n threads too.
    let run = |n| {
        rayon::ThreadPoolBuilder::new()
            .num_threads(n)
            .build()
            .unwrap()
            .install(|| {
                let mut g = g.clone();
                g.set_grid_mode(GridMode::Always);
                g.locate(&pts)
            })
    };
    let one = run(1);
    assert!(one.labels.len() > 10);
    assert_eq!(one, run(4));
    assert_eq!(one, run(7));
}

#[test]
fn octrees_where_asked() {
    let mut g = scene(11);
    g.set_grid_mode(GridMode::Always);
    let with = g
        .search()
        .levels()
        .iter()
        .filter(|l| l.octree().is_some())
        .count();
    let non_empty = g.search().levels().iter().filter(|l| !l.is_empty()).count();
    assert_eq!(with, non_empty);
    assert!(
        g.search()
            .levels()
            .iter()
            .any(|l| l.octree().is_some_and(|t| t.node_count() > 1))
    );
    g.set_grid_mode(GridMode::Off);
    assert!(g.search().levels().iter().all(|l| l.octree().is_none()));
}

/// A ring of 360 φ slices placed by rotation (ATLAS's STAC, ECO1, TBM1): each slice's
/// box is its sector's, so a point of the ring has a handful of candidates, not 360
/// (more at diagonals, where a thin radial slice's box is a square spanning neighbours).
#[test]
fn phi_slices_are_separate_candidates() {
    let mut b = Builder::new();
    b.add_material("m");
    let s = b.add_solid(
        "slice",
        &Solid::Tube {
            rmin: 150.0,
            rmax: 197.0,
            dz: 300.0,
            phi: Phi {
                start: (-0.5f64).to_radians(),
                delta: 1f64.to_radians(),
            },
        },
    );
    let v = b.add_volume(Volume {
        name: "slice".into(),
        kind: VolumeKind::Solid {
            solid: s,
            material: 0,
        },
        placements: 0..0,
    });
    let pl: Vec<Placement> = (0..360)
        .map(|k| Placement {
            name: format!("p{k}"),
            copy_number: k,
            volume: v,
            // Mother → daughter: rotate back by the slice's angle.
            transform: Affine::new(rotation([0.0, 0.0, 1.0], -(k as f64)), [0.0; 3]).unwrap(),
            many: false,
        })
        .collect();
    let range = b.add_placements(pl);
    let w = b.add_solid(
        "w",
        &Solid::Box {
            dx: 300.0,
            dy: 300.0,
            dz: 400.0,
        },
    );
    let world = b.add_volume(Volume {
        name: "world".into(),
        kind: VolumeKind::Solid {
            solid: w,
            material: 0,
        },
        placements: range,
    });
    let mut g = b.build(world).unwrap();
    g.set_grid_mode(GridMode::Off);
    let lvl = g.search().level_of(world).unwrap();
    let mut r = Rng(5);
    let mut total = 0;
    for _ in 0..2000 {
        let (rho, a) = (r.f(150.0, 197.0), r.f(0.0, std::f64::consts::TAU));
        let p = [rho * a.cos(), rho * a.sin(), r.f(-300.0, 300.0)];
        let mut n = 0;
        lvl.bvh.query(p, |_| n += 1);
        assert!((1..=16).contains(&n), "{p:?}: {n} candidates");
        total += n;
        assert_eq!(g.locate_point(p), reference::locate(&g, p));
    }
    assert!(
        total < 8 * 2000,
        "{} candidates per point",
        total as f64 / 2000.0
    );
}

#[test]
fn shared_placements_share_a_level() {
    let g = scene(3);
    let shared = g
        .volumes
        .iter()
        .enumerate()
        .filter(|(_, v)| v.name.starts_with('c'))
        .count();
    let solid_volumes = g
        .volumes
        .iter()
        .enumerate()
        .filter(|&(i, v)| v.kind != VolumeKind::Assembly || i as u32 == g.world)
        .count();
    assert!(g.search().levels().len() <= solid_volumes - shared);
}

#[test]
fn labels_round_trip_through_their_keys() {
    let l = Label {
        status: Status::Overlap,
        path: vec![3, 9],
        involved: vec![vec![1], vec![4, 5, 6]],
    };
    let mut k = Vec::new();
    encode(&l, &mut k);
    assert_eq!(decode(&k), l);
}

#[test]
fn rebuild_random_scenes_with_octrees_is_byte_identical() {
    let save_bytes = |g: &Geometry| {
        let mut out = Vec::new();
        g.save(&mut out).unwrap();
        out
    };
    for seed in 1..=12 {
        let mut base = scene(seed);
        base.set_grid_mode(GridMode::Always);

        // No-op rebuild reuses everything and matches byte-for-byte.
        let mut noop = base.clone();
        let stats = noop.rebuild_search(&base, GridMode::Always);
        assert_eq!(stats.levels_rebuilt, 0, "seed {seed}");
        assert_eq!(save_bytes(&noop), save_bytes(&base), "seed {seed} noop");

        // Perturb one placement and compare incremental rebuild vs fresh build.
        if !base.placements.is_empty() {
            let mut edited_fresh = base.clone();
            edited_fresh.placements[0].transform = edited_fresh.placements[0]
                .transform
                .compose(&Affine::translation([1.25, -0.75, 0.5]));
            let mut edited_rebuilt = edited_fresh.clone();

            edited_fresh.set_grid_mode(GridMode::Always);
            edited_rebuilt.rebuild_search(&base, GridMode::Always);
            assert_eq!(
                save_bytes(&edited_rebuilt),
                save_bytes(&edited_fresh),
                "seed {seed} edited"
            );
        }
    }
}
