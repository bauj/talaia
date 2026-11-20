use super::*;
use crate::geometry::{Builder, Contains, Placement, Volume, VolumeKind};
use crate::solid::{Phi, Solid};
use crate::testkit;

fn cube(b: &mut Builder, name: &str, dx: f64, dy: f64, dz: f64) -> u32 {
    b.add_solid(name, &Solid::Box { dx, dy, dz })
}

/// Mother → daughter: the daughter centred at `c`.
fn at(volume: u32, c: Vec3, many: bool) -> Placement {
    Placement {
        name: format!("p{volume}"),
        copy_number: 0,
        volume,
        transform: Affine::translation(c.map(|x| -x)),
        many,
    }
}

fn vol(b: &mut Builder, name: &str, solid: Option<u32>, pl: Vec<Placement>) -> u32 {
    let placements = b.add_placements(pl);
    let kind = match solid {
        Some(solid) => VolumeKind::Solid { solid, material: 0 },
        None => VolumeKind::Assembly,
    };
    b.add_volume(Volume {
        name: name.into(),
        kind,
        placements,
    })
}

/// A world box of half size 100 holding `daughters` (volume, centre, many) of cubes of
/// half size 10 (or the given volumes).
fn world_of(b: &mut Builder, daughters: Vec<Placement>) -> Geometry {
    let w = cube(b, "world", 100.0, 100.0, 100.0);
    let world = vol(b, "world", Some(w), daughters);
    std::mem::take(b).build(world).unwrap()
}

fn builder() -> (Builder, u32) {
    let mut b = Builder::new();
    b.add_material("m");
    let c = cube(&mut b, "c10", 10.0, 10.0, 10.0);
    let v = vol(&mut b, "cube", Some(c), vec![]);
    (b, v)
}

fn opts(h: f64) -> CheckOptions {
    CheckOptions::new(h)
}

/// The estimate is within 5 sigma (and 5 %) of `want`.
fn near(p: &Problem, want: f64) {
    assert!(
        (p.estimate - want).abs() <= 5.0 * p.sigma + 0.05 * want,
        "volume {} ± {} vs {want}",
        p.estimate,
        p.sigma
    );
}

#[test]
fn overlapping_cubes_are_found_with_their_depth_and_volume() {
    let (mut b, c) = builder();
    // [-10, 10] and [5, 25] along x: 5 deep, 5 × 20 × 20.
    let g = world_of(
        &mut b,
        vec![at(c, [0.0; 3], false), at(c, [15.0, 0.0, 0.0], false)],
    );
    let r = g.check(None, &opts(0.5)).unwrap();
    assert_eq!(r.problems.len(), 1, "{:?}", r.problems);
    let p = &r.problems[0];
    assert_eq!(p.kind, ProblemKind::Overlap { a: 0, b: 1 });
    assert!((p.depth - 5.0).abs() < 1e-9, "depth {}", p.depth);
    // A face of each inside the other by 5 at most, at its centre.
    assert!(p.reach > 4.5 && p.reach <= 5.0 + 1e-9, "reach {}", p.reach);
    near(p, 2000.0);
    assert!(p.point[0] > 5.0 && p.point[0] < 10.0);
    assert!(p.bbox.lo[0] >= 5.0 - 1e-6 && p.bbox.hi[0] <= 10.0 + 1e-6);
    assert_eq!(p.instances, 1);
    assert_eq!(p.chains, vec![vec![0], vec![1]]);
}

#[test]
fn touching_daughters_are_no_problem() {
    let (mut b, c) = builder();
    let g = world_of(
        &mut b,
        vec![
            at(c, [0.0; 3], false),
            at(c, [20.0, 0.0, 0.0], false),
            at(c, [0.0, 20.0, 0.0], false),
            // Touching the world's face from inside.
            at(c, [90.0, 0.0, 0.0], false),
        ],
    );
    let r = g.check(None, &opts(0.5)).unwrap();
    assert!(r.problems.is_empty(), "{:?}", r.problems);
    assert!(r.below.is_empty(), "{:?}", r.below);
}

#[test]
fn protrusions_are_found_many_or_not() {
    let (mut b, c) = builder();
    // Out by 5 at +x; a MANY one out by 2 at +y; overlapping MANY ones are legal.
    let g = world_of(
        &mut b,
        vec![
            at(c, [95.0, 0.0, 0.0], false),
            at(c, [0.0, 92.0, 0.0], true),
            at(c, [0.0, 0.0, 0.0], true),
            at(c, [5.0, 0.0, 0.0], false),
        ],
    );
    let r = g.check(None, &opts(0.5)).unwrap();
    // The MANY one apart.
    let kinds: Vec<ProblemKind> = r.problems.iter().map(|p| p.kind).collect();
    assert_eq!(
        kinds,
        vec![ProblemKind::Protrusion { d: 0 }],
        "{:?}",
        r.problems
    );
    let many: Vec<ProblemKind> = r.many.iter().map(|p| p.kind).collect();
    assert_eq!(many, vec![ProblemKind::Protrusion { d: 1 }], "{:?}", r.many);
    let (a, b) = (&r.problems[0], &r.many[0]);
    assert!(!a.many && b.many);
    assert!((a.depth - 5.0).abs() < 1e-9);
    assert!((b.depth - 2.0).abs() < 1e-9);
    assert!((a.reach - 5.0).abs() < 1e-9, "{}", a.reach);
    assert!((b.reach - 2.0).abs() < 1e-9, "{}", b.reach);
    near(a, 2000.0);
    near(b, 800.0);
}

#[test]
fn thin_overlaps_fall_below_the_threshold_with_their_true_depth() {
    let (mut b, c) = builder();
    // 1e-4 deep, far above the tolerance, below the default threshold.
    let g = world_of(
        &mut b,
        vec![
            at(c, [0.0; 3], false),
            at(c, [20.0 - 1e-4, 0.0, 0.0], false),
        ],
    );
    let r = g.check(None, &opts(0.5)).unwrap();
    assert!(r.problems.is_empty());
    assert_eq!(r.below.len(), 1);
    // Lines cross it at every angle; the depth along the normal stays 1e-4.
    assert!(
        (r.below[0].depth - 1e-4).abs() < 1e-9,
        "{}",
        r.below[0].depth
    );
    let r = g
        .check(
            None,
            &CheckOptions {
                min_depth: 0.0,
                ..opts(0.5)
            },
        )
        .unwrap();
    assert_eq!(r.problems.len(), 1);
}

#[test]
fn rotated_and_curved_daughters() {
    let mut b = Builder::new();
    b.add_material("m");
    let t = b.add_solid(
        "tube",
        &Solid::Tube {
            rmin: 0.0,
            rmax: 10.0,
            dz: 30.0,
            phi: Phi::FULL,
        },
    );
    let tube = vol(&mut b, "tube", Some(t), vec![]);
    let c = cube(&mut b, "c", 10.0, 10.0, 10.0);
    let cube_v = vol(&mut b, "cube", Some(c), vec![]);
    // The tube along x (rotated about y), and a cube whose corner region reaches into
    // it: cube centred at (0, 0, 15) spans z in [5, 25]; tube spans z in [-10, 10].
    let rot = crate::transform::rotation([0.0, 1.0, 0.0], 90.0);
    let tr = Affine::new(rot, [0.0; 3]).unwrap();
    let g = world_of(
        &mut b,
        vec![
            Placement {
                name: "tube".into(),
                copy_number: 0,
                volume: tube,
                transform: tr,
                many: false,
            },
            at(cube_v, [0.0, 0.0, 15.0], false),
        ],
    );
    let r = g.check(None, &opts(0.4)).unwrap();
    assert_eq!(r.problems.len(), 1, "{:?}", r.problems);
    let p = &r.problems[0];
    // The overlap: x in [-10, 10], y in [-10, 10], 5 < z < sqrt(100 - y²).
    // Its volume: 20 · ∫ (sqrt(100 - y²) - 5) dy over |y| < sqrt(75).
    let n = 200_000;
    let ym = 75f64.sqrt();
    let mut area = 0.0;
    for i in 0..n {
        let y = -ym + (i as f64 + 0.5) * 2.0 * ym / n as f64;
        area += ((100.0 - y * y).sqrt() - 5.0) * 2.0 * ym / n as f64;
    }
    near(p, 20.0 * area);
    // Deepest at y = 0: 10 - 5 = 5 along the normal.
    assert!(p.depth > 4.5 && p.depth <= 5.0 + 1e-9, "depth {}", p.depth);
    // The point is in both.
    let cand = |e: u32| {
        let lvl = g.search.level_of(g.world).unwrap();
        let en = &lvl.entries[e as usize];
        (en.solid, path_transform(&g, lvl.chain(en)))
    };
    for e in [0, 1] {
        let (s, t) = cand(e);
        assert_eq!(g.contains(s, t.apply(p.point)), Contains::Inside);
    }
}

#[test]
fn shared_volumes_are_checked_once_with_their_instances() {
    let (mut b, c) = builder();
    // A holder with two overlapping cubes, placed three times; it protrudes nothing.
    let h = cube(&mut b, "h", 30.0, 30.0, 30.0);
    let holder = vol(
        &mut b,
        "holder",
        Some(h),
        vec![at(c, [0.0; 3], false), at(c, [10.0, 0.0, 0.0], false)],
    );
    let g = world_of(
        &mut b,
        vec![
            at(holder, [-60.0, 0.0, 0.0], false),
            at(holder, [0.0, 0.0, 0.0], false),
            at(holder, [60.0, 0.0, 0.0], false),
        ],
    );
    let r = g.check(None, &opts(0.5)).unwrap();
    assert_eq!(r.problems.len(), 1, "{:?}", r.problems);
    let p = &r.problems[0];
    assert_eq!(g.volumes[p.volume as usize].name, "holder");
    assert_eq!(p.instances, 3);
    assert!((p.depth - 10.0).abs() < 1e-9);
    // In the world through the first instance.
    let (path, w) = p.world.clone().unwrap();
    assert_eq!(path.len(), 1);
    assert!((w[0] - (p.point[0] - 60.0)).abs() < 1e-9);
    // Only the holder.
    let only_world = g.check(Some(&[g.world]), &opts(0.5)).unwrap();
    assert!(only_world.problems.is_empty());
}

#[test]
fn assemblies_are_opened_into_their_mother() {
    let (mut b, c) = builder();
    let asm = vol(&mut b, "asm", None, vec![at(c, [0.0; 3], false)]);
    // The assembly's cube overlaps a cube of the world; the assembly sticks out.
    let g = world_of(
        &mut b,
        vec![
            at(asm, [0.0; 3], false),
            at(c, [12.0, 0.0, 0.0], false),
            at(asm, [-95.0, 0.0, 0.0], false),
        ],
    );
    let r = g.check(None, &opts(0.5)).unwrap();
    let kinds: Vec<ProblemKind> = r.problems.iter().map(|p| p.kind).collect();
    assert_eq!(
        kinds,
        vec![
            ProblemKind::Overlap { a: 0, b: 1 },
            ProblemKind::Protrusion { d: 2 }
        ]
    );
    assert_eq!(r.problems[0].chains[0].len(), 2);
}

/// Fast candidates and brute force give the same problems on random scenes, and so do
/// one thread and several; every point reported is in what it names.
#[test]
fn fast_is_brute_force_and_points_are_in_their_problems() {
    let mut found = 0;
    for seed in 0..30 {
        let g = testkit::scene(seed);
        let o = CheckOptions {
            min_depth: 0.0,
            ..opts(0.25)
        };
        let fast = g.check(None, &o).unwrap();
        let brute = g
            .check(
                None,
                &CheckOptions {
                    brute: true,
                    ..o.clone()
                },
            )
            .unwrap();
        assert_eq!(fast.problems, brute.problems, "seed {seed}");
        assert_eq!(fast.many, brute.many, "seed {seed}");
        let one = rayon::ThreadPoolBuilder::new()
            .num_threads(1)
            .build()
            .unwrap()
            .install(|| g.check(None, &o).unwrap());
        assert_eq!(fast.problems, one.problems, "seed {seed}: one thread");
        for p in fast.problems.iter().chain(&fast.many) {
            found += 1;
            let lvl = g.search.level_of(p.volume).unwrap();
            let entry = |e: u32| {
                let en = &lvl.entries[e as usize];
                (en.solid, path_transform(&g, lvl.chain(en)))
            };
            let inside = |e: u32| {
                let (s, t) = entry(e);
                g.contains(s, t.apply(p.point))
            };
            match p.kind {
                ProblemKind::Overlap { a, b } => {
                    assert_eq!(inside(a), Contains::Inside, "seed {seed}: {p:?}");
                    assert_eq!(inside(b), Contains::Inside, "seed {seed}: {p:?}");
                    assert!(!lvl.entries[a as usize].many && !lvl.entries[b as usize].many);
                }
                ProblemKind::Protrusion { d } => {
                    assert_eq!(inside(d), Contains::Inside, "seed {seed}: {p:?}");
                    let VolumeKind::Solid { solid, .. } = g.volumes[p.volume as usize].kind else {
                        panic!("a protrusion out of an assembly")
                    };
                    assert_eq!(g.contains(solid, p.point), Contains::Outside, "seed {seed}");
                }
            }
            assert!(p.depth > 0.0 && p.depth <= norm(sub(p.bbox.hi, p.bbox.lo)) + 1e-9);
        }
    }
    assert!(found > 30, "only {found} problems in the random scenes");
}

fn sub(a: Vec3, b: Vec3) -> Vec3 {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

#[test]
fn bad_options_are_refused() {
    let (mut b, c) = builder();
    let g = world_of(&mut b, vec![at(c, [0.0; 3], false)]);
    assert!(g.check(None, &opts(0.0)).is_err());
    assert!(
        g.check(
            None,
            &CheckOptions {
                probes: 1,
                ..opts(1.0)
            }
        )
        .is_err()
    );
}

/// A plate 1 mm thick sticking 15 mm out of the world: thin, but reaching far (what
/// TGeoChecker reports for such plates on ATLAS).
#[test]
fn a_thin_plate_far_out_is_thin_and_reaches_far() {
    let mut b = Builder::new();
    b.add_material("m");
    let s = cube(&mut b, "plate", 20.0, 10.0, 0.5);
    let plate = vol(&mut b, "plate", Some(s), vec![]);
    let g = world_of(&mut b, vec![at(plate, [95.0, 0.0, 0.0], false)]);
    let r = g.check(None, &opts(0.2)).unwrap();
    assert_eq!(r.problems.len(), 1);
    let p = &r.problems[0];
    assert!((p.depth - 1.0).abs() < 1e-9, "depth {}", p.depth);
    assert!((p.reach - 15.0).abs() < 1e-6, "reach {}", p.reach);
    near(p, 15.0 * 20.0 * 1.0);
}
