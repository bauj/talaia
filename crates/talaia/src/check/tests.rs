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

/// Passes 1 alone and 1–3 on `g` at spacing `h`, everything listed.
fn both(g: &Geometry, h: f64) -> (Check, Check) {
    let o = CheckOptions {
        min_depth: 0.0,
        ..opts(h)
    };
    let lines = g
        .check(
            None,
            &CheckOptions {
                edges: false,
                ..o.clone()
            },
        )
        .unwrap();
    (lines, g.check(None, &o).unwrap())
}

/// Corners of two cubes 1 mm and 0.1 mm into each other: pass 1 at h = 30 misses them,
/// the edges find them with their depth and volume.
#[test]
fn small_corner_overlaps_are_found_by_the_edges() {
    for (d, seed) in [(1.0, 1), (0.1, 1), (1.0, 7)] {
        let (mut b, c) = builder();
        let s = 20.0 - d;
        let g = world_of(
            &mut b,
            vec![at(c, [0.0; 3], false), at(c, [s, s, s], false)],
        );
        let o = CheckOptions {
            seed,
            min_depth: 0.0,
            ..opts(30.0)
        };
        let lines = g
            .check(
                None,
                &CheckOptions {
                    edges: false,
                    ..o.clone()
                },
            )
            .unwrap();
        assert!(lines.problems.is_empty() && lines.below.is_empty(), "d {d}");
        let r = g.check(None, &o).unwrap();
        assert_eq!(r.problems.len(), 1, "d {d}: {:?} {:?}", r.problems, r.unmet);
        let p = &r.problems[0];
        assert_eq!(p.found_by, Pass::Edges);
        assert_eq!(p.kind, ProblemKind::Overlap { a: 0, b: 1 });
        // A cube d on a side: d thick (a maximum over sampled middles, so at most d),
        // d³.
        assert!(
            p.depth <= d * (1.0 + 1e-9) && p.depth > 0.85 * d,
            "d {d}: depth {}",
            p.depth
        );
        near(p, d * d * d);
        assert!(r.seeds == 1 && r.unmet.is_empty());
    }
}

/// A tube's side 0.1 mm into a box's face, along the box: a thin sliver, found by the
/// tube's surface lines.
#[test]
fn a_tube_rim_through_a_face_is_found_by_the_edges() {
    let (mut b, c) = builder();
    let (r, dz, h) = (5.0, 10.0, 0.1);
    let t = b.add_solid(
        "t",
        &Solid::Tube {
            rmin: 0.0,
            rmax: r,
            dz,
            phi: Phi::FULL,
        },
    );
    let tv = vol(&mut b, "t", Some(t), vec![]);
    let g = world_of(
        &mut b,
        vec![
            at(c, [0.0; 3], false),
            at(tv, [10.0 + r - h, 0.0, 0.0], false),
        ],
    );
    let (_, all) = both(&g, 30.0);
    assert_eq!(all.problems.len(), 1, "{:?} {:?}", all.problems, all.unmet);
    let p = &all.problems[0];
    assert!((p.depth - h).abs() < 0.01 * h, "depth {}", p.depth);
    // The circular segment h deep, 2 dz long.
    let seg = r * r * ((r - h) / r).acos() - (r - h) * (2.0 * r * h - h * h).sqrt();
    near(p, seg * 2.0 * dz);
}

/// A cube turned 45° about z, its vertical edge 0.2 mm out of the world's +x face: a
/// prism of triangles 0.2 high, 0.4 wide, 20 long.
#[test]
fn a_corner_out_through_the_mother_is_found_by_the_edges() {
    let (mut b, c) = builder();
    let (s, k) = (
        std::f64::consts::FRAC_1_SQRT_2,
        10.0 * std::f64::consts::SQRT_2,
    );
    let turned = Affine::from_local_to_parent(
        [[s, -s, 0.0], [s, s, 0.0], [0.0, 0.0, 1.0]],
        [100.0 - k + 0.2, 0.0, 0.0],
    )
    .unwrap();
    let g = world_of(
        &mut b,
        vec![Placement {
            name: "turned".into(),
            copy_number: 0,
            volume: c,
            transform: turned,
            many: false,
        }],
    );
    let (lines, all) = both(&g, 30.0);
    assert!(lines.problems.is_empty(), "{:?}", lines.problems);
    assert_eq!(all.problems.len(), 1, "{:?} {:?}", all.problems, all.unmet);
    let p = &all.problems[0];
    assert_eq!(p.kind, ProblemKind::Protrusion { d: 0 });
    assert_eq!(p.found_by, Pass::Edges);
    // The inscribed circle of a right isosceles triangle of legs 0.2·√2.
    let leg = 0.2 * std::f64::consts::SQRT_2;
    let want = 2.0 * leg - 0.4;
    assert!(
        p.depth <= want * (1.0 + 1e-9) && p.depth > 0.85 * want,
        "depth {} vs {want}",
        p.depth
    );
    near(p, 0.04 * 20.0);
}

/// Solids sharing an edge or touching along a face: no seed at all.
#[test]
fn shared_edges_and_faces_seed_nothing() {
    let (mut b, c) = builder();
    let g = world_of(
        &mut b,
        vec![
            at(c, [0.0; 3], false),
            at(c, [20.0, 20.0, 0.0], false),
            at(c, [20.0, 0.0, 0.0], false),
            at(c, [-20.0, 5.0, 3.0], false),
            at(c, [90.0, 90.0, 90.0], false),
        ],
    );
    let (_, all) = both(&g, 30.0);
    assert!(all.problems.is_empty(), "{:?}", all.problems);
    assert_eq!(all.seeds, 0);
}

/// On random scenes, passes 1–3 keep every problem pass 1 finds.
#[test]
fn edges_keep_what_the_lines_find() {
    let mut added = 0;
    for seed in 0..30 {
        let g = testkit::scene(seed);
        let (lines, all) = both(&g, 2.0);
        for p in lines.problems.iter().chain(&lines.many).chain(&lines.below) {
            let same = all
                .problems
                .iter()
                .chain(&all.many)
                .chain(&all.below)
                .find(|q| q.volume == p.volume && q.kind == p.kind)
                .unwrap_or_else(|| panic!("seed {seed}: {:?} lost", p.kind));
            assert_eq!(same, p, "seed {seed}");
        }
        added += all.problems.len() + all.many.len() + all.below.len()
            - (lines.problems.len() + lines.many.len() + lines.below.len());
    }
    assert!(added > 0, "the edges added nothing on 30 scenes at h = 2");
}

/// One pair overlapping at two corners 34 mm apart (b is a union of two cubes): the
/// pair's box holds both, and the volumes add up.
#[test]
fn far_apart_corners_of_one_pair_add_up() {
    let (mut b, c) = builder();
    let small = cube(&mut b, "c10b", 10.0, 10.0, 10.0);
    let s = 19.0;
    let two = b.add_solid(
        "two",
        &Solid::Boolean {
            op: crate::solid::BoolOp::Union,
            a: small,
            b: small,
            ta: Affine::translation([-s, -s, -s]),
            tb: Affine::translation([s, s, s]),
        },
    );
    let tv = vol(&mut b, "two", Some(two), vec![]);
    let g = world_of(
        &mut b,
        vec![at(c, [0.0; 3], false), at(tv, [0.0; 3], false)],
    );
    let (lines, all) = both(&g, 30.0);
    assert!(lines.problems.is_empty() && lines.below.is_empty());
    assert_eq!(all.problems.len(), 1, "{:?} {:?}", all.problems, all.unmet);
    let p = &all.problems[0];
    assert_eq!(p.found_by, Pass::Edges);
    near(p, 2.0);
    // Its segments are at both corners.
    assert!(p.bbox.lo[0] < -8.0 && p.bbox.hi[0] > 8.0, "{:?}", p.bbox);
}

/// A polycone mother with a section plane at z = 0 (same radii on both sides): the
/// chords of its outer circle there (60 per turn) run inside it, their middles at
/// 50·cos 3° = 49.93 mm from the axis, so a tube daughter of radius 49.95 holds them.
/// They are no surface of the mother: no seed.
#[test]
fn a_mother_segment_inside_it_seeds_nothing() {
    let mut b = Builder::new();
    b.add_material("m");
    let plane = |z: f64| crate::solid::ZPlane {
        z,
        rmin: 0.0,
        rmax: 50.0,
    };
    let m = b.add_solid(
        "pcon",
        &Solid::Polycone {
            phi: Phi::FULL,
            planes: vec![plane(-10.0), plane(0.0), plane(0.0), plane(10.0)],
        },
    );
    let t = b.add_solid(
        "t",
        &Solid::Tube {
            rmin: 0.0,
            rmax: 49.95,
            dz: 9.0,
            phi: Phi::FULL,
        },
    );
    let tv = vol(&mut b, "t", Some(t), vec![]);
    let world = vol(&mut b, "pcon", Some(m), vec![at(tv, [0.0; 3], false)]);
    let g = b.build(world).unwrap();
    let o = CheckOptions {
        edge_reach: true,
        min_depth: 0.0,
        ..opts(30.0)
    };
    let r = g.check(None, &o).unwrap();
    assert_eq!(r.seeds, 0);
    assert!(r.problems.is_empty() && r.below.is_empty(), "{:?}", r.below);
}

/// A turned cube's edge 1e-4 mm out of the world's +x face: a prism too thin for any
/// finer line. Without `edge_reach` an unmet seed; with it, reported by its reach from
/// the edge, its depth and volume not measured.
#[test]
fn an_edge_no_line_meets_is_reported_by_its_reach() {
    let (mut b, c) = builder();
    let (s, k) = (
        std::f64::consts::FRAC_1_SQRT_2,
        10.0 * std::f64::consts::SQRT_2,
    );
    let out = 1e-4;
    let turned = Affine::from_local_to_parent(
        [[s, -s, 0.0], [s, s, 0.0], [0.0, 0.0, 1.0]],
        [100.0 - k + out, 0.0, 0.0],
    )
    .unwrap();
    let g = world_of(
        &mut b,
        vec![Placement {
            name: "turned".into(),
            copy_number: 0,
            volume: c,
            transform: turned,
            many: false,
        }],
    );
    let o = CheckOptions {
        min_depth: 0.0,
        ..opts(30.0)
    };
    let plain = g.check(None, &o).unwrap();
    assert!(plain.problems.is_empty() && plain.below.is_empty());
    assert_eq!(plain.unmet.len(), 1);
    let r = g
        .check(
            None,
            &CheckOptions {
                edge_reach: true,
                ..o.clone()
            },
        )
        .unwrap();
    assert!(r.unmet.is_empty());
    assert_eq!(r.problems.len(), 1, "{:?}", r.problems);
    let p = &r.problems[0];
    assert_eq!(p.found_by, Pass::EdgesAlone);
    assert_eq!(p.kind, ProblemKind::Protrusion { d: 0 });
    assert!((p.reach - out).abs() < 1e-3 * out, "reach {}", p.reach);
    assert_eq!((p.depth, p.estimate, p.segments), (0.0, 0.0, 0));
    // At the threshold 1e-3 mm: below it, by its reach.
    let r = g
        .check(
            None,
            &CheckOptions {
                edge_reach: true,
                ..opts(30.0)
            },
        )
        .unwrap();
    assert!(r.problems.is_empty() && r.below.len() == 1);
}

/// With `edge_reach`, on random scenes at the default threshold: no problem is lost, none
/// gets shallower or reaches less far, and the seeds no finer line met are added.
#[test]
fn edge_reach_only_adds() {
    for seed in 0..30 {
        let g = testkit::scene(seed);
        let o = opts(2.0);
        let plain = g.check(None, &o).unwrap();
        let er = g
            .check(
                None,
                &CheckOptions {
                    edge_reach: true,
                    ..o.clone()
                },
            )
            .unwrap();
        let all = |c: &Check| -> Vec<Problem> {
            c.problems
                .iter()
                .chain(&c.many)
                .chain(&c.below)
                .cloned()
                .collect()
        };
        let (a, b) = (all(&plain), all(&er));
        for p in &a {
            let q = b
                .iter()
                .find(|q| q.volume == p.volume && q.kind == p.kind)
                .unwrap_or_else(|| panic!("seed {seed}: {:?} lost", p.kind));
            assert!(
                q.depth >= p.depth && q.reach >= p.reach,
                "seed {seed}: {p:?} {q:?}"
            );
        }
        assert_eq!(b.len(), a.len() + plain.unmet.len(), "seed {seed}");
        assert!(er.unmet.is_empty());
    }
}

/// Two cubes meeting in a thin wedge: b's face turned max/20 rad about z, 0 deep in a at
/// y = −10 and `max` at y = 10. Pass 1 meets it where it is thin and measures it below
/// the threshold; with `edge_reach` the pair goes through the edges too, and b's edge
/// at y = 10 reaches `max`.
#[test]
fn a_wedge_pass_1_meets_thinly_is_measured_by_the_edges() {
    let max: f64 = 1.2e-3;
    let tilt = max / 20.0;
    let (mut b, c) = builder();
    let (sn, cs) = (tilt.sin(), tilt.cos());
    // b's −x face through (10 − max/2, 0, 0), its normal turned by `tilt`.
    let x0 = 10.0 - 0.5 * max + 10.0 * cs;
    let turned = Affine::from_local_to_parent(
        [[cs, -sn, 0.0], [sn, cs, 0.0], [0.0, 0.0, 1.0]],
        [x0, 0.0, 0.0],
    )
    .unwrap();
    let g = world_of(
        &mut b,
        vec![
            at(c, [0.0; 3], false),
            Placement {
                name: "turned".into(),
                copy_number: 0,
                volume: c,
                transform: turned,
                many: false,
            },
        ],
    );
    for seed in [1, 2, 3] {
        let o = CheckOptions { seed, ..opts(30.0) };
        let plain = g.check(None, &o).unwrap();
        let kind = ProblemKind::Overlap { a: 0, b: 1 };
        let p = plain.below.iter().find(|p| p.kind == kind);
        let Some(p) = p.filter(|p| p.found_by == Pass::Lines) else {
            continue; // pass 1 did not meet it thinly with this seed
        };
        assert!(
            plain.problems.is_empty() && p.reach < max * 0.9,
            "seed {seed}: {p:?}"
        );
        let er = g
            .check(
                None,
                &CheckOptions {
                    edge_reach: true,
                    ..o
                },
            )
            .unwrap();
        assert_eq!(er.problems.len(), 1, "seed {seed}: {:?}", er.below);
        let q = &er.problems[0];
        assert_eq!(q.kind, kind);
        assert!(
            (q.reach - max).abs() < 0.02 * max,
            "seed {seed}: reach {} vs {max}",
            q.reach
        );
        return;
    }
    panic!("pass 1 met the wedge thinly with none of the seeds");
}

/// A boolean seam: a box minus a tube whose side runs along the box's edge at x = y = 10
/// (the hole takes the box's quarter there), and a small cube around that edge. The edge
/// is kept, on the boundary of the difference, and runs inside the cube, but the
/// difference has no inside next to it: nothing within √2·5 mm of it, so the cube
/// overlaps nothing. A seed met by no finer line, never a problem, with or without `edge_reach`.
#[test]
fn a_boolean_seam_inside_another_solid_is_no_problem() {
    let mut b = Builder::new();
    b.add_material("m");
    let bx = cube(&mut b, "c10", 10.0, 10.0, 10.0);
    let r = 5.0;
    let c = 10.0 - r * std::f64::consts::FRAC_1_SQRT_2;
    let hole = b.add_solid(
        "hole",
        &Solid::Tube {
            rmin: 0.0,
            rmax: r,
            dz: 20.0,
            phi: Phi::FULL,
        },
    );
    let cut = b.add_solid(
        "cut",
        &Solid::Boolean {
            op: crate::solid::BoolOp::Subtraction,
            a: bx,
            b: hole,
            ta: Affine::IDENTITY,
            tb: Affine::translation([-c, -c, 0.0]),
        },
    );
    let cv = vol(&mut b, "cut", Some(cut), vec![]);
    let small = cube(&mut b, "c2", 2.0, 2.0, 2.0);
    let sv = vol(&mut b, "small", Some(small), vec![]);
    let g = world_of(
        &mut b,
        vec![at(cv, [0.0; 3], false), at(sv, [10.0, 10.0, 0.0], false)],
    );
    // The scene is as described: the seam point is on the difference's boundary with
    // only outside around it, and inside the small cube.
    let p = [10.0, 10.0, 0.0];
    assert_eq!(g.contains(cut, p), Contains::Surface);
    assert_eq!(g.contains(cut, [9.0, 9.0, 0.0]), Contains::Outside);
    assert_eq!(g.contains(cut, [9.0, 2.0, 0.0]), Contains::Inside);
    for edge_reach in [false, true] {
        let o = CheckOptions {
            edge_reach,
            min_depth: 0.0,
            ..opts(30.0)
        };
        let r = g.check(None, &o).unwrap();
        assert!(
            r.seeds > 0,
            "edge_reach {edge_reach}: the seam seeds nothing"
        );
        assert_eq!(r.unmet.len(), 1, "edge_reach {edge_reach}");
        assert!(
            r.problems.is_empty() && r.below.is_empty(),
            "edge_reach {edge_reach}: {:?} {:?}",
            r.problems,
            r.below
        );
    }
}

#[test]
fn check_with_progress_reports_and_cancels_and_world_bbox() {
    use std::sync::atomic::AtomicBool;

    let (mut b, c) = builder();
    let g = world_of(
        &mut b,
        vec![at(c, [-5.0, 0.0, 0.0], false), at(c, [5.0, 0.0, 0.0], false)],
    );
    let o = opts(5.0);
    // 1. Pre-cancelled returns Ok(None) immediately.
    let yes = AtomicBool::new(true);
    let mut steps = Vec::new();
    let res = g
        .check_with_progress(None, &o, &yes, &mut |s| steps.push(s.to_string()))
        .unwrap();
    assert!(res.is_none());
    assert!(steps.is_empty());

    // 2. Uncancelled reports progress steps and matches `check`.
    let no = AtomicBool::new(false);
    let expected = g.check(None, &o).unwrap();
    let got = g
        .check_with_progress(None, &o, &no, &mut |s| steps.push(s.to_string()))
        .unwrap()
        .expect("not cancelled");
    assert!(!steps.is_empty());
    assert_eq!(got.problems.len(), expected.problems.len());
    assert_eq!(got.problems[0].depth, expected.problems[0].depth);

    // 3. Representative world_bbox contains the overlap region [-5..5, -10..10, -10..10].
    let wb = got.problems[0].world_bbox(&g).expect("placed below world");
    assert!(wb.lo[0] < -4.0 && wb.hi[0] > 4.0, "{wb:?}");
    assert!(wb.lo[1] < -9.0 && wb.hi[1] > 9.0, "{wb:?}");
}
