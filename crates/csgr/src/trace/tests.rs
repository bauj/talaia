//! Tracing against brute force and against point location, on the random scenes of the
//! locate tests (llevant's contracts for `trace`).

use super::*;
use crate::geometry::{Builder, Placement, Volume, VolumeKind};
use crate::locate::GridMode;
use crate::reference::{self, on_surface_next_to};
use crate::solid::Solid;
use crate::testkit::{Rng, points, scene};
use crate::vec3::normalize;

const MODES: [GridMode; 3] = [GridMode::Auto, GridMode::Always, GridMode::Off];

/// Random lines across the world, lines through points inside placed solids, and
/// axis-parallel ones through them (coincident faces, grazing runs).
fn lines(g: &Geometry, seed: u64, n: usize) -> Vec<Line> {
    let mut r = Rng(seed.wrapping_mul(0x94d049bb133111eb) | 1);
    let pts = points(g, seed + 77, n);
    pts.iter()
        .enumerate()
        .map(|(i, &p)| match i % 3 {
            0 => {
                let o = [0, 1, 2].map(|_| r.f(-22.0, 22.0));
                let d = normalize([0, 1, 2].map(|_| r.f(-1.0, 1.0)));
                Line::new(o, d, 0.0, r.f(5.0, 60.0))
            }
            1 => {
                let d = normalize([0, 1, 2].map(|_| r.f(-1.0, 1.0)));
                Line::new(p, d, -r.f(1.0, 30.0), r.f(1.0, 30.0))
            }
            _ => {
                let mut d = [0.0; 3];
                d[r.below(3)] = if r.chance(0.5) { 1.0 } else { -1.0 };
                Line::new(p, d, -30.0, 30.0)
            }
        })
        .collect()
}

fn show(segs: &[Segment]) -> String {
    segs.iter()
        .map(|s| {
            format!(
                "  [{:.9}, {:.9}] {:?} {:?} inv {:?} ({:?} → {:?})",
                s.t0,
                s.t1,
                s.label.status,
                s.label.path,
                s.label.involved,
                s.surface_in,
                s.surface_out
            )
        })
        .collect::<Vec<_>>()
        .join("\n")
}

#[test]
fn fast_traces_agree_with_brute_force() {
    let mut segments = 0;
    for seed in 0..40 {
        let mut g = scene(seed);
        let ls = lines(&g, seed, 300);
        let brute = reference::trace(&g, &ls).unwrap();
        for mode in MODES {
            g.set_grid_mode(mode);
            let fast = g.trace(&ls).unwrap();
            for (i, l) in ls.iter().enumerate() {
                let (a, b) = (fast.line(i), brute.line(i));
                segments += a.len();
                assert!(
                    traces_agree(&g, l, &a, &b),
                    "{mode:?}, seed {seed}, line {i} {l:?}\nfast\n{}\nbrute\n{}",
                    show(&a),
                    show(&b)
                );
            }
        }
    }
    assert!(segments > 100_000, "{segments} segments");
}

/// The full segments at level `n`: labels cut, neighbours with the same label merged.
fn cut_segments(g: &Geometry, segs: &[Segment], n: u32) -> Vec<Segment> {
    let mut out: Vec<Segment> = Vec::new();
    for s in segs {
        let label = s.label.at_level(g, n);
        match out.last_mut() {
            Some(p) if p.label == label && p.t1 == s.t0 => {
                p.t1 = s.t1;
                p.surface_out = s.surface_out;
            }
            _ => out.push(Segment { label, ..s.clone() }),
        }
    }
    out
}

/// `--level` along lines: fast and brute force give the full segments cut there.
#[test]
fn levels_cut_full_traces() {
    let (mut lines_cut, mut checked) = (0, 0);
    for seed in 0..40 {
        let mut g = scene(seed);
        let ls = lines(&g, seed + 7, 150);
        let full = reference::trace(&g, &ls).unwrap();
        for n in 0..4 {
            let depth = Depth::Level(n);
            let brute = reference::trace_to(&g, &ls, depth).unwrap();
            for mode in MODES {
                g.set_grid_mode(mode);
                let fast = g.trace_to(&ls, depth).unwrap();
                for (i, l) in ls.iter().enumerate() {
                    let want = cut_segments(&g, &full.line(i), n);
                    lines_cut += usize::from(want.len() < full.line(i).len());
                    checked += 1;
                    for (what, got) in [("brute", brute.line(i)), ("fast", fast.line(i))] {
                        assert!(
                            got == want || traces_agree(&g, l, &got, &want),
                            "{what} {mode:?}, seed {seed}, level {n}, line {i}\ngot\n{}\nwant\n{}",
                            show(&got),
                            show(&want)
                        );
                    }
                }
            }
        }
    }
    assert!(lines_cut > 1000, "{lines_cut} of {checked} lines cut");
}

#[test]
fn segments_cover_each_line_exactly() {
    for seed in 0..20 {
        let g = scene(seed);
        let ls = lines(&g, seed, 300);
        let tr = g.trace(&ls).unwrap();
        for (i, l) in ls.iter().enumerate() {
            let segs = tr.line(i);
            assert_eq!(segs.first().unwrap().t0, l.t_min);
            assert_eq!(segs.last().unwrap().t1, l.t_max);
            for w in segs.windows(2) {
                assert_eq!(w[0].t1, w[1].t0, "seed {seed}, line {i}");
                assert!(w[0].label != w[1].label || w[0].t1 == w[0].t0);
            }
            assert!(segs.iter().all(|s| s.t0 <= s.t1));
        }
    }
}

#[test]
fn points_along_segments_have_their_labels() {
    let (mut checked, mut band) = (0, 0);
    for seed in 0..40 {
        let g = scene(seed);
        let ls = lines(&g, seed, 300);
        let tr = g.trace(&ls).unwrap();
        for (i, l) in ls.iter().enumerate() {
            for s in tr.line(i) {
                if s.t1 - s.t0 < 1e-4 {
                    continue;
                }
                for f in [0.5, 0.123, 0.877] {
                    let t = s.t0 + f * (s.t1 - s.t0);
                    let p = reference::locate(&g, l.at(t));
                    checked += 1;
                    if p == s.label {
                        continue;
                    }
                    band += 1;
                    assert!(
                        on_surface_next_to(&p, &s.label),
                        "seed {seed}, line {i}, t {t}: point {p:?}, segment {:?}\n{}",
                        s.label,
                        show(&tr.line(i))
                    );
                }
            }
        }
    }
    assert!(
        checked > 50_000 && band * 1000 < checked,
        "{band} of {checked}"
    );
}

#[test]
fn results_do_not_depend_on_thread_count() {
    let g = scene(5);
    let ls = lines(&g, 5, 3000);
    let run = |n| {
        rayon::ThreadPoolBuilder::new()
            .num_threads(n)
            .build()
            .unwrap()
            .install(|| g.trace(&ls).unwrap())
    };
    let one = run(1);
    assert_eq!(one, run(4));
    assert_eq!(one, run(7));
}

#[test]
fn bad_lines_are_errors() {
    let g = scene(1);
    assert!(
        g.trace(&[Line {
            origin: [0.0; 3],
            dir: [2.0, 0.0, 0.0],
            t_min: 0.0,
            t_max: 1.0
        }])
        .is_err()
    );
    assert!(
        g.trace(&[Line {
            origin: [0.0; 3],
            dir: [1.0, 0.0, 0.0],
            t_min: 1.0,
            t_max: 0.0
        }])
        .is_err()
    );
    assert!(
        g.trace(&[Line::new([0.0; 3], [1.0, 0.0, 0.0], 0.0, f64::INFINITY)])
            .is_err()
    );
}

/// A world box of half size 10 with a box of half size 1 at x = 3, holding a box of half
/// size 0.5: the line along x, from outside to outside.
#[test]
fn a_line_through_nested_boxes() {
    let mut b = Builder::new();
    b.add_material("m");
    let cube = |b: &mut Builder, h: f64| {
        b.add_solid(
            format!("c{h}"),
            &Solid::Box {
                dx: h,
                dy: h,
                dz: h,
            },
        )
    };
    let (s10, s1, s05) = (cube(&mut b, 10.0), cube(&mut b, 1.0), cube(&mut b, 0.5));
    let small = b.add_volume(Volume {
        name: "small".into(),
        kind: VolumeKind::Solid {
            solid: s05,
            material: 0,
        },
        placements: 0..0,
    });
    let pl = b.add_placements([Placement {
        name: "ps".into(),
        copy_number: 0,
        volume: small,
        transform: Affine::IDENTITY,
        many: false,
    }]);
    let holder = b.add_volume(Volume {
        name: "holder".into(),
        kind: VolumeKind::Solid {
            solid: s1,
            material: 0,
        },
        placements: pl,
    });
    let pw = b.add_placements([Placement {
        name: "ph".into(),
        copy_number: 0,
        volume: holder,
        transform: Affine::translation([-3.0, 0.0, 0.0]),
        many: false,
    }]);
    let world = b.add_volume(Volume {
        name: "world".into(),
        kind: VolumeKind::Solid {
            solid: s10,
            material: 0,
        },
        placements: pw.clone(),
    });
    let g = b.build(world).unwrap();
    let segs = g
        .trace_line(&Line::new([-20.0, 0.1, 0.2], [1.0, 0.0, 0.0], 0.0, 40.0))
        .unwrap();
    let got: Vec<(f64, f64, Status, usize)> = segs
        .iter()
        .map(|s| (s.t0, s.t1, s.label.status, s.label.path.len()))
        .collect();
    let close = |a: f64, b: f64| (a - b).abs() < 1e-6;
    let want = [
        (0.0, 10.0, Status::Outside, 0),
        (10.0, 22.0, Status::Inside, 0),
        (22.0, 22.5, Status::Inside, 1),
        (22.5, 23.5, Status::Inside, 2),
        (23.5, 24.0, Status::Inside, 1),
        (24.0, 30.0, Status::Inside, 0),
        (30.0, 40.0, Status::Outside, 0),
    ];
    assert_eq!(got.len(), want.len(), "{}", show(&segs));
    for (g, w) in got.iter().zip(&want) {
        assert!(
            close(g.0, w.0) && close(g.1, w.1) && g.2 == w.2 && g.3 == w.3,
            "{}",
            show(&segs)
        );
    }
    // Entering and leaving the boxes is on their faces.
    assert!(
        segs[1..6]
            .iter()
            .all(|s| s.surface_in.is_some() && s.surface_out.is_some())
    );
}

/// Segment ends name the primitive solid whose surface they are on, through booleans:
/// a box with a tube cut out of it, the tube moved by the boolean.
#[test]
fn surfaces_name_their_primitive_solid_and_face() {
    use crate::solid::{BoolOp, Phi};
    let mut b = Builder::new();
    b.add_material("m");
    let world_s = b.add_solid(
        "world_box",
        &Solid::Box {
            dx: 10.0,
            dy: 10.0,
            dz: 10.0,
        },
    );
    let outer = b.add_solid(
        "outer",
        &Solid::Box {
            dx: 5.0,
            dy: 5.0,
            dz: 5.0,
        },
    );
    let hole = b.add_solid(
        "hole",
        &Solid::Tube {
            rmin: 0.0,
            rmax: 2.0,
            dz: 6.0,
            phi: Phi::FULL,
        },
    );
    let cut = b.add_solid(
        "cut",
        &Solid::Boolean {
            op: BoolOp::Subtraction,
            a: outer,
            b: hole,
            ta: Affine::IDENTITY,
            tb: Affine::translation([-1.0, 0.0, 0.0]),
        },
    );
    let v = b.add_volume(Volume {
        name: "v".into(),
        kind: VolumeKind::Solid {
            solid: cut,
            material: 0,
        },
        placements: 0..0,
    });
    let pl = b.add_placements([Placement {
        name: "pv".into(),
        copy_number: 0,
        volume: v,
        transform: Affine::IDENTITY,
        many: false,
    }]);
    let world = b.add_volume(Volume {
        name: "world".into(),
        kind: VolumeKind::Solid {
            solid: world_s,
            material: 0,
        },
        placements: pl,
    });
    let g = b.build(world).unwrap();
    assert_eq!(g.faces.len(), g.shapes.len());
    let segs = g
        .trace_line(&Line::new([-20.0, 0.1, 0.2], [1.0, 0.0, 0.0], 0.0, 40.0))
        .unwrap();
    let name = |s: Option<u32>| {
        s.map(|s| {
            let f = g.faces[s as usize];
            (g.solids[f.solid as usize].name.as_str(), f.face)
        })
    };
    let got: Vec<_> = segs
        .iter()
        .map(|s| (name(s.surface_in), name(s.surface_out)))
        .collect();
    // Boxes are lowered as x, y, z slabs (faces −x, +x, −y, …); a tube as its z slab,
    // then its outer radius (face 2).
    let want = [
        (None, Some(("world_box", 0))),
        (Some(("world_box", 0)), Some(("outer", 0))),
        (Some(("outer", 0)), Some(("hole", 2))),
        (Some(("hole", 2)), Some(("hole", 2))),
        (Some(("hole", 2)), Some(("outer", 1))),
        (Some(("outer", 1)), Some(("world_box", 1))),
        (Some(("world_box", 1)), None),
    ];
    assert_eq!(got, want, "{}", show(&segs));
}

/// Daughters touching along faces that coincide up to rounding: a ring of 360 φ slices
/// placed by rotation (ATLAS's STAC) and a stack of 50 boxes placed by translation. Run
/// ends within the tolerance are snapped, so no sliver of mother or overlap shows
/// between neighbours.
#[test]
fn touching_daughters_leave_no_slivers() {
    use crate::solid::Phi;
    use crate::transform::rotation;
    let mut b = Builder::new();
    b.add_material("m");
    let slice = b.add_solid(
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
    let plate = b.add_solid(
        "plate",
        &Solid::Box {
            dx: 0.037,
            dy: 40.0,
            dz: 40.0,
        },
    );
    let vol = |b: &mut Builder, name: &str, solid| {
        b.add_volume(Volume {
            name: name.into(),
            kind: VolumeKind::Solid { solid, material: 0 },
            placements: 0..0,
        })
    };
    let (vs, vp) = (vol(&mut b, "slice", slice), vol(&mut b, "plate", plate));
    let mut pl: Vec<Placement> = (0..360)
        .map(|k| Placement {
            name: format!("s{k}"),
            copy_number: k,
            volume: vs,
            transform: Affine::new(rotation([0.0, 0.0, 1.0], -(k as f64)), [0.0; 3]).unwrap(),
            many: false,
        })
        .collect();
    pl.extend((0..50).map(|k| Placement {
        name: format!("p{k}"),
        copy_number: k,
        volume: vp,
        // Plates 0.074 thick, side by side from x = -1.85 (in the ring's bore).
        transform: Affine::translation([-(-1.85 + 0.037 + 0.074 * k as f64), 0.0, 0.0]),
        many: false,
    }));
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
    let g = b.build(world).unwrap();
    let mut r = Rng(9);
    let mut ls: Vec<Line> = (0..400)
        .map(|_| {
            // Round the ring, near the slices' common radius.
            let tau = std::f64::consts::TAU;
            let (a0, a1) = (r.f(0.0, tau), r.f(0.0, tau));
            let (r0, r1) = (r.f(155.0, 190.0), r.f(155.0, 190.0));
            Line::between(
                [r0 * a0.cos(), r0 * a0.sin(), r.f(-200.0, 200.0)],
                [r1 * a1.cos(), r1 * a1.sin(), r.f(-200.0, 200.0)],
            )
        })
        .collect();
    // Across the plates.
    ls.extend((0..200).map(|_| {
        Line::between(
            [-3.0, r.f(-30.0, 30.0), r.f(-30.0, 30.0)],
            [3.0, r.f(-30.0, 30.0), r.f(-30.0, 30.0)],
        )
    }));
    let fast = g.trace(&ls).unwrap();
    let brute = reference::trace(&g, &ls).unwrap();
    for (i, l) in ls.iter().enumerate() {
        let segs = fast.line(i);
        assert!(
            traces_agree(&g, l, &segs, &brute.line(i)),
            "line {i}\n{}",
            show(&segs)
        );
        for s in &segs {
            let short = s.t1 - s.t0 < 1e-6;
            let sliver = short && matches!(s.label.status, Status::Inside | Status::Overlap);
            assert!(!sliver, "line {i}: a sliver\n{}", show(&segs));
        }
    }
}

/// A trace that stops at the first segment a rule holds for gives the whole trace's
/// segments up to that one, exactly (that one may end sooner: nothing after it is
/// merged in).
#[test]
fn a_stopped_trace_is_the_start_of_the_whole_trace() {
    let mut stopped = 0;
    for seed in 0..40 {
        let g = scene(seed);
        let ls = lines(&g, seed, 300);
        for salt in 0..3u32 {
            // A rule on labels: holds for about a third of them.
            let rule = move |key: &[u32], _: &mut Vec<u32>| {
                let h = key.iter().fold(salt.wrapping_add(17), |h, &k| {
                    h.wrapping_mul(31).wrapping_add(k)
                });
                h.wrapping_mul(0x9e37_79b9) >> 29 < 3
            };
            let stop: &StopAt<'_> = &rule;
            let mut whole = Tracer::new(&g, false, Depth::All);
            let mut part = Tracer::new(&g, false, Depth::All);
            part.stop = Some(stop);
            let (mut a, mut b) = (Vec::new(), Vec::new());
            for (i, l) in ls.iter().enumerate() {
                whole.line(l, &mut a);
                part.line(l, &mut b);
                let key = |tr: &Tracer<'_>, s: &Seg| tr.keys()[s.key.0..s.key.1].to_vec();
                let first = a
                    .iter()
                    .position(|s| rule(&key(&whole, s), &mut Vec::new()));
                let n = first.map_or(a.len(), |k| k + 1);
                let ctx = || format!("seed {seed} salt {salt} line {i} {l:?}");
                assert_eq!(b.len(), n, "{}", ctx());
                assert_eq!(part.stopped, first.is_some(), "{}", ctx());
                for (k, (x, y)) in a.iter().zip(&b).enumerate() {
                    assert_eq!(key(&whole, x), key(&part, y), "{} segment {k}", ctx());
                    assert_eq!((x.t0, x.s0), (y.t0, y.s0), "{} segment {k}", ctx());
                    if k + 1 < n {
                        assert_eq!((x.t1, x.s1), (y.t1, y.s1), "{} segment {k}", ctx());
                    } else {
                        assert!(y.t1 <= x.t1, "{} segment {k}", ctx());
                    }
                }
                stopped += first.is_some() as usize;
            }
        }
    }
    assert!(stopped > 10_000, "{stopped} stopped");
}
