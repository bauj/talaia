//! First hits against brute-force tracing, cutaways, cameras and what a view shows.

use super::*;
use crate::bbox::Aabb;
use crate::geometry::{Builder, Placement, Volume};
use crate::locate::encode;
use crate::reference;
use crate::solid::Solid;
use crate::testkit::{Rng, scene};
use crate::transform::Affine;
use crate::vec3::{add, normalize, sub};
use crate::view::{Clip, Cutaway};

fn cube(b: &mut Builder, name: &str, h: f64) -> u32 {
    b.add_solid(
        name,
        &Solid::Box {
            dx: h,
            dy: h,
            dz: h,
        },
    )
}

fn vol(b: &mut Builder, name: &str, solid: u32, material: u32, pl: Vec<Placement>) -> u32 {
    let placements = b.add_placements(pl);
    b.add_volume(Volume {
        name: name.into(),
        kind: VolumeKind::Solid { solid, material },
        placements,
    })
}

/// Mother → daughter: the daughter centred at `c`.
fn at(volume: u32, c: Vec3) -> Placement {
    Placement {
        name: format!("p{volume}"),
        copy_number: 0,
        volume,
        transform: Affine::translation(c.map(|x| -x)),
        many: false,
    }
}

/// The first segment of brute-force tracing that `vis` shows.
fn brute_hit(g: &Geometry, r: &Line, vis: &Visibility<'_>) -> Option<(f64, Label)> {
    let tr = reference::trace_to(g, std::slice::from_ref(r), vis.depth()).unwrap();
    let mut key = Vec::new();
    let mut scratch = Vec::new();
    tr.line(0).into_iter().find_map(|s| {
        encode(&s.label, &mut key);
        vis.shows(g, &key, &mut scratch).then_some((s.t0, s.label))
    })
}

/// Rays from 300 mm away (so past two windows first) through random points of the
/// scene.
fn rays(seed: u64, n: usize) -> Vec<Line> {
    let mut r = Rng(seed.wrapping_add(7));
    (0..n)
        .map(|_| {
            let mut v = || [0, 1, 2].map(|_| r.f(-1.0, 1.0));
            let (d, aim) = (normalize(v()), scale(v(), 18.0));
            let origin = sub(aim, scale(d, 300.0));
            Line::new(origin, d, 0.0, 600.0)
        })
        .collect()
}

fn agree(g: &Geometry, h: &Hits, i: usize, want: Option<(f64, Label)>) -> bool {
    match (h.label(i), want) {
        (None, None) => true,
        (Some(l), Some((t, w))) => *l == w && (h.t[i] - t).abs() <= 4.0 * g.tolerance,
        _ => false,
    }
}

/// On random scenes, every hit is the first segment brute force shows: everything
/// drawn, then some volumes see-through and some instances hidden.
#[test]
fn hits_are_the_first_visible_segment_of_brute_force() {
    let mut hit = 0;
    for seed in 0..30 {
        let g = scene(seed);
        let rs = rays(seed, 200);
        let mut r = Rng(seed + 3);
        let hidden: Vec<u32> = (0..g.placements.len() as u32)
            .filter(|_| r.chance(0.2))
            .collect();
        let filter = |path: &[u32]| !path.iter().any(|p| hidden.contains(p));
        let all = Visibility::all(&g);
        let mut some = Visibility::all(&g);
        for d in some.drawn.iter_mut() {
            if r.chance(0.3) {
                *d = false;
            }
        }
        some.instances = Some(&filter);
        for vis in [&all, &some] {
            let h = g.first_hits(&rs, vis).unwrap();
            for (i, ray) in rs.iter().enumerate() {
                let want = brute_hit(&g, ray, vis);
                assert!(
                    agree(&g, &h, i, want.clone()),
                    "seed {seed} ray {i}: {:?} at {} vs {want:?}",
                    h.label(i),
                    h.t[i]
                );
                hit += h.label(i).is_some() as usize;
            }
        }
    }
    assert!(hit > 1000, "{hit} hits");
}

/// With a level, hits are those of brute force traced down to it, a volume at the
/// level drawn whatever its flag.
#[test]
fn levels_draw_their_volumes_solid() {
    for seed in 0..10 {
        let g = scene(seed);
        let rs = rays(seed, 100);
        for level in 0..2 {
            let mut vis = Visibility::all(&g);
            vis.drawn.iter_mut().for_each(|d| *d = false);
            vis.level = Some(level);
            let h = g.first_hits(&rs, &vis).unwrap();
            for (i, ray) in rs.iter().enumerate() {
                let want = brute_hit(&g, ray, &vis);
                if let Some((_, l)) = &want
                    && l.status == Status::Inside
                {
                    assert_eq!(l.path.len(), level as usize + 1);
                }
                assert!(agree(&g, &h, i, want), "seed {seed} level {level} ray {i}");
            }
        }
    }
}

/// A cube's face 0.3 mm before the first window's end: the hit is on the face, with
/// its surface and normal, not at the next window's start.
#[test]
fn a_face_at_a_window_end_keeps_its_surface() {
    let mut b = Builder::new();
    let m = b.add_material("m");
    let c = cube(&mut b, "c", 10.0);
    let cv = vol(&mut b, "c", c, m, vec![]);
    let w = cube(&mut b, "w", 1000.0);
    let world = vol(&mut b, "w", w, m, vec![at(cv, [0.0; 3])]);
    let g = b.build(world).unwrap();
    let vis = Visibility::all(&g);
    for gap in [0.3, 0.0, -0.3, 1.5] {
        let x0 = -10.0 - FIRST_WINDOW + gap;
        let r = Line::new([x0, 0.1, 0.2], [1.0, 0.0, 0.0], 0.0, 500.0);
        let h = g.first_hits(&[r], &vis).unwrap();
        assert!(
            (h.t[0] - (FIRST_WINDOW - gap)).abs() < 1e-9,
            "gap {gap}: t {}",
            h.t[0]
        );
        assert_ne!(h.surface[0], NO_SURFACE, "gap {gap}");
        assert!(
            (h.normal[0][0] + 1.0).abs() < 1e-12,
            "gap {gap}: {:?}",
            h.normal[0]
        );
    }
}

/// Normals are unit vectors facing the ray, along the face of a turned cube.
#[test]
fn normals_face_the_ray_in_the_world_frame() {
    let mut b = Builder::new();
    let m = b.add_material("m");
    let c = cube(&mut b, "c", 10.0);
    let cv = vol(&mut b, "c", c, m, vec![]);
    let (s, k) = (0.6, 0.8);
    // Turned about z: the cube's +x face normal is (0.6, 0.8, 0) in the world.
    let turn = Affine::from_local_to_parent([[s, -k, 0.0], [k, s, 0.0], [0.0, 0.0, 1.0]], [0.0; 3])
        .unwrap();
    let w = cube(&mut b, "w", 100.0);
    let world = vol(
        &mut b,
        "w",
        w,
        m,
        vec![Placement {
            name: "turned".into(),
            copy_number: 0,
            volume: cv,
            transform: turn,
            many: false,
        }],
    );
    let g = b.build(world).unwrap();
    let n = [s, k, 0.0];
    let r = Line::new(scale(n, 50.0), scale(n, -1.0), 0.0, 100.0);
    let h = g.first_hits(&[r], &Visibility::all(&g)).unwrap();
    assert!((h.t[0] - 40.0).abs() < 1e-9);
    for i in 0..3 {
        assert!((h.normal[0][i] - n[i]).abs() < 1e-12, "{:?}", h.normal[0]);
    }
    // A ray from inside the cube starts in it: no surface, no normal.
    let r = Line::new([0.0; 3], [0.0, 0.0, 1.0], 0.0, 50.0);
    let h = g.first_hits(&[r], &Visibility::all(&g)).unwrap();
    assert_eq!(
        (h.t[0], h.surface[0], h.normal[0]),
        (0.0, NO_SURFACE, [0.0; 3])
    );
}

/// Two cubes overlapping: a ray meeting the overlap first stops there (an `Overlap`
/// label); without problems it goes on to the cube behind; hiding one of the two
/// hides the overlap too.
#[test]
fn an_overlap_stops_the_ray() {
    let mut b = Builder::new();
    let m = b.add_material("m");
    let c = cube(&mut b, "c", 10.0);
    let cv = vol(&mut b, "c", c, m, vec![]);
    let w = cube(&mut b, "w", 100.0);
    let world = vol(
        &mut b,
        "w",
        w,
        m,
        vec![at(cv, [0.0; 3]), at(cv, [15.0, 0.0, 0.0])],
    );
    let g = b.build(world).unwrap();
    // Along y through x = 7.5, in both cubes.
    let r = Line::new([7.5, -50.0, 0.0], [0.0, 1.0, 0.0], 0.0, 100.0);
    let vis = Visibility::all(&g);
    let h = g.first_hits(&[r], &vis).unwrap();
    assert_eq!(h.label(0).unwrap().status, Status::Overlap);
    assert!((h.t[0] - 40.0).abs() < 1e-9);
    // Along x from -50: the first cube, then the overlap from x = 5.
    let r = Line::new([-50.0, 0.0, 0.0], [1.0, 0.0, 0.0], 0.0, 100.0);
    let h = g.first_hits(&[r], &vis).unwrap();
    assert_eq!(h.label(0).unwrap().status, Status::Inside);
    let mut off = Visibility::all(&g);
    off.problems = false;
    let r = Line::new([7.5, -50.0, 0.0], [0.0, 1.0, 0.0], 0.0, 100.0);
    let h = g.first_hits(&[r], &off).unwrap();
    assert!(h.label(0).is_none(), "{:?}", h.label(0));
    // Hiding both cubes leaves their overlap shown, as in llevant.
    let none = |p: &[u32]| p.is_empty();
    let mut hidden = Visibility::all(&g);
    hidden.instances = Some(&none);
    let h = g.first_hits(&[r], &hidden).unwrap();
    assert_eq!(h.label(0).unwrap().status, Status::Overlap);
    // Problems of one of the two only: still shown; of neither: not.
    let first = |p: &[u32]| p == [0];
    hidden.problems_of = Some(&first);
    let h = g.first_hits(&[r], &hidden).unwrap();
    assert_eq!(h.label(0).unwrap().status, Status::Overlap, "one involved");
    hidden.problems_of = Some(&none);
    let h = g.first_hits(&[r], &hidden).unwrap();
    assert!(h.label(0).is_none());
}

/// Air and vacuum are see-through by default: a ray goes through an air box to the
/// steel cube inside it.
#[test]
fn air_is_see_through_by_default() {
    let mut b = Builder::new();
    let steel = b.add_material("steel");
    b.set_density(steel, Some(7.9));
    let air = b.add_material("air");
    b.set_density(air, Some(0.0012));
    let nist = b.add_material("G4_Galactic");
    let c = cube(&mut b, "c", 5.0);
    let cv = vol(&mut b, "c", c, steel, vec![]);
    let a = cube(&mut b, "a", 20.0);
    let av = vol(&mut b, "a", a, air, vec![at(cv, [0.0; 3])]);
    let v = cube(&mut b, "v", 40.0);
    let vv = vol(&mut b, "v", v, nist, vec![at(av, [0.0; 3])]);
    let w = cube(&mut b, "w", 100.0);
    let world = vol(&mut b, "w", w, steel, vec![at(vv, [0.0; 3])]);
    let g = b.build(world).unwrap();
    let r = Line::new([-90.0, 0.0, 0.0], [1.0, 0.0, 0.0], 0.0, 200.0);
    let h = g.first_hits(&[r], &Visibility::solid(&g)).unwrap();
    assert!((h.t[0] - 85.0).abs() < 1e-9, "t {}", h.t[0]);
    assert_eq!(h.label(0).unwrap().volume(&g), Some(cv));
    // Everything drawn but the world: the vacuum box first.
    let h = g.first_hits(&[r], &Visibility::all(&g)).unwrap();
    assert!((h.t[0] - 50.0).abs() < 1e-9, "t {}", h.t[0]);
}

/// The parts a cutaway keeps are the points it does not remove, on random cuts.
#[test]
fn kept_parts_are_what_is_not_removed() {
    let mut r = Rng(11);
    for case in 0..200 {
        let mut v = || [0, 1, 2].map(|_| r.f(-1.0, 1.0));
        let (p, n, o, d) = (v(), v(), v(), normalize(v()));
        let (a, z, b0, b1) = (v(), v(), v(), v());
        let bx = Aabb {
            lo: [0, 1, 2].map(|k| b0[k].min(b1[k])),
            hi: [0, 1, 2].map(|k| b0[k].max(b1[k])),
        };
        let cut = match case % 4 {
            0 => Cutaway::plane(Clip {
                point: p,
                normal: n,
            }),
            1 => Cutaway::wedge(p, a, z, 360.0 * r.f(0.0, 1.0), 360.0 * r.f(0.0, 1.0)),
            2 => Cutaway::keep_box(&bx),
            _ => Cutaway::remove_box(&bx).union(Cutaway::plane(Clip {
                point: p,
                normal: n,
            })),
        };
        let kept = cut.kept(o, d, -3.0, 3.0);
        for k in 0..600 {
            let t = -3.0 + 6.0 * (k as f64 + 0.5) / 600.0;
            let inside = kept.iter().any(|q| q.t0 < t && t < q.t1);
            let near = kept
                .iter()
                .any(|q| (q.t0 - t).abs() < 1e-9 || (q.t1 - t).abs() < 1e-9);
            if !near {
                assert_eq!(
                    inside,
                    !cut.removes(add(o, scale(d, t))),
                    "case {case} t {t}"
                );
            }
        }
        for q in &kept {
            if let Some(n) = q.normal {
                assert!(
                    dot(n, d) < 0.0,
                    "case {case}: the cut face's normal faces the ray"
                );
            }
        }
    }
}

/// A camera cut by a plane through a cube: the cube's pixels hit the cut face, with
/// the plane's normal; a fitted camera sees the whole box.
#[test]
fn a_cut_face_is_hit_with_its_normal() {
    let mut b = Builder::new();
    let m = b.add_material("m");
    let c = cube(&mut b, "c", 10.0);
    let cv = vol(&mut b, "c", c, m, vec![]);
    let w = cube(&mut b, "w", 100.0);
    let world = vol(&mut b, "w", w, m, vec![at(cv, [0.0; 3])]);
    let g = b.build(world).unwrap();
    let region = Aabb {
        lo: [-10.0; 3],
        hi: [10.0; 3],
    };
    let mut cam = Camera::fit(&region, [1.0, 0.0, 0.0], 31, 21);
    let vis = Visibility::all(&g);
    let plain = g.render(&cam, &vis).unwrap();
    // The cube fills the middle; every corner of the image misses.
    assert!(plain.label(15 + 10 * 31).is_some());
    assert!(plain.label(0).is_none() && plain.label(31 * 21 - 1).is_none());
    // Cut away x < 2 (towards the eye): the middle pixel hits the cut face at x = 2.
    cam.cut = Cutaway::plane(Clip {
        point: [2.0, 0.0, 0.0],
        normal: [-1.0, 0.0, 0.0],
    });
    let h = g.render(&cam, &vis).unwrap();
    let mid = 15 + 10 * 31;
    let p = cam.point(15, 10, h.t[mid]);
    assert!((p[0] - 2.0).abs() < 1e-9, "{p:?}");
    assert_eq!(h.surface[mid], NO_SURFACE);
    assert_eq!(h.normal[mid], [-1.0, 0.0, 0.0]);
    // Orthographic: every ray along +x.
    cam.ortho = Some(25.0);
    cam.cut = Cutaway::none();
    let h = g.render(&cam, &vis).unwrap();
    for (k, &t) in h.t.iter().enumerate() {
        if h.ids[k] != NO_HIT {
            let p = cam.point(k % 31, k / 31, t);
            assert!((p[0] + 10.0).abs() < 1e-9, "pixel {k}: {p:?}");
        }
    }
    // A degenerate camera is an error.
    cam.up = [1.0, 0.0, 0.0];
    assert!(g.render(&cam, &vis).is_err());
}

#[test]
fn bad_visibility_is_refused() {
    let g = scene(1);
    let mut vis = Visibility::all(&g);
    vis.drawn.pop();
    assert!(g.first_hits(&rays(1, 3), &vis).is_err());
}

/// Windows start where a ray enters the world's box, widened by the overlap: for a
/// solid world its solid's box, for an assembly world the box of what it holds. A ray
/// starting inside keeps its start; one missing the box hits nothing.
#[test]
fn rays_are_traced_within_the_world_box() {
    let mut b = Builder::new();
    let m = b.add_material("m");
    let c = cube(&mut b, "c", 10.0);
    let cv = vol(&mut b, "c", c, m, vec![]);
    let w = cube(&mut b, "w", 100.0);
    let world = vol(&mut b, "w", w, m, vec![at(cv, [50.0, 0.0, 0.0])]);
    let g = b.build(world).unwrap();
    let span = |g: &Geometry, o: Vec3, d: Vec3| g.world_span(&Line::new(o, d, 0.0, 1e6));
    let (a, z) = span(&g, [-1e5, 0.0, 0.0], [1.0, 0.0, 0.0]).unwrap();
    assert!((a - (1e5 - 101.0)).abs() < 1e-6 && (z - (1e5 + 101.0)).abs() < 1e-6);
    let (a, _) = span(&g, [0.0; 3], [1.0, 0.0, 0.0]).unwrap();
    assert_eq!(a, 0.0);
    assert!(span(&g, [-1e5, 200.0, 0.0], [1.0, 0.0, 0.0]).is_none());

    let mut b = Builder::new();
    let m = b.add_material("m");
    let c = cube(&mut b, "c", 10.0);
    let cv = vol(&mut b, "c", c, m, vec![]);
    let placements = b.add_placements(vec![at(cv, [50.0, 0.0, 0.0])]);
    let world = b.add_volume(Volume {
        name: "w".into(),
        kind: VolumeKind::Assembly,
        placements,
    });
    let g = b.build(world).unwrap();
    let (a, z) = span(&g, [-1e5, 0.0, 0.0], [1.0, 0.0, 0.0]).unwrap();
    assert!(a > 1e5 + 30.0 && a <= 1e5 + 39.0, "{a}");
    assert!((1e5 + 61.0..1e5 + 70.0).contains(&z), "{z}");
    let r = Line::new([-1e5, 0.0, 0.0], [1.0, 0.0, 0.0], 0.0, 1e6);
    let h = g.first_hits(&[r], &Visibility::all(&g)).unwrap();
    assert!((h.t[0] - (1e5 + 40.0)).abs() < 1e-6, "{}", h.t[0]);
}

/// From 100 m away, so that the windows before the world's box would be many: hits
/// are still the first visible segment of brute force.
#[test]
fn hits_from_far_away_are_those_of_brute_force() {
    let mut hit = 0;
    for seed in 0..20 {
        let g = scene(seed);
        let rs: Vec<Line> = rays(seed, 100)
            .into_iter()
            .map(|r| {
                let origin = sub(r.origin, scale(r.dir, 1e5));
                Line::new(origin, r.dir, 0.0, 1e5 + 600.0)
            })
            .collect();
        let vis = Visibility::all(&g);
        let h = g.first_hits(&rs, &vis).unwrap();
        for (i, ray) in rs.iter().enumerate() {
            let want = brute_hit(&g, ray, &vis);
            assert!(
                agree(&g, &h, i, want.clone()),
                "seed {seed} ray {i}: {:?} vs {want:?}",
                h.label(i)
            );
            hit += h.label(i).is_some() as usize;
        }
    }
    assert!(hit > 200, "{hit} hits");
}

/// Ghost volumes are stepped through while their non-ghost daughters still show; each
/// ray records its first ghost boundary and total count of ghost boundaries crossed
/// before the hit (or along the whole ray on a miss).
#[test]
fn ghost_volumes_pass_through_and_record_boundaries() {
    let mut b = Builder::new();
    let steel = b.add_material("steel");
    b.set_density(steel, Some(7.9));
    let air = b.add_material("air");
    b.set_density(air, Some(0.0012));
    let inner_s = cube(&mut b, "inner", 4.0);
    let inner_v = vol(&mut b, "inner", inner_s, steel, vec![]);
    let outer_s = cube(&mut b, "outer", 20.0);
    let outer_v = vol(&mut b, "outer", outer_s, steel, vec![at(inner_v, [0.0; 3])]);
    let w_s = cube(&mut b, "w", 100.0);
    let world = vol(&mut b, "w", w_s, air, vec![at(outer_v, [0.0; 3])]);
    let g = b.build(world).unwrap();

    let mut vis = Visibility::solid(&g);
    vis.ghosts = vec![false; g.volumes.len()];
    vis.ghosts[outer_v as usize] = true;

    // Ray through the centre hits the solid inner cube after crossing outer's entry face.
    let centre = Line::new([-50.0, 0.0, 0.0], [1.0, 0.0, 0.0], 0.0, 120.0);
    // Ray missing inner crosses both outer faces (count = 2) and misses everything solid.
    let rim = Line::new([-50.0, 12.0, 0.0], [1.0, 0.0, 0.0], 0.0, 120.0);
    // Ray missing outer altogether has count = 0.
    let miss = Line::new([-50.0, 30.0, 0.0], [1.0, 0.0, 0.0], 0.0, 120.0);

    let h = g.first_hits(&[centre, rim, miss], &vis).unwrap();
    assert_eq!(h.ghosts.len(), 3);

    // Centre: hits inner at t = 46 (x = -4), ghost entry at t = 30 (x = -20), count = 1.
    assert_eq!(h.label(0).unwrap().volume(&g), Some(inner_v));
    assert!((h.t[0] - 46.0).abs() < 1e-9);
    assert_eq!(h.ghosts[0].count, 1);
    assert_eq!(h.ghosts[0].volume, outer_v);
    assert!((h.ghosts[0].t - 30.0).abs() < 1e-9);
    assert!((h.ghosts[0].normal[0] + 1.0).abs() < 1e-9);

    // Rim: misses solid, crosses outer entry (t = 30) and exit (t = 70), count = 2.
    assert!(h.label(1).is_none());
    assert_eq!(h.ghosts[1].count, 2);
    assert_eq!(h.ghosts[1].volume, outer_v);
    assert!((h.ghosts[1].t - 30.0).abs() < 1e-9);

    // Miss: no hit, no ghost boundaries.
    assert!(h.label(2).is_none());
    assert_eq!(h.ghosts[2].count, 0);
    assert_eq!(h.ghosts[2].volume, NO_VOLUME);
}
