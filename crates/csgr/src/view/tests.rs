//! Slices against point location, and the sizes `info` reports.

use super::*;
use crate::geometry::{Builder, Placement, Volume};
use crate::reference::{self, on_surface_next_to};
use crate::solid::Solid;
use crate::testkit::{Rng, scene};
use crate::trace::Line;
use crate::transform::Affine;

/// Every pixel's label is what brute-force `locate` gives its centre, but for the
/// on-surface band next to a segment at grazing incidence (as for any line).
#[test]
fn pixels_are_located_as_points() {
    let (mut checked, mut band) = (0usize, 0usize);
    for seed in 0..30 {
        let g = scene(seed);
        let mut r = Rng(seed + 1);
        let world = Aabb {
            lo: [-22.0; 3],
            hi: [22.0; 3],
        };
        let axis = [Axis::X, Axis::Y, Axis::Z][r.below(3)];
        let s = if seed % 2 == 0 {
            Slice::axis(axis, r.f(-10.0, 10.0), &world, 61)
        } else {
            let mut d = || [0, 1, 2].map(|_| r.f(-1.0, 1.0));
            let (u, v) = (d(), d());
            Slice::plane([0.0; 3], u, v, 40.0, 30.0, 53).unwrap()
        };
        let tr = g.slice(&s).unwrap();
        let ids = s.pixels(&tr);
        assert_eq!(ids.len(), s.nx * s.ny);
        for j in 0..s.ny {
            for i in 0..s.nx {
                let got = &tr.labels[ids[j * s.nx + i] as usize];
                let want = reference::locate(&g, s.pixel_centre(i, j));
                checked += 1;
                if *got != want {
                    band += 1;
                    assert!(
                        on_surface_next_to(&want, got),
                        "seed {seed}, pixel ({i}, {j}): slice {got:?}, locate {want:?}"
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
fn axis_slices_keep_pixels_square_and_rows_from_the_top() {
    let region = Aabb {
        lo: [-10.0, -5.0, 0.0],
        hi: [30.0, 15.0, 8.0],
    };
    let s = Slice::axis(Axis::Y, 2.5, &region, 200);
    assert_eq!((s.width, s.height, s.nx, s.ny), (40.0, 8.0, 200, 40));
    // Row 0 is at the top, column 0 at the left; centres are half a pixel in.
    assert_eq!(s.pixel_centre(0, 0), [-9.9, 2.5, 7.9]);
    let c = s.pixel_centre(199, 39);
    assert!((c[0] - 29.9).abs() < 1e-12 && c[1] == 2.5 && (c[2] - 0.1).abs() < 1e-12);
    let rows = s.rows();
    assert_eq!(rows.len(), 40);
    assert_eq!(rows[0].at(0.1), s.pixel_centre(0, 0));
    let s = Slice::axis(Axis::X, 0.0, &region, 100);
    assert_eq!((s.u, s.v, s.ny), ([0.0, 1.0, 0.0], [0.0, 0.0, 1.0], 40));
    assert!(Slice::plane([0.0; 3], [1.0, 0.0, 0.0], [2.0, 0.0, 0.0], 1.0, 1.0, 10).is_none());
    let r = Slice::radial(
        [0.0; 3],
        [0.0, 0.0, 2.0],
        [1.0, 0.0, 0.0],
        90.0,
        4.0,
        2.0,
        40,
    );
    let r = r.unwrap();
    assert!((r.u[1] - 1.0).abs() < 1e-15 && r.v == [0.0, 0.0, 1.0]);
    assert!(Geometry::slice(&scene(1), &Slice { nx: 0, ..s }).is_err());
}

/// A world holding an assembly placed twice, which holds a box placed three times.
fn nested() -> Geometry {
    let mut b = Builder::new();
    b.add_material("m");
    let cube = b.add_solid(
        "cube",
        &Solid::Box {
            dx: 1.0,
            dy: 1.0,
            dz: 1.0,
        },
    );
    let big = b.add_solid(
        "big",
        &Solid::Box {
            dx: 50.0,
            dy: 50.0,
            dz: 50.0,
        },
    );
    let leaf = b.add_volume(Volume {
        name: "leaf".into(),
        kind: VolumeKind::Solid {
            solid: cube,
            material: 0,
        },
        placements: 0..0,
    });
    let pl = |name: &str, volume: u32, x: f64| Placement {
        name: name.into(),
        copy_number: 0,
        volume,
        transform: Affine::translation([-x, 0.0, 0.0]),
        many: false,
    };
    let three = b.add_placements([0.0, 3.0, 6.0].map(|x| pl("leaf", leaf, x)));
    let asm = b.add_volume(Volume {
        name: "asm".into(),
        kind: VolumeKind::Assembly,
        placements: three,
    });
    let two = b.add_placements([0.0, 20.0].map(|x| pl("asm", asm, x)));
    let world = b.add_volume(Volume {
        name: "World".into(),
        kind: VolumeKind::Solid {
            solid: big,
            material: 0,
        },
        placements: two.clone(),
    });
    let g = b.build(world).unwrap();
    // Solid boxes are padded outward.
    assert!((g.bounds().hi[0] - 50.0).abs() < 1e-6);
    // The same with an assembly as the world.
    let mut b2 = Builder::new();
    b2.add_material("m");
    let cube = b2.add_solid(
        "cube",
        &Solid::Box {
            dx: 1.0,
            dy: 1.0,
            dz: 1.0,
        },
    );
    let leaf = b2.add_volume(Volume {
        name: "leaf".into(),
        kind: VolumeKind::Solid {
            solid: cube,
            material: 0,
        },
        placements: 0..0,
    });
    let three = b2.add_placements([0.0, 3.0, 6.0].map(|x| pl("leaf", leaf, x)));
    let world = b2.add_volume(Volume {
        name: "World".into(),
        kind: VolumeKind::Assembly,
        placements: three,
    });
    let a = b2.build(world).unwrap();
    let bb = a.bounds();
    assert!(
        bb.lo[0] <= -1.0 && bb.hi[0] >= 7.0 && bb.hi[0] < 7.001,
        "{bb:?}"
    );
    g
}

#[test]
fn instances_depth_and_text() {
    let g = nested();
    // 2 assemblies, 6 leaves.
    assert_eq!(g.instances(), 8);
    assert_eq!(g.depth(), 2);
    let l = g.locate_point([23.0, 0.5, 0.0]);
    assert_eq!(describe(&g, &l), "inside /World/asm[0]/leaf[0]");
    assert_eq!(g.material_of(&l), Some(0));
    let out = g.locate_point([0.0, 0.0, 60.0]);
    assert_eq!(describe(&g, &out), "outside");
    assert_eq!(g.material_of(&out), None);
}

#[test]
fn an_opened_volume_is_the_world() {
    let mut g = nested();
    assert!(g.volumes_named("nothing").is_empty());
    let asm = g.volumes_named("asm")[0];
    g.open_volume(asm).unwrap();
    // An assembly opened: its three leaves, nothing of its own.
    assert_eq!((g.instances(), g.depth()), (3, 1));
    let l = g.locate_point([3.5, 0.0, 0.0]);
    assert_eq!(describe(&g, &l), "inside /asm/leaf[0]");
    assert_eq!(l, reference::locate(&g, [3.5, 0.0, 0.0]));
    assert_eq!(g.locate_point([1.5, 0.0, 0.0]).status, Status::Outside);
    assert!((g.bounds().hi[0] - 7.0).abs() < 1e-3, "{:?}", g.bounds());
    let leaf = g.volumes_named("leaf")[0];
    g.open_volume(leaf).unwrap();
    assert_eq!((g.instances(), g.depth()), (0, 0));
    assert_eq!(
        describe(&g, &g.locate_point([0.5, 0.0, 0.0])),
        "inside /leaf"
    );
    assert!(g.open_volume(99).is_err());
}

/// Random scenes opened at each of their volumes: fast locate and trace still give
/// brute force's labels.
#[test]
fn opened_volumes_keep_the_fast_paths_exact() {
    use crate::testkit::points;
    for seed in 0..20 {
        let full = scene(seed);
        for v in 0..full.volumes.len() as u32 {
            let mut g = full.clone();
            g.open_volume(v).unwrap();
            let pts = points(&g, seed, 300);
            let loc = g.locate(&pts);
            for (i, &p) in pts.iter().enumerate() {
                assert_eq!(
                    loc.label(i),
                    &reference::locate(&g, p),
                    "seed {seed}, volume {v}"
                );
            }
            let lines: Vec<Line> = pts
                .as_chunks::<2>()
                .0
                .iter()
                .filter(|&&[a, b]| a != b)
                .map(|&[a, b]| Line::between(a, b))
                .collect();
            let (fast, brute) = (
                g.trace(&lines).unwrap(),
                reference::trace(&g, &lines).unwrap(),
            );
            for (i, l) in lines.iter().enumerate() {
                assert!(
                    reference::traces_agree(&g, l, &fast.line(i), &brute.line(i)),
                    "seed {seed}, volume {v}, line {i}"
                );
            }
        }
    }
}

/// Where `p` lands on `cam`'s image: `x` from -aspect to aspect, `y` from -1 to 1.
fn on_image(cam: &Camera, p: crate::vec3::Vec3) -> (f64, f64) {
    use crate::vec3::{dot, sub};
    let [f, r, u] = cam.basis();
    let rel = sub(p, cam.eye);
    let z = dot(rel, f);
    assert!(z > 0.0, "{p:?} is behind the eye");
    let t = (0.5 * cam.fov_deg).to_radians().tan();
    (dot(rel, r) / (z * t), dot(rel, u) / (z * t))
}

#[test]
fn a_fitted_camera_frames_the_box_tightly_in_any_image_shape() {
    // A tall box, as a detector seen from the side, and a flat one.
    let boxes = [
        Aabb {
            lo: [-1.0, -1.0, -2.5],
            hi: [1.0, 1.0, 2.5],
        },
        Aabb {
            lo: [-3.0, -2.0, -0.5],
            hi: [3.0, 2.0, 0.5],
        },
    ];
    let dirs = [[0.6, 0.7, -0.4], [1.0, 0.0, 0.0], [0.0, 0.0, -1.0]];
    for b in &boxes {
        for dir in dirs {
            for (w, h) in [(1920, 1080), (1080, 1920), (500, 500)] {
                let cam = Camera::fit(b, dir, w, h);
                let aspect = w as f64 / h as f64;
                let (mut x, mut y) = (0.0f64, 0.0f64);
                for i in 0..8 {
                    let c = [
                        if i & 1 == 0 { b.lo[0] } else { b.hi[0] },
                        if i & 2 == 0 { b.lo[1] } else { b.hi[1] },
                        if i & 4 == 0 { b.lo[2] } else { b.hi[2] },
                    ];
                    let (cx, cy) = on_image(&cam, c);
                    x = x.max(cx.abs());
                    y = y.max(cy.abs());
                }
                let fill = (x / aspect).max(y);
                assert!(
                    fill <= 1.0,
                    "{b:?} {dir:?} {w}x{h}: a corner is outside ({fill})"
                );
                assert!(
                    fill >= 0.9,
                    "{b:?} {dir:?} {w}x{h}: framed loosely ({fill})"
                );
                // The rays reach past the far corners.
                let far = (0..3)
                    .map(|k| (b.hi[k] - b.lo[k]).powi(2))
                    .sum::<f64>()
                    .sqrt();
                let to_centre = crate::vec3::norm(crate::vec3::sub(b.center(), cam.eye));
                assert!(cam.reach >= (to_centre + 0.5 * far) * (1.0 - 1e-12));
            }
        }
    }
}
