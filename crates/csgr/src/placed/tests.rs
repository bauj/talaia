use super::*;
use crate::geometry::{Builder, Contains};
use crate::solid::{BoolOp, Phi, Solid, XSection, ZPlane};
use crate::testkit::{Rng, transform};
use crate::transform::rotation;
use crate::vec3::Vec3;

fn phi(start_deg: f64, delta_deg: f64) -> Phi {
    Phi {
        start: start_deg.to_radians(),
        delta: delta_deg.to_radians(),
    }
}

fn zp(z: f64, rmin: f64, rmax: f64) -> ZPlane {
    ZPlane { z, rmin, rmax }
}

/// One of each kind of solid, a boolean and a moved one: the geometry and their indices.
fn zoo() -> (Geometry, Vec<u32>) {
    let mut b = Builder::new();
    let mut ids = Vec::new();
    let mut add = |b: &mut Builder, name: &str, s: Solid| {
        let id = b.add_solid(name, &s);
        ids.push(id);
        id
    };
    add(
        &mut b,
        "box",
        Solid::Box {
            dx: 1.0,
            dy: 2.0,
            dz: 3.0,
        },
    );
    let tube = add(
        &mut b,
        "tube",
        Solid::Tube {
            rmin: 1.0,
            rmax: 3.0,
            dz: 2.0,
            phi: phi(30.0, 100.0),
        },
    );
    add(
        &mut b,
        "cone",
        Solid::Cone {
            rmin1: 0.0,
            rmax1: 1.0,
            rmin2: 0.5,
            rmax2: 3.0,
            dz: 2.0,
            phi: Phi::FULL,
        },
    );
    add(
        &mut b,
        "sphere",
        Solid::Sphere {
            rmin: 1.0,
            rmax: 3.0,
            phi: phi(-40.0, 250.0),
            theta_start: 20f64.to_radians(),
            theta_delta: 100f64.to_radians(),
        },
    );
    add(
        &mut b,
        "torus",
        Solid::Torus {
            rmin: 0.5,
            rmax: 1.0,
            rtor: 3.0,
            phi: phi(0.0, 270.0),
        },
    );
    add(
        &mut b,
        "ellipsoid",
        Solid::Ellipsoid {
            ax: 1.0,
            by: 2.0,
            cz: 3.0,
            zlo: Some(-1.0),
            zhi: None,
        },
    );
    add(
        &mut b,
        "twisted",
        Solid::Arb8 {
            vertices: [
                [-1.0, -1.0],
                [-1.0, 1.0],
                [1.0, 1.0],
                [1.0, -1.0],
                [-2.0, -0.5],
                [-0.5, 2.0],
                [2.0, 0.5],
                [0.5, -2.0],
            ],
            dz: 2.0,
        },
    );
    add(
        &mut b,
        "polycone",
        Solid::Polycone {
            phi: phi(20.0, 90.0),
            planes: vec![
                zp(-3.0, 0.0, 1.0),
                zp(-1.0, 0.5, 2.0),
                zp(1.0, 1.0, 3.0),
                zp(3.0, 0.0, 1.5),
            ],
        },
    );
    add(
        &mut b,
        "polyhedra",
        Solid::Polyhedra {
            phi: Phi::FULL,
            sides: 6,
            planes: vec![zp(-2.0, 0.5, 2.0), zp(2.0, 0.5, 1.0)],
        },
    );
    add(
        &mut b,
        "xtru",
        Solid::Xtru {
            polygon: vec![
                [-2.0, -1.0],
                [2.0, -1.0],
                [2.0, 1.0],
                [0.0, 0.0],
                [-2.0, 1.0],
            ],
            sections: vec![
                XSection {
                    z: -2.0,
                    offset: [0.0, 0.0],
                    scale: 1.0,
                },
                XSection {
                    z: 2.0,
                    offset: [1.0, 0.5],
                    scale: 0.5,
                },
            ],
        },
    );
    add(
        &mut b,
        "hype",
        Solid::Hype {
            rmin: 0.5,
            rmax: 2.0,
            inst: 0.3,
            outst: 0.6,
            dz: 2.0,
        },
    );
    add(
        &mut b,
        "paraboloid",
        Solid::Paraboloid {
            rlo: 0.5,
            rhi: 2.0,
            dz: 2.0,
        },
    );
    let slab = b.add_solid(
        "slab",
        &Solid::Box {
            dx: 4.0,
            dy: 4.0,
            dz: 1.0,
        },
    );
    let tilt = Affine::new(rotation([1.0, 0.0, 0.0], 30.0), [0.0, 0.0, 0.5]).unwrap();
    add(
        &mut b,
        "minus",
        Solid::Boolean {
            op: BoolOp::Subtraction,
            a: tube,
            b: slab,
            ta: Affine::IDENTITY,
            tb: tilt,
        },
    );
    add(
        &mut b,
        "and",
        Solid::Boolean {
            op: BoolOp::Intersection,
            a: tube,
            b: slab,
            ta: Affine::IDENTITY,
            tb: tilt,
        },
    );
    let stretch = Affine::new(
        [[0.5, 0.0, 0.0], [0.0, 1.0, 0.2], [0.0, 0.0, 2.0]],
        [0.3, 0.0, 0.0],
    )
    .unwrap();
    add(
        &mut b,
        "scaled tube",
        Solid::Transformed {
            solid: tube,
            transform: stretch,
        },
    );
    let world = b.add_solid(
        "world",
        &Solid::Box {
            dx: 50.0,
            dy: 50.0,
            dz: 50.0,
        },
    );
    let m = b.add_material("m");
    let v = b.add_volume(crate::geometry::Volume {
        name: "World".into(),
        kind: VolumeKind::Solid {
            solid: world,
            material: m,
        },
        placements: 0..0,
    });
    (b.build(v).unwrap(), ids)
}

/// A rotation (maybe mirrored), or a general map with a scale, frame → local.
fn any_map(r: &mut Rng) -> Affine {
    let t = transform(r, 5.0);
    if r.chance(0.25) {
        let s = Affine::new(
            [[1.3, 0.2, 0.0], [0.0, 0.7, 0.0], [0.1, 0.0, 1.1]],
            [0.0; 3],
        )
        .unwrap();
        s.compose(&t)
    } else {
        t
    }
}

/// Points spread over `b`, some on a grid of its corners and faces.
fn points_in(r: &mut Rng, b: &Aabb, n: usize) -> Vec<Vec3> {
    (0..n)
        .map(|_| [0, 1, 2].map(|i| b.lo[i] + r.f(0.0, 1.0) * (b.hi[i] - b.lo[i])))
        .collect()
}

#[test]
fn placed_boxes_hold_every_point_of_the_solid() {
    let (g, ids) = zoo();
    let mut r = Rng(7);
    for &s in &ids {
        let local = g.solids[s as usize].bbox;
        for round in 0..12 {
            let t = any_map(&mut r);
            let loose = local.transformed(&t.inverse());
            // Half the rounds clip to a box around part of the solid.
            let clip = if round % 2 == 0 {
                Aabb::INFINITE
            } else {
                let c = loose.center();
                let h = [0, 1, 2].map(|i| 0.35 * (loose.hi[i] - loose.lo[i]));
                Aabb {
                    lo: [0, 1, 2].map(|i| c[i] - h[i] + r.f(-1.0, 1.0)),
                    hi: [0, 1, 2].map(|i| c[i] + h[i] + r.f(-1.0, 1.0)),
                }
            };
            let placed = g.placed_solid_box(s, &t, &clip);
            assert!(placed.exact, "{}", g.solids[s as usize].name);
            let outer = loose.intersect(&clip);
            for k in 0..3 {
                assert!(
                    placed.global.is_empty()
                        || (placed.global.lo[k] >= outer.lo[k]
                            && placed.global.hi[k] <= outer.hi[k]),
                    "{} inside its loose box",
                    g.solids[s as usize].name
                );
            }
            let mut inside = 0;
            for q in points_in(&mut r, &local, 4000) {
                let p = t.apply_inv(q);
                if !clip.contains(p) || g.contains(s, q) == Contains::Outside {
                    continue;
                }
                inside += 1;
                assert!(
                    placed.global.contains(p),
                    "{} round {round}: {p:?} inside, box {:?}",
                    g.solids[s as usize].name,
                    placed.global
                );
            }
            assert!(
                round % 2 == 1 || inside > 0,
                "{}",
                g.solids[s as usize].name
            );
        }
    }
}

#[test]
fn rotated_tubes_get_their_own_box() {
    let mut b = Builder::new();
    let (rmax, dz) = (1.0, 5.0);
    let s = b.add_solid(
        "rod",
        &Solid::Tube {
            rmin: 0.0,
            rmax,
            dz,
            phi: Phi::FULL,
        },
    );
    let w = b.add_solid(
        "world",
        &Solid::Box {
            dx: 50.0,
            dy: 50.0,
            dz: 50.0,
        },
    );
    let m = b.add_material("m");
    let v = b.add_volume(crate::geometry::Volume {
        name: "World".into(),
        kind: VolumeKind::Solid {
            solid: w,
            material: m,
        },
        placements: 0..0,
    });
    let g = b.build(v).unwrap();
    let mut r = Rng(11);
    let (mut worst, mut worst_loose) = (0.0f64, 0.0f64);
    for _ in 0..50 {
        let axis = [0, 1, 2].map(|_| r.f(-1.0, 1.0));
        let lin = rotation(axis, r.f(0.0, 360.0));
        let t = Affine::new(lin, [r.f(-3.0, 3.0), 0.0, 1.0]).unwrap();
        let got = g.placed_solid_box(s, &t, &Aabb::INFINITE).global;
        let loose = g.solids[s as usize].bbox.transformed(&t.inverse());
        // The rod's axis in the frame: local z carried out.
        let a = t.apply_dir_inv([0.0, 0.0, 1.0]);
        let c = t.apply_inv([0.0; 3]);
        for i in 0..3 {
            // A finite cylinder reaches dz·|aᵢ| + r·√(1 − aᵢ²) from its centre.
            let half = dz * a[i].abs() + rmax * (1.0 - a[i] * a[i]).max(0.0).sqrt();
            let (lo, hi) = (c[i] - half, c[i] + half);
            assert!(
                got.lo[i] <= lo + 1e-9 && got.hi[i] >= hi - 1e-9,
                "conservative"
            );
            // Through its hull (two circles): exact, but for the padding.
            let excess = (lo - got.lo[i]).max(got.hi[i] - hi);
            worst = worst.max(excess / rmax);
            worst_loose = worst_loose.max((lo - loose.lo[i]).max(loose.hi[i] - hi) / rmax);
            assert!(
                excess < 1e-6,
                "tight along {i}: {got:?} vs [{lo}, {hi}], loose {loose:?}"
            );
        }
    }
    eprintln!("worst excess {worst:.4}, loose {worst_loose:.4}");
    // The box of the rotated box was up to 41 % of the radius over.
    assert!(worst_loose > 0.3, "{worst_loose}");
    // About its own axis, the rotated box of the tube's box is √2 too wide.
    let t = Affine::new(rotation([0.0, 0.0, 1.0], 45.0), [0.0; 3]).unwrap();
    let got = g.placed_solid_box(s, &t, &Aabb::INFINITE).global;
    assert!((got.hi[0] - rmax).abs() < 1e-6, "{got:?}");
}

#[test]
fn clipped_away_and_unsupported() {
    let (g, ids) = zoo();
    let s = ids[0];
    let far = Aabb {
        lo: [100.0; 3],
        hi: [101.0; 3],
    };
    assert!(
        g.placed_solid_box(s, &Affine::IDENTITY, &far)
            .global
            .is_empty()
    );
    let mut b = Builder::new();
    let u = b.add_solid(
        "u",
        &Solid::Unsupported {
            what: "x".into(),
            bbox: Aabb {
                lo: [-1.0; 3],
                hi: [1.0; 3],
            },
        },
    );
    let m = b.add_material("m");
    let v = b.add_volume(crate::geometry::Volume {
        name: "W".into(),
        kind: VolumeKind::Solid {
            solid: u,
            material: m,
        },
        placements: 0..0,
    });
    let g = b.build(v).unwrap();
    let p = g.placed_solid_box(u, &Affine::translation([1.0, 0.0, 0.0]), &Aabb::INFINITE);
    assert!(!p.exact && p.global.lo[0] < -1.9 && p.global.hi[0] > -0.1);
}
