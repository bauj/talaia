use super::*;
use crate::solid::{Phi, ZPlane};

#[test]
fn a_box_has_its_twelve_edges() {
    let e = of(&Solid::Box {
        dx: 1.0,
        dy: 2.0,
        dz: 3.0,
    })
    .unwrap();
    assert_eq!(e.len(), 12);
    let total: f64 = e
        .iter()
        .map(|s| crate::vec3::norm(crate::vec3::sub(s[1], s[0])))
        .sum();
    assert!((total - 4.0 * (2.0 + 4.0 + 6.0)).abs() < 1e-12);
}

#[test]
fn tube_points_lie_on_its_surfaces() {
    let (rmin, rmax, dz) = (2.0, 5.0, 3.0);
    let phi = Phi {
        start: 0.3,
        delta: 1.2,
    };
    let e = of(&Solid::Tube {
        rmin,
        rmax,
        dz,
        phi,
    })
    .unwrap();
    assert!(!e.is_empty());
    for s in &e {
        for p in s {
            let r = p[0].hypot(p[1]);
            let on_r = (r - rmin).abs() < 1e-9 || (r - rmax).abs() < 1e-9;
            let on_z = (p[2].abs() - dz).abs() < 1e-12;
            let t = p[1].atan2(p[0]);
            let on_phi = (t - 0.3).abs() < 1e-9 || (t - 1.5).abs() < 1e-9;
            assert!(on_r || on_z || on_phi, "{p:?}");
            assert!(r <= rmax + 1e-9 && r >= rmin - 1e-9 && p[2].abs() <= dz + 1e-12);
            assert!((0.3 - 1e-9..=1.5 + 1e-9).contains(&t));
        }
    }
}

#[test]
fn polyhedra_corners_are_at_the_apothem_over_the_cosine() {
    let e = of(&Solid::Polyhedra {
        phi: Phi::FULL,
        sides: 4,
        planes: vec![
            ZPlane {
                z: -1.0,
                rmin: 0.0,
                rmax: 1.0,
            },
            ZPlane {
                z: 1.0,
                rmin: 0.0,
                rmax: 1.0,
            },
        ],
    })
    .unwrap();
    let r = 1.0 / (std::f64::consts::PI / 4.0).cos();
    assert!(
        e.iter()
            .flatten()
            .any(|p| (p[0].hypot(p[1]) - r).abs() < 1e-12)
    );
    assert!(e.iter().flatten().all(|p| p[0].hypot(p[1]) <= r + 1e-12));
}
