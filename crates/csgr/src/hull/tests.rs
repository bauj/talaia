use super::*;
use crate::transform::rotation;

#[test]
fn a_rotated_box_and_tube_get_their_exact_boxes() {
    let t = Affine::new(rotation([0.0, 0.0, 1.0], 45.0), [0.0; 3]).unwrap();
    let tube = Hull::of(&Solid::Tube {
        rmin: 0.0,
        rmax: 1.0,
        dz: 5.0,
        phi: crate::solid::Phi::FULL,
    })
    .unwrap();
    let b = tube.bbox_in(&t).unwrap();
    assert!(
        (b.hi[0] - 1.0).abs() < 1e-6 && (b.hi[2] - 5.0).abs() < 1e-6,
        "{b:?}"
    );
    let cube = Hull::of(&Solid::Box {
        dx: 1.0,
        dy: 1.0,
        dz: 1.0,
    })
    .unwrap();
    let b = cube.bbox_in(&t).unwrap();
    assert!((b.hi[0] - 2f64.sqrt()).abs() < 1e-6, "{b:?}");
}

#[test]
fn circles_do_not_survive_a_scaling_map() {
    let s = Affine::new(
        [[2.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
        [0.0; 3],
    )
    .unwrap();
    let tube = Hull::of(&Solid::Tube {
        rmin: 0.0,
        rmax: 1.0,
        dz: 1.0,
        phi: crate::solid::Phi::FULL,
    })
    .unwrap();
    assert!(tube.bbox_in(&s).is_none() && tube.moved(&s).is_none());
    let cube = Hull::of(&Solid::Box {
        dx: 1.0,
        dy: 1.0,
        dz: 1.0,
    })
    .unwrap();
    let b = cube.bbox_in(&s).unwrap();
    assert!((b.hi[0] - 0.5).abs() < 1e-6, "{b:?}");
}
