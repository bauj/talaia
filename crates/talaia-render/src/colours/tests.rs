use super::*;
use talaia::geometry::{Builder, Placement, Volume, VolumeKind};
use talaia::solid::Solid;
use talaia::{Aabb, Affine, Axis};

/// In a world of air, x −20..20, y and z −10..10: boxes A (x −15..−5) and B (−5..5), both
/// iron, touch at x = −5; box C (5..15), lead. Lead boxes D (x 10..16, y 5.5..8.5) and E
/// (14..20, 6.5..9.5) overlap each other, and D overlaps C.
fn scene() -> Geometry {
    let mut b = Builder::new();
    let air = b.add_material("air");
    let iron = b.add_material("iron");
    let lead = b.add_material("lead");
    let cube = |b: &mut Builder, name: &str, dx: f64, dy: f64| {
        b.add_solid(name, &Solid::Box { dx, dy, dz: 10.0 })
    };
    let half = cube(&mut b, "half", 5.0, 10.0);
    let small = cube(&mut b, "small", 3.0, 1.5);
    let world_box = b.add_solid(
        "world",
        &Solid::Box {
            dx: 20.0,
            dy: 10.0,
            dz: 10.0,
        },
    );
    let leaf = |b: &mut Builder, name: &str, solid, material| {
        b.add_volume(Volume {
            name: name.into(),
            kind: VolumeKind::Solid { solid, material },
            placements: 0..0,
        })
    };
    let a = leaf(&mut b, "A", half, iron);
    let bv = leaf(&mut b, "B", half, iron);
    let c = leaf(&mut b, "C", half, lead);
    let d = leaf(&mut b, "D", small, lead);
    let e = leaf(&mut b, "E", small, lead);
    let at = |name: &str, volume, x: f64, y: f64| Placement {
        name: name.into(),
        copy_number: 0,
        volume,
        transform: Affine::translation([-x, -y, 0.0]),
        many: false,
    };
    let pls = b.add_placements([
        at("A", a, -10.0, 0.0),
        at("B", bv, 0.0, 0.0),
        at("C", c, 10.0, 0.0),
        at("D", d, 13.0, 7.0),
        at("E", e, 17.0, 8.0),
    ]);
    let world = b.add_volume(Volume {
        name: "World".into(),
        kind: VolumeKind::Solid {
            solid: world_box,
            material: air,
        },
        placements: pls,
    });
    b.build(world).unwrap()
}

fn image(g: &Geometry, by: ColourBy, o: Option<Outlines>) -> (Slice, Vec<u8>) {
    // 10 pixels a mm over x −25..25, y −10..10: beyond the world on the left.
    let region = Aabb {
        lo: [-25.0, -10.0, -10.0],
        hi: [25.0, 10.0, 10.0],
    };
    let s = Slice::axis(Axis::Z, 0.5, &region, 500);
    let tr = g.slice(&s).unwrap();
    let ids = s.pixels(&tr);
    let img = slice_rgb(&Paint::new(g, by), &s, &tr.labels, &ids, o);
    (s, img)
}

fn px(s: &Slice, img: &[u8], x: f64, y: f64) -> Rgb {
    let i = ((x + 25.0) / 50.0 * s.nx as f64) as usize;
    let j = ((10.0 - y) / 20.0 * s.ny as f64) as usize;
    let k = 3 * (j * s.nx + i);
    [img[k], img[k + 1], img[k + 2]]
}

#[test]
fn outlines_between_volumes_and_materials() {
    let g = scene();
    // Pixel columns just left of x = −5 (A | B), 5 (B | C), 15 (C | world).
    let lines = |o| {
        let (s, img) = image(&g, ColourBy::Volume, o);
        let at = |x: f64| px(&s, &img, x - 0.05, -5.0) == OUTLINE;
        (at(-5.0), at(5.0), at(15.0))
    };
    assert_eq!(lines(None), (false, false, false));
    assert_eq!(lines(Some(Outlines::Volume)), (true, true, true));
    assert_eq!(lines(Some(Outlines::Material)), (false, true, true));
}

#[test]
fn colours_by_volume_material_and_depth() {
    let g = scene();
    let (s, img) = image(&g, ColourBy::Volume, None);
    let at = |x, y| px(&s, &img, x, y);
    assert_eq!(at(-22.0, 0.0), BACKGROUND, "outside the world");
    assert_eq!(at(-10.0, 0.0), volume_colour("A"));
    assert_eq!(at(0.0, 0.0), volume_colour("B"));
    assert_eq!(at(18.0, -5.0), volume_colour("World"));
    assert_ne!(volume_colour("A"), volume_colour("B"));
    let (s, img) = image(&g, ColourBy::Material, None);
    let at = |x, y| px(&s, &img, x, y);
    assert_eq!(at(-10.0, 0.0), material_colour("iron"));
    assert_eq!(at(0.0, 0.0), material_colour("iron"));
    assert_eq!(at(10.0, 0.0), material_colour("lead"));
    assert_eq!(at(18.0, -5.0), material_colour("air"));
    let (s, img) = image(&g, ColourBy::Depth, None);
    assert_eq!(px(&s, &img, 18.0, -5.0), ramp(0.0));
    assert_eq!(px(&s, &img, 0.0, 0.0), ramp(1.0));
}

#[test]
fn overlaps_are_striped() {
    let g = scene();
    let (s, img) = image(&g, ColourBy::Volume, Some(Outlines::Volume));
    // D and E alone overlap on x 15..16, y 6.5..8.5.
    let mut seen = std::collections::HashSet::new();
    for k in 0..8 {
        seen.insert(px(&s, &img, 15.1 + 0.1 * f64::from(k), 7.5));
    }
    assert_eq!(seen, [PROBLEM, PROBLEM_STRIPE].into(), "{seen:?}");
    // No colour of a volume or material has green 0.
    for n in ["A", "B", "World", "iron", "x", ""] {
        assert!(volume_colour(n)[1] >= 64 && material_colour(n)[1] >= 64);
    }
}

#[test]
fn problem_stripes_alternate() {
    let mut seen = std::collections::HashSet::new();
    for j in 0..12 {
        for i in 0..12 {
            seen.insert(problem(i, j));
        }
    }
    assert_eq!(seen.len(), 2);
    assert_eq!(problem(0, 0), PROBLEM);
    assert_eq!(problem(STRIPE_PX, 0), PROBLEM_STRIPE);
    assert_eq!(ramp(-1.0), RAMP[0]);
    assert_eq!(ramp(2.0), RAMP[8]);
}
