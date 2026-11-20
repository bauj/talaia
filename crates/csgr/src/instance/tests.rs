use super::*;
use crate::geometry::{Builder, Placement, Volume, VolumeKind};
use crate::solid::Solid;
use crate::testkit::scene;
use crate::transform::Affine;

/// Every instance's path, depth first from the world.
fn paths(g: &Geometry) -> Vec<Vec<u32>> {
    fn walk(g: &Geometry, v: u32, path: &mut Vec<u32>, out: &mut Vec<Vec<u32>>) {
        out.push(path.clone());
        let first = g.first_placement(v);
        for (k, p) in g.placements_of(v).iter().enumerate() {
            path.push(first + k as u32);
            walk(g, p.volume, path, out);
            path.pop();
        }
    }
    let mut out = Vec::new();
    walk(g, g.world, &mut Vec::new(), &mut out);
    out
}

fn check(g: &Geometry) {
    let ids = Instances::new(g);
    let all = paths(g);
    assert_eq!(ids.total(), Some(all.len() as u64));
    assert_eq!(all.len() as u64, g.instances() + 1, "the world counts here");
    let mut seen = vec![false; all.len()];
    for p in &all {
        let id = ids.of_path(g, p).unwrap();
        assert!(!seen[id as usize], "id {id} twice");
        seen[id as usize] = true;
        let v = p
            .last()
            .map_or(g.world, |&q| g.placements[q as usize].volume);
        assert!(ids.of_volume(v).unwrap().contains(&id));
        assert_eq!(ids.path(g, id).as_ref(), Some(p), "id {id}");
    }
    assert!(ids.path(g, all.len() as u64).is_none());
}

#[test]
fn ids_are_dense_and_round_trip() {
    for seed in 0..40 {
        check(&scene(seed));
    }
}

/// Two division cells sharing their daughters: each gives its own sites.
#[test]
fn shared_daughters_give_sites_per_mother() {
    let mut b = Builder::new();
    b.add_material("m");
    let cube = b.add_solid(
        "c",
        &Solid::Box {
            dx: 1.0,
            dy: 1.0,
            dz: 1.0,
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
    let pl = |volume: u32, x: f64| Placement {
        name: format!("p{volume}"),
        copy_number: 0,
        volume,
        transform: Affine::translation([-x, 0.0, 0.0]),
        many: false,
    };
    let shared = b.add_placements([pl(leaf, 0.0), pl(leaf, 0.5)]);
    let cell = |b: &mut Builder, name: &str| {
        b.add_volume(Volume {
            name: name.into(),
            kind: VolumeKind::Solid {
                solid: cube,
                material: 0,
            },
            placements: shared.clone(),
        })
    };
    let (c0, c1) = (cell(&mut b, "cell0"), cell(&mut b, "cell1"));
    let top = b.add_placements([pl(c0, 0.0), pl(c1, 3.0), pl(c1, 6.0)]);
    let world = b.add_volume(Volume {
        name: "w".into(),
        kind: VolumeKind::Solid {
            solid: cube,
            material: 0,
        },
        placements: top,
    });
    let g = b.build(world).unwrap();
    check(&g);
    // leaf: 2 sites in cell0 (1 instance each) + 2 in cell1 (2 each) = 6.
    let ids = g.instance_ids();
    assert_eq!(ids.of_volume(leaf).unwrap().count(), 6);
    assert_eq!(ids.total(), Some(1 + 1 + 2 + 6));
}

#[test]
fn labels_give_their_instance() {
    let g = scene(3);
    let mut n = 0;
    for p in crate::testkit::points(&g, 3, 500) {
        let l = g.locate_point(p);
        match g.instance_of(&l) {
            Some(id) => {
                n += 1;
                assert_eq!(g.instance_ids().path(&g, id).unwrap(), l.path);
            }
            None => assert_ne!(l.status, crate::reference::Status::Inside),
        }
    }
    assert!(n > 100);
}
