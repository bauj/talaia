use super::*;
use crate::Rule;
use talaia::Builder;
use talaia::geometry::{Placement, Volume, VolumeKind};
use talaia::solid::Solid;

/// World (box 50) holding an assembly `asm` twice (at x = 0 and 20), which holds three
/// leaves (box 1, iron) at x = 0, 3, 6; and a lead box `slab` (box 2) at y = 30.
fn scene() -> Geometry {
    let mut b = Builder::new();
    let (iron, lead) = (b.add_material("iron"), b.add_material("lead0x1234"));
    let cube = b.add_solid(
        "cube",
        &Solid::Box {
            dx: 1.0,
            dy: 1.0,
            dz: 1.0,
        },
    );
    let flat = b.add_solid(
        "flat",
        &Solid::Box {
            dx: 2.0,
            dy: 2.0,
            dz: 2.0,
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
    let solid = |solid, material| VolumeKind::Solid { solid, material };
    let leaf = b.add_volume(Volume {
        name: "leaf".into(),
        kind: solid(cube, iron),
        placements: 0..0,
    });
    let slab = b.add_volume(Volume {
        name: "slab".into(),
        kind: solid(flat, lead),
        placements: 0..0,
    });
    let at = |name: &str, copy, volume, t: [f64; 3]| Placement {
        name: name.into(),
        copy_number: copy,
        volume,
        transform: Affine::translation(t.map(|x| -x)),
        many: false,
    };
    let three = b.add_placements(
        [0.0, 3.0, 6.0]
            .iter()
            .enumerate()
            .map(|(k, &x)| at("leaf_pv", k as i64, leaf, [x, 0.0, 0.0])),
    );
    let asm = b.add_volume(Volume {
        name: "asm".into(),
        kind: VolumeKind::Assembly,
        placements: three,
    });
    let top = b.add_placements([
        at("asm_pv", 0, asm, [0.0, 0.0, 0.0]),
        at("asm_pv", 1, asm, [20.0, 0.0, 0.0]),
        at("slab_pv", 0, slab, [0.0, 30.0, 0.0]),
    ]);
    let world = b.add_volume(Volume {
        name: "World".into(),
        kind: solid(big, iron),
        placements: top,
    });
    b.build(world).unwrap()
}

/// Paths of the instances `rule` selects, as text.
fn select(g: &Geometry, rule: &str) -> Vec<String> {
    let m = rule.parse::<Rule>().unwrap().compile(g).unwrap();
    let mut out = Vec::new();
    for_each_instance(g, &m, |p, _, _| out.push(g.path_text(p)));
    out
}

#[test]
fn rules_select_instances() {
    let g = scene();
    let leaves = |c: &[(i64, i64)]| -> Vec<String> {
        c.iter()
            .map(|(a, l)| format!("/World/asm_pv[{a}]/leaf_pv[{l}]"))
            .collect()
    };
    assert_eq!(select(&g, "all").len(), 1 + 2 + 6 + 1);
    assert_eq!(select(&g, "lv World"), ["/World"]);
    assert_eq!(
        select(&g, "lv leaf"),
        leaves(&[(0, 0), (0, 1), (0, 2), (1, 0), (1, 1), (1, 2)])
    );
    assert_eq!(select(&g, "pv slab*"), ["/World/slab_pv[0]"]);
    assert_eq!(
        select(&g, "mat lead"),
        ["/World/slab_pv[0]"],
        "0x… suffix taken off"
    );
    assert_eq!(select(&g, "solid flat"), ["/World/slab_pv[0]"]);
    assert_eq!(
        select(&g, "path /World/asm_pv[1]/*"),
        leaves(&[(1, 0), (1, 1), (1, 2)])
    );
    assert_eq!(select(&g, "path /World/asm_pv[1]"), ["/World/asm_pv[1]"]);
    assert_eq!(
        select(&g, "path /W*/*/leaf_pv[2]"),
        leaves(&[(0, 2), (1, 2)])
    );
    assert_eq!(
        select(&g, "in path /World/asm_pv[1]"),
        [
            vec!["/World/asm_pv[1]".to_string()],
            leaves(&[(1, 0), (1, 1), (1, 2)])
        ]
        .concat()
    );
    assert_eq!(
        select(&g, "lv leaf and not in pv asm_pv & !path /*/*/leaf_pv[0]").len(),
        0
    );
    assert_eq!(select(&g, "lv leaf & !path /*/*/leaf_pv[0]").len(), 4);
    assert_eq!(select(&g, "in lv asm & mat iron").len(), 6);
    assert_eq!(select(&g, "not in lv asm").len(), 2);
    // `in` inside `in`.
    assert_eq!(select(&g, "in (in pv asm_pv & lv leaf)").len(), 6);
}

#[test]
fn unknown_names_and_terms_are_errors() {
    let g = scene();
    for (rule, why) in [
        ("lv nothing", "no volume named \"nothing\""),
        ("pv leaf", "no placement named \"leaf\""),
        ("mat gold", "no material"),
        ("solid sphere", "no solid"),
        ("shown", "needs a view"),
        ("overlapping", "check"),
    ] {
        let e = rule.parse::<Rule>().unwrap().compile(&g).unwrap_err();
        assert!(e.contains(why), "{rule}: {e}");
    }
}

#[test]
fn boxes_are_in_the_world_frame() {
    let g = scene();
    let m = "lv leaf | pv slab_pv"
        .parse::<Rule>()
        .unwrap()
        .compile(&g)
        .unwrap();
    let mut boxes = Vec::new();
    for_each_placed(&g, &m, |_, _, _, b| boxes.push(b.global));
    assert_eq!(boxes.len(), 7);
    let u = union_box(&boxes).unwrap();
    let close = |a: [f64; 3], b: [f64; 3]| (0..3).all(|i| (a[i] - b[i]).abs() < 1e-3);
    assert!(
        close(u.lo, [-2.0, -1.0, -2.0]) && close(u.hi, [27.0, 32.0, 2.0]),
        "{u:?}"
    );
    // The last leaf: at x = 20 + 6.
    assert!(close(boxes[5].center(), [26.0, 0.0, 0.0]), "{:?}", boxes[5]);
    // An assembly's box is around its daughters.
    let m = "pv asm_pv".parse::<Rule>().unwrap().compile(&g).unwrap();
    let mut boxes = Vec::new();
    for_each_placed(&g, &m, |_, _, _, b| boxes.push(b.global));
    assert!(close(boxes[1].lo, [19.0, -1.0, -1.0]) && close(boxes[1].hi, [27.0, 1.0, 1.0]));
    assert!(union_box(&[]).is_none());
}

/// Skipping subtrees changes nothing: the same instances as a full walk.
#[test]
fn pruning_keeps_every_instance() {
    let g = scene();
    let terms = [
        "lv leaf",
        "pv asm_pv",
        "mat lead",
        "path /World/asm_pv[1]/*",
        "in pv asm_pv",
        "lv asm",
        "all",
        "path /World",
        "in path /World/slab_pv",
    ];
    let mut rules: Vec<String> = terms.iter().map(|t| t.to_string()).collect();
    for a in terms {
        rules.push(format!("not ({a})"));
        rules.push(format!("in ({a})"));
        for b in terms {
            rules.push(format!("({a}) and not ({b})"));
            rules.push(format!("({a}) or in ({b})"));
            rules.push(format!("in (({a}) and ({b}))"));
        }
    }
    for r in &rules {
        let m = r.parse::<Rule>().unwrap().compile(&g).unwrap();
        let run = |prune, boxes| {
            let mut out = Vec::new();
            instances(&g, &m, prune, boxes, |p, v, _, b| {
                out.push((p.to_vec(), v, b.map(|b| b.global)))
            });
            out
        };
        assert_eq!(run(true, false), run(false, false), "{r}");
        assert_eq!(run(true, true), run(false, true), "{r}: boxes");
    }
}

/// A rod rotated about its axis gets its own box, not its rotated box's; a daughter
/// reaching out of its mother is clipped to the mother; the clip goes down the levels.
#[test]
fn placed_boxes_are_tight_and_clipped_to_their_mothers() {
    let mut b = Builder::new();
    let m = b.add_material("m");
    let rod = b.add_solid(
        "rod",
        &Solid::Tube {
            rmin: 0.0,
            rmax: 1.0,
            dz: 10.0,
            phi: talaia::solid::Phi::FULL,
        },
    );
    let env = b.add_solid(
        "env",
        &Solid::Box {
            dx: 5.0,
            dy: 5.0,
            dz: 5.0,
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
    let solid = |solid| VolumeKind::Solid { solid, material: m };
    let rod_v = b.add_volume(Volume {
        name: "rod".into(),
        kind: solid(rod),
        placements: 0..0,
    });
    let place = |name: &str, volume, lin, at: [f64; 3]| Placement {
        name: name.into(),
        copy_number: 0,
        volume,
        transform: Affine::from_local_to_parent(lin, at).unwrap(),
        many: false,
    };
    let id = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
    let (c, s) = (0.5f64.sqrt(), 0.5f64.sqrt());
    let about_z = [[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]];
    // The rod inside the envelope sticks out of it along z (10 > 5).
    let inner = b.add_placements([place("rod_in", rod_v, about_z, [0.0; 3])]);
    let env_v = b.add_volume(Volume {
        name: "env".into(),
        kind: solid(env),
        placements: inner,
    });
    let top = b.add_placements([
        place("rod_pv", rod_v, about_z, [20.0, 0.0, 0.0]),
        place("env_pv", env_v, id, [-20.0, 0.0, 0.0]),
    ]);
    let world = b.add_volume(Volume {
        name: "World".into(),
        kind: solid(big),
        placements: top,
    });
    let g = b.build(world).unwrap();
    let boxes = |rule: &str| {
        let m = rule.parse::<Rule>().unwrap().compile(&g).unwrap();
        let mut out = Vec::new();
        for_each_placed(&g, &m, |_, _, _, b| out.push(b.global));
        out
    };
    let close = |a: [f64; 3], b: [f64; 3]| (0..3).all(|i| (a[i] - b[i]).abs() < 1e-3);
    let free = boxes("pv rod_pv")[0];
    assert!(
        close(free.lo, [19.0, -1.0, -10.0]) && close(free.hi, [21.0, 1.0, 10.0]),
        "about its axis: {free:?}"
    );
    let held = boxes("pv rod_in")[0];
    assert!(
        close(held.lo, [-21.0, -1.0, -5.0]) && close(held.hi, [-19.0, 1.0, 5.0]),
        "clipped to its envelope: {held:?}"
    );
}

/// A rule asked of each path, as views ask it, selects what the walk selects.
#[test]
fn paths_are_selected_as_the_walk_selects() {
    let g = scene();
    let all = "all".parse::<Rule>().unwrap().compile(&g).unwrap();
    let mut paths = Vec::new();
    for_each_instance(&g, &all, |p, _, _| paths.push(p.to_vec()));
    for rule in [
        "all",
        "lv World",
        "lv leaf",
        "pv slab*",
        "mat lead",
        "path /World/asm_pv[1]/*",
        "path /W*/*/leaf_pv[2]",
        "in path /World/asm_pv[1]",
        "lv leaf & !path /*/*/leaf_pv[0]",
        "in lv asm & mat iron",
        "not in lv asm",
        "in (in pv asm_pv & lv leaf)",
    ] {
        let m = rule.parse::<Rule>().unwrap().compile(&g).unwrap();
        let mut want = Vec::new();
        for_each_instance(&g, &m, |p, _, _| want.push(p.to_vec()));
        let got: Vec<Vec<u32>> = paths
            .iter()
            .filter(|p| m.selects_path(&g, p))
            .cloned()
            .collect();
        assert_eq!(got, want, "{rule}");
    }
}
