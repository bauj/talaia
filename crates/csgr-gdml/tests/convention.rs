//! The GDML transform convention against ROOT (design.md, sections 5 and 11).
//!
//! `tests/data/convention/<case>.gdml` and the matching `.golden` files are written by
//! `tools/oracle/gdml_convention.py`. Each golden file holds ROOT's node matrices and the
//! node ROOT's `FindNode` returns for random points. The scenes are rebuilt here by hand
//! from the same parameters, because the parser does not exist yet. Once it does, the
//! reader can load the `.gdml` files and replay the same golden data.
//!
//! Every solid is asymmetric and every angle distinct and not a multiple of 90°, so a
//! transposed rotation, a wrong axis order or a wrong sign changes the answers. The test
//! `swapped_convention_is_caught` checks that it does.

use std::collections::BTreeMap;
use std::path::PathBuf;

use csgr::{Affine, Vec3};
use csgr_gdml::convention::{operand_transform, physvol_transform, rotation};

// ---------------------------------------------------------------------------------------
// Golden files

struct Golden {
    /// Path → ROOT's node matrix (daughter → mother): rows of the rotation, translation.
    nodes: BTreeMap<String, ([Vec3; 3], Vec3)>,
    /// Point (mm) → path of the node ROOT found, `-` for the world.
    points: Vec<(Vec3, String)>,
}

fn data_dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/data/convention")
}

fn read_golden(case: &str) -> Golden {
    let path = data_dir().join(format!("{case}.golden"));
    let text = std::fs::read_to_string(&path).unwrap_or_else(|e| {
        panic!(
            "{}: {e} (run tools/oracle/gdml_convention.py)",
            path.display()
        )
    });
    let mut g = Golden {
        nodes: BTreeMap::new(),
        points: Vec::new(),
    };
    for line in text.lines().filter(|l| !l.starts_with('#')) {
        let mut w = line.split_whitespace();
        let tag = w.next().unwrap();
        match tag {
            "node" => {
                let name = w.next().unwrap().to_string();
                let v: Vec<f64> = w.map(|s| s.parse().unwrap()).collect();
                assert_eq!(v.len(), 12, "{line}");
                let rot = [[v[0], v[1], v[2]], [v[3], v[4], v[5]], [v[6], v[7], v[8]]];
                g.nodes.insert(name, (rot, [v[9], v[10], v[11]]));
            }
            "point" => {
                let v: Vec<&str> = w.collect();
                assert_eq!(v.len(), 4, "{line}");
                let p = [0, 1, 2].map(|i| v[i].parse().unwrap());
                g.points.push((p, v[3].to_string()));
            }
            _ => panic!("{}: unknown line {line:?}", path.display()),
        }
    }
    assert!(!g.points.is_empty());
    g
}

// ---------------------------------------------------------------------------------------
// Scenes, rebuilt by hand from the parameters in tools/oracle/gdml_convention.py

/// Which convention a scene is built with: the pinned one, or the pinned one with the
/// physvol and boolean rotations swapped (the classic bug), to check that the data
/// catches it.
#[derive(Clone, Copy, PartialEq)]
enum Convention {
    Pinned,
    Swapped,
}

/// GDML angles in degrees → radians.
fn deg(a: [f64; 3]) -> Vec3 {
    a.map(f64::to_radians)
}

fn pv_t(c: Convention, pos: Vec3, rot_deg: [f64; 3], scale: Vec3) -> Affine {
    let a = deg(rot_deg);
    match c {
        Convention::Pinned => physvol_transform(pos, a, scale).unwrap(),
        Convention::Swapped => {
            let r = rotation(a);
            let lin = [0, 1, 2].map(|i| [0, 1, 2].map(|j| r[i][j] * scale[j]));
            Affine::from_local_to_parent(lin, pos).unwrap()
        }
    }
}

fn op_t(c: Convention, pos: Vec3, rot_deg: [f64; 3]) -> Affine {
    match c {
        Convention::Pinned => operand_transform(pos, deg(rot_deg)).unwrap(),
        Convention::Swapped => physvol_transform(pos, deg(rot_deg), [1.0; 3]).unwrap(),
    }
}

enum Solid {
    /// Half-lengths (GDML gives full lengths).
    Box(Vec3),
    /// Each operand with its engine transform (boolean frame → operand frame).
    Union(Box<(Solid, Affine)>, Box<(Solid, Affine)>),
    Subtraction(Box<(Solid, Affine)>, Box<(Solid, Affine)>),
}

impl Solid {
    /// Positive inside, negative outside, and its size is a lower bound on the distance to
    /// the boundary (exact enough for isometries, which keep distances).
    fn margin(&self, p: Vec3) -> f64 {
        match self {
            Solid::Box(h) => (0..3)
                .map(|i| h[i] - p[i].abs())
                .fold(f64::INFINITY, f64::min),
            Solid::Union(a, b) => a.0.margin(a.1.apply(p)).max(b.0.margin(b.1.apply(p))),
            Solid::Subtraction(a, b) => a.0.margin(a.1.apply(p)).min(-b.0.margin(b.1.apply(p))),
        }
    }
}

struct Pv {
    name: &'static str,
    /// Engine transform: mother → daughter.
    t: Affine,
    solid: Solid,
    daughters: Vec<Pv>,
}

/// Boxes from GDML full lengths.
fn bx(x: f64, y: f64, z: f64) -> Solid {
    Solid::Box([x / 2.0, y / 2.0, z / 2.0])
}
fn a_box() -> Solid {
    bx(20.0, 40.0, 60.0)
}
fn b_box() -> Solid {
    bx(8.0, 14.0, 30.0)
}
fn first(s: Solid) -> Box<(Solid, Affine)> {
    Box::new((s, Affine::IDENTITY))
}
fn pv(name: &'static str, t: Affine, solid: Solid) -> Pv {
    Pv {
        name,
        t,
        solid,
        daughters: Vec::new(),
    }
}

const ROT: [f64; 3] = [30.0, 40.0, 50.0];
const POS: Vec3 = [12.0, -21.0, 33.0];
const NO_SCALE: Vec3 = [1.0; 3];

/// The daughters of the world for each case.
fn scene(case: &str, c: Convention) -> Vec<Pv> {
    let ident = |pos: Vec3| pv_t(c, pos, [0.0; 3], NO_SCALE);
    match case {
        "physvol_rot_x" => vec![pv(
            "pvA",
            pv_t(c, [0.0; 3], [35.0, 0.0, 0.0], NO_SCALE),
            a_box(),
        )],
        "physvol_rot_y" => vec![pv(
            "pvA",
            pv_t(c, [0.0; 3], [0.0, 35.0, 0.0], NO_SCALE),
            a_box(),
        )],
        "physvol_rot_z" => vec![pv(
            "pvA",
            pv_t(c, [0.0; 3], [0.0, 0.0, 35.0], NO_SCALE),
            a_box(),
        )],
        // physvol_refs_units is the same placement through refs, in cm and rad.
        "physvol_rot_xyz" | "physvol_refs_units" => {
            vec![pv("pvA", pv_t(c, POS, ROT, NO_SCALE), a_box())]
        }
        "physvol_mirror" => {
            let l = Solid::Union(
                first(a_box()),
                Box::new((b_box(), op_t(c, [14.0, 9.0, 5.0], [0.0; 3]))),
            );
            vec![pv("pvL", pv_t(c, POS, ROT, [-1.0, 1.0, 1.0]), l)]
        }
        "physvol_nested" => {
            let mut outer = pv(
                "pvO",
                pv_t(c, [30.0, -10.0, 5.0], [10.0, 20.0, 30.0], NO_SCALE),
                bx(120.0, 90.0, 150.0),
            );
            outer.daughters.push(pv(
                "pvA",
                pv_t(c, [-15.0, 10.0, 20.0], [-25.0, 15.0, 60.0], NO_SCALE),
                a_box(),
            ));
            vec![outer]
        }
        "bool_union_second" => {
            let u = Solid::Union(first(a_box()), Box::new((b_box(), op_t(c, POS, ROT))));
            vec![pv("pvU", ident([0.0; 3]), u)]
        }
        "bool_subtraction_second" => {
            let s = Solid::Subtraction(
                first(a_box()),
                Box::new((b_box(), op_t(c, [6.0, -9.0, 14.0], ROT))),
            );
            vec![pv("pvS", ident([0.0; 3]), s)]
        }
        "bool_first" => {
            let u = Solid::Union(
                Box::new((a_box(), op_t(c, [-7.0, 4.0, 9.0], ROT))),
                Box::new((b_box(), op_t(c, [20.0, 5.0, -10.0], [-20.0, 35.0, 15.0]))),
            );
            vec![pv("pvU", ident([0.0; 3]), u)]
        }
        "bool_in_rotated_physvol" => {
            let u = Solid::Union(
                first(a_box()),
                Box::new((b_box(), op_t(c, [14.0, 9.0, 5.0], [-20.0, 35.0, 15.0]))),
            );
            vec![pv("pvU", pv_t(c, POS, ROT, NO_SCALE), u)]
        }
        _ => panic!("no scene for case {case}"),
    }
}

const CASES: [&str; 11] = [
    "physvol_rot_x",
    "physvol_rot_y",
    "physvol_rot_z",
    "physvol_rot_xyz",
    "physvol_refs_units",
    "physvol_mirror",
    "physvol_nested",
    "bool_union_second",
    "bool_subtraction_second",
    "bool_first",
    "bool_in_rotated_physvol",
];

/// Points closer than this to a boundary (mm) are skipped: they test tolerance, not the
/// convention.
const NEAR: f64 = 1e-6;

/// Brute-force locate in a scene without overlaps: the deepest placement containing `p`,
/// as a path, or `None` when `p` is within [`NEAR`] of a boundary it had to test.
fn locate(world: &[Pv], p: Vec3) -> Option<String> {
    let mut path: Vec<&str> = Vec::new();
    let mut daughters = world;
    let mut q = p;
    'down: loop {
        for d in daughters {
            let local = d.t.apply(q);
            let m = d.solid.margin(local);
            if m.abs() < NEAR {
                return None;
            }
            if m > 0.0 {
                path.push(d.name);
                daughters = &d.daughters;
                q = local;
                continue 'down;
            }
        }
        break;
    }
    Some(if path.is_empty() {
        "-".into()
    } else {
        path.join("/")
    })
}

/// Placements by path, with their engine transforms.
fn placements<'a>(pvs: &'a [Pv], prefix: &str, out: &mut BTreeMap<String, &'a Pv>) {
    for d in pvs {
        let path = if prefix.is_empty() {
            d.name.to_string()
        } else {
            format!("{prefix}/{}", d.name)
        };
        placements(&d.daughters, &path, out);
        out.insert(path, d);
    }
}

/// How many points `c` classifies differently from ROOT, and how many were skipped.
fn mismatches(case: &str, c: Convention, g: &Golden) -> (usize, usize, Vec<String>) {
    let world = scene(case, c);
    let (mut bad, mut skipped, mut shown) = (0, 0, Vec::new());
    for (p, want) in &g.points {
        match locate(&world, *p) {
            None => skipped += 1,
            Some(got) if got != *want => {
                bad += 1;
                if shown.len() < 5 {
                    shown.push(format!("{p:?}: ROOT {want}, here {got}"));
                }
            }
            Some(_) => {}
        }
    }
    (bad, skipped, shown)
}

// ---------------------------------------------------------------------------------------
// Tests

#[test]
fn node_matrices_match_root() {
    for case in CASES {
        let g = read_golden(case);
        let world = scene(case, Convention::Pinned);
        let mut by_path = BTreeMap::new();
        placements(&world, "", &mut by_path);
        assert_eq!(
            by_path.keys().collect::<Vec<_>>(),
            g.nodes.keys().collect::<Vec<_>>(),
            "{case}: placements"
        );
        for (path, (rot, tr)) in &g.nodes {
            // ROOT's matrix maps daughter → mother: the inverse of the engine transform.
            let back = by_path[path].t.inverse();
            for i in 0..3 {
                for j in 0..3 {
                    let d = (back.lin()[i][j] - rot[i][j]).abs();
                    assert!(d < 1e-12, "{case} {path}: rotation[{i}][{j}] off by {d}");
                }
                let d = (back.disp()[i] - tr[i]).abs();
                assert!(d < 1e-9, "{case} {path}: translation[{i}] off by {d}");
            }
        }
    }
}

#[test]
fn points_locate_as_in_root() {
    for case in CASES {
        let g = read_golden(case);
        let (bad, skipped, shown) = mismatches(case, Convention::Pinned, &g);
        assert!(
            skipped * 100 < g.points.len(),
            "{case}: {skipped} points skipped"
        );
        assert_eq!(
            bad,
            0,
            "{case}: {bad} points differ from ROOT:\n{}",
            shown.join("\n")
        );
        // Each case must exercise its solids, not only the world.
        assert!(
            g.points.iter().filter(|(_, w)| w != "-").count() >= 50,
            "{case}: too few points inside"
        );
    }
}

#[test]
fn swapped_convention_is_caught() {
    for case in CASES {
        let g = read_golden(case);
        let (bad, _, _) = mismatches(case, Convention::Swapped, &g);
        assert!(
            bad >= 30,
            "{case}: the swapped convention gives only {bad} wrong points"
        );
    }
}
