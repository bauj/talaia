//! Points located by brute force against ROOT's FindNode (design.md, section 11).
//!
//! `tests/data/points/<stem>.points` are written by `tools/oracle/gdml_points.py` (2000
//! points each) on GDML files kept outside the repository: they are looked for in
//! `CSGR_TEST_GDML` (a directory), by default `~/SHAPER_tests/CSG/root_tests`. A file
//! that is not found is skipped, with a message.
//!
//! A point agrees when ROOT's path has our depth, the same volume at every level (names
//! without ROOT's `0x…` suffixes), and the same deepest node: the same matrix, or the
//! same copy numbers (ROOT numbers division copies from 1, we from 0). Where we find an
//! overlap, ROOT's node must be in one of the daughters involved. A few points may be
//! on a surface.

use std::collections::HashMap;
use std::path::PathBuf;

use csgr::reference::{Label, Status, locate, path_transform};
use csgr::{Geometry, Vec3};

fn short(name: &str) -> &str {
    match name.rfind("0x") {
        Some(i) if i + 2 < name.len() && name[i + 2..].chars().all(|c| c.is_ascii_hexdigit()) => {
            &name[..i]
        }
        _ => name,
    }
}

struct Hit {
    vols: Vec<String>,
    copies: Vec<i64>,
    rot: [f64; 9],
    disp: Vec3,
}

fn read(path: &std::path::Path) -> Vec<(Vec3, Option<Hit>)> {
    let text = std::fs::read_to_string(path).unwrap();
    text.lines()
        .filter(|l| l.starts_with("point "))
        .map(|line| {
            let w: Vec<&str> = line.split_whitespace().collect();
            let p = [1, 2, 3].map(|i| w[i].parse().unwrap());
            if w[4] == "outside" {
                return (p, None);
            }
            let n: Vec<f64> = w[7..19].iter().map(|s| s.parse().unwrap()).collect();
            let hit = Hit {
                vols: w[5].split('/').map(|s| short(s).to_string()).collect(),
                copies: match w[6] {
                    "-" => vec![],
                    c => c.split(',').map(|s| s.parse().unwrap()).collect(),
                },
                rot: n[..9].try_into().unwrap(),
                disp: [n[9], n[10], n[11]],
            };
            (p, Some(hit))
        })
        .collect()
}

/// Volume names from the world along `path`, and the deepest node's matrix to the world.
fn along(g: &Geometry, names: &[String], path: &[u32]) -> (Vec<String>, [f64; 9], Vec3) {
    let mut vols = vec![names[g.world as usize].clone()];
    vols.extend(
        path.iter()
            .map(|&p| names[g.placements[p as usize].volume as usize].clone()),
    );
    let t = path_transform(g, path).inverse();
    let m = t.lin();
    let rot = [0, 1, 2].map(|i| m[i]).concat().try_into().unwrap();
    (vols, rot, t.disp())
}

fn same_node(g: &Geometry, names: &[String], path: &[u32], h: &Hit) -> bool {
    let (vols, rot, disp) = along(g, names, path);
    if vols != h.vols {
        return false;
    }
    let matrix = rot.iter().zip(&h.rot).all(|(a, b)| (a - b).abs() < 1e-6)
        && disp
            .iter()
            .zip(&h.disp)
            .all(|(a, b)| (a - b).abs() < 1e-6 * (1.0 + a.abs()));
    let copies = h.copies.len() == path.len()
        && path.iter().zip(&h.copies).all(|(&p, &c)| {
            let n = g.placements[p as usize].copy_number;
            n == c || n + 1 == c
        });
    matrix || copies
}

fn agrees(g: &Geometry, names: &[String], l: &Label, root: &Option<Hit>) -> Option<bool> {
    match (l.status, root) {
        (Status::Outside, None) => Some(true),
        (Status::Inside, Some(h)) => Some(same_node(g, names, &l.path, h)),
        (Status::Overlap, Some(h)) => Some(l.involved.iter().any(|c| {
            let mut path = l.path.clone();
            path.extend(c);
            // ROOT may go further down the daughter it chose.
            let (vols, _, _) = along(g, names, &path);
            h.vols.len() >= vols.len()
                && h.vols[..vols.len()] == vols[..]
                && (h.vols.len() > vols.len() || same_node(g, names, &path, h))
        })),
        (Status::OnSurface, _) => None,
        _ => Some(false),
    }
}

fn gdml_dir() -> PathBuf {
    match std::env::var_os("CSGR_TEST_GDML") {
        Some(d) => PathBuf::from(d),
        None => PathBuf::from(std::env::var_os("HOME").unwrap_or_default())
            .join("SHAPER_tests/CSG/root_tests"),
    }
}

#[test]
fn points_locate_as_root_find_node() {
    let data = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/data/points");
    let mut files: Vec<PathBuf> = std::fs::read_dir(&data)
        .unwrap()
        .map(|e| e.unwrap().path())
        .filter(|p| p.extension().is_some_and(|e| e == "points"))
        .collect();
    files.sort();
    assert!(
        files.len() >= 7,
        "golden files missing in {}",
        data.display()
    );
    let mut checked = 0;
    for points in files {
        let stem = points.file_stem().unwrap().to_str().unwrap();
        let gdml = gdml_dir().join(format!("{stem}.gdml"));
        if !gdml.exists() {
            eprintln!(
                "skipped {stem}: {} not found (set CSGR_TEST_GDML)",
                gdml.display()
            );
            continue;
        }
        let doc = csgr_gdml::read_file(&gdml).unwrap();
        let (g, notices) = csgr_gdml::build(&doc).unwrap();
        assert!(notices.is_empty(), "{stem}: {notices:?}");
        let file_names: HashMap<&str, &str> = doc
            .volumes
            .iter()
            .map(|v| (v.name.as_str(), v.file_name.as_str()))
            .collect();
        let names: Vec<String> = g
            .volumes
            .iter()
            .map(|v| short(file_names.get(v.name.as_str()).copied().unwrap_or(&v.name)).to_string())
            .collect();
        let golden = read(&points);
        let (mut bad, mut surface) = (Vec::new(), 0);
        for (p, root) in &golden {
            let l = locate(&g, *p);
            match agrees(&g, &names, &l, root) {
                Some(true) => {}
                Some(false) => bad.push(format!("{p:?}: {:?} {:?}", l.status, l.path)),
                None => surface += 1,
            }
        }
        assert!(
            bad.is_empty(),
            "{stem}: {} of {} points differ from ROOT, e.g.\n{}",
            bad.len(),
            golden.len(),
            bad[..bad.len().min(5)].join("\n")
        );
        assert!(
            surface * 100 < golden.len(),
            "{stem}: {surface} points on surfaces"
        );
        checked += 1;
    }
    eprintln!("{checked} files checked against ROOT");
}
