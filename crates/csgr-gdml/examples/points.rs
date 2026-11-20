//! Compares the brute-force locate with ROOT's FindNode on the points of
//! `tools/oracle/gdml_points.py`: `cargo run --release --example points -- a.gdml a.points`.
//!
//! A point matches when ROOT's path has our depth, the same volume at every level (names
//! compared without ROOT's `0x…` suffixes) and the same matrix for the deepest node.
//! Points we find on a surface, unsupported or in an overlap are counted apart: for an
//! overlap, ROOT's node one level down should be one of the daughters involved.

use std::collections::{BTreeMap, HashMap};
use std::time::Instant;

use csgr::reference::{self, Label, Status, path_transform};
use csgr::{Geometry, Vec3};

struct Root {
    p: Vec3,
    /// `None` outside.
    hit: Option<(Vec<String>, [f64; 9], Vec3)>,
    /// Copy numbers below the top.
    copies: Vec<i64>,
}

fn short(name: &str) -> &str {
    match name.rfind("0x") {
        Some(i) if name[i + 2..].chars().all(|c| c.is_ascii_hexdigit()) && i + 2 < name.len() => {
            &name[..i]
        }
        _ => name,
    }
}

fn read_points(path: &str) -> Vec<Root> {
    let text = std::fs::read_to_string(path).unwrap();
    let mut out = Vec::new();
    for line in text.lines().filter(|l| l.starts_with("point ")) {
        let w: Vec<&str> = line.split_whitespace().collect();
        let p = [1, 2, 3].map(|i| w[i].parse().unwrap());
        if w[4] == "outside" {
            out.push(Root {
                p,
                hit: None,
                copies: vec![],
            });
            continue;
        }
        let vols = w[5].split('/').map(|s| short(s).to_string()).collect();
        let copies = match w[6] {
            "-" => vec![],
            c => c.split(',').map(|s| s.parse().unwrap()).collect(),
        };
        let n: Vec<f64> = w[7..19].iter().map(|s| s.parse().unwrap()).collect();
        let r: [f64; 9] = n[..9].try_into().unwrap();
        out.push(Root {
            p,
            hit: Some((vols, r, [n[9], n[10], n[11]])),
            copies,
        });
    }
    out
}

/// The volume names along a label's path, from the world, and the deepest matrix to the
/// world.
fn ours(g: &Geometry, names: &[String], _l: &Label, path: &[u32]) -> (Vec<String>, [f64; 9], Vec3) {
    let mut vols = vec![names[g.world as usize].clone()];
    for &p in path {
        vols.push(names[g.placements[p as usize].volume as usize].clone());
    }
    let t = path_transform(g, path).inverse();
    let m = t.lin();
    (
        vols,
        [
            m[0][0], m[0][1], m[0][2], m[1][0], m[1][1], m[1][2], m[2][0], m[2][1], m[2][2],
        ],
        t.disp(),
    )
}

fn same_matrix(a: &([f64; 9], Vec3), b: &([f64; 9], Vec3)) -> bool {
    a.0.iter().zip(&b.0).all(|(x, y)| (x - y).abs() < 1e-6)
        && a.1
            .iter()
            .zip(&b.1)
            .all(|(x, y)| (x - y).abs() < 1e-6 * (1.0 + x.abs()))
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let mut doc = csgr_gdml::read_file(args[0].as_ref()).unwrap();
    // ROOT 6.40 drops a physvol's mirror (scale −1) when its mother is an assembly;
    // ROOT_ASSEMBLY_MIRRORS=drop does the same, to tell those points apart.
    if std::env::var("ROOT_ASSEMBLY_MIRRORS").as_deref() == Ok("drop") {
        let mut dropped = 0;
        for v in &mut doc.volumes {
            if v.kind == csgr_gdml::VolumeKind::Assembly {
                for pv in &mut v.physvols {
                    if pv.placement.scale != [1.0; 3] {
                        pv.placement.scale = [1.0; 3];
                        dropped += 1;
                    }
                }
            }
        }
        println!("dropped {dropped} mirrors in assemblies, as ROOT does");
    }
    let (g, _) = csgr_gdml::build(&doc).unwrap();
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
    let pts = read_points(&args[1]);
    let t0 = Instant::now();
    let labels: Vec<Label> = pts.iter().map(|r| reference::locate(&g, r.p)).collect();
    let dt = t0.elapsed().as_secs_f64();
    let mut tally: BTreeMap<&str, usize> = BTreeMap::new();
    let mut shown = 0;
    for (r, l) in pts.iter().zip(&labels) {
        let kind = match (l.status, &r.hit) {
            (Status::Outside, None) => "match (outside)",
            (Status::Inside, Some((vols, rm, t))) => {
                let (ov, om, ot) = ours(&g, &names, l, &l.path);
                // ROOT numbers division copies from 1, we from 0.
                let copies_agree = r.copies.len() == l.path.len()
                    && l.path.iter().zip(&r.copies).all(|(&p, &c)| {
                        let n = g.placements[p as usize].copy_number;
                        n == c || n + 1 == c
                    });
                if ov != *vols {
                    "MISMATCH"
                } else if same_matrix(&(om, ot), &(*rm, *t)) {
                    "match"
                } else if copies_agree {
                    "match (same copies, other matrix)"
                } else {
                    "MISMATCH"
                }
            }
            (Status::Overlap, Some((vols, rm, t))) => {
                let hit = l.involved.iter().any(|c| {
                    let mut path = l.path.clone();
                    path.extend(c);
                    let (ov, om, ot) = ours(&g, &names, l, &path);
                    vols.len() >= ov.len()
                        && vols[..ov.len()] == ov[..]
                        && (vols.len() > ov.len() || same_matrix(&(om, ot), &(*rm, *t)))
                });
                if hit {
                    "overlap (ROOT in one of them)"
                } else {
                    "overlap (ROOT elsewhere)"
                }
            }
            (Status::OnSurface, _) => "on surface",
            (Status::Unsupported, _) => "unsupported",
            _ => "MISMATCH",
        };
        *tally.entry(kind).or_default() += 1;
        let show = std::env::var("SHOW").unwrap_or_else(|_| "MISMATCH".into());
        if kind.starts_with(show.as_str()) && shown < 10 {
            shown += 1;
            let mine = if l.status == Status::Inside {
                format!("{:?}", ours(&g, &names, l, &l.path))
            } else {
                let inv: Vec<String> = l
                    .involved
                    .iter()
                    .map(|c| {
                        c.iter()
                            .map(|&p| {
                                let pl = &g.placements[p as usize];
                                format!("{}#{}", names[pl.volume as usize], pl.copy_number)
                            })
                            .collect::<Vec<_>>()
                            .join("/")
                    })
                    .collect();
                format!("{:?} {:?} involved {inv:?}", l.status, l.path)
            };
            println!(
                "  {:?}\n    ROOT {:?} {:?}\n    ours {mine} {:?}",
                r.p,
                r.hit,
                r.copies,
                l.path
                    .iter()
                    .map(|&p| g.placements[p as usize].copy_number)
                    .collect::<Vec<_>>()
            );
        }
    }
    if std::env::var("OVERLAPS").is_ok() {
        let mut pairs: BTreeMap<String, usize> = BTreeMap::new();
        for l in labels.iter().filter(|l| l.status == Status::Overlap) {
            let mother = l
                .path
                .last()
                .map_or(g.world, |&p| g.placements[p as usize].volume);
            let mut inv: Vec<&str> = l
                .involved
                .iter()
                .map(|c| names[g.placements[*c.last().unwrap() as usize].volume as usize].as_str())
                .collect();
            inv.sort();
            *pairs
                .entry(format!(
                    "in {}: {}",
                    names[mother as usize],
                    inv.join(" + ")
                ))
                .or_default() += 1;
        }
        let mut v: Vec<_> = pairs.into_iter().collect();
        v.sort_by_key(|a| std::cmp::Reverse(a.1));
        for (k, n) in v.iter().take(12) {
            println!("  {n:>6} {k}");
        }
    }
    println!(
        "{}: {} points in {:.2} s ({:.0} µs each)",
        args[0],
        pts.len(),
        dt,
        1e6 * dt / pts.len() as f64
    );
    for (k, n) in tally {
        println!("    {n:>7} {k}");
    }
}
