//! Points located by ROOT's `FindNode` (`tools/oracle/points.py`), compared with the
//! brute-force [`csgr::reference::locate`] (design.md, section 11). Shared by the GDML
//! and ROOT readers' tests and tools.
//!
//! A points file has one line per point, lengths in mm:
//!
//! ```text
//! point x y z outside
//! point x y z <level> <vol_0>/.../<vol_level> <copy_1>,...,<copy_level> r00 ... r22 t0 t1 t2
//! ```
//!
//! A point agrees when ROOT's path has our depth, the same volume at every level (names
//! without ROOT's `0x…` suffixes), and the same deepest node: the same matrix to the
//! world, or the same copy numbers (ROOT numbers GDML division copies from 1, the GDML
//! reader from 0). Where we find an overlap, ROOT's node must be in one of the daughters
//! involved, or below one.

use std::collections::BTreeMap;
use std::time::Instant;

use csgr::reference::{self, Label, Status, path_transform};
use csgr::{Geometry, Vec3};

/// A name without ROOT's `0x…` suffix.
pub fn short(name: &str) -> &str {
    match name.rfind("0x") {
        Some(i) if i + 2 < name.len() && name[i + 2..].chars().all(|c| c.is_ascii_hexdigit()) => {
            &name[..i]
        }
        _ => name,
    }
}

/// Where ROOT found a point.
#[derive(Clone, Debug, PartialEq)]
pub struct Hit {
    /// Volume names from the top (short names).
    pub vols: Vec<String>,
    /// Copy numbers below the top.
    pub copies: Vec<i64>,
    /// The deepest node's local → world map: rotation row by row, then translation.
    pub rot: [f64; 9],
    pub disp: Vec3,
}

/// A point and where ROOT found it (`None`: outside).
pub type RootPoint = (Vec3, Option<Hit>);

pub fn parse(text: &str) -> Result<Vec<RootPoint>, String> {
    text.lines()
        .enumerate()
        .filter(|(_, l)| l.starts_with("point "))
        .map(|(i, line)| parse_line(line).ok_or_else(|| format!("line {}: {line}", i + 1)))
        .collect()
}

pub fn read(path: &std::path::Path) -> Result<Vec<RootPoint>, String> {
    let text = std::fs::read_to_string(path).map_err(|e| format!("{}: {e}", path.display()))?;
    parse(&text).map_err(|e| format!("{}: {e}", path.display()))
}

fn parse_line(line: &str) -> Option<RootPoint> {
    let w: Vec<&str> = line.split_whitespace().collect();
    let num = |s: &str| s.parse::<f64>().ok();
    let p = [num(w.get(1)?)?, num(w.get(2)?)?, num(w.get(3)?)?];
    if *w.get(4)? == "outside" {
        return Some((p, None));
    }
    if w.len() != 19 {
        return None;
    }
    let n: Vec<f64> = w[7..19].iter().map(|s| num(s)).collect::<Option<_>>()?;
    let copies = match w[6] {
        "-" => vec![],
        c => c
            .split(',')
            .map(|s| s.parse().ok())
            .collect::<Option<_>>()?,
    };
    Some((
        p,
        Some(Hit {
            vols: w[5].split('/').map(|s| short(s).to_string()).collect(),
            copies,
            rot: n[..9].try_into().ok()?,
            disp: [n[9], n[10], n[11]],
        }),
    ))
}

/// Volume names from the world along `path`, and the deepest node's local → world map.
pub fn along(g: &Geometry, names: &[String], path: &[u32]) -> (Vec<String>, [f64; 9], Vec3) {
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

pub fn same_node(g: &Geometry, names: &[String], path: &[u32], h: &Hit) -> bool {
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

/// How a label compares with ROOT.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Verdict {
    Match,
    MatchOutside,
    /// The same copies down the path, but another matrix (ROOT keeps some mirrored
    /// nodes its own way).
    MatchCopies,
    /// We find an overlap and ROOT's node is one of the daughters involved, or below.
    OverlapRootInOne,
    OverlapRootElsewhere,
    OnSurface,
    Unsupported,
    Mismatch,
}

impl Verdict {
    pub fn name(self) -> &'static str {
        match self {
            Verdict::Match => "match",
            Verdict::MatchOutside => "match (outside)",
            Verdict::MatchCopies => "match (same copies, other matrix)",
            Verdict::OverlapRootInOne => "overlap (ROOT in one of them)",
            Verdict::OverlapRootElsewhere => "overlap (ROOT elsewhere)",
            Verdict::OnSurface => "on surface",
            Verdict::Unsupported => "unsupported",
            Verdict::Mismatch => "MISMATCH",
        }
    }

    /// Whether the point counts against us. On-surface and unsupported points are
    /// counted apart.
    pub fn disagrees(self) -> bool {
        matches!(self, Verdict::Mismatch | Verdict::OverlapRootElsewhere)
    }
}

pub fn verdict(g: &Geometry, names: &[String], l: &Label, root: &Option<Hit>) -> Verdict {
    match (l.status, root) {
        (Status::Outside, None) => Verdict::MatchOutside,
        (Status::Inside, Some(h)) => {
            let (vols, rot, disp) = along(g, names, &l.path);
            if vols != h.vols {
                Verdict::Mismatch
            } else if rot.iter().zip(&h.rot).all(|(a, b)| (a - b).abs() < 1e-6)
                && disp
                    .iter()
                    .zip(&h.disp)
                    .all(|(a, b)| (a - b).abs() < 1e-6 * (1.0 + a.abs()))
            {
                Verdict::Match
            } else if same_node(g, names, &l.path, h) {
                Verdict::MatchCopies
            } else {
                Verdict::Mismatch
            }
        }
        (Status::Overlap, Some(h)) => {
            let hit = l.involved.iter().any(|c| {
                let mut path = l.path.clone();
                path.extend(c);
                // ROOT may go further down the daughter it chose.
                let (vols, _, _) = along(g, names, &path);
                h.vols.len() >= vols.len()
                    && h.vols[..vols.len()] == vols[..]
                    && (h.vols.len() > vols.len() || same_node(g, names, &path, h))
            });
            if hit {
                Verdict::OverlapRootInOne
            } else {
                Verdict::OverlapRootElsewhere
            }
        }
        (Status::OnSurface, _) => Verdict::OnSurface,
        (Status::Unsupported, _) => Verdict::Unsupported,
        _ => Verdict::Mismatch,
    }
}

/// Each engine volume's name as ROOT shows it, from a name per volume.
pub fn short_names<'a>(names: impl IntoIterator<Item = &'a str>) -> Vec<String> {
    names.into_iter().map(|n| short(n).to_string()).collect()
}

/// Locate every point, compare with ROOT and print the tally, as the `points` examples
/// do. Environment: `SHOW=<verdict prefix>` prints up to 10 such points (default
/// MISMATCH); `OVERLAPS=1` prints the most frequent overlapping daughters. Returns the
/// number of points that disagree.
pub fn compare_and_print(what: &str, g: &Geometry, names: &[String], pts: &[RootPoint]) -> usize {
    let t0 = Instant::now();
    let labels: Vec<Label> = pts.iter().map(|r| reference::locate(g, r.0)).collect();
    let dt = t0.elapsed().as_secs_f64();
    let show = std::env::var("SHOW").unwrap_or_else(|_| "MISMATCH".into());
    let mut tally: BTreeMap<Verdict, usize> = BTreeMap::new();
    let mut shown = 0;
    for ((p, root), l) in pts.iter().zip(&labels) {
        let v = verdict(g, names, l, root);
        *tally.entry(v).or_default() += 1;
        if v.name().starts_with(show.as_str()) && shown < 10 {
            shown += 1;
            let chain = |c: &[u32]| {
                c.iter()
                    .map(|&p| {
                        let pl = &g.placements[p as usize];
                        format!("{}#{}", names[pl.volume as usize], pl.copy_number)
                    })
                    .collect::<Vec<_>>()
                    .join("/")
            };
            let involved: Vec<String> = l.involved.iter().map(|c| chain(c)).collect();
            println!(
                "  {p:?}\n    ROOT {root:?}\n    ours {:?} {} involved {involved:?}",
                l.status,
                chain(&l.path)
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
        "{what}: {} points in {dt:.2} s ({:.1} µs each)",
        pts.len(),
        1e6 * dt / pts.len().max(1) as f64
    );
    let mut bad = 0;
    for (v, n) in tally {
        println!("    {n:>7} {}", v.name());
        if v.disagrees() {
            bad += n;
        }
    }
    bad
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reads_both_kinds_of_line() {
        let pts = parse(
            "# header\npoint 1 2 3 outside\n\
             point 0 0 0 1 TOP/A0x55aa 4 1 0 0 0 1 0 0 0 1 10 20 30\n",
        )
        .unwrap();
        assert_eq!(pts.len(), 2);
        assert_eq!(pts[0], ([1.0, 2.0, 3.0], None));
        let h = pts[1].1.as_ref().unwrap();
        assert_eq!(h.vols, ["TOP", "A"]);
        assert_eq!(h.copies, [4]);
        assert_eq!(h.disp, [10.0, 20.0, 30.0]);
        assert!(parse("point 1 2 3 1 TOP/A 4 1 2").is_err());
    }

    #[test]
    fn short_strips_only_hex_suffixes() {
        assert_eq!(short("vol0x1f2e"), "vol");
        assert_eq!(short("box0xzz"), "box0xzz");
        assert_eq!(short("0x"), "0x");
    }
}
