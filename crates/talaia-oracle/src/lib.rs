//! Points located by ROOT's `FindNode` (`tools/oracle/points.py`), compared with talaia's
//! fast [`talaia::Geometry::locate`], itself checked against the brute-force
//! [`talaia::reference::locate`] (design.md, section 11). Shared by the GDML
//! and ROOT readers' tests and tools.
//!
//! A points file has one line per point, lengths in mm:
//!
//! ```text
//! point x y z outside
//! point x y z <level> <vol_0>/.../<vol_level> <copy_1>,...,<copy_level> r00 ... r22 t0 t1 t2
//! ```
//!
//! Volume names are percent-encoded (`End%20Beams`).
//!
//! A point agrees when ROOT's path has our depth, the same volume at every level (names
//! without ROOT's `0x…` suffixes), and the same deepest node: the same matrix to the
//! world, or the same copy numbers (ROOT numbers GDML division copies from 1, the GDML
//! reader from 0). Where we find an overlap, ROOT's node must be in one of the daughters
//! involved, or below one.

use std::collections::BTreeMap;
use std::time::Instant;

use talaia::reference::{self, Label, Status, path_transform};
use talaia::{Geometry, Vec3};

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
            vols: w[5]
                .split('/')
                .map(|s| decode(s).map(|n| short(&n).to_string()))
                .collect::<Option<_>>()?,
            copies,
            rot: n[..9].try_into().ok()?,
            disp: [n[9], n[10], n[11]],
        }),
    ))
}

/// A percent-encoded name (`%20` for a space, `%2F` for a slash…), decoded.
fn decode(s: &str) -> Option<String> {
    let b = s.as_bytes();
    let mut out = Vec::with_capacity(b.len());
    let mut i = 0;
    while i < b.len() {
        if b[i] == b'%' {
            let h = s.get(i + 1..i + 3)?;
            out.push(u8::from_str_radix(h, 16).ok()?);
            i += 3;
        } else {
            out.push(b[i]);
            i += 1;
        }
    }
    String::from_utf8(out).ok()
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

/// ROOT's path in our geometry, found by volume names and copy numbers (and the deepest
/// node's matrix among equal ones), with the point in each placement's frame; `None`
/// when no such path holds the point.
fn root_path(g: &Geometry, names: &[String], p: Vec3, h: &Hit) -> Option<Vec<u32>> {
    fn walk(
        g: &Geometry,
        names: &[String],
        h: &Hit,
        v: u32,
        q: Vec3,
        level: usize,
        path: &mut Vec<u32>,
    ) -> bool {
        if level + 1 == h.vols.len() {
            return true;
        }
        let first = g.first_placement(v);
        for (k, pl) in g.placements_of(v).iter().enumerate() {
            let n = pl.copy_number;
            let c = h.copies[level];
            if names[pl.volume as usize] != h.vols[level + 1] || !(n == c || n + 1 == c) {
                continue;
            }
            let ql = pl.transform.apply(q);
            let holds = match g.volumes[pl.volume as usize].kind {
                talaia::geometry::VolumeKind::Solid { solid, .. } => {
                    g.contains(solid, ql) == talaia::geometry::Contains::Inside
                }
                talaia::geometry::VolumeKind::Assembly => true,
            };
            if !holds {
                continue;
            }
            path.push(first + k as u32);
            if walk(g, names, h, pl.volume, ql, level + 1, path) {
                return true;
            }
            path.pop();
        }
        false
    }
    if h.vols.first() != Some(&names[g.world as usize]) || h.copies.len() + 1 != h.vols.len() {
        return None;
    }
    let mut path = Vec::new();
    walk(g, names, h, g.world, p, 0, &mut path).then_some(path)
}

fn many_choice(g: &Geometry, names: &[String], p: Vec3, l: &Label, h: &Hit) -> bool {
    let Some(rp) = root_path(g, names, p, h) else {
        return false;
    };
    let many = |path: &[u32]| path.iter().any(|&i| g.placements[i as usize].many);
    many(&rp) && many(&l.path)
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
    /// Inside a MANY placement for both, but another one: ROOT's path holds the point in
    /// our geometry too, so only the choice between overlapping MANY nodes differs.
    ManyChoice,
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
            Verdict::ManyChoice => "MANY choice (ROOT's node holds it too)",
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

/// How `l`, our label for the point `p` (world frame), compares with ROOT's `root`.
pub fn verdict(g: &Geometry, names: &[String], p: Vec3, l: &Label, root: &Option<Hit>) -> Verdict {
    match (l.status, root) {
        (Status::Outside, None) => Verdict::MatchOutside,
        (Status::Inside, Some(h)) => {
            let (vols, rot, disp) = along(g, names, &l.path);
            if vols != h.vols {
                if many_choice(g, names, p, l, h) {
                    Verdict::ManyChoice
                } else {
                    Verdict::Mismatch
                }
            } else if rot.iter().zip(&h.rot).all(|(a, b)| (a - b).abs() < 1e-6)
                && disp
                    .iter()
                    .zip(&h.disp)
                    .all(|(a, b)| (a - b).abs() < 1e-6 * (1.0 + a.abs()))
            {
                Verdict::Match
            } else if same_node(g, names, &l.path, h) {
                Verdict::MatchCopies
            } else if many_choice(g, names, p, l, h) {
                Verdict::ManyChoice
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
    let points: Vec<Vec3> = pts.iter().map(|r| r.0).collect();
    let t0 = Instant::now();
    let brute: Vec<Label> = points.iter().map(|&p| reference::locate(g, p)).collect();
    let t_brute = t0.elapsed().as_secs_f64();
    let labels: Vec<Label> = points.iter().map(|&p| g.locate_point(p)).collect();
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(1)
        .build()
        .unwrap();
    let t0 = Instant::now();
    let one = pool.install(|| g.locate(&points));
    let t_one = t0.elapsed().as_secs_f64();
    let t0 = Instant::now();
    let batch = g.locate(&points);
    let t_batch = t0.elapsed().as_secs_f64();
    let fast_vs_brute = (0..points.len())
        .filter(|&i| {
            labels[i] != brute[i] || batch.label(i) != &brute[i] || one.label(i) != &brute[i]
        })
        .count();
    let show = std::env::var("SHOW").unwrap_or_else(|_| "MISMATCH".into());
    let mut tally: BTreeMap<Verdict, usize> = BTreeMap::new();
    let mut shown = 0;
    for ((p, root), l) in pts.iter().zip(&labels) {
        let v = verdict(g, names, *p, l, root);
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
    let us = |t: f64| 1e6 * t / pts.len().max(1) as f64;
    println!(
        "{what}: {} points; µs per point: brute force {:.2}, fast {:.3} (one thread), \
         {:.3} (batch, {} threads)",
        pts.len(),
        us(t_brute),
        us(t_one),
        us(t_batch),
        rayon_threads(),
    );
    let mut bad = fast_vs_brute;
    if fast_vs_brute > 0 {
        println!("    {fast_vs_brute:>7} FAST ≠ BRUTE FORCE");
    }
    for (v, n) in tally {
        println!("    {n:>7} {}", v.name());
        if v.disagrees() {
            bad += n;
        }
    }
    bad
}

/// Trace `n` random chords of the world (seeded), fast and by brute force, compare them
/// with [`talaia::reference::traces_agree`], and check points inside the segments against
/// brute-force [`talaia::reference::locate`] (the on-surface band next to a segment
/// allowed). Prints timings and returns the number of lines that disagree.
pub fn check_tracing(what: &str, g: &Geometry, n: usize, seed: u64) -> usize {
    use talaia::trace::Line;
    let bb = world_box(g);
    let mut r = seed.wrapping_mul(0x9e3779b97f4a7c15) | 1;
    let mut f = || {
        r ^= r << 13;
        r ^= r >> 7;
        r ^= r << 17;
        (r >> 11) as f64 / (1u64 << 53) as f64
    };
    let mut pick = || [0, 1, 2].map(|i| bb.lo[i] + f() * (bb.hi[i] - bb.lo[i]));
    let lines: Vec<Line> = (0..n).map(|_| Line::between(pick(), pick())).collect();
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(1)
        .build()
        .unwrap();
    let t0 = Instant::now();
    let fast = pool.install(|| g.trace(&lines).unwrap());
    let t_one = t0.elapsed().as_secs_f64();
    let t0 = Instant::now();
    let batch = g.trace(&lines).unwrap();
    let t_all = t0.elapsed().as_secs_f64();
    let t0 = Instant::now();
    let brute = reference::trace(g, &lines).unwrap();
    let t_brute = t0.elapsed().as_secs_f64();
    let (mut bad, mut shown) = (0, 0);
    let (mut checked, mut band, mut wrong) = (0usize, 0usize, 0usize);
    for (i, l) in lines.iter().enumerate() {
        let (a, b) = (fast.line(i), brute.line(i));
        if batch.line(i) != a || !reference::traces_agree(g, l, &a, &b) {
            bad += 1;
            if shown < 3 {
                shown += 1;
                // Around the first segment that differs.
                let k = (0..a.len().min(b.len()))
                    .find(|&k| {
                        a[k].label != b[k].label || (a[k].t1 - b[k].t1).abs() > 2.0 * g.tolerance
                    })
                    .unwrap_or(a.len().min(b.len()));
                println!(
                    "  line {i} {l:?}: fast ({}) and brute force ({}) differ at segment {k}",
                    a.len(),
                    b.len()
                );
                for (name, segs) in [("fast", &a), ("brute", &b)] {
                    println!("    {name}");
                    for s in &segs[k.saturating_sub(2)..(k + 3).min(segs.len())] {
                        println!(
                            "      [{:.9}, {:.9}] {:?} {:?} {:?} ({:?} → {:?})",
                            s.t0,
                            s.t1,
                            s.label.status,
                            s.label.path,
                            s.label.involved,
                            s.surface_in,
                            s.surface_out
                        );
                    }
                }
            }
        }
        for s in &a {
            if s.t1 - s.t0 < 1e-3 {
                continue;
            }
            let p = reference::locate(g, l.at(0.5 * (s.t0 + s.t1)));
            checked += 1;
            if p != s.label {
                if reference::on_surface_next_to(&p, &s.label) {
                    band += 1;
                } else {
                    wrong += 1;
                    if wrong <= 3 {
                        println!("  line {i}: point {p:?} in segment {:?}", s.label);
                    }
                }
            }
        }
    }
    let segs = fast.t0.len();
    println!(
        "{what}: {n} lines, {:.1} segments each; ms per 1000 lines: fast {:.1} (one thread), \
         {:.1} (batch, {} threads), brute force {:.1}",
        segs as f64 / n as f64,
        1e6 * t_one / n as f64,
        1e6 * t_all / n as f64,
        rayon_threads(),
        1e6 * t_brute / n as f64,
    );
    println!(
        "    {bad} lines where fast ≠ brute force; points at segment midpoints: {checked}, \
         {band} in the on-surface band next to theirs, {wrong} with another label"
    );
    bad + wrong
}

/// Placed boxes (`talaia bbox`, task #35): `n` random points (seeded) are located, and
/// each instance a point is in must hold it in its placed box: every placement of its
/// path, each within its mother's box as `talaia_scene::bounds` clips them, and for an
/// overlap each daughter involved. Prints the time and returns the number of instances
/// whose box misses a point of theirs.
pub fn check_placed(what: &str, g: &Geometry, n: usize, seed: u64) -> usize {
    use talaia::geometry::VolumeKind;
    use talaia::{Aabb, Affine};
    let bb = world_box(g);
    let mut r = seed.wrapping_mul(0x9e3779b97f4a7c15) | 1;
    let mut f = || {
        r ^= r << 13;
        r ^= r >> 7;
        r ^= r << 17;
        (r >> 11) as f64 / (1u64 << 53) as f64
    };
    // Half the points uniform in the world, half aimed at an instance deep down: a random
    // walk down the daughters, then a point in the box of the volume it ends at.
    let mut pts: Vec<Vec3> = Vec::with_capacity(n);
    while pts.len() < n {
        let mut b = bb;
        if pts.len() % 2 == 1 {
            let (mut v, mut t) = (g.world, Affine::IDENTITY);
            for _ in 0..talaia::reference::MAX_DEPTH {
                let ds = g.placements_of(v);
                if ds.is_empty() || f() < 0.15 {
                    break;
                }
                let pl = &ds[((f() * ds.len() as f64) as usize).min(ds.len() - 1)];
                t = pl.transform.compose(&t);
                v = pl.volume;
            }
            b = g.volume_box(v).transformed(&t.inverse());
        }
        if b.is_finite() {
            pts.push([0, 1, 2].map(|i| b.lo[i] + f() * (b.hi[i] - b.lo[i])));
        }
    }
    let loc = g.locate(&pts);
    let t0 = Instant::now();
    let (mut bad, mut checked) = (0, 0);
    // The box of `v` placed with `t` within `clip`, and the clip of its daughters.
    let place = |v: u32, t: &Affine, clip: &Aabb| {
        let b = g.placed_volume_box(v, t, clip);
        let below = match g.volumes[v as usize].kind {
            VolumeKind::Solid { .. } => b.global,
            VolumeKind::Assembly => *clip,
        };
        (b.global, below)
    };
    for (i, &p) in pts.iter().enumerate() {
        let label = loc.label(i);
        if !matches!(label.status, Status::Inside | Status::Overlap) {
            continue;
        }
        let mut miss = |chain: &[u32], start: (Affine, Aabb)| {
            let (mut t, mut clip) = start;
            for &id in chain {
                let pl = &g.placements[id as usize];
                t = pl.transform.compose(&t);
                let (b, below) = place(pl.volume, &t, &clip);
                checked += 1;
                if !b.contains(p) {
                    bad += 1;
                    if bad <= 3 {
                        println!(
                            "  {p:?} in {} but outside its placed box {b:?}",
                            g.path_text(chain)
                        );
                    }
                    return None;
                }
                clip = below;
            }
            Some((t, clip))
        };
        let (_, world) = place(g.world, &Affine::IDENTITY, &Aabb::INFINITE);
        let Some(end) = miss(&label.path, (Affine::IDENTITY, world)) else {
            continue;
        };
        if label.status == Status::Overlap {
            for chain in &label.involved {
                miss(chain, end);
            }
        }
    }
    println!(
        "{what}: placed boxes: {checked} instances of {n} points checked in {:.2} s, {bad} \
         miss a point of theirs",
        t0.elapsed().as_secs_f64()
    );
    bad
}

/// `--level`: at every level of `g`, fast `locate_to` and `trace_to` on `n` random
/// points and chords (seeded) against the full labels and segments cut there
/// ([`Label::at_level`]). Prints the time per level and returns the number of points
/// and lines that differ.
pub fn check_levels(what: &str, g: &Geometry, n: usize, seed: u64) -> usize {
    use talaia::Depth;
    use talaia::trace::{Line, Segment};
    let bb = world_box(g);
    let mut r = seed.wrapping_mul(0x9e3779b97f4a7c15) | 1;
    let mut f = || {
        r ^= r << 13;
        r ^= r >> 7;
        r ^= r << 17;
        (r >> 11) as f64 / (1u64 << 53) as f64
    };
    let mut pick = || [0, 1, 2].map(|i| bb.lo[i] + f() * (bb.hi[i] - bb.lo[i]));
    let pts: Vec<Vec3> = (0..n).map(|_| pick()).collect();
    let lines: Vec<Line> = (0..n / 10).map(|_| Line::between(pick(), pick())).collect();
    let t0 = Instant::now();
    let full = g.locate(&pts);
    let t_full = t0.elapsed().as_secs_f64();
    let t0 = Instant::now();
    let full_tr = g.trace(&lines).unwrap();
    let tt_full = t0.elapsed().as_secs_f64();
    let cut = |segs: &[Segment], k: u32| {
        let mut out: Vec<Segment> = Vec::new();
        for s in segs {
            let label = s.label.at_level(g, k);
            match out.last_mut() {
                Some(p) if p.label == label && p.t1 == s.t0 => {
                    p.t1 = s.t1;
                    p.surface_out = s.surface_out;
                }
                _ => out.push(Segment { label, ..s.clone() }),
            }
        }
        out
    };
    let mut bad = 0;
    let mut times = Vec::new();
    for k in 0..g.depth() as u32 {
        let t0 = Instant::now();
        let loc = g.locate_to(&pts, Depth::Level(k));
        let t_loc = t0.elapsed().as_secs_f64();
        let t0 = Instant::now();
        let tr = g.trace_to(&lines, Depth::Level(k)).unwrap();
        let t_tr = t0.elapsed().as_secs_f64();
        times.push(format!("{k}: {:.0}/{:.0}", 1e3 * t_loc, 1e3 * t_tr));
        for i in 0..pts.len() {
            let want = full.label(i).at_level(g, k);
            if loc.label(i) != &want {
                bad += 1;
                if bad <= 3 {
                    println!(
                        "  level {k}, point {:?}: {:?}, want {want:?}",
                        pts[i],
                        loc.label(i)
                    );
                }
            }
        }
        for (i, l) in lines.iter().enumerate() {
            let (got, want) = (tr.line(i), cut(&full_tr.line(i), k));
            if got != want && !reference::traces_agree(g, l, &got, &want) {
                bad += 1;
                if bad <= 3 {
                    println!("  level {k}, line {i} {l:?} differs from the full one cut");
                }
            }
        }
    }
    println!(
        "{what}: levels on {n} points and {} lines, {bad} differ; ms locate/trace: all {:.0}/{:.0}, {}",
        lines.len(),
        1e3 * t_full,
        1e3 * tt_full,
        times.join(", ")
    );
    bad
}

/// Saved geometries (design.md, section 8.7): `g` saved and read back answers `n`
/// random points and `n / 10` chords (seeded) exactly as `g`. Returns the number that
/// differ, or panics if it does not read back.
pub fn check_saved(what: &str, g: &Geometry, n: usize, seed: u64) -> usize {
    use talaia::trace::Line;
    let mut bytes = Vec::new();
    g.save(&mut bytes).unwrap();
    let t0 = Instant::now();
    let back = Geometry::from_bytes(&bytes).unwrap();
    let t_read = t0.elapsed().as_secs_f64();
    let bb = world_box(g);
    let mut r = seed.wrapping_mul(0x9e3779b97f4a7c15) | 1;
    let mut f = || {
        r ^= r << 13;
        r ^= r >> 7;
        r ^= r << 17;
        (r >> 11) as f64 / (1u64 << 53) as f64
    };
    let mut pick = || [0, 1, 2].map(|i| bb.lo[i] + f() * (bb.hi[i] - bb.lo[i]));
    let pts: Vec<Vec3> = (0..n).map(|_| pick()).collect();
    let lines: Vec<Line> = (0..n / 10).map(|_| Line::between(pick(), pick())).collect();
    let (a, b) = (g.locate(&pts), back.locate(&pts));
    let mut bad = (0..n).filter(|&i| a.label(i) != b.label(i)).count();
    let (a, b) = (g.trace(&lines).unwrap(), back.trace(&lines).unwrap());
    bad += (0..lines.len()).filter(|&i| a.line(i) != b.line(i)).count();
    println!(
        "{what}: saved {:.1} MB, read back in {:.0} ms; {bad} of {n} points and {} lines differ",
        bytes.len() as f64 / 1e6,
        1e3 * t_read,
        lines.len()
    );
    bad
}

/// The world solid's box, or for an assembly world its daughters' boxes.
fn world_box(g: &Geometry) -> talaia::Aabb {
    use talaia::geometry::VolumeKind;
    match g.volumes[g.world as usize].kind {
        VolumeKind::Solid { solid, .. } => g.solids[solid as usize].bbox,
        VolumeKind::Assembly => g
            .placements_of(g.world)
            .iter()
            .filter_map(|p| match g.volumes[p.volume as usize].kind {
                VolumeKind::Solid { solid, .. } => Some(
                    g.solids[solid as usize]
                        .bbox
                        .transformed(&p.transform.inverse()),
                ),
                VolumeKind::Assembly => None,
            })
            .fold(talaia::Aabb::EMPTY, |a, b| a.union(&b)),
    }
}

fn rayon_threads() -> usize {
    std::env::var("RAYON_NUM_THREADS")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or_else(|| std::thread::available_parallelism().map_or(1, |n| n.get()))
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
        let enc = parse("point 0 0 0 1 TOP/End%20Beams%2Fb 4 1 0 0 0 1 0 0 0 1 0 0 0").unwrap();
        assert_eq!(enc[0].1.as_ref().unwrap().vols, ["TOP", "End Beams/b"]);
        assert!(parse("point 0 0 0 1 TOP/A%2 4 1 0 0 0 1 0 0 0 1 0 0 0").is_err());
    }

    /// A world with two overlapping MANY boxes, `a` at x = 0 and `b` at x = 1 (half
    /// size 1). In 0 < x < 1 we choose `a`, the first defined.
    fn two_many() -> (Geometry, Vec<String>) {
        use talaia::geometry::{Builder, Placement, Volume, VolumeKind};
        use talaia::solid::Solid;
        let mut b = Builder::new();
        let m = b.add_material("m");
        let cube = |b: &mut Builder, h: f64| {
            b.add_solid(
                "c",
                &Solid::Box {
                    dx: h,
                    dy: h,
                    dz: h,
                },
            )
        };
        let (s1, s10) = (cube(&mut b, 1.0), cube(&mut b, 10.0));
        let solid = |solid| VolumeKind::Solid { solid, material: m };
        let va = b.add_volume(Volume {
            name: "a".into(),
            kind: solid(s1),
            placements: 0..0,
        });
        let vb = b.add_volume(Volume {
            name: "b".into(),
            kind: solid(s1),
            placements: 0..0,
        });
        let at = |volume, x: f64| Placement {
            name: String::new(),
            copy_number: 1,
            volume,
            transform: talaia::Affine::translation([-x, 0.0, 0.0]),
            many: true,
        };
        let r = b.add_placements([at(va, 0.0), at(vb, 1.0)]);
        let w = b.add_volume(Volume {
            name: "w".into(),
            kind: solid(s10),
            placements: r,
        });
        let g = b.build(w).unwrap();
        let names = g.volumes.iter().map(|v| v.name.clone()).collect();
        (g, names)
    }

    fn hit(vol: &str, x: f64) -> Option<Hit> {
        Some(Hit {
            vols: vec!["w".into(), vol.into()],
            copies: vec![1],
            rot: [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0],
            disp: [x, 0.0, 0.0],
        })
    }

    #[test]
    fn another_many_node_holding_the_point_is_a_many_choice() {
        let (g, names) = two_many();
        let p = [0.5, 0.0, 0.0];
        let l = reference::locate(&g, p);
        assert_eq!(verdict(&g, &names, p, &l, &hit("a", 0.0)), Verdict::Match);
        assert_eq!(
            verdict(&g, &names, p, &l, &hit("b", 1.0)),
            Verdict::ManyChoice
        );
        // Where only `a` holds the point, ROOT in `b` is a mismatch.
        let p = [-0.5, 0.0, 0.0];
        let l = reference::locate(&g, p);
        assert_eq!(
            verdict(&g, &names, p, &l, &hit("b", 1.0)),
            Verdict::Mismatch
        );
    }

    #[test]
    fn short_strips_only_hex_suffixes() {
        assert_eq!(short("vol0x1f2e"), "vol");
        assert_eq!(short("box0xzz"), "box0xzz");
        assert_eq!(short("0x"), "0x");
    }
}
