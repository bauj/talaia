//! A whole view traced on the CPU and on the GPU, compared pixel by pixel.
//!
//! `cargo run --release -p talaia-gpu --example gpu_check -- FILE.talaia.json|FILE.gdml [WxH]
//! [px,py,pz,ax,ay,az,from,to]` (the last: a wedge cut away, as `talaia render --wedge`).
//! Prints the counts, then the pairs of volumes that differ most often.

use std::collections::HashMap;
use std::time::Instant;

use talaia::{Aabb, Camera, Cutaway, Geometry, Status as CpuStatus, Visibility};
use talaia_gpu::{Gpu, GpuGeometry, GpuVisibility, Status};

fn contents_box(g: &Geometry) -> Aabb {
    let clip = g.bounds();
    let mut b = Aabb::EMPTY;
    for p in g.placements_of(g.world) {
        b = b.union(&g.placed_volume_box(p.volume, &p.transform, &clip).global);
    }
    b
}

/// How a level picks among the MANY daughters holding a point when no ONLY one does.
#[derive(Clone, Copy, Debug)]
enum Choose {
    /// The first defined (MANY rule 3; the GPU today).
    First,
    /// The last defined.
    Last,
    /// The one whose subtree reaches deepest (precomputed, per volume), the first
    /// defined on a tie.
    DeepestSubtree,
}

/// Placements below each volume at most (a path through it, assemblies included).
fn subtree_depths(g: &Geometry) -> Vec<u32> {
    fn depth(g: &Geometry, v: u32, memo: &mut Vec<Option<u32>>) -> u32 {
        if let Some(d) = memo[v as usize] {
            return d;
        }
        let mut d = 0;
        for pl in g.placements_of(v) {
            d = d.max(1 + depth(g, pl.volume, memo));
        }
        memo[v as usize] = Some(d);
        d
    }
    let mut memo = vec![None; g.volumes.len()];
    (0..g.volumes.len() as u32)
        .map(|v| depth(g, v, &mut memo))
        .collect()
}

/// The path of `p` under MANY rules 1-3 with `choose` in place of rule 3 (no rule 4);
/// ONLY overlaps take the first ONLY daughter, as the GPU.
fn locate_rule(g: &Geometry, p: [f64; 3], choose: Choose, sub: &[u32]) -> Vec<u32> {
    use talaia::geometry::{Contains, VolumeKind};
    fn gather(
        g: &Geometry,
        v: u32,
        q: [f64; 3],
        chain: &mut Vec<u32>,
        many: bool,
        out: &mut Vec<(bool, Vec<u32>, [f64; 3])>,
    ) {
        let first = g.first_placement(v);
        for (k, pl) in g.placements_of(v).iter().enumerate() {
            let ql = pl.transform.apply(q);
            chain.push(first + k as u32);
            let m = many || pl.many;
            match g.volumes[pl.volume as usize].kind {
                VolumeKind::Assembly => gather(g, pl.volume, ql, chain, m, out),
                VolumeKind::Solid { solid, .. } => {
                    if g.contains(solid, ql) == Contains::Inside {
                        out.push((m, chain.clone(), ql));
                    }
                }
            }
            chain.pop();
        }
    }
    let (mut v, mut q, mut path) = (g.world, p, Vec::new());
    loop {
        let mut found = Vec::new();
        gather(g, v, q, &mut Vec::new(), false, &mut found);
        let c = match found.iter().find(|f| !f.0) {
            Some(c) => c,
            None => {
                let manys = found.iter();
                let c = match choose {
                    Choose::First => found.first(),
                    Choose::Last => found.last(),
                    Choose::DeepestSubtree => {
                        let mut best: Option<&(bool, Vec<u32>, [f64; 3])> = None;
                        let key = |f: &(bool, Vec<u32>, [f64; 3])| {
                            f.1.len() as u32
                                + sub[g.placements[*f.1.last().unwrap() as usize].volume as usize]
                        };
                        for f in manys {
                            if best.is_none_or(|b| key(f) > key(b)) {
                                best = Some(f);
                            }
                        }
                        best
                    }
                };
                match c {
                    Some(c) => c,
                    None => return path,
                }
            }
        };
        path.extend_from_slice(&c.1);
        v = g.placements[*c.1.last().unwrap() as usize].volume;
        q = c.2;
    }
}

/// RULES=N: for each pixel, N points along its ray up to the CPU's hit, plus the hit:
/// does each MANY choice agree with rule 4 (the CPU) on what is drawn there?
fn measure_rules(g: &Geometry, cam: &Camera, cpu: &talaia::Hits, vis: &Visibility<'_>, n: usize) {
    use rayon::prelude::*;
    let sub = subtree_depths(g);
    let has_many = |path: &[u32]| path.iter().any(|&p| g.placements[p as usize].many);
    let vol = |path: &[u32]| {
        path.last()
            .map_or(g.world, |&p| g.placements[p as usize].volume)
    };
    let wb = g.bounds();
    let rules = [Choose::First, Choose::Last, Choose::DeepestSubtree];
    let (w, h) = (cam.width, cam.height);
    // Per pixel: whether its ray meets a MANY choice; per rule, right or not.
    let per: Vec<(bool, [bool; 3])> = (0..w * h)
        .into_par_iter()
        .map(|k| {
            let (i, j) = (k % w, k / w);
            let l = cpu.label(k);
            if l.is_some_and(|l| l.status == CpuStatus::Overlap) {
                return (false, [true; 3]);
            }
            let o = cam.origin(i, j);
            let d = cam.direction(i, j);
            let (mut a, mut b) = (0.0f64, f64::INFINITY);
            for x in 0..3 {
                let inv = 1.0 / d[x];
                let (t1, t2) = ((wb.lo[x] - o[x]) * inv, (wb.hi[x] - o[x]) * inv);
                a = a.max(t1.min(t2));
                b = b.min(t1.max(t2));
            }
            if a > b {
                return (false, [true; 3]);
            }
            let end = if cpu.t[k].is_finite() { cpu.t[k] } else { b };
            let mut ts: Vec<(f64, bool)> = (0..n)
                .map(|s| (a + (end - a) * (s as f64 + 0.5) / n as f64, false))
                .collect();
            if cpu.t[k].is_finite() {
                ts.push((cpu.t[k] + 0.05, true));
            }
            let mut met = false;
            let mut ok = [true; 3];
            for (t, at_hit) in ts {
                let p = cam.point(i, j, t);
                if cam.cut.removes(p) {
                    continue;
                }
                let truth = g.locate_point(p);
                if truth.status != CpuStatus::Inside || !has_many(&truth.path) {
                    continue;
                }
                met = true;
                let tv = vol(&truth.path);
                for (r, rule) in rules.iter().enumerate() {
                    let pv = vol(&locate_rule(g, p, *rule, &sub));
                    let same = if at_hit {
                        pv == tv
                    } else {
                        vis.drawn[pv as usize] == vis.drawn[tv as usize]
                    };
                    ok[r] &= same;
                }
            }
            (met, ok)
        })
        .collect();
    let met = per.iter().filter(|x| x.0).count();
    println!(
        "{} pixels, {met} whose ray meets a MANY choice ({n} points per ray + the hit)",
        w * h
    );
    for (r, rule) in rules.iter().enumerate() {
        let wrong = per.iter().filter(|x| x.0 && !x.1[r]).count();
        println!("  {rule:?}: {wrong} pixels differ from rule 4");
    }
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let path = args.first().expect("FILE.talaia.json");
    let (w, h) = args
        .get(1)
        .and_then(|s| s.split_once('x'))
        .map(|(a, b)| (a.parse().unwrap(), b.parse().unwrap()))
        .unwrap_or((480usize, 270usize));
    let g = if path.to_ascii_lowercase().ends_with(".gdml") {
        let doc = talaia_gdml::read_file(path.as_ref()).expect("read");
        talaia_gdml::build(&doc).expect("build").0
    } else {
        let doc = talaia_root::read_file(path.as_ref()).expect("read");
        talaia_root::build(&doc).expect("build").0
    };
    let mut cam = Camera::fit(&contents_box(&g), [0.6, 0.7, -0.4], w, h);
    if let Some(wedge) = args.get(2) {
        let v: Vec<f64> = wedge.split(',').map(|x| x.parse().unwrap()).collect();
        cam.cut = Cutaway::wedge(
            [v[0], v[1], v[2]],
            [v[3], v[4], v[5]],
            [1.0, 0.0, 0.0],
            v[6],
            v[7],
        );
    }
    // HIDE=rule;rule..., ISOLATE=rule: as `talaia render --hide`, `--isolate`.
    let compile = |text: &str| -> talaia_scene::rule::Matcher {
        let r: talaia_scene::Rule = text.parse().expect("rule");
        r.compile(&g).expect("compile")
    };
    let hide: Vec<_> = std::env::var("HIDE")
        .map(|h| h.split(';').map(compile).collect())
        .unwrap_or_default();
    let only = std::env::var("ISOLATE")
        .ok()
        .map(|r| compile(&format!("in ({r})")));
    let filter = |path: &[u32]| {
        !hide.iter().any(|m| m.selects_path(&g, path))
            && only.as_ref().is_none_or(|m| m.selects_path(&g, path))
    };
    // As `talaia render --isolate`: framed on the isolated instances, only their
    // problems shown.
    if let Ok(r) = std::env::var("ISOLATE") {
        let m = compile(&r);
        let mut b = Aabb::EMPTY;
        talaia_scene::bounds::for_each_placed(&g, &m, |_, _, _, placed| {
            b = b.union(&placed.global);
        });
        let cut = cam.cut.clone();
        cam = Camera::fit(&b, [0.6, 0.7, -0.4], w, h);
        cam.cut = cut;
    }
    let problems_of = |path: &[u32]| only.as_ref().is_none_or(|m| m.selects_path(&g, path));
    let mut vis = Visibility::solid(&g);
    if !hide.is_empty() || only.is_some() {
        vis.instances = Some(&filter);
    }
    if only.is_some() {
        vis.problems_of = Some(&problems_of);
    }
    let rules = talaia_gpu::InstanceRules {
        hide: &hide,
        only: only.as_ref(),
    };

    let t = Instant::now();
    let cpu = g.render(&cam, &vis).expect("CPU render");
    eprintln!("CPU {:.2} s", t.elapsed().as_secs_f64());

    if let Ok(n) = std::env::var("RULES") {
        let t = Instant::now();
        measure_rules(&g, &cam, &cpu, &vis, n.parse().unwrap());
        eprintln!("measured in {:.1} s", t.elapsed().as_secs_f64());
        return;
    }
    let gpu = Gpu::new().expect("GPU");
    let e = g.export();
    let mut gg = GpuGeometry::new(&gpu, &e).expect("upload");
    if let Ok(x) = std::env::var("EPS_REL") {
        gg.eps_rel = x.parse().unwrap();
    }
    if let Ok(x) = std::env::var("EPS_ABS") {
        gg.eps_abs = x.parse().unwrap();
    }
    // MANY_DEEPEST=0: the GPU's MANY choice is the first defined (rule 3).
    let deepest = std::env::var("MANY_DEEPEST").map_or(true, |x| x != "0");
    if !deepest {
        gg.set_constants(&gpu, &[("MANY_DEEPEST", 0.0)]);
    }
    let gpu_rule = if deepest {
        Choose::DeepestSubtree
    } else {
        Choose::First
    };
    let sub = subtree_depths(&g);
    gg.set_visibility(
        &gpu,
        &e,
        &GpuVisibility::with_rules(&g, &e, &vis, &rules).expect("vis"),
    )
    .expect("set visibility");
    let frame = gg.render(&gpu, &cam).expect("GPU render");
    eprintln!("GPU frame {:.3} s", frame.gpu_seconds);
    {
        let steps: Vec<u32> = frame.hits.iter().map(|h| h.steps).collect();
        let mut sorted = steps.clone();
        sorted.sort_unstable();
        eprintln!(
            "GPU steps per ray: mean {:.1}, 99th percentile {}, max {}",
            steps.iter().map(|&s| s as f64).sum::<f64>() / steps.len() as f64,
            sorted[sorted.len() * 99 / 100],
            sorted.last().unwrap()
        );
        // The rays with the most steps: TOP=n.
        if let Ok(n) = std::env::var("TOP") {
            let mut idx: Vec<usize> = (0..steps.len()).collect();
            idx.sort_by_key(|&k| std::cmp::Reverse(steps[k]));
            let list: Vec<String> = idx[..n.parse().unwrap()]
                .iter()
                .map(|&k| format!("{},{}:{}", k % w, k / w, steps[k]))
                .collect();
            eprintln!("most steps (pixel:steps): {}", list.join(" "));
        }
    }

    let name = |p: u32| {
        let pl = &g.placements[p as usize];
        format!("{}({})", pl.name, g.volumes[pl.volume as usize].name)
    };
    // GROWTH=i,j: that pixel's ray traced on the GPU with t_max growing in 25 mm
    // steps; where its step count grows, with the status and hit at each end.
    if let Ok(px) = std::env::var("GROWTH") {
        let (i, j) = px.split_once(',').unwrap();
        let (i, j): (usize, usize) = (i.parse().unwrap(), j.parse().unwrap());
        let (line, _) = cam.segments(i, j)[0];
        let t1 = frame.hits[j * w + i].t as f64 + 1.0;
        let ends: Vec<f64> = (0..)
            .map(|k| k as f64 * 25.0)
            .take_while(|&t| t <= t1)
            .collect();
        let rays: Vec<_> = ends
            .iter()
            .map(|&te| talaia::trace::Line { t_max: te, ..line })
            .collect();
        let hits = gg.trace_rays(&gpu, &rays).expect("trace");
        let mut last = u32::MAX;
        for (te, h) in ends.iter().zip(&hits) {
            if h.steps != last {
                let p = talaia::vec3::add(line.origin, talaia::vec3::scale(line.dir, *te));
                let path = locate_rule(&g, p, gpu_rule, &sub);
                let names: Vec<String> = path.iter().map(|&q| name(q)).collect();
                println!(
                    "  t_max {te:8.0}: {:4} steps {:?}  at end: {}",
                    h.steps,
                    h.status,
                    names.join("/")
                );
                last = h.steps;
            }
        }
        return;
    }
    // WALK=i,j: along that pixel's ray, from SPAN mm (default 3000) before the CPU's
    // hit to it in 1 mm samples, each change of the path the GPU's rule and the first
    // defined pick (CPU emulations).
    if let Ok(px) = std::env::var("WALK") {
        let (i, j) = px.split_once(',').unwrap();
        let (i, j): (usize, usize) = (i.parse().unwrap(), j.parse().unwrap());
        let k = j * w + i;
        let span: f64 = std::env::var("SPAN").map_or(3000.0, |s| s.parse().unwrap());
        let pathname = |path: &[u32]| {
            path.iter()
                .map(|&p| {
                    let m = if g.placements[p as usize].many {
                        "*"
                    } else {
                        ""
                    };
                    format!("{}{m}", name(p))
                })
                .collect::<Vec<_>>()
                .join("/")
        };
        println!(
            "pixel {i},{j}: CPU t {:.1}, GPU {} steps",
            cpu.t[k], frame.hits[k].steps
        );
        for (what, rule) in [
            ("deepest subtree", Choose::DeepestSubtree),
            ("first defined", Choose::First),
        ] {
            println!("  {what}:");
            let mut last: Option<Vec<u32>> = None;
            let mut changes = 0;
            let t1 = cpu.t[k];
            let mut t = (t1 - span).max(0.0);
            while t <= t1 + 0.5 {
                let p = locate_rule(&g, cam.point(i, j, t), rule, &sub);
                if last.as_ref() != Some(&p) {
                    changes += 1;
                    if changes <= std::env::var("LIMIT").map_or(60, |s| s.parse().unwrap()) {
                        println!("    t {t:9.1}  {}", pathname(&p));
                    }
                    last = Some(p);
                }
                t += 1.0;
            }
            println!("    {changes} changes");
        }
        return;
    }
    // PIXELS=i,j;i,j...: the CPU's full answer at both hits' points.
    if let Ok(px) = std::env::var("PIXELS") {
        let pathname = |path: &[u32]| {
            path.iter()
                .map(|&p| {
                    let m = if g.placements[p as usize].many {
                        "*"
                    } else {
                        ""
                    };
                    format!("{}{m}", name(p))
                })
                .collect::<Vec<_>>()
                .join("/")
        };
        for ij in px.split(';') {
            let (i, j) = ij.split_once(',').unwrap();
            let (i, j): (usize, usize) = (i.parse().unwrap(), j.parse().unwrap());
            let k = j * w + i;
            let gh = &frame.hits[k];
            println!(
                "pixel {i},{j}: CPU t {:.3}, GPU t {:.3} {:?} {:?}, {} steps",
                cpu.t[k],
                gh.t,
                gh.status,
                gg.hit_placement(gh).map(name),
                gh.steps
            );
            if let Some(l) = cpu.label(k) {
                println!("  CPU label {:?} {}", l.status, pathname(&l.path));
                for c in &l.involved {
                    println!("    involved {}", pathname(c));
                }
            }
            if let (Some(l), Some(gp)) = (cpu.label(k), gg.hit_placement(gh)) {
                let v = g.placements[*l.path.last().unwrap() as usize].volume;
                let first = g.first_placement(v);
                let ds = g.placements_of(v);
                if let Some(d) = (0..ds.len()).find(|&d| first + d as u32 == gp) {
                    let to = talaia::reference::path_transform(&g, &l.path);
                    let pl = &ds[d];
                    let talaia::geometry::VolumeKind::Solid { solid, .. } =
                        g.volumes[pl.volume as usize].kind
                    else {
                        unreachable!()
                    };
                    for dt in [-1.0, -0.01, 0.0, 0.001, 0.01, 0.05, 0.5, 5.0] {
                        let q = pl.transform.apply(to.apply(cam.point(i, j, cpu.t[k] + dt)));
                        println!(
                            "    GPU's {} is a daughter of the CPU's last volume; contains at t{dt:+}: {:?}",
                            name(gp),
                            g.contains(solid, q)
                        );
                    }
                } else {
                    println!("    GPU's placement is not a daughter of the CPU's last volume");
                }
            }
            for (what, t) in [("at CPU t", cpu.t[k]), ("at GPU t", gh.t as f64)] {
                if t.is_finite() {
                    let p = locate_rule(&g, cam.point(i, j, t + 0.05), gpu_rule, &sub);
                    println!("  GPU rule {what}+0.05: {}", pathname(&p));
                }
                if !t.is_finite() {
                    continue;
                }
                let l = g.locate_point(cam.point(i, j, t + 0.05));
                println!("  locate {what}+0.05: {:?} {}", l.status, pathname(&l.path));
                for c in &l.involved {
                    println!("    involved {}", pathname(c));
                }
            }
        }
        return;
    }
    let (mut same, mut excluded, mut differ) = (0usize, 0usize, 0usize);
    let mut pairs: HashMap<(String, String), (usize, usize)> = HashMap::new();
    let mut kinds: HashMap<&str, usize> = HashMap::new();
    for (k, gh) in frame.hits.iter().enumerate() {
        let label = cpu.label(k);
        let many = label.is_some_and(|l| {
            l.status == CpuStatus::Overlap
                || l.path.iter().any(|&p| g.placements[p as usize].many)
                || l.involved
                    .iter()
                    .flatten()
                    .any(|&p| g.placements[p as usize].many)
        });
        if many {
            excluded += 1;
        }
        let ok = match (label, gh.status) {
            (None, Status::Miss) => true,
            (Some(l), Status::Inside) => {
                l.status == CpuStatus::Inside
                    && l.path.last().copied() == gg.hit_placement(gh)
                    && l.path.len() as u32 == gh.path_len
            }
            (Some(l), Status::Problem) => l.status == CpuStatus::Unsupported,
            _ => false,
        };
        if ok {
            if !many {
                same += 1;
            }
            continue;
        }
        if !many {
            differ += 1;
        }
        let c = match label {
            None => "miss".to_string(),
            Some(l) => format!(
                "{:?} {} len {}",
                l.status,
                l.path.last().map_or("-".into(), |&p| name(p)),
                l.path.len()
            ),
        };
        let gtext = match gg.hit_placement(gh) {
            Some(p) => format!("{:?} {} len {}", gh.status, name(p), gh.path_len),
            None => format!("{:?}", gh.status),
        };
        if many {
            let kind = if label.is_some_and(|l| l.status == CpuStatus::Overlap) {
                "ONLY overlap (GPU takes the first)"
            } else if label.is_some_and(|l| {
                gg.hit_placement(gh).is_some_and(|gp| {
                    let v = g.placements[*l.path.last().unwrap() as usize].volume;
                    let r = g.first_placement(v);
                    gp >= r && gp < r + g.placements_of(v).len() as u32
                }) && (cpu.t[k] - gh.t as f64).abs() < 1.0
            }) {
                "GPU one level deeper, same t (thin wall)"
            } else {
                let p = locate_rule(&g, cam.point(k % w, k / w, cpu.t[k] + 0.05), gpu_rule, &sub);
                if p.last().copied() != label.and_then(|l| l.path.last().copied()) {
                    "MANY choice (GPU rule vs rule 4)"
                } else {
                    "other"
                }
            };
            *kinds.entry(kind).or_insert(0usize) += 1;
        }
        let c = if many { format!("[MANY] {c}") } else { c };
        let entry = pairs.entry((c, gtext)).or_insert((0, k));
        entry.0 += 1;
    }
    println!(
        "{} pixels: {same} same, {excluded} excluded (overlap or MANY on the CPU), {differ} differ",
        w * h
    );
    for (k, n) in &kinds {
        println!("  excluded and different: {n:6} {k}");
    }
    let mut v: Vec<_> = pairs.into_iter().collect();
    v.sort_by_key(|x| std::cmp::Reverse(x.1.0));
    for ((c, gt), (n, k)) in v
        .iter()
        .filter(|x| std::env::var("ALL").is_ok() || !x.0.0.starts_with("[MANY]"))
        .take(25)
    {
        println!(
            "{n:6}  CPU {c}  |  GPU {gt}  (pixel {},{} t cpu {:.1} gpu {:.1})",
            k % w,
            k / w,
            cpu.t[*k],
            frame.hits[*k].t
        );
    }
}
