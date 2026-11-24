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

/// The path MANY rules 1-3 alone give (the GPU's rule): at each level an ONLY daughter
/// holding the point, else the first MANY one; and each level's MANY candidates.
fn first_many(g: &Geometry, p: [f64; 3]) -> (Vec<u32>, Vec<Vec<u32>>) {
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
    let (mut v, mut q, mut path, mut levels) = (g.world, p, Vec::new(), Vec::new());
    loop {
        let mut found = Vec::new();
        gather(g, v, q, &mut Vec::new(), false, &mut found);
        let manys: Vec<u32> = found
            .iter()
            .filter(|f| f.0)
            .map(|f| *f.1.last().unwrap())
            .collect();
        if manys.len() > 1 {
            levels.push(manys);
        }
        let Some(c) = found.iter().find(|f| !f.0).or_else(|| found.first()) else {
            return (path, levels);
        };
        path.extend_from_slice(&c.1);
        v = g.placements[*c.1.last().unwrap() as usize].volume;
        q = c.2;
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
    let vis = Visibility::solid(&g);

    let t = Instant::now();
    let cpu = g.render(&cam, &vis).expect("CPU render");
    eprintln!("CPU {:.2} s", t.elapsed().as_secs_f64());

    let gpu = Gpu::new().expect("GPU");
    let e = g.export();
    let mut gg = GpuGeometry::new(&gpu, &e).expect("upload");
    if let Ok(x) = std::env::var("EPS_REL") {
        gg.eps_rel = x.parse().unwrap();
    }
    if let Ok(x) = std::env::var("EPS_ABS") {
        gg.eps_abs = x.parse().unwrap();
    }
    gg.set_visibility(&gpu, &e, &GpuVisibility::new(&g, &e, &vis).expect("vis"))
        .expect("set visibility");
    let frame = gg.render(&gpu, &cam).expect("GPU render");
    eprintln!("GPU frame {:.3} s", frame.gpu_seconds);

    let name = |p: u32| {
        let pl = &g.placements[p as usize];
        format!("{}({})", pl.name, g.volumes[pl.volume as usize].name)
    };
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
                "pixel {i},{j}: CPU t {:.3}, GPU t {:.3} {:?} {:?}",
                cpu.t[k],
                gh.t,
                gh.status,
                gg.hit_placement(gh).map(name)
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
                    let (p, all) = first_many(&g, cam.point(i, j, t + 0.05));
                    println!("  GPU rule {what}+0.05: {}", pathname(&p));
                    for c in all {
                        println!(
                            "    MANY level candidates {}",
                            c.iter().map(|&p| name(p)).collect::<Vec<_>>().join(" ")
                        );
                    }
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
                let (p, _) = first_many(&g, cam.point(k % w, k / w, cpu.t[k] + 0.05));
                if p.last().copied() != label.and_then(|l| l.path.last().copied()) {
                    "MANY choice (rules 1-3 vs 4)"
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
    for ((c, gt), (n, k)) in v.iter().filter(|x| std::env::var("ALL").is_ok() || !x.0.0.starts_with("[MANY]")).take(25) {
        println!(
            "{n:6}  CPU {c}  |  GPU {gt}  (pixel {},{} t cpu {:.1} gpu {:.1})",
            k % w,
            k / w,
            cpu.t[*k],
            frame.hits[*k].t
        );
    }
}
