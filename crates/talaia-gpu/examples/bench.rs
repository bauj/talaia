//! GPU against CPU frame times on the views `talaia render` draws, in one process, timed
//! the same way each round, then the shader's override constants flipped one at a time.
//!
//! `cargo run --release -p talaia-gpu --example bench -- GEOM.talaia.json [GEOM.gdml]`
//!
//! Views of the first file: the whole, a quarter cut away (`--wedge 0,0,0,0,0,1,180,270`),
//! `--isolate "lv INNE"` (framed on INNE, as the CLI); of the second, the whole. Environment:
//! SIZE (WxH, default 1920x1080), ISOLATED_SIZE (default 960x540: the CPU takes about a
//! minute there), ROUNDS (2), CPU_RUNS (3; 1 for the isolated view), GPU_RUNS (10),
//! NO_CPU, NO_OVERRIDES, ISOLATE (the rule, default `lv INNE`).
//!
//! CPU: `Geometry::render` on all threads, best of CPU_RUNS. GPU: `render_seconds` (frames
//! back to back, no readback), after one frame not timed; best and median of GPU_RUNS.

use std::time::Instant;

use talaia::{Aabb, Camera, Cutaway, Geometry, Visibility};
use talaia_gpu::{Gpu, GpuGeometry, GpuVisibility, InstanceRules};
use talaia_scene::rule::Matcher;

fn contents_box(g: &Geometry) -> Aabb {
    let clip = g.bounds();
    let mut b = Aabb::EMPTY;
    for p in g.placements_of(g.world) {
        b = b.union(&g.placed_volume_box(p.volume, &p.transform, &clip).global);
    }
    b
}

fn size(var: &str, default: (usize, usize)) -> (usize, usize) {
    std::env::var(var)
        .ok()
        .and_then(|s| {
            let (a, b) = s.split_once('x')?;
            Some((a.parse().ok()?, b.parse().ok()?))
        })
        .unwrap_or(default)
}

fn count(var: &str, default: usize) -> usize {
    std::env::var(var).map_or(default, |v| v.parse().expect(var))
}

/// `talaia render`'s default direction (from [-0.6, -0.7, 0.4]).
const LOOK: [f64; 3] = [0.6, 0.7, -0.4];

struct View {
    name: String,
    geom: usize,
    cam: Camera,
    /// `None`: everything; else the `in (rule)` matcher isolated.
    only: Option<Matcher>,
}

fn load(path: &str) -> Geometry {
    if path.to_ascii_lowercase().ends_with(".gdml") {
        let doc = talaia_gdml::read_file(path.as_ref()).expect("read");
        talaia_gdml::build(&doc).expect("build").0
    } else {
        let doc = talaia_root::read_file(path.as_ref()).expect("read");
        talaia_root::build(&doc).expect("build").0
    }
}

fn compile(g: &Geometry, text: &str) -> Matcher {
    let r: talaia_scene::Rule = text.parse().expect("rule");
    r.compile(g).expect("compile")
}

fn median(mut v: Vec<f64>) -> f64 {
    v.sort_by(f64::total_cmp);
    v[v.len() / 2]
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let (w, h) = size("SIZE", (1920, 1080));
    let (iw, ih) = size("ISOLATED_SIZE", (960, 540));
    let rounds = count("ROUNDS", 2);
    let cpu_runs = count("CPU_RUNS", 3);
    let gpu_runs = count("GPU_RUNS", 10);
    let rule = std::env::var("ISOLATE").unwrap_or_else(|_| "lv INNE".into());

    let geoms: Vec<Geometry> = args.iter().map(|p| load(p)).collect();
    let mut views = Vec::new();
    {
        let g = &geoms[0];
        let b = contents_box(g);
        views.push(View {
            name: "whole".into(),
            geom: 0,
            cam: Camera::fit(&b, LOOK, w, h),
            only: None,
        });
        let mut cam = Camera::fit(&b, LOOK, w, h);
        cam.cut = Cutaway::wedge([0.0; 3], [0.0, 0.0, 1.0], [1.0, 0.0, 0.0], 180.0, 270.0);
        views.push(View {
            name: "quarter cut".into(),
            geom: 0,
            cam,
            only: None,
        });
        let m = compile(g, &rule);
        let mut ib = Aabb::EMPTY;
        talaia_scene::bounds::for_each_placed(g, &m, |_, _, _, placed| {
            ib = ib.union(&placed.global);
        });
        views.push(View {
            name: format!("isolate {rule}"),
            geom: 0,
            cam: Camera::fit(&ib, LOOK, iw, ih),
            only: Some(compile(g, &format!("in ({rule})"))),
        });
    }
    if geoms.len() > 1 {
        let g = &geoms[1];
        views.push(View {
            name: "gdml whole".into(),
            geom: 1,
            cam: Camera::fit(&contents_box(g), LOOK, w, h),
            only: None,
        });
    }

    let gpu = Gpu::new().expect("GPU");
    println!(
        "GPU {} ({:?}); CPU {} threads; {w}x{h}, isolated {iw}x{ih}",
        gpu.info.name,
        gpu.info.backend,
        rayon::current_num_threads()
    );
    let exports: Vec<_> = geoms.iter().map(|g| g.export()).collect();
    let mut ggs: Vec<GpuGeometry> = exports
        .iter()
        .map(|e| {
            let t = Instant::now();
            let gg = GpuGeometry::new(&gpu, e).expect("upload");
            println!("upload and shader {:.2} s", t.elapsed().as_secs_f64());
            gg
        })
        .collect();

    // A view's visibility, as `talaia render`.
    let set_gpu_vis = |ggs: &mut Vec<GpuGeometry>, v: &View| {
        let g = &geoms[v.geom];
        let filter = |path: &[u32]| v.only.as_ref().is_none_or(|m| m.selects_path(g, path));
        let mut vis = Visibility::solid(g);
        if v.only.is_some() {
            vis.instances = Some(&filter);
            vis.problems_of = Some(&filter);
        }
        let rules = InstanceRules {
            hide: &[],
            only: v.only.as_ref(),
        };
        let gv = GpuVisibility::with_rules(g, &exports[v.geom], &vis, &rules).expect("vis");
        ggs[v.geom]
            .set_visibility(&gpu, &exports[v.geom], &gv)
            .expect("set visibility");
    };
    let gpu_time = |ggs: &Vec<GpuGeometry>, v: &View| -> (f64, f64) {
        let gg = &ggs[v.geom];
        gg.render_seconds(&gpu, &v.cam).expect("GPU render");
        let t: Vec<f64> = (0..gpu_runs)
            .map(|_| gg.render_seconds(&gpu, &v.cam).expect("GPU render"))
            .collect();
        let best = t.iter().copied().fold(f64::INFINITY, f64::min);
        (best, median(t))
    };

    for round in 1..=rounds {
        println!("\nround {round}");
        for v in &views {
            set_gpu_vis(&mut ggs, v);
            let (gb, gm) = gpu_time(&ggs, v);
            let cpu = if std::env::var("NO_CPU").is_ok() {
                f64::NAN
            } else {
                let g = &geoms[v.geom];
                let filter = |path: &[u32]| v.only.as_ref().is_none_or(|m| m.selects_path(g, path));
                let mut vis = Visibility::solid(g);
                if v.only.is_some() {
                    vis.instances = Some(&filter);
                    vis.problems_of = Some(&filter);
                }
                let runs = if v.only.is_some() { 1 } else { cpu_runs };
                (0..runs)
                    .map(|_| {
                        let t = Instant::now();
                        g.render(&v.cam, &vis).expect("CPU render");
                        t.elapsed().as_secs_f64()
                    })
                    .fold(f64::INFINITY, f64::min)
            };
            println!(
                "  {:<16} {}x{}  CPU {:7.3} s   GPU best {:.4} s median {:.4} s   x{:.0}",
                v.name,
                v.cam.width,
                v.cam.height,
                cpu,
                gb,
                gm,
                cpu / gm
            );
        }
    }

    // Steps per ray (one readback per view).
    println!("\nsteps per ray (GPU)");
    for v in &views {
        set_gpu_vis(&mut ggs, v);
        let f = ggs[v.geom].render(&gpu, &v.cam).expect("GPU render");
        let mut s: Vec<u32> = f.hits.iter().map(|h| h.steps).collect();
        let n = s.len();
        let total: u64 = s.iter().map(|&x| x as u64).sum();
        s.sort_unstable();
        let over = |k: u32| s.iter().filter(|&&x| x > k).count();
        let tail: u64 = s.iter().filter(|&&x| x > 50).map(|&x| x as u64).sum();
        println!(
            "  {:<16} mean {:.2}  p99 {}  p99.9 {}  max {}  rays >50: {} (holding {:.0}% of all steps), >100: {}",
            v.name,
            total as f64 / n as f64,
            s[n * 99 / 100],
            s[n * 999 / 1000],
            s[n - 1],
            over(50),
            100.0 * tail as f64 / total.max(1) as f64,
            over(100)
        );
    }

    if std::env::var("NO_OVERRIDES").is_ok() {
        return;
    }
    // Each override flipped alone, between baseline runs.
    println!("\noverrides (GPU median of {gpu_runs}; baseline timed before each)");
    let flips: [(&str, f64); 6] = [
        ("CACHE_EXITS", 0.0),
        ("ENTRY_BOUND", 0.0),
        ("EXIT_BOUND", 0.0),
        ("USE_OCTREE", 0.0),
        ("MANY_DEEPEST", 0.0),
        ("MAX_LEAVES", 16.0),
    ];
    for (name, value) in flips {
        let mut line = format!("  {name}={value:<4}");
        for v in &views {
            set_gpu_vis(&mut ggs, v);
            ggs[v.geom].set_constants(&gpu, &[]);
            let (_, base) = gpu_time(&ggs, v);
            let t = Instant::now();
            ggs[v.geom].set_constants(&gpu, &[(name, value)]);
            let compile = t.elapsed().as_secs_f64();
            let (_, m) = gpu_time(&ggs, v);
            line += &format!(
                "  {}: {:.4} -> {:.4} s ({:+.0}%)",
                v.name,
                base,
                m,
                100.0 * (m / base - 1.0)
            );
            if compile > 0.5 {
                line += &format!(" [compile {compile:.1} s]");
            }
        }
        println!("{line}");
        for gg in &mut ggs {
            gg.set_constants(&gpu, &[]);
        }
    }
}
