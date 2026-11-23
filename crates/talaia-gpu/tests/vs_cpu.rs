//! The GPU against the CPU, ray by ray, on random scenes (design: "Testing"). Skipped
//! without a GPU adapter; `WGPU_ADAPTER_NAME=llvmpipe` runs it on Mesa's software one.

use std::sync::OnceLock;

use talaia::testkit::{Rng, points, scene};
use talaia::{Geometry, GridMode, Line, Status as CpuStatus, Visibility};
use talaia_gpu::{Gpu, GpuGeometry, GpuVisibility, Hit, Sizes, Status};

fn gpu() -> Option<&'static Gpu> {
    static GPU: OnceLock<Option<Gpu>> = OnceLock::new();
    GPU.get_or_init(|| match Gpu::new() {
        Ok(g) => {
            eprintln!("GPU tests on {} ({:?})", g.info.name, g.info.backend);
            Some(g)
        }
        Err(e) => {
            eprintln!("GPU tests skipped: {e}");
            None
        }
    })
    .as_ref()
}

/// Rays from outside the scene towards its points.
fn rays(g: &Geometry, seed: u64, n: usize) -> Vec<Line> {
    let mut r = Rng(seed.wrapping_mul(0x2545f4914f6cdd1d) | 1);
    points(g, seed ^ 0x55, n)
        .into_iter()
        .map(|p| {
            let d = loop {
                let v = [0, 1, 2].map(|_| r.f(-1.0, 1.0));
                let l = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
                if l > 0.1 && l <= 1.0 {
                    break v.map(|x| x / l);
                }
            };
            let o = [0, 1, 2].map(|i| p[i] - 60.0 * d[i]);
            Line::new(o, d, 0.0, 200.0)
        })
        .collect()
}

#[derive(Default, Debug)]
struct Tally {
    rays: usize,
    /// Left out: the CPU's hit is an overlap, or its path holds a MANY placement.
    excluded: usize,
    same: usize,
    /// Same hit with its normal more than ~8° off.
    normals_off: usize,
    differ: Vec<String>,
}

fn compare(g: &Geometry, gg: &GpuGeometry, rays: &[Line], vis: &Visibility<'_>, t: &mut Tally) {
    let cpu = g.first_hits(rays, vis).expect("CPU first hits");
    let gpu_hits: Vec<Hit> = gg.trace_rays(gpu().unwrap(), rays).expect("GPU trace");
    for (k, h) in gpu_hits.iter().enumerate() {
        t.rays += 1;
        let label = cpu.label(k);
        if let Some(l) = label {
            let many = l.path.iter().any(|&p| g.placements[p as usize].many)
                || l.involved
                    .iter()
                    .flatten()
                    .any(|&p| g.placements[p as usize].many);
            if l.status == CpuStatus::Overlap || many {
                t.excluded += 1;
                continue;
            }
        }
        let same = match (label, h.status) {
            (None, Status::Miss) => true,
            (Some(l), Status::Inside) => {
                l.status == CpuStatus::Inside
                    && l.path.last().copied() == gg.hit_placement(h)
                    && l.path.len() as u32 == h.path_len
                    && (cpu.t[k] - h.t as f64).abs() < 1e-2 + 1e-5 * cpu.t[k].abs()
            }
            (Some(l), Status::Problem) => l.status == CpuStatus::Unsupported,
            _ => false,
        };
        if same {
            t.same += 1;
            let n = cpu.normal[k];
            let m = h.normal.map(f64::from);
            let dot: f64 = (0..3).map(|i| n[i] * m[i]).sum();
            let has = |v: [f64; 3]| v != [0.0; 3];
            if (has(n) || has(m)) && dot < 0.99 {
                t.normals_off += 1;
            }
        } else if t.differ.len() < 12 {
            t.differ.push(format!(
                "ray {k} {:?}: CPU {:?} t {:.4}, GPU {:?} t {:.4} placement {:?} len {}",
                rays[k],
                label.map(|l| (l.status, l.path.clone())),
                cpu.t[k],
                h.status,
                h.t,
                gg.hit_placement(h),
                h.path_len
            ));
        }
    }
}

fn check(t: &Tally, what: &str) {
    let compared = t.rays - t.excluded;
    eprintln!(
        "{what}: {} rays, {} excluded, {} of {compared} the same, {} normals off",
        t.rays, t.excluded, t.same, t.normals_off
    );
    for d in &t.differ {
        eprintln!("  {d}");
    }
    assert!(compared > t.rays / 2, "too many excluded");
    assert!(
        t.same as f64 >= 0.995 * compared as f64,
        "{what}: {} of {compared} the same",
        t.same
    );
    assert!(
        t.normals_off as f64 <= 0.005 * t.same as f64,
        "{what}: {} normals off",
        t.normals_off
    );
}

const SCENES: u64 = 30;

/// Sizes every test's shader has at least, so that all tests share it.
const SHARED: Sizes = Sizes {
    levels: 8,
    code_stack: 8,
    bvh_stack: 16,
};

fn run(mode: GridMode, what: &str, vis_of: impl Fn(&Geometry) -> Visibility<'static>) {
    let Some(gpu) = gpu() else { return };
    let mut t = Tally::default();
    let scenes: Vec<Geometry> = (0..SCENES)
        .map(|seed| {
            let mut g = scene(seed);
            g.set_grid_mode(mode);
            g
        })
        .collect();
    // One shader for every scene: compiled once (tens of seconds), then cached.
    let sizes = scenes
        .iter()
        .map(|g| Sizes::of(&g.export()))
        .fold(SHARED, Sizes::max);
    for (seed, g) in scenes.iter().enumerate() {
        let (g, seed) = (g, seed as u64);
        let e = g.export();
        let gg = GpuGeometry::with_sizes(gpu, &e, sizes).expect("upload");
        let vis = vis_of(g);
        gg.set_visibility(
            gpu,
            &e,
            &GpuVisibility::new(g, &e, &vis).expect("visibility"),
        )
        .expect("set visibility");
        compare(g, &gg, &rays(g, seed, 400), &vis, &mut t);
    }
    check(&t, what);
}

#[test]
fn random_scenes_every_volume() {
    run(GridMode::Off, "BVH, all", Visibility::all);
}

#[test]
fn random_scenes_with_octrees() {
    run(GridMode::Always, "octrees, all", Visibility::all);
}

#[test]
fn random_scenes_solid_volumes_only() {
    // Half the volumes hidden, so rays step through hidden ones.
    run(GridMode::Off, "BVH, half hidden", |g| {
        let mut v = Visibility::all(g);
        for (i, d) in v.drawn.iter_mut().enumerate() {
            if i % 2 == 1 {
                *d = false;
            }
        }
        v
    });
}
