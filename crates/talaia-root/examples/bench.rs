//! Times fast `locate` on the points of `tools/oracle/points.py` exactly as
//! `tools/oracle/find_node_bench.C` times ROOT's FindNode: the points `reps` times
//! over, best of three runs, on one thread and on `threads`:
//! `cargo run --release -p talaia-root --example bench -- a.talaia.json a.points [threads] [reps]`.

use std::time::Instant;

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let threads: usize = args.get(2).map_or(12, |s| s.parse().unwrap());
    let reps: usize = args.get(3).map_or(10, |s| s.parse().unwrap());
    let t0 = Instant::now();
    let doc = talaia_root::read_file(args[0].as_ref()).unwrap();
    let (g, _) = talaia_root::build(&doc).unwrap();
    let load = t0.elapsed().as_secs_f64();
    let levels = g.search().levels();
    let trees: Vec<_> = levels.iter().filter_map(|l| l.octree()).collect();
    println!(
        "{} levels, {} with an octree: {} nodes, {:.1} MB",
        levels.len(),
        trees.len(),
        trees.iter().map(|t| t.node_count()).sum::<usize>(),
        trees.iter().map(|t| t.bytes()).sum::<usize>() as f64 / 1e6
    );
    let pts: Vec<talaia::Vec3> = talaia_oracle::read(args[1].as_ref())
        .unwrap()
        .into_iter()
        .map(|r| r.0)
        .collect();
    let all: Vec<talaia::Vec3> = (0..reps).flat_map(|_| pts.iter().copied()).collect();
    let timed = |n: usize| {
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(n)
            .build()
            .unwrap();
        (0..3)
            .map(|_| {
                let t = Instant::now();
                let l = pool.install(|| g.locate(&all));
                std::hint::black_box(l);
                t.elapsed().as_secs_f64()
            })
            .fold(f64::INFINITY, f64::min)
            * 1e6
            / all.len() as f64
    };
    let one = timed(1);
    let many = timed(threads);
    println!(
        "{}: load {load:.2} s, {} points x {reps}; locate µs per point: {one:.3} (1 thread), \
         {many:.3} ({threads} threads)",
        args[0],
        pts.len()
    );
}
