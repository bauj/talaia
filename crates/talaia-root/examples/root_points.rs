//! Compares the brute-force locate on an exported ROOT geometry with ROOT's FindNode on
//! the points of `tools/oracle/points.py`, run on the same input:
//! `cargo run --release -p talaia-root --example root_points -- a.talaia.json a.points`.
//! The comparison rules and the `SHOW`/`OVERLAPS` variables are talaia-oracle's.

use std::time::Instant;

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let t0 = Instant::now();
    let doc = talaia_root::read_file(args[0].as_ref()).unwrap();
    let t1 = Instant::now();
    let (g, notices) = talaia_root::build(&doc).unwrap();
    let t2 = Instant::now();
    println!(
        "read {:.3} s, build {:.3} s: {} volumes, {} placements, {} solids ({} unsupported)",
        (t1 - t0).as_secs_f64(),
        (t2 - t1).as_secs_f64(),
        g.volumes.len(),
        g.placements.len(),
        g.solids.len(),
        g.solids.iter().filter(|s| s.unsupported.is_some()).count()
    );
    for n in notices.iter().take(10) {
        println!("  notice: {}", n.message);
    }
    if notices.len() > 10 {
        println!("  … {} notices in all", notices.len());
    }
    let names = talaia_oracle::short_names(g.volumes.iter().map(|v| v.name.as_str()));
    let pts = talaia_oracle::read(args[1].as_ref()).unwrap();
    let bad = talaia_oracle::compare_and_print(&args[0], &g, &names, &pts);
    std::process::exit(i32::from(bad > 0));
}
