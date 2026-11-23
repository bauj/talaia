//! Reads and builds GDML files, printing counts, timings and solids that could not be
//! lowered: `cargo run --release --example build -- a.gdml…`

use std::collections::BTreeMap;
use std::time::Instant;

fn main() {
    let mut failed = false;
    for path in std::env::args().skip(1) {
        let t0 = Instant::now();
        let doc = match talaia_gdml::read_file(path.as_ref()) {
            Ok(d) => d,
            Err(e) => {
                failed = true;
                println!("{path}: {e}");
                continue;
            }
        };
        let t1 = Instant::now();
        match talaia_gdml::build(&doc) {
            Ok((g, notices)) => {
                let t2 = Instant::now();
                let unsupported = g.solids.iter().filter(|s| s.unsupported.is_some()).count();
                println!(
                    "{path}: read {:.2} s, build {:.2} s: {} solids ({unsupported} unsupported), {} shapes, {} code words, {} volumes, {} placements",
                    (t1 - t0).as_secs_f64(),
                    (t2 - t1).as_secs_f64(),
                    g.solids.len(),
                    g.shapes.len(),
                    g.code.len(),
                    g.volumes.len(),
                    g.placements.len()
                );
                let mut why: BTreeMap<String, usize> = BTreeMap::new();
                for n in &notices {
                    let m = n.message.split_once(": ").map_or(&*n.message, |x| x.1);
                    *why.entry(m.to_string()).or_default() += 1;
                }
                for (m, k) in why {
                    println!("    {k} × {m}");
                }
            }
            Err(e) => {
                failed = true;
                println!("{path}: build: {e}");
            }
        }
    }
    std::process::exit(i32::from(failed));
}
