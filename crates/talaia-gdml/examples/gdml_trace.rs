//! Traces random chords of a geometry, fast and by brute force, and checks them as
//! `talaia_oracle::check_tracing` does:
//! `cargo run --release -p talaia-gdml --example gdml_trace -- <input> [lines] [seed]`.

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let n = args.get(1).map_or(2000, |s| s.parse().unwrap());
    let seed = args.get(2).map_or(1, |s| s.parse().unwrap());
    let doc = talaia_gdml::read_file(args[0].as_ref()).unwrap();
    let (g, _) = talaia_gdml::build(&doc).unwrap();
    let bad = talaia_oracle::check_tracing(&args[0], &g, n, seed)
        + talaia_oracle::check_levels(&args[0], &g, 10 * n, seed)
        + talaia_oracle::check_placed(&args[0], &g, 10 * n, seed)
        + talaia_oracle::check_saved(&args[0], &g, 10 * n, seed);
    std::process::exit(i32::from(bad > 0));
}
