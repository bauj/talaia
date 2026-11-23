// Included by the build.rs of talaia, talaia-gdml and talaia-root (after llevant's build.rs):
// a digest of a crate's source, version and the workspace's Cargo.lock, set as the
// environment variable `var` for the crate. Saved geometries and cache keys carry it,
// so that a build that reads or builds differently never takes another build's.

fn source_hash(var: &str) {
    use std::path::{Path, PathBuf};
    fn collect(dir: &Path, out: &mut Vec<PathBuf>) {
        for e in std::fs::read_dir(dir).unwrap().flatten() {
            let p = e.path();
            if p.is_dir() {
                collect(&p, out);
            } else {
                out.push(p);
            }
        }
    }
    println!("cargo:rerun-if-changed=src");
    println!("cargo:rerun-if-changed=Cargo.toml");
    println!("cargo:rerun-if-changed=../../Cargo.lock");
    let mut files = Vec::new();
    collect(Path::new("src"), &mut files);
    files.sort();
    let mut h = blake3::Hasher::new();
    h.update(std::env::var("CARGO_PKG_VERSION").unwrap().as_bytes());
    if let Ok(lock) = std::fs::read("../../Cargo.lock") {
        h.update(&lock);
    }
    if let Ok(toml) = std::fs::read("Cargo.toml") {
        h.update(&toml);
    }
    for f in files {
        h.update(f.to_string_lossy().as_bytes());
        h.update(&std::fs::read(&f).unwrap());
    }
    println!("cargo:rustc-env={var}={}", h.finalize().to_hex());
}
