//! How long uploading a geometry takes: mostly the driver compiling the shader. Run with
//! `MESA_SHADER_CACHE_DISABLE=true` to time the compile itself.
//!
//! Arguments: [FILE (.talaia.json or .gdml)], a random scene without one. Environment:
//! LEVELS, CODE_STACK, BVH_STACK raise the shader's sizes (see `Sizes`).

use std::time::Instant;

fn main() {
    let gpu = talaia_gpu::Gpu::new().expect("GPU");
    eprintln!("{}", gpu.info.name);
    let g = match std::env::args().nth(1) {
        Some(path) if path.to_ascii_lowercase().ends_with(".gdml") => {
            let doc = talaia_gdml::read_file(path.as_ref()).expect("read");
            talaia_gdml::build(&doc).expect("build").0
        }
        Some(path) => {
            let doc = talaia_root::read_file(path.as_ref()).expect("read");
            talaia_root::build(&doc).expect("build").0
        }
        None => talaia::testkit::scene(0),
    };
    let e = g.export();
    let var = |name: &str| std::env::var(name).map_or(0, |v| v.parse().expect(name));
    let min = talaia_gpu::Sizes {
        levels: var("LEVELS"),
        code_stack: var("CODE_STACK"),
        bvh_stack: var("BVH_STACK"),
    };
    let sizes = talaia_gpu::Sizes::of(&e).max(min);
    eprintln!(
        "sizes: {} levels, code stack {}, BVH stack {}",
        sizes.levels, sizes.code_stack, sizes.bvh_stack
    );
    let t = Instant::now();
    let gg = talaia_gpu::GpuGeometry::with_sizes(&gpu, &e, min).expect("upload");
    eprintln!(
        "upload + compile {:.1} s, {} levels",
        t.elapsed().as_secs_f64(),
        gg.levels
    );
}
