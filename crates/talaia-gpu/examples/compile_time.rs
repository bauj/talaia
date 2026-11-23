//! How long uploading one random scene takes: mostly the driver compiling the shader.

use std::time::Instant;

fn main() {
    let gpu = talaia_gpu::Gpu::new().expect("GPU");
    eprintln!("{}", gpu.info.name);
    let g = talaia::testkit::scene(0);
    let e = g.export();
    let t = Instant::now();
    let gg = talaia_gpu::GpuGeometry::new(&gpu, &e).expect("upload");
    eprintln!(
        "upload + compile {:.1} s, {} levels",
        t.elapsed().as_secs_f64(),
        gg.levels
    );
}
