//! Reads GDML files and prints a summary, or the error: `cargo run --example read -- a.gdml…`

fn main() {
    let mut failed = false;
    for path in std::env::args().skip(1) {
        match csgr_gdml::read_file(path.as_ref()) {
            Ok(doc) => {
                let placements: usize = doc.volumes.iter().map(|v| v.physvols.len()).sum();
                println!(
                    "{path}: ok, {} materials, {} solids, {} volumes, {placements} placements, world '{}', {} notices",
                    doc.materials.len(),
                    doc.solids.len(),
                    doc.volumes.len(),
                    doc.volumes[doc.world].name,
                    doc.notices.len()
                );
            }
            Err(e) => {
                failed = true;
                println!("{path}: {e}");
            }
        }
    }
    std::process::exit(i32::from(failed));
}
