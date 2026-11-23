//! Reads GDML files and prints a summary, or the error: `cargo run --example read -- a.gdml…`

fn main() {
    let mut failed = false;
    for path in std::env::args().skip(1) {
        match talaia_gdml::read_file(path.as_ref()) {
            Ok(doc) => {
                // Division copies count as placements, expanded as the engine will.
                let copies = |v: &talaia_gdml::Volume| -> usize {
                    let talaia_gdml::VolumeKind::Volume { solid, .. } = v.kind else {
                        return 0;
                    };
                    let mother = &doc.solids[solid].shape;
                    v.divisions
                        .iter()
                        .map(|d| d.expand(mother).map_or(0, |e| e.copies.len()))
                        .sum()
                };
                let placements: usize = doc
                    .volumes
                    .iter()
                    .map(|v| v.physvols.len() + copies(v))
                    .sum();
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
