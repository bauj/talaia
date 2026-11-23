//! Compares the brute-force locate with ROOT's FindNode on the points of
//! `tools/oracle/points.py`: `cargo run --release -p talaia-gdml --example gdml_points -- a.gdml a.points`.
//! The comparison rules and the `SHOW`/`OVERLAPS` variables are talaia-oracle's.
//!
//! `ROOT_ASSEMBLY_MIRRORS=drop` drops the mirrors of physvols inside assemblies, as
//! ROOT 6.40 does (design.md, section 3.1), to tell those points apart.

use std::collections::HashMap;

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let mut doc = talaia_gdml::read_file(args[0].as_ref()).unwrap();
    if std::env::var("ROOT_ASSEMBLY_MIRRORS").as_deref() == Ok("drop") {
        let mut dropped = 0;
        for v in &mut doc.volumes {
            if v.kind == talaia_gdml::VolumeKind::Assembly {
                for pv in &mut v.physvols {
                    if pv.placement.scale != [1.0; 3] {
                        pv.placement.scale = [1.0; 3];
                        dropped += 1;
                    }
                }
            }
        }
        println!("dropped {dropped} mirrors in assemblies, as ROOT does");
    }
    let (g, _) = talaia_gdml::build(&doc).unwrap();
    let file_names: HashMap<&str, &str> = doc
        .volumes
        .iter()
        .map(|v| (v.name.as_str(), v.file_name.as_str()))
        .collect();
    let names = talaia_oracle::short_names(
        g.volumes
            .iter()
            .map(|v| file_names.get(v.name.as_str()).copied().unwrap_or(&v.name)),
    );
    let pts = talaia_oracle::read(args[1].as_ref()).unwrap();
    talaia_oracle::compare_and_print(&args[0], &g, &names, &pts);
}
