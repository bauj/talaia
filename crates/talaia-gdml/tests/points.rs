//! Points located by brute force and the fast path against ROOT's FindNode (design.md, section 11),
//! and lines traced on the same geometries, fast against brute force.
//!
//! `tests/data/points/<stem>.points` are written by `tools/oracle/points.py` (2000 points
//! each) on GDML files kept outside the repository: they are looked for in
//! `TALAIA_TEST_GDML` (a directory), by default `~/SHAPER_tests/CSG/root_tests`. A file
//! that is not found is skipped, with a message. Small GDML files of our own (such as
//! `ellipsoids.gdml`, one ellipsoid per z-cut case) sit next to their points and are
//! always checked. The comparison rules are talaia-oracle's;
//! a few points may be on a surface.

use std::collections::HashMap;
use std::path::PathBuf;

use talaia::reference::locate;
use talaia_oracle::Verdict;

fn gdml_dir() -> PathBuf {
    match std::env::var_os("TALAIA_TEST_GDML") {
        Some(d) => PathBuf::from(d),
        None => PathBuf::from(std::env::var_os("HOME").unwrap_or_default())
            .join("SHAPER_tests/CSG/root_tests"),
    }
}

#[test]
fn points_locate_as_root_find_node() {
    let data = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/data/points");
    let mut files: Vec<PathBuf> = std::fs::read_dir(&data)
        .unwrap()
        .map(|e| e.unwrap().path())
        .filter(|p| p.extension().is_some_and(|e| e == "points"))
        .collect();
    files.sort();
    assert!(
        files.len() >= 8,
        "golden files missing in {}",
        data.display()
    );
    let mut checked = 0;
    for points in files {
        let stem = points.file_stem().unwrap().to_str().unwrap();
        let own = data.join(format!("{stem}.gdml"));
        let gdml = if own.exists() {
            own
        } else {
            gdml_dir().join(format!("{stem}.gdml"))
        };
        if !gdml.exists() {
            eprintln!(
                "skipped {stem}: {} not found (set TALAIA_TEST_GDML)",
                gdml.display()
            );
            continue;
        }
        let doc = talaia_gdml::read_file(&gdml).unwrap();
        let (g, notices) = talaia_gdml::build(&doc).unwrap();
        // Tracing: fast against brute force, and points along the segments.
        assert_eq!(
            talaia_oracle::check_tracing(stem, &g, 300, 1),
            0,
            "{stem}: tracing"
        );
        assert_eq!(
            talaia_oracle::check_levels(stem, &g, 2000, 1),
            0,
            "{stem}: levels"
        );
        assert_eq!(
            talaia_oracle::check_placed(stem, &g, 2000, 1),
            0,
            "{stem}: placed boxes"
        );
        assert_eq!(
            talaia_oracle::check_saved(stem, &g, 2000, 1),
            0,
            "{stem}: saved"
        );
        assert!(notices.is_empty(), "{stem}: {notices:?}");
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
        let golden = talaia_oracle::read(&points).unwrap();
        let (mut bad, mut surface) = (Vec::new(), 0);
        let pts: Vec<_> = golden.iter().map(|r| r.0).collect();
        let fast = g.locate(&pts);
        for (i, (p, root)) in golden.iter().enumerate() {
            let l = locate(&g, *p);
            assert_eq!(fast.label(i), &l, "{stem}: fast ≠ brute force at {p:?}");
            match talaia_oracle::verdict(&g, &names, *p, &l, root) {
                Verdict::OnSurface => surface += 1,
                v if v.disagrees() || v == Verdict::Unsupported => {
                    bad.push(format!("{p:?}: {:?} {:?}", l.status, l.path))
                }
                _ => {}
            }
        }
        assert!(
            bad.is_empty(),
            "{stem}: {} of {} points differ from ROOT, e.g.\n{}",
            bad.len(),
            golden.len(),
            bad[..bad.len().min(5)].join("\n")
        );
        assert!(
            surface * 100 < golden.len(),
            "{stem}: {surface} points on surfaces"
        );
        checked += 1;
    }
    eprintln!("{checked} files checked against ROOT");
}
