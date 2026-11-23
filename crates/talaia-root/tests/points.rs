//! Exported ROOT geometries located by brute force and the fast path against ROOT's FindNode (design.md,
//! sections 3.2 and 11), and traced, fast against brute force.
//!
//! `tests/data/<stem>.talaia.json` were written by `tools/root-export/export.py` and
//! `tests/data/<stem>.points` by `tools/oracle/points.py -n 2000`, both on the same input
//! (the zoo `tools/oracle/root_zoo.C`, ROOT tutorial macros, a .root file). Both are
//! committed, so this test needs neither ROOT nor the inputs. Every point must agree
//! (talaia-oracle's rules); a few may be on a surface or in an unsupported solid.

use std::path::PathBuf;

use talaia::reference::locate;
use talaia_oracle::Verdict;

#[test]
fn exported_geometries_locate_as_root_find_node() {
    let data = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/data");
    let mut files: Vec<PathBuf> = std::fs::read_dir(&data)
        .unwrap()
        .map(|e| e.unwrap().path())
        .filter(|p| p.extension().is_some_and(|e| e == "points"))
        .collect();
    files.sort();
    assert!(
        files.len() >= 5,
        "golden files missing in {}",
        data.display()
    );
    for points in files {
        let stem = points.file_stem().unwrap().to_str().unwrap();
        let doc = talaia_root::read_file(&data.join(format!("{stem}.talaia.json"))).unwrap();
        let (g, _) = talaia_root::build(&doc).unwrap();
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
        let names = talaia_oracle::short_names(g.volumes.iter().map(|v| v.name.as_str()));
        let golden = talaia_oracle::read(&points).unwrap();
        let (mut bad, mut aside) = (Vec::new(), 0);
        let pts: Vec<_> = golden.iter().map(|r| r.0).collect();
        let fast = g.locate(&pts);
        for (i, (p, root)) in golden.iter().enumerate() {
            let l = locate(&g, *p);
            assert_eq!(fast.label(i), &l, "{stem}: fast ≠ brute force at {p:?}");
            match talaia_oracle::verdict(&g, &names, *p, &l, root) {
                Verdict::OnSurface | Verdict::Unsupported => aside += 1,
                v if v.disagrees() => bad.push(format!("{p:?}: {v:?} {:?} {:?}", l.status, l.path)),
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
            aside * 100 < golden.len(),
            "{stem}: {aside} points on surfaces or unsupported"
        );
    }
}
