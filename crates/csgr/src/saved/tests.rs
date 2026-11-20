//! A geometry read back from its saved bytes answers exactly as the one built, and bytes
//! that are not a saved geometry are refused (after llevant's `tests/saved.rs`).

use super::*;
use crate::locate::GridMode;
use crate::testkit::{points, scene};
use crate::trace::Line;

fn saved(g: &Geometry) -> Vec<u8> {
    let mut bytes = Vec::new();
    g.save(&mut bytes).unwrap();
    bytes
}

#[test]
fn saved_geometries_answer_as_built_ones() {
    let mut octrees = 0;
    for seed in 0..30 {
        let mut fresh = scene(seed);
        // Octrees everywhere, so that they are saved too.
        fresh.set_grid_mode(GridMode::Always);
        octrees += fresh
            .search
            .levels
            .iter()
            .filter(|l| l.grid.is_some())
            .count();
        let bytes = saved(&fresh);
        let back = Geometry::read(&mut bytes.as_slice()).unwrap();
        let pts = points(&fresh, seed, 2000);
        let (x, y) = (fresh.locate(&pts), back.locate(&pts));
        assert_eq!(x, y, "seed {seed}");
        let lines: Vec<Line> = pts
            .as_chunks::<2>()
            .0
            .iter()
            .filter(|[a, b]| a != b)
            .map(|&[a, b]| Line::between(a, b))
            .collect();
        assert_eq!(fresh.trace(&lines).unwrap(), back.trace(&lines).unwrap());
        // The same octrees, and saving again gives the same bytes.
        for (a, b) in fresh.search.levels.iter().zip(&back.search.levels) {
            match (&a.grid, &b.grid) {
                (Some(a), Some(b)) => assert!(a.nodes.len() == b.nodes.len() && a.items == b.items),
                (None, None) => {}
                _ => panic!("seed {seed}: an octree lost or gained"),
            }
        }
        assert_eq!(saved(&back), bytes);
        assert_eq!(fresh.instance_ids().total(), back.instance_ids().total());
    }
    assert!(octrees > 30, "{octrees} octrees");
}

#[test]
fn other_bytes_are_refused() {
    let mut g = scene(7);
    g.set_grid_mode(GridMode::Always);
    let bytes = saved(&g);
    let refused = |b: &[u8]| Geometry::from_bytes(b).is_err();
    assert!(refused(b"<gdml>not a geometry</gdml>"));
    // Another format version, another build.
    for at in [8, 16] {
        let mut other = bytes.clone();
        other[at] ^= 1;
        assert!(refused(&other), "byte {at}");
    }
    // Cut anywhere (at section boundaries too), or with bytes after it.
    for n in (0..bytes.len()).step_by(bytes.len() / 97 + 1) {
        assert!(refused(&bytes[..n]), "cut at {n} of {}", bytes.len());
    }
    assert!(refused(&bytes[..bytes.len() - 1]));
    let mut longer = bytes.clone();
    longer.push(0);
    assert!(refused(&longer));
    // A bad section length.
    let mut other = bytes.clone();
    let at = 8 + 4 + 4 + ENGINE_HASH.len();
    other[at + 7] = 0xff;
    assert!(refused(&other));
    assert!(!refused(&bytes));
}
