use super::*;
use crate::geometry::Contains;
use crate::locate::GridMode;
use crate::reference::Status;
use crate::testkit::{points, scene};
use crate::vec3::Vec3;

#[test]
fn nesting_depth_of_programs() {
    // AND(1, OR(2, AND(3, 4)), 5)
    let or = NODE | crate::expr::OR;
    let code = [NODE | 9, NONE, 1, or | 6, NONE, 2, NODE | 3, NONE, 3, 4];
    assert_eq!(code_depth(&code), 3);
    assert_eq!(code_depth(&[1]), 0);
}

/// Entries of level `l` whose search structure (octree leaf, else BVH and `always`)
/// lists them for point `q` of the level's frame.
fn candidates(e: &Export, l: &ExportLevel, q: Vec3) -> Vec<u32> {
    let mut out = Vec::new();
    if l.grid_root != NONE && l.grid_box.contains(q) {
        let mut b = l.grid_box;
        let mut n = e.grid_nodes[l.grid_root as usize];
        while n.len == GRID_INNER {
            let c = b.center();
            let mut k = 0;
            for a in 0..3 {
                if q[a] >= c[a] {
                    k |= 1 << a;
                    b.lo[a] = c[a];
                } else {
                    b.hi[a] = c[a];
                }
            }
            n = e.grid_nodes[(n.first + k) as usize];
        }
        out.extend_from_slice(&e.grid_items[n.first as usize..(n.first + n.len) as usize]);
        return out;
    }
    if l.bvh_root != NONE {
        let mut stack = vec![l.bvh_root];
        while let Some(i) = stack.pop() {
            let n = e.bvh_nodes[i as usize];
            if !n.bbox.contains(q) {
                continue;
            }
            if n.count > 0 {
                for k in n.start..n.start + n.count {
                    if e.bvh_boxes[k as usize].contains(q) {
                        out.push(e.bvh_items[k as usize]);
                    }
                }
            } else {
                stack.extend([n.start, n.start + 1]);
            }
        }
    }
    out.extend_from_slice(&e.always[l.always.range()]);
    out
}

/// Walk a located point's path through the export: each step is an entry of the
/// current level whose chain is the next placements of the path, which the level's
/// search lists, and whose composed transform puts the point inside its solid.
fn check_paths(g: &Geometry, e: &Export, pts: &[Vec3], surface: &mut usize) -> usize {
    let mut walked = 0;
    for &p in pts {
        let l = g.locate_point(p);
        if l.status != Status::Inside {
            continue;
        }
        assert!(
            l.path.len() as u32 <= e.path_len,
            "path longer than path_len"
        );
        let (mut v, mut q, mut at, mut levels) = (e.world, p, 0usize, 1u32);
        while at < l.path.len() {
            let lvl = e.levels[e.volumes[v as usize].level as usize];
            let found = e.entries[lvl.entries.range()].iter().position(|en| {
                let c = &e.chains[en.chain.range()];
                l.path[at..].starts_with(c)
            });
            let i =
                lvl.entries.start + found.expect("the path's next entry is in the level") as u32;
            let en = e.entries[i as usize];
            assert!(
                candidates(e, &lvl, q).contains(&i),
                "search misses the entry"
            );
            q = en.transform.apply(q);
            // Composing the chain once rounds differently from applying it placement by
            // placement: within the tolerance of a surface either may say on it.
            match g.contains(en.solid, q) {
                Contains::Inside => {}
                Contains::Surface => *surface += 1,
                c => panic!("{c:?} through the composed transform"),
            }
            at += en.chain.len as usize;
            v = en.volume;
            levels += 1;
            walked += 1;
        }
        assert!(levels <= e.path_levels);
        assert_eq!(v, l.volume(g).unwrap());
    }
    walked
}

#[test]
fn located_paths_walk_through_the_export() {
    let (mut walked, mut surface) = (0, 0);
    for seed in 0..40 {
        for mode in [GridMode::Off, GridMode::Always] {
            let mut g = scene(seed);
            g.set_grid_mode(mode);
            let e = g.export();
            assert_eq!(e.volumes.len(), g.volumes.len());
            assert_eq!(e.shape_kind.len(), g.shapes.len());
            assert!(e.path_levels != NONE);
            walked += check_paths(&g, &e, &points(&g, seed, 400), &mut surface);
        }
    }
    assert!(walked > 5000, "{walked} steps walked");
    assert!(
        surface * 1000 < walked,
        "{surface} of {walked} steps on a surface"
    );
}
