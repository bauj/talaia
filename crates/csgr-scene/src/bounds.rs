//! Where the instances a rule selects are, in the world frame: the box of each, and
//! the box around them all, to frame a view or give `--region` (`csgr bbox`). After
//! `llevant-scene`'s `bounds.rs`.
//!
//! An instance's box is its volume's box ([`Geometry::volume_box`]: its solid's, or
//! its daughters' for an assembly) carried to the world frame. It is conservative:
//! solid boxes are padded outward, and under a rotation the box of the rotated box can
//! be larger than the instance's own.

use csgr::reference::MAX_DEPTH;
use csgr::{Aabb, Affine, Geometry};

use crate::rule::{Matcher, Node};

/// Call `f(path, volume, world_to_local)` for every instance `m` selects, in depth-first
/// order (daughters in definition order), the world first. Nesting deeper than
/// [`MAX_DEPTH`] is not walked.
pub fn for_each_instance(g: &Geometry, m: &Matcher, f: impl FnMut(&[u32], u32, &Affine)) {
    instances(g, m, true, f)
}

/// [`for_each_instance`], skipping subtrees where nothing can match when `prune`.
fn instances(g: &Geometry, m: &Matcher, prune: bool, mut f: impl FnMut(&[u32], u32, &Affine)) {
    let world = Node {
        depth: 0,
        placement: None,
        volume: g.world,
    };
    let state = m.world_state(g);
    if m.selects(&world, &state) {
        f(&[], g.world, &Affine::IDENTITY);
    }
    let mut path = Vec::new();
    if !prune || m.may_select_below(g.world, &state) {
        walk(
            g,
            m,
            prune,
            g.world,
            &state,
            &Affine::IDENTITY,
            &mut path,
            &mut f,
        );
    }
}

#[allow(clippy::too_many_arguments)]
fn walk(
    g: &Geometry,
    m: &Matcher,
    prune: bool,
    v: u32,
    state: &[bool],
    to_local: &Affine,
    path: &mut Vec<u32>,
    f: &mut impl FnMut(&[u32], u32, &Affine),
) {
    if path.len() >= MAX_DEPTH {
        return;
    }
    let first = g.first_placement(v);
    for (k, pl) in g.placements_of(v).iter().enumerate() {
        // Empty (no allocation) unless the rule has `in` or `path` terms.
        let mut cur = vec![false; m.state_len()];
        let id = first + k as u32;
        path.push(id);
        let node = Node {
            depth: path.len(),
            placement: Some(id),
            volume: pl.volume,
        };
        m.state(g, &node, Some(state), &mut cur);
        let t = pl.transform.compose(to_local);
        if m.selects(&node, &cur) {
            f(path, pl.volume, &t);
        }
        if !prune || m.may_select_below(pl.volume, &cur) {
            walk(g, m, prune, pl.volume, &cur, &t, path, f);
        }
        path.pop();
    }
}

/// The box of volume `v` placed with `world_to_local`, in the world frame.
pub fn instance_box(g: &Geometry, v: u32, world_to_local: &Affine) -> Aabb {
    g.volume_box(v).transformed(&world_to_local.inverse())
}

/// The box around boxes; `None` when there are none (or all are empty).
pub fn union_box<'a>(boxes: impl IntoIterator<Item = &'a Aabb>) -> Option<Aabb> {
    let b = boxes.into_iter().fold(Aabb::EMPTY, |a, b| a.union(b));
    (!b.is_empty()).then_some(b)
}

#[cfg(test)]
mod tests;
