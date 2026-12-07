//! Where the instances a rule selects are, in the world frame: the box of each, and
//! the box around them all, to frame a view or give `--region` (`talaia bbox`). After
//! `llevant-scene`'s `bounds.rs`.
//!
//! An instance's box is its solid bounded again in the world frame, within its mother's
//! box ([`for_each_placed`], after llevant's `placed_boxes`); for an assembly, the box
//! around its daughters'. It is conservative: padded outward; exact for boxes, arb8s and
//! full tubes at any angle; a solid bounded from its program (no hull) can be up to
//! about 8 % of its radius over (the LP's octagons).

use talaia::geometry::VolumeKind;
use talaia::reference::MAX_DEPTH;
use talaia::{Aabb, Affine, Geometry, PlacedBox};

use crate::rule::{Matcher, Node};

/// The box around the world's daughters, where they are placed: what a view frames by
/// default (a world solid is often far larger than what it holds). `None` when they have
/// no finite box.
pub fn contents_box(g: &Geometry) -> Option<Aabb> {
    let clip = g.bounds();
    let boxes: Vec<Aabb> = g
        .placements_of(g.world)
        .iter()
        .map(|p| g.placed_volume_box(p.volume, &p.transform, &clip).global)
        .collect();
    union_box(&boxes).filter(|b| !b.is_empty() && b.is_finite())
}

/// Call `f(path, volume, world_to_local)` for every instance `m` selects, in depth-first
/// order (daughters in definition order), the world first. Nesting deeper than
/// [`MAX_DEPTH`] is not walked.
pub fn for_each_instance(g: &Geometry, m: &Matcher, mut f: impl FnMut(&[u32], u32, &Affine)) {
    instances(g, m, true, false, |p, v, t, _| f(p, v, t))
}

/// [`for_each_instance`] with each instance's box in the world frame
/// ([`Geometry::placed_volume_box`]): its solid bounded again where it is placed, within
/// the box of what holds it (its mother's placed box, itself within the grandmother's,
/// up to the world), after llevant's `placed_boxes`. Under design section 6 the part of
/// a daughter outside its mother is the mother's, so it is not in the daughter's box.
pub fn for_each_placed(
    g: &Geometry,
    m: &Matcher,
    mut f: impl FnMut(&[u32], u32, &Affine, &PlacedBox),
) {
    instances(g, m, true, true, |p, v, t, b| {
        f(p, v, t, b.expect("boxes are made when asked"))
    })
}

/// What a walk calls back with: the path, the volume, world → local, and with `boxes`
/// the instance's box.
type Visit<'a> = dyn FnMut(&[u32], u32, &Affine, Option<&PlacedBox>) + 'a;

/// The walk, skipping subtrees where nothing can match when `prune`, boxing each
/// instance when `boxes`.
fn instances(
    g: &Geometry,
    m: &Matcher,
    prune: bool,
    boxes: bool,
    mut f: impl FnMut(&[u32], u32, &Affine, Option<&PlacedBox>),
) {
    let world = Node {
        depth: 0,
        placement: None,
        volume: g.world,
    };
    let state = m.world_state(g);
    let selected = m.selects(&world, &state);
    let below = !prune || m.may_select_below(g.world, &state);
    let here = (boxes && (selected || below))
        .then(|| g.placed_volume_box(g.world, &Affine::IDENTITY, &Aabb::INFINITE));
    if selected {
        f(&[], g.world, &Affine::IDENTITY, here.as_ref());
    }
    if below {
        let walk = Walk { g, m, prune, boxes };
        let clip = clip_below(g, g.world, here.as_ref(), &Aabb::INFINITE);
        walk.at(
            g.world,
            &state,
            &Affine::IDENTITY,
            &clip,
            &mut Vec::new(),
            &mut f,
        );
    }
}

/// The clip of a volume's daughters: the volume's own box, or for an assembly (which
/// holds nothing itself) its own clip.
fn clip_below(g: &Geometry, v: u32, here: Option<&PlacedBox>, clip: &Aabb) -> Aabb {
    match (here, &g.volumes[v as usize].kind) {
        (Some(b), VolumeKind::Solid { .. }) => b.global,
        _ => *clip,
    }
}

struct Walk<'a> {
    g: &'a Geometry,
    m: &'a Matcher,
    prune: bool,
    boxes: bool,
}

impl Walk<'_> {
    fn at(
        &self,
        v: u32,
        state: &[bool],
        to_local: &Affine,
        clip: &Aabb,
        path: &mut Vec<u32>,
        f: &mut Visit,
    ) {
        let (g, m) = (self.g, self.m);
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
            let selected = m.selects(&node, &cur);
            let below = !self.prune || m.may_select_below(pl.volume, &cur);
            let solid = matches!(g.volumes[pl.volume as usize].kind, VolumeKind::Solid { .. });
            // A box is made where it is reported, or clips what is below.
            let here = (self.boxes && (selected || (below && solid)))
                .then(|| g.placed_volume_box(pl.volume, &t, clip));
            if selected {
                f(path, pl.volume, &t, here.as_ref());
            }
            if below {
                let inner = clip_below(g, pl.volume, here.as_ref(), clip);
                self.at(pl.volume, &cur, &t, &inner, path, f);
            }
            path.pop();
        }
    }
}

/// The box around boxes; `None` when there are none (or all are empty).
pub fn union_box<'a>(boxes: impl IntoIterator<Item = &'a Aabb>) -> Option<Aabb> {
    let b = boxes.into_iter().fold(Aabb::EMPTY, |a, b| a.union(b));
    (!b.is_empty()).then_some(b)
}

#[cfg(test)]
mod tests;
