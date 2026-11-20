//! The reference the fast paths will be tested against: points located by brute force,
//! every daughter of every level evaluated, no boxes beyond each solid's own, with the
//! semantics of design.md, section 6:
//!
//! - a point in a volume is in the daughter whose solid holds it, recursively; the
//!   mother's material fills the rest;
//! - assemblies are transparent: their daughters are candidates of the level they are
//!   placed at, and an assembly world bounds nothing but its daughters;
//! - two ONLY daughters holding the point are an overlap;
//! - MANY placements (ROOT's rules): an ONLY daughter wins over MANY ones; among MANY
//!   ones the deepest path wins, the first defined on a tie.

use crate::geometry::{Contains, Geometry, VolumeKind};
use crate::transform::Affine;
use crate::vec3::Vec3;

/// Nesting deeper than this is reported as [`Status::TooDeep`].
pub const MAX_DEPTH: usize = 64;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Status {
    /// In one daughter at every level, or in the mother's own material.
    Inside,
    /// In two or more ONLY daughters of the volume the path ends at.
    Overlap,
    /// Within the tolerance of a surface that decides the point.
    OnSurface,
    /// Outside the world.
    Outside,
    /// A solid that could not be lowered may hold the point.
    Unsupported,
    /// Nesting beyond [`MAX_DEPTH`].
    TooDeep,
}

impl Status {
    pub fn name(self) -> &'static str {
        match self {
            Status::Inside => "inside",
            Status::Overlap => "overlap",
            Status::OnSurface => "on-surface",
            Status::Outside => "outside",
            Status::Unsupported => "unsupported",
            Status::TooDeep => "too-deep",
        }
    }
}

/// Where a point is.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct Label {
    pub status: Status,
    /// Placements (indices in [`Geometry::placements`]) from the world down, assemblies
    /// included. For [`Status::Inside`], the volume of the last one (the world when
    /// empty) holds the point; otherwise the problem is among that volume's daughters.
    pub path: Vec<u32>,
    /// For overlaps, on-surface and unsupported points: the daughters involved, each as
    /// the placements from the end of `path` down to the daughter's solid (more than one
    /// when assemblies lie between: an assembly placed twice gives two chains ending in
    /// the same placement).
    pub involved: Vec<Vec<u32>>,
}

impl Label {
    /// The volume holding the point, for [`Status::Inside`].
    pub fn volume(&self, g: &Geometry) -> Option<u32> {
        (self.status == Status::Inside).then(|| match self.path.last() {
            Some(&p) => g.placements[p as usize].volume,
            None => g.world,
        })
    }
}

/// How deep queries go (llevant's `Depth`; design.md, section 7.3, `--level`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum Depth {
    /// Every level.
    #[default]
    All,
    /// Down to level `n`, 0 being the world's daughters, as ROOT's `SetVisLevel`. A
    /// label is the full one cut there: see [`Label::at_level`].
    Level(u32),
}

impl Depth {
    /// The path length at which a descent stops: the first chain end at or past it.
    pub(crate) fn cut(self) -> usize {
        match self {
            Depth::All => usize::MAX,
            Depth::Level(n) => n as usize + 1,
        }
    }
}

/// The length of the shortest prefix of `path` at least `cut` long that does not end
/// in an assembly (a chain end), if `path` is that long.
pub(crate) fn cut_len(g: &Geometry, path: &[u32], cut: usize) -> Option<usize> {
    if path.len() < cut {
        return None;
    }
    (cut..=path.len()).find(|&n| {
        let v = g.placements[path[n - 1] as usize].volume;
        g.volumes[v as usize].kind != VolumeKind::Assembly
    })
}

impl Label {
    /// This label at level `n` (0 is the world's daughters): a path longer than `n`
    /// placements is cut after `n + 1` of them (more when that would end in an
    /// assembly, which holds nothing of its own), and the point is then inside the
    /// volume it ends at, whatever lies below: problems below the level are not seen.
    /// Shorter paths are kept with their status.
    pub fn at_level(&self, g: &Geometry, n: u32) -> Label {
        match cut_len(g, &self.path, n as usize + 1) {
            None => self.clone(),
            Some(k) => Label {
                status: Status::Inside,
                path: self.path[..k].to_vec(),
                involved: vec![],
            },
        }
    }
}

/// Locate `p`, given in the world frame.
pub fn locate(g: &Geometry, p: Vec3) -> Label {
    locate_to(g, p, Depth::All)
}

/// Locate `p` down to `depth`, by brute force.
pub fn locate_to(g: &Geometry, p: Vec3, depth: Depth) -> Label {
    let mut path = Vec::new();
    let cut = depth.cut();
    match g.volumes[g.world as usize].kind {
        VolumeKind::Solid { solid, .. } => match g.contains(solid, p) {
            Contains::Outside => label(Status::Outside, path, vec![]),
            Contains::Surface => label(Status::OnSurface, path, vec![]),
            Contains::Unsupported => label(Status::Unsupported, path, vec![]),
            Contains::Inside => descend(g, g.world, p, 0, &mut path, true, cut),
        },
        VolumeKind::Assembly => descend(g, g.world, p, 0, &mut path, false, cut),
    }
}

fn label(status: Status, path: Vec<u32>, mut involved: Vec<Vec<u32>>) -> Label {
    involved.sort_unstable();
    involved.dedup();
    Label {
        status,
        path,
        involved,
    }
}

/// A daughter of the level being searched: the placements leading to it from the
/// volume (assemblies, then the daughter) and the point in its frame.
struct Candidate {
    chain: Vec<u32>,
    q: Vec3,
}

/// The daughters of volume `v` that hold or may hold `q` (in `v`'s frame), assemblies
/// opened, sorted by what their solids say.
#[derive(Default)]
struct Found {
    inside_only: Vec<Candidate>,
    inside_many: Vec<Candidate>,
    surface: Vec<Vec<u32>>,
    unsupported: Vec<Vec<u32>>,
}

fn gather(
    g: &Geometry,
    v: u32,
    q: Vec3,
    chain: &mut Vec<u32>,
    many: bool,
    depth: usize,
    out: &mut Found,
) -> Result<(), ()> {
    if depth > MAX_DEPTH {
        return Err(());
    }
    let first = g.first_placement(v);
    for (k, pl) in g.placements_of(v).iter().enumerate() {
        let id = first + k as u32;
        let ql = pl.transform.apply(q);
        let m = many || pl.many;
        chain.push(id);
        match g.volumes[pl.volume as usize].kind {
            VolumeKind::Assembly => gather(g, pl.volume, ql, chain, m, depth + 1, out)?,
            VolumeKind::Solid { solid, .. } => match g.contains(solid, ql) {
                Contains::Inside => {
                    let c = Candidate {
                        chain: chain.clone(),
                        q: ql,
                    };
                    if m {
                        out.inside_many.push(c);
                    } else {
                        out.inside_only.push(c);
                    }
                }
                Contains::Surface => out.surface.push(chain.clone()),
                Contains::Unsupported => out.unsupported.push(chain.clone()),
                Contains::Outside => {}
            },
        }
        chain.pop();
    }
    Ok(())
}

/// `q` is in volume `v` (in its frame) at the end of `path`; `bounded` is false for an
/// assembly world, which holds nothing of its own.
fn descend(
    g: &Geometry,
    v: u32,
    q: Vec3,
    depth: usize,
    path: &mut Vec<u32>,
    bounded: bool,
    cut: usize,
) -> Label {
    if depth > MAX_DEPTH {
        return label(Status::TooDeep, path.clone(), vec![]);
    }
    let mut f = Found::default();
    if gather(g, v, q, &mut Vec::new(), false, depth, &mut f).is_err() {
        return label(Status::TooDeep, path.clone(), vec![]);
    }
    if f.inside_only.len() > 1 {
        let inv = f.inside_only.into_iter().map(|c| c.chain).collect();
        return label(Status::Overlap, path.clone(), inv);
    }
    if let Some(c) = f.inside_only.pop() {
        return enter(g, &c, depth, path, cut);
    }
    if !f.inside_many.is_empty() {
        // The deepest full path wins, the first defined on a tie; then it is cut.
        let mut best: Option<Label> = None;
        for c in &f.inside_many {
            let l = enter(g, c, depth, &mut path.clone(), usize::MAX);
            if best.as_ref().is_none_or(|b| l.path.len() > b.path.len()) {
                best = Some(l);
            }
        }
        let best = best.unwrap();
        return match cut_len(g, &best.path, cut) {
            None => best,
            Some(k) => label(Status::Inside, best.path[..k].to_vec(), vec![]),
        };
    }
    if !f.unsupported.is_empty() {
        return label(Status::Unsupported, path.clone(), f.unsupported);
    }
    if !f.surface.is_empty() {
        return label(Status::OnSurface, path.clone(), f.surface);
    }
    if bounded {
        label(Status::Inside, path.clone(), vec![])
    } else {
        label(Status::Outside, vec![], vec![])
    }
}

fn enter(g: &Geometry, c: &Candidate, depth: usize, path: &mut Vec<u32>, cut: usize) -> Label {
    path.extend_from_slice(&c.chain);
    if path.len() >= cut {
        return label(Status::Inside, path.clone(), vec![]);
    }
    let last = *c.chain.last().unwrap();
    let v = g.placements[last as usize].volume;
    descend(g, v, c.q, depth + c.chain.len(), path, true, cut)
}

/// Trace `lines` as [`Geometry::trace`], by brute force: every daughter of each level is
/// a candidate over the whole line.
pub fn trace(g: &Geometry, lines: &[crate::trace::Line]) -> Result<crate::trace::Tracing, String> {
    crate::trace::trace_brute(g, lines, Depth::All)
}

/// [`trace`] down to `depth`, as [`Geometry::trace_to`].
pub fn trace_to(
    g: &Geometry,
    lines: &[crate::trace::Line],
    depth: Depth,
) -> Result<crate::trace::Tracing, String> {
    crate::trace::trace_brute(g, lines, depth)
}

pub use crate::trace::traces_agree;

/// Whether `point`, the label of a point inside a segment labelled `segment`, is the
/// on-surface band next to the segment's daughter that a line at grazing incidence runs
/// through (`tol / sin θ` long; llevant's deliberate semantics): on-surface at some level
/// of the segment's path, that path down to there, and the daughter the segment is in
/// at that level among those involved.
pub fn on_surface_next_to(point: &Label, segment: &Label) -> bool {
    let k = point.path.len();
    point.status == Status::OnSurface
        && segment.path.len() > k
        && segment.path[..k] == point.path[..]
        && point
            .involved
            .iter()
            .any(|c| segment.path[k..].starts_with(c))
}

/// The transform from the world frame to the frame of the volume at the end of `path`.
pub fn path_transform(g: &Geometry, path: &[u32]) -> Affine {
    path.iter().fold(Affine::IDENTITY, |t, &p| {
        g.placements[p as usize].transform.compose(&t)
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::geometry::{Builder, Placement, Volume, VolumeKind};
    use crate::solid::{BoolOp, Solid};

    fn cube(b: &mut Builder, name: &str, h: f64) -> u32 {
        b.add_solid(
            name,
            &Solid::Box {
                dx: h,
                dy: h,
                dz: h,
            },
        )
    }

    fn at(volume: u32, x: f64, many: bool) -> Placement {
        Placement {
            name: format!("p{volume}@{x}"),
            copy_number: 0,
            volume,
            // Mother → daughter: the daughter sits at +x in its mother.
            transform: Affine::translation([-x, 0.0, 0.0]),
            many,
        }
    }

    fn vol(b: &mut Builder, name: &str, solid: Option<u32>, pl: Vec<Placement>) -> u32 {
        let placements = b.add_placements(pl);
        let kind = match solid {
            Some(solid) => VolumeKind::Solid { solid, material: 0 },
            None => VolumeKind::Assembly,
        };
        b.add_volume(Volume {
            name: name.into(),
            kind,
            placements,
        })
    }

    /// A world of half size 10 with: an ONLY cube of half size 1 at x = −5 holding a
    /// smaller cube, two overlapping ONLY cubes at x = 0 and 1, an assembly at x = 5
    /// holding a cube, and two MANY cubes at y = 0 around x = 8.
    fn scene(many_inner: bool) -> Geometry {
        let mut b = Builder::new();
        b.add_material("m");
        let s1 = cube(&mut b, "c1", 1.0);
        let s05 = cube(&mut b, "c05", 0.5);
        let s10 = cube(&mut b, "c10", 10.0);
        let small = vol(&mut b, "small", Some(s05), vec![]);
        let holder = vol(&mut b, "holder", Some(s1), vec![at(small, 0.0, false)]);
        let plain = vol(&mut b, "plain", Some(s1), vec![]);
        let asm = vol(&mut b, "asm", None, vec![at(plain, 0.0, false)]);
        let deep = vol(&mut b, "deep", Some(s1), vec![at(small, 0.5, many_inner)]);
        let world = vol(
            &mut b,
            "world",
            Some(s10),
            vec![
                at(holder, -5.0, false),
                at(plain, 0.0, false),
                at(plain, 1.0, false),
                at(asm, 5.0, false),
                at(plain, 8.0, true),
                at(deep, 8.5, true),
            ],
        );
        b.build(world).unwrap()
    }

    #[test]
    fn hierarchy_rules() {
        let g = scene(false);
        let name = |l: &Label| l.volume(&g).map(|v| g.volumes[v as usize].name.clone());
        // Outside, the world's own material, a nested daughter.
        assert_eq!(locate(&g, [20.0, 0.0, 0.0]).status, Status::Outside);
        assert_eq!(name(&locate(&g, [0.0, 5.0, 0.0])).as_deref(), Some("world"));
        let l = locate(&g, [-5.0, 0.0, 0.0]);
        assert_eq!(name(&l).as_deref(), Some("small"));
        assert_eq!(l.path.len(), 2);
        assert_eq!(
            name(&locate(&g, [-5.8, 0.0, 0.0])).as_deref(),
            Some("holder")
        );
        // Two ONLY cubes overlap on 0 < x < 1.
        let l = locate(&g, [0.5, 0.0, 0.0]);
        assert_eq!(l.status, Status::Overlap);
        let w = g.first_placement(g.world);
        assert_eq!(l.involved, vec![vec![w + 1], vec![w + 2]]);
        // The assembly is a level of the path, transparent.
        let l = locate(&g, [5.0, 0.0, 0.0]);
        assert_eq!((name(&l).as_deref(), l.path.len()), (Some("plain"), 2));
        // On a surface.
        assert_eq!(locate(&g, [-4.0, 0.0, 0.0]).status, Status::OnSurface);
    }

    #[test]
    fn many_rules() {
        let g = scene(false);
        let name = |l: &Label| l.volume(&g).map(|v| g.volumes[v as usize].name.clone());
        // Where only the first MANY cube is (7 < x < 7.5): it.
        assert_eq!(name(&locate(&g, [7.2, 0.0, 0.0])).as_deref(), Some("plain"));
        // Both MANY: the deepest path wins (the second holds a daughter at 8.5 + 0.5).
        assert_eq!(name(&locate(&g, [8.9, 0.0, 0.0])).as_deref(), Some("small"));
        // Both MANY, equal depth: the first defined.
        assert_eq!(name(&locate(&g, [8.2, 0.4, 0.0])).as_deref(), Some("plain"));
    }

    #[test]
    fn assembly_world_bounds_nothing() {
        let mut b = Builder::new();
        b.add_material("m");
        let s = cube(&mut b, "c", 1.0);
        let v = vol(&mut b, "v", Some(s), vec![]);
        let w = vol(
            &mut b,
            "w",
            None,
            vec![at(v, 0.0, false), at(v, 3.0, false)],
        );
        let g = b.build(w).unwrap();
        assert_eq!(locate(&g, [3.0, 0.0, 0.0]).volume(&g), Some(v));
        assert_eq!(locate(&g, [1.5, 0.0, 0.0]).status, Status::Outside);
    }

    #[test]
    fn booleans_and_moved_operands() {
        let mut b = Builder::new();
        b.add_material("m");
        let a = cube(&mut b, "a", 2.0);
        let c = b.add_solid(
            "c",
            &Solid::Box {
                dx: 1.0,
                dy: 1.0,
                dz: 5.0,
            },
        );
        let ta = Affine::IDENTITY;
        // The operand sits at x = +2 in the boolean's frame.
        let tb = Affine::translation([-2.0, 0.0, 0.0]);
        let sub = b.add_solid(
            "sub",
            &Solid::Boolean {
                op: BoolOp::Subtraction,
                a,
                b: c,
                ta,
                tb,
            },
        );
        let uni = b.add_solid(
            "uni",
            &Solid::Boolean {
                op: BoolOp::Union,
                a,
                b: c,
                ta,
                tb,
            },
        );
        let int = b.add_solid(
            "int",
            &Solid::Boolean {
                op: BoolOp::Intersection,
                a,
                b: c,
                ta,
                tb,
            },
        );
        let g = b.build_solids_only();
        let inside = |s, p| g.contains(s, p) == Contains::Inside;
        assert!(inside(sub, [0.0, 0.0, 0.0]) && !inside(sub, [1.5, 0.0, 0.0]));
        assert!(inside(uni, [2.5, 0.0, 4.0]) && !inside(uni, [3.5, 0.0, 0.0]));
        assert!(inside(int, [1.5, 0.0, 1.0]) && !inside(int, [0.0, 0.0, 0.0]));
        // The moved shapes of `c` are shared by the three booleans.
        assert_eq!(g.shapes.len(), 12 + 6);
    }
}
