//! The geometry model (design.md, section 4): shapes, solid programs, logical volumes
//! and their placements, built once and then read-only.
//!
//! [`Builder`] takes solids, volumes and placements from a reader. Each solid is lowered
//! as it is added ([`crate::solid`]); one that cannot be keeps the reason, which only
//! matters where it would decide a point.

use std::collections::HashMap;
use std::ops::Range;

use crate::bbox::Aabb;
use crate::edges::{self, Segment};
use crate::expr::{self, Expr, Tri};
use crate::hull::Hull;
use crate::instance::Instances;
use crate::locate::{GridMode, RebuildStats, Search};
use crate::solid::{self, BoolOp, Solid};
use crate::surface::{Shape, Side};
use crate::transform::Affine;
use crate::vec3::Vec3;

/// Navigation tolerance, mm (llevant's 1e-8 cm; design.md, section 6, to be measured).
pub const TOLERANCE: f64 = 1e-7;

/// A lowered solid.
#[derive(Clone, Debug, serde::Serialize, serde::Deserialize)]
pub struct SolidInfo {
    pub name: String,
    /// Structured solid parameters as built (used by the inspector and live solid edits).
    pub solid: Solid,
    /// Its program in [`Geometry::code`]; empty when unsupported.
    pub code: Range<u32>,
    /// Conservative, in the solid's frame.
    pub bbox: Aabb,
    /// Why it could not be lowered.
    pub unsupported: Option<String>,
    /// What it lies within the convex hull of, in its frame, when known
    /// ([`crate::hull`]): its box in any frame without bounding its program.
    pub hull: Option<Hull>,
    /// Segments on its edges and surfaces, in its frame ([`crate::edges`]), not yet
    /// clipped to it: the check's second pass.
    pub edges: Vec<Segment>,
}

#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
pub enum VolumeKind {
    /// A solid (index in [`Geometry::solids`]) filled with a material (index in
    /// [`Geometry::materials`]).
    Solid { solid: u32, material: u32 },
    /// No solid: the union of its daughters, transparent (design.md, section 4).
    Assembly,
}

#[derive(Clone, Debug, serde::Serialize, serde::Deserialize)]
pub struct Volume {
    pub name: String,
    pub kind: VolumeKind,
    /// Its daughters in [`Geometry::placements`], in definition order. Volumes that are
    /// copies of one another (division cells) share the same range.
    pub placements: Range<u32>,
}

#[derive(Clone, Debug, serde::Serialize, serde::Deserialize)]
pub struct Placement {
    pub name: String,
    pub copy_number: i64,
    /// Index in [`Geometry::volumes`].
    pub volume: u32,
    /// Mother → daughter.
    pub transform: Affine,
    /// ROOT's `AddNodeOverlap` (design.md, section 6).
    pub many: bool,
}

/// Where a shape comes from: the `face`-th surface the lowering of solid `solid` made
/// (design.md, section 5). A shape moved into a boolean or a transformed solid keeps
/// its origin, so a surface names the primitive solid it bounds.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, serde::Serialize, serde::Deserialize)]
pub struct Face {
    pub solid: u32,
    pub face: u32,
}

#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct Material {
    pub name: String,
    /// g/cm3; `None` when the input does not give it (a NIST name GDML only refers to).
    pub density: Option<f64>,
    /// What it is made of, flattened by the readers (design.md, section 4): element mass
    /// fractions `(Z, fraction)`, by ascending Z, summing to 1. Empty when the input does
    /// not say (a NIST name, a density alone).
    pub elements: Vec<(u32, f64)>,
}

#[derive(Clone, Debug, serde::Serialize, serde::Deserialize)]
pub struct Geometry {
    pub shapes: Vec<Shape>,
    /// The origin of each shape, by shape index.
    pub faces: Vec<Face>,
    pub code: Vec<u32>,
    pub solids: Vec<SolidInfo>,
    pub volumes: Vec<Volume>,
    pub placements: Vec<Placement>,
    pub materials: Vec<Material>,
    /// Index in [`Geometry::volumes`]: a volume, or an assembly (then nothing bounds the
    /// geometry but its daughters).
    pub world: u32,
    pub tolerance: f64,
    /// The levels fast `locate` searches ([`crate::locate`]).
    pub(crate) search: Search,
    /// Instance ids, numbered on first use (not saved).
    #[serde(skip)]
    pub(crate) ids: std::sync::OnceLock<Instances>,
}

/// What a solid's program says about a point.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Contains {
    Inside,
    Outside,
    /// Within the tolerance of a surface that decides it.
    Surface,
    /// The solid could not be lowered and its box holds the point.
    Unsupported,
}

impl Geometry {
    /// Whether solid `s` holds `q`, given in the solid's frame.
    #[inline]
    pub fn contains(&self, s: u32, q: Vec3) -> Contains {
        let info = &self.solids[s as usize];
        if !info.bbox.contains(q) {
            return Contains::Outside;
        }
        if info.unsupported.is_some() {
            return Contains::Unsupported;
        }
        let code = &self.code[info.code.start as usize..info.code.end as usize];
        let tol = self.tolerance;
        match expr::eval(code, q, None, &mut |i, want_pos| match (
            self.shapes[i as usize].side(q, tol),
            want_pos,
        ) {
            (Side::On, _) => Tri::Unknown,
            (Side::Pos, true) | (Side::Neg, false) => Tri::True,
            _ => Tri::False,
        }) {
            Tri::True => Contains::Inside,
            Tri::False => Contains::Outside,
            Tri::Unknown => Contains::Surface,
        }
    }

    /// The instance numbering ([`crate::instance`]), made on first use (milliseconds).
    pub fn instance_ids(&self) -> &Instances {
        self.ids.get_or_init(|| Instances::new(self))
    }

    /// The id of the instance holding a point labelled `l`, for [`Status::Inside`].
    ///
    /// [`Status::Inside`]: crate::reference::Status::Inside
    pub fn instance_of(&self, l: &crate::reference::Label) -> Option<u64> {
        l.volume(self)?;
        self.instance_ids().of_path(self, &l.path)
    }

    /// The levels fast `locate` searches.
    pub fn search(&self) -> &Search {
        &self.search
    }

    /// Build the levels again, with octrees as `mode` says (built with
    /// [`GridMode::Auto`]).
    pub fn set_grid_mode(&mut self, mode: GridMode) {
        self.search = Search::build(self, mode);
    }

    /// Incrementally rebuild the search structures against `prev`, reusing unchanged
    /// levels' BVHs and octrees while producing a [`Search`] byte-identical to
    /// [`Search::build`].
    pub fn rebuild_search(&mut self, prev: &Geometry, mode: GridMode) -> RebuildStats {
        let (search, stats) = Search::rebuild(self, prev, mode);
        self.search = search;
        stats
    }

    pub fn placements_of(&self, v: u32) -> &[Placement] {
        let r = &self.volumes[v as usize].placements;
        &self.placements[r.start as usize..r.end as usize]
    }

    /// The first placement index of volume `v`'s daughters.
    pub fn first_placement(&self, v: u32) -> u32 {
        self.volumes[v as usize].placements.start
    }

    /// Return the placement chain inside `mother`'s level ending at `target_placement`
    /// (length 1 for direct daughters, > 1 when inside an assembly).
    pub fn entry_chain(&self, mother: u32, target_placement: u32) -> Option<Vec<u32>> {
        let li = self.search.level_index(mother)?;
        let lvl = &self.search.levels[li as usize];
        for e in &lvl.entries {
            let chain = lvl.chain(e);
            if chain.last() == Some(&target_placement) {
                return Some(chain.to_vec());
            }
        }
        None
    }

    /// How many physical instances of logical volume `v` exist below the world.
    pub fn instance_count(&self, v: u32) -> u64 {
        self.instance_ids()
            .of_volume(v)
            .map_or(0, |r| r.end - r.start)
    }

    /// How many physical instances are affected by editing placement `p` (accounts for
    /// both repeated mothers and division cells sharing a placement range).
    pub fn placement_instance_count(&self, p: u32) -> u64 {
        let mut total = 0u64;
        for (v, vol) in self.volumes.iter().enumerate() {
            if vol.placements.start <= p && p < vol.placements.end {
                total = total.saturating_add(self.instance_count(v as u32));
            }
        }
        total
    }

    /// How many logical volumes directly reference `solid` (or a Boolean/Transformed
    /// solid depending on it), and how many total physical instances those volumes have.
    pub fn solid_usage(&self, solid: u32) -> (usize, u64) {
        let mut affected = vec![false; self.solids.len()];
        if (solid as usize) < affected.len() {
            affected[solid as usize] = true;
        }
        for i in 0..self.solids.len() {
            if affected[i] {
                continue;
            }
            let dep = match self.solids[i].solid {
                Solid::Transformed { solid: s, .. } => affected[s as usize],
                Solid::Boolean { a, b, .. } => affected[a as usize] || affected[b as usize],
                Solid::MultiUnion(ref nodes) => nodes.iter().any(|&(s, _)| affected[s as usize]),
                _ => false,
            };
            if dep {
                affected[i] = true;
            }
        }
        let mut vols = 0usize;
        let mut insts = 0u64;
        for (v, vol) in self.volumes.iter().enumerate() {
            if let VolumeKind::Solid { solid: s, .. } = vol.kind
                && affected[s as usize]
            {
                vols += 1;
                insts = insts.saturating_add(self.instance_count(v as u32));
            }
        }
        (vols, insts)
    }
}

/// Builds a [`Geometry`]. Solids, volumes and materials are numbered in the order they
/// are added.
#[derive(Default)]
pub struct Builder {
    shapes: Vec<Shape>,
    faces: Vec<Face>,
    code: Vec<u32>,
    solids: Vec<SolidInfo>,
    /// Each solid's expression in its own frame, `None` when unsupported.
    exprs: Vec<Option<Expr>>,
    /// Moved copies of shapes: (shape, transform bits) → shape.
    moved: HashMap<(u32, [u64; 12]), u32>,
    volumes: Vec<Volume>,
    placements: Vec<Placement>,
    materials: Vec<Material>,
}

fn key(t: &Affine) -> [u64; 12] {
    let mut k = [0u64; 12];
    for i in 0..3 {
        for j in 0..3 {
            k[3 * i + j] = t.lin()[i][j].to_bits();
        }
        k[9 + i] = t.disp()[i].to_bits();
    }
    k
}

impl Builder {
    pub fn new() -> Builder {
        Builder::default()
    }

    /// Add a solid; [`Solid::Transformed`] and [`Solid::Boolean`] refer to solids added
    /// before. Returns its index. A solid that cannot be lowered is kept, with the
    /// reason ([`SolidInfo::unsupported`]).
    pub fn add_solid(&mut self, name: impl Into<String>, s: &Solid) -> u32 {
        let id = self.solids.len() as u32;
        let lowered = self.lower(s);
        // Shapes the lowering made (moved copies already have their origin).
        let first = self.faces.len() as u32;
        for i in first..self.shapes.len() as u32 {
            self.faces.push(Face {
                solid: id,
                face: i - first,
            });
        }
        let (expr, bbox) = match lowered {
            Ok(v) => v,
            Err(e) => {
                let bbox = self.bbox(s);
                self.push_solid(name.into(), s.clone(), None, bbox, Some(e));
                return (self.solids.len() - 1) as u32;
            }
        };
        let start = self.code.len() as u32;
        let res = expr::lower(&expr, &mut self.code);
        let end = self.code.len() as u32;
        match res {
            Ok(()) => {
                self.push_solid(name.into(), s.clone(), Some((expr, start..end)), bbox, None);
                let hull = self.hull(s);
                let edges = self.edges(s);
                let last = self.solids.last_mut().expect("just pushed");
                last.hull = hull;
                last.edges = edges;
            }
            Err(e) => {
                self.code.truncate(start as usize);
                self.push_solid(name.into(), s.clone(), None, bbox, Some(e));
            }
        }
        (self.solids.len() - 1) as u32
    }

    fn push_solid(
        &mut self,
        name: String,
        solid: Solid,
        lowered: Option<(Expr, Range<u32>)>,
        bbox: Aabb,
        unsupported: Option<String>,
    ) {
        let (expr, code) = match lowered {
            Some((e, c)) => (Some(e), c),
            None => (None, 0..0),
        };
        self.exprs.push(expr);
        self.solids.push(SolidInfo {
            name,
            solid,
            code,
            bbox,
            unsupported,
            hull: None,
            edges: Vec::new(),
        });
    }

    /// A lowered solid's hull: from its parameters, or from its operands'.
    fn hull(&self, s: &Solid) -> Option<Hull> {
        let of = |i: u32, t: &Affine| self.solids[i as usize].hull.as_ref()?.moved(t);
        match s {
            Solid::Transformed { solid, transform } => of(*solid, transform),
            Solid::Boolean { op, a, b, ta, tb } => match op {
                BoolOp::Union => Some(of(*a, ta)?.with(&of(*b, tb)?)),
                BoolOp::Subtraction => of(*a, ta),
                BoolOp::Intersection => of(*a, ta).or_else(|| of(*b, tb)),
            },
            Solid::MultiUnion(nodes) => {
                let mut iter = nodes.iter();
                let (first_s, first_t) = iter.next()?;
                let mut h = of(*first_s, first_t)?;
                for (s, t) in iter {
                    h = h.with(&of(*s, t)?);
                }
                Some(h)
            }
            _ => Hull::of(s),
        }
    }

    /// A lowered solid's segments: from its parameters, or its operands' carried over.
    fn edges(&self, s: &Solid) -> Vec<Segment> {
        let of = |i: u32, t: &Affine| edges::moved(&self.solids[i as usize].edges, t);
        match s {
            Solid::Transformed { solid, transform } => of(*solid, transform),
            Solid::Boolean { a, b, ta, tb, .. } => {
                let mut e = of(*a, ta);
                e.extend(of(*b, tb));
                e
            }
            Solid::MultiUnion(nodes) => {
                let mut e = Vec::new();
                for (s, t) in nodes {
                    e.extend(of(*s, t));
                }
                e
            }
            _ => edges::of(s).unwrap_or_default(),
        }
    }

    /// A solid of an earlier index, checked.
    fn earlier(&self, i: u32) -> Result<&Expr, String> {
        match self.exprs.get(i as usize) {
            None => Err(format!("solid {i} is not defined yet")),
            Some(None) => Err(format!(
                "operand {} is unsupported: {}",
                self.solids[i as usize].name,
                self.solids[i as usize].unsupported.as_deref().unwrap_or("")
            )),
            Some(Some(e)) => Ok(e),
        }
    }

    fn lower(&mut self, s: &Solid) -> Result<(Expr, Aabb), String> {
        match s {
            Solid::Transformed { solid, transform } => {
                let e = self.earlier(*solid)?.clone();
                let e = self.moved(&e, transform)?;
                let b = self.solids[*solid as usize]
                    .bbox
                    .transformed(&transform.inverse());
                Ok((e, b))
            }
            Solid::Boolean { op, a, b, ta, tb } => {
                let ea = self.earlier(*a)?.clone();
                let eb = self.earlier(*b)?.clone();
                let ea = self.moved(&ea, ta)?;
                let eb = self.moved(&eb, tb)?;
                let ba = self.solids[*a as usize].bbox.transformed(&ta.inverse());
                let bb = self.solids[*b as usize].bbox.transformed(&tb.inverse());
                Ok(match op {
                    BoolOp::Union => (Expr::Or(vec![ea, eb]), ba.union(&bb)),
                    BoolOp::Intersection => {
                        let e = Expr::And(vec![ea, eb]);
                        let mut b = ba.intersect(&bb);
                        if !(b.lo.iter().all(|x| x.is_finite())
                            && b.hi.iter().all(|x| x.is_finite()))
                        {
                            let mut code = Vec::new();
                            if expr::lower(&e, &mut code).is_ok() {
                                b = crate::bbox::Bounder::new(&self.shapes).bound(&code, b);
                            }
                        }
                        (e, b)
                    }
                    BoolOp::Subtraction => (Expr::And(vec![ea, eb.not()]), ba),
                })
            }
            Solid::MultiUnion(nodes) => {
                if nodes.is_empty() {
                    return Err("multiUnion has no nodes".into());
                }
                let mut kids = Vec::with_capacity(nodes.len());
                let mut bbox: Option<Aabb> = None;
                for (child, t) in nodes {
                    let e = self.earlier(*child)?.clone();
                    let e = self.moved(&e, t)?;
                    kids.push(e);
                    let b = self.solids[*child as usize].bbox.transformed(&t.inverse());
                    bbox = Some(match bbox {
                        Some(acc) => acc.union(&b),
                        None => b,
                    });
                }
                Ok((Expr::Or(kids), bbox.unwrap()))
            }
            _ => {
                let e = solid::lower(s, &mut self.shapes)?;
                Ok((e, solid::bbox(s)))
            }
        }
    }

    fn bbox(&self, s: &Solid) -> Aabb {
        match s {
            Solid::Transformed { solid, transform } => self
                .solids
                .get(*solid as usize)
                .map_or(Aabb::INFINITE, |i| i.bbox.transformed(&transform.inverse())),
            Solid::Boolean { a, ta, .. } => self
                .solids
                .get(*a as usize)
                .map_or(Aabb::INFINITE, |i| i.bbox.transformed(&ta.inverse())),
            Solid::MultiUnion(nodes) => {
                let mut b: Option<Aabb> = None;
                for (child, t) in nodes {
                    let cb = self
                        .solids
                        .get(*child as usize)
                        .map_or(Aabb::INFINITE, |i| i.bbox.transformed(&t.inverse()));
                    b = Some(match b {
                        Some(acc) => acc.union(&cb),
                        None => cb,
                    });
                }
                b.unwrap_or(Aabb::INFINITE)
            }
            _ => solid::bbox(s),
        }
    }

    /// `e`, written in the frame `t` maps from (t: this frame → e's frame).
    fn moved(&mut self, e: &Expr, t: &Affine) -> Result<Expr, String> {
        if *t == Affine::IDENTITY {
            return Ok(e.clone());
        }
        let k = key(t);
        self.move_with(e, t, &k)
    }

    fn move_with(&mut self, e: &Expr, t: &Affine, k: &[u64; 12]) -> Result<Expr, String> {
        Ok(match e {
            Expr::Leaf { shape, pos } => {
                let shape = match self.moved.get(&(*shape, *k)) {
                    Some(&s) => s,
                    None => {
                        let sh = self.shapes[*shape as usize]
                            .to_parent(t)
                            .ok_or("a torus under a scaling transform")?;
                        self.shapes.push(sh);
                        self.faces.push(self.faces[*shape as usize]);
                        let s = (self.shapes.len() - 1) as u32;
                        self.moved.insert((*shape, *k), s);
                        s
                    }
                };
                Expr::Leaf { shape, pos: *pos }
            }
            Expr::Not(x) => Expr::Not(Box::new(self.move_with(x, t, k)?)),
            Expr::And(v) => Expr::And(
                v.iter()
                    .map(|x| self.move_with(x, t, k))
                    .collect::<Result<_, _>>()?,
            ),
            Expr::Or(v) => Expr::Or(
                v.iter()
                    .map(|x| self.move_with(x, t, k))
                    .collect::<Result<_, _>>()?,
            ),
        })
    }

    /// Set material `m`'s density (g/cm3).
    pub fn set_density(&mut self, m: u32, density: Option<f64>) {
        self.materials[m as usize].density = density;
    }

    /// Set material `m`'s composition from element masses `(Z, mass)` in any order and
    /// scale: merged by Z and normalised. Empty (unknown) when no mass is positive and
    /// finite, or a Z is out of 1..=118.
    pub fn set_elements(&mut self, m: u32, masses: impl IntoIterator<Item = (u32, f64)>) {
        self.materials[m as usize].elements = element_fractions(masses);
    }

    pub fn add_material(&mut self, name: impl Into<String>) -> u32 {
        self.materials.push(Material {
            name: name.into(),
            density: None,
            elements: Vec::new(),
        });
        (self.materials.len() - 1) as u32
    }

    /// Add placements as one volume's daughters; returns their range, for
    /// [`Builder::add_volume`].
    pub fn add_placements(&mut self, p: impl IntoIterator<Item = Placement>) -> Range<u32> {
        let start = self.placements.len() as u32;
        self.placements.extend(p);
        start..self.placements.len() as u32
    }

    pub fn add_volume(&mut self, v: Volume) -> u32 {
        self.volumes.push(v);
        (self.volumes.len() - 1) as u32
    }

    /// Set a volume's daughters (for readers that add volumes before their daughters).
    pub fn set_placements(&mut self, v: u32, r: Range<u32>) {
        self.volumes[v as usize].placements = r;
    }

    pub fn volume_count(&self) -> u32 {
        self.volumes.len() as u32
    }

    pub fn solid(&self, s: u32) -> &SolidInfo {
        &self.solids[s as usize]
    }

    /// A geometry of the solids alone, for tests: one material and one volume.
    #[cfg(test)]
    pub(crate) fn build_solids_only(mut self) -> Geometry {
        self.add_material("m");
        let v = self.add_volume(Volume {
            name: "w".into(),
            kind: VolumeKind::Solid {
                solid: 0,
                material: 0,
            },
            placements: 0..0,
        });
        self.build(v).unwrap()
    }

    /// Check the references and finish.
    pub fn build(self, world: u32) -> Result<Geometry, String> {
        let mut g = self.finish(world)?;
        g.search = Search::build(&g, GridMode::Auto);
        Ok(g)
    }

    /// Check the references and finish, rebuilding search structures incrementally
    /// against `prev` so unchanged volumes reuse their BVHs and octrees while staying
    /// byte-identical to [`Builder::build`] (design.md §8.4).
    pub fn build_against(self, world: u32, prev: &Geometry) -> Result<(Geometry, RebuildStats), String> {
        let mut g = self.finish(world)?;
        let stats = g.rebuild_search(prev, GridMode::Auto);
        Ok((g, stats))
    }

    fn finish(self, world: u32) -> Result<Geometry, String> {
        let nv = self.volumes.len() as u32;
        if world >= nv {
            return Err(format!("world volume {world} does not exist"));
        }
        for v in &self.volumes {
            if v.placements.end as usize > self.placements.len() {
                return Err(format!("volume {}: placements out of range", v.name));
            }
            if let VolumeKind::Solid { solid, material } = v.kind
                && (solid as usize >= self.solids.len()
                    || material as usize >= self.materials.len())
            {
                return Err(format!("volume {}: solid or material out of range", v.name));
            }
        }
        if let Some(p) = self.placements.iter().find(|p| p.volume >= nv) {
            return Err(format!("placement {}: volume out of range", p.name));
        }
        Ok(Geometry {
            shapes: self.shapes,
            faces: self.faces,
            code: self.code,
            solids: self.solids,
            volumes: self.volumes,
            placements: self.placements,
            materials: self.materials,
            world,
            tolerance: TOLERANCE,
            search: Search::default(),
            ids: Default::default(),
        })
    }
}

/// Element masses `(Z, mass)` merged by Z, normalised to sum to 1, by ascending Z; empty
/// when they cannot be: no positive finite mass, a negative or non-finite one, or a Z out
/// of 1..=118 (see [`Builder::set_elements`]).
pub fn element_fractions(masses: impl IntoIterator<Item = (u32, f64)>) -> Vec<(u32, f64)> {
    let mut v: Vec<(u32, f64)> = Vec::new();
    for (z, w) in masses {
        if !(1..=118).contains(&z) || !w.is_finite() || w < 0.0 {
            return Vec::new();
        }
        if w > 0.0 {
            v.push((z, w));
        }
    }
    v.sort_by_key(|e| e.0);
    v.dedup_by(|b, a| {
        let same = a.0 == b.0;
        if same {
            a.1 += b.1;
        }
        same
    });
    let total: f64 = v.iter().map(|e| e.1).sum();
    if !(total > 0.0 && total.is_finite()) {
        return Vec::new();
    }
    for e in &mut v {
        e.1 /= total;
    }
    v
}
