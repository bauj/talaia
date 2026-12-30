//! The GDML reader (design.md, section 3.1), ported from SHAPER's
//! `ExchangePlugin_GDMLReader` and extended with expressions and source spans.
//!
//! Rules kept from SHAPER, checked against ROOT there:
//! - a reference names the latest definition read before it, and a name defined twice
//!   gets a unique `<name>_<i>`; definitions that differ give a notice;
//! - a `position`'s own `unit` applies, never the enclosing element's;
//! - a `physvol` scale can only mirror (±1 per axis);
//! - an `assembly` has no solid and no material, and cannot be the world.
//!
//! Added: CLHEP expressions and `<define>` constants, variables, quantities and
//! expressions ([`crate::eval`]); every unit CLHEP knows; byte spans of every element and
//! value. Elements read and ignored give a notice, and anything unknown is an error.

use std::collections::{HashMap, HashSet};
use std::fmt;
use std::path::Path;

use talaia::Vec3;

use crate::eval::{Dim, Scope, unit};
use crate::model::{
    Axis, BoolOp, Boolean, Component, Composition, Division, Document, Element as GdmlElement,
    ElementKind, Isotope, Material, MultiUnionNode, Notice, Physvol, Placement, RzPoint, Section,
    Shape, Solid, Span, Src, State, Vertex2, Volume, VolumeKind, ZPlane,
};
use crate::xml::{self, Element};

/// Why a file could not be read, and where.
#[derive(Clone, Debug, PartialEq)]
pub struct ReadError {
    pub message: String,
    /// Byte offset, and the matching 1-based line and column (0 when not from the file).
    pub offset: usize,
    pub line: usize,
    pub column: usize,
}

impl fmt::Display for ReadError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        if self.line > 0 {
            write!(
                f,
                "line {}, column {}: {}",
                self.line, self.column, self.message
            )
        } else {
            f.write_str(&self.message)
        }
    }
}

impl std::error::Error for ReadError {}

/// Reads a GDML file.
pub fn read_file(path: &Path) -> Result<Document, ReadError> {
    let src = std::fs::read_to_string(path).map_err(|e| ReadError {
        message: format!("{}: {e}", path.display()),
        offset: 0,
        line: 0,
        column: 0,
    })?;
    read_str(&src)
}

/// Reads GDML from a string. Spans in the result are byte offsets into `src`.
pub fn read_str(src: &str) -> Result<Document, ReadError> {
    let located = |message: String, offset: usize| {
        let (line, column) = xml::line_col(src, offset);
        ReadError {
            message,
            offset,
            line,
            column,
        }
    };
    let root = xml::parse(src).map_err(|e| located(e.message, e.offset))?;
    read_root(&root).map_err(|e| located(e.message, e.at))
}

/// An error at a byte offset.
struct E {
    message: String,
    at: usize,
}

fn err<T>(at: usize, message: impl Into<String>) -> Result<T, E> {
    Err(E {
        message: message.into(),
        at,
    })
}

/// How an element is named in messages: `<tube name='T'>`.
fn label(el: &Element) -> String {
    match el.value("name") {
        Some(n) => format!("<{} name='{n}'>", el.name),
        None => format!("<{}>", el.name),
    }
}

fn src_of(el: &Element) -> Src {
    Src {
        span: el.span.clone(),
        attrs: el
            .attrs
            .iter()
            .map(|a| (crate::model::attr_name(a.name), a.span.clone()))
            .collect(),
    }
}

// ---------------------------------------------------------------------------------------
// Names

/// The definitions of one kind (solids or volumes) by name in the file.
#[derive(Default)]
struct Names {
    used: HashSet<String>,
    /// File name → (offset of the definition, index), in file order.
    defs: HashMap<String, Vec<(usize, usize)>>,
}

impl Names {
    /// A new definition of `file_name`, complete at offset `at` (the end of its element, so
    /// that references inside it name an earlier definition); returns its unique name.
    fn declare(&mut self, file_name: &str, at: usize, index: usize) -> String {
        let mut unique = file_name.to_string();
        let mut i = 2;
        while !self.used.insert(unique.clone()) {
            unique = format!("{file_name}_{i}");
            i += 1;
        }
        self.defs
            .entry(file_name.to_string())
            .or_default()
            .push((at, index));
        unique
    }

    /// The definition a reference at `at` names: the latest one before it, as in ROOT;
    /// failing that, the first one after it.
    fn resolve(&self, file_name: &str, at: usize) -> Option<usize> {
        let defs = self.defs.get(file_name)?;
        defs.iter()
            .rev()
            .find(|d| d.0 < at)
            .or_else(|| defs.first())
            .map(|d| d.1)
    }

    /// The latest definition ending before `at`, only: materials are read in order, as
    /// Geant4 and ROOT read them.
    fn resolve_before(&self, file_name: &str, at: usize) -> Option<usize> {
        self.defs
            .get(file_name)?
            .iter()
            .rev()
            .find(|d| d.0 < at)
            .map(|d| d.1)
    }

    /// Names defined more than once, with their indices.
    fn repeated(&self) -> Vec<(&str, Vec<usize>)> {
        let mut out: Vec<_> = self
            .defs
            .iter()
            .filter(|(_, d)| d.len() > 1)
            .map(|(n, d)| (n.as_str(), d.iter().map(|x| x.1).collect()))
            .collect();
        out.sort();
        out
    }
}

/// Children of `<solids>` that are read and ignored.
fn ignored_in_solids(tag: &str) -> bool {
    matches!(tag, "opticalsurface")
}

/// The first two sides of a closed polygon that cross, numbered from 0 (side i joins
/// vertices i and i + 1). Sides sharing a vertex do not count, nor sides only touching.
fn crossing(v: &[[f64; 2]]) -> Option<(usize, usize)> {
    let n = v.len();
    let p = |i: usize| v[i % n];
    let orient = |a: [f64; 2], b: [f64; 2], c: [f64; 2]| {
        ((b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])).signum()
    };
    for i in 0..n {
        for j in i + 2..n {
            if i == 0 && j == n - 1 {
                continue;
            }
            let (a, b, c, d) = (p(i), p(i + 1), p(j), p(j + 1));
            let (o1, o2) = (orient(a, b, c), orient(a, b, d));
            let (o3, o4) = (orient(c, d, a), orient(c, d, b));
            if o1 * o2 < 0.0 && o3 * o4 < 0.0 {
                return Some((i, j));
            }
        }
    }
    None
}

// ---------------------------------------------------------------------------------------
// The reader

struct Reader {
    scope: Scope,
    positions: HashMap<String, (Vec3, Src)>,
    rotations: HashMap<String, (Vec3, Src)>,
    scales: HashMap<String, (Vec3, Src)>,
    solid_names: Names,
    volume_names: Names,
    isotope_names: Names,
    element_names: Names,
    material_names: Names,
    /// Unique material names from pass 1, for `materialref`s read before `<materials>`.
    material_unique: Vec<String>,
    solids: Vec<Solid>,
    volumes: Vec<Volume>,
    isotopes: Vec<Isotope>,
    elements: Vec<GdmlElement>,
    materials: Vec<Material>,
    notices: Vec<Notice>,
}

fn read_root(root: &Element) -> Result<Document, E> {
    if root.name != "gdml" {
        return err(
            root.span.start,
            format!("the root element is <{}>, not <gdml>", root.name),
        );
    }
    let mut r = Reader {
        scope: Scope::new(),
        positions: HashMap::new(),
        rotations: HashMap::new(),
        scales: HashMap::new(),
        solid_names: Names::default(),
        volume_names: Names::default(),
        isotope_names: Names::default(),
        element_names: Names::default(),
        material_names: Names::default(),
        material_unique: Vec::new(),
        solids: Vec::new(),
        volumes: Vec::new(),
        isotopes: Vec::new(),
        elements: Vec::new(),
        materials: Vec::new(),
        notices: Vec::new(),
    };

    // Pass 1: declare every solid and volume, so that references resolve by position in
    // the file whatever the order.
    let (mut ns, mut nv) = (0, 0);
    let mut solid_unique = Vec::new();
    let mut volume_unique = Vec::new();
    let mut isotope_unique = Vec::new();
    let mut element_unique = Vec::new();
    for top in &root.children {
        match top.name {
            "materials" => {
                for el in &top.children {
                    let (names, unique) = match el.name {
                        "isotope" => (&mut r.isotope_names, &mut isotope_unique),
                        "element" => (&mut r.element_names, &mut element_unique),
                        "material" => (&mut r.material_names, &mut r.material_unique),
                        _ => continue,
                    };
                    let name = required_name(el)?;
                    let index = unique.len();
                    unique.push(names.declare(name, el.span.end, index));
                }
            }
            "solids" => {
                for el in top.children.iter().filter(|c| !ignored_in_solids(c.name)) {
                    let name = required_name(el)?;
                    solid_unique.push(r.solid_names.declare(name, el.span.end, ns));
                    ns += 1;
                }
            }
            "structure" => {
                for el in &top.children {
                    if el.name == "volume" || el.name == "assembly" {
                        let name = required_name(el)?;
                        volume_unique.push(r.volume_names.declare(name, el.span.end, nv));
                        nv += 1;
                    }
                }
            }
            _ => {}
        }
    }

    // Pass 2, in file order: a `<define>` value is the latest one read so far.
    let mut world_ref: Option<&Element> = None;
    for top in &root.children {
        match top.name {
            "define" => r.defines(top)?,
            "materials" => {
                for el in &top.children {
                    match el.name {
                        "isotope" => {
                            let mut i = r.isotope(el)?;
                            i.name = isotope_unique[r.isotopes.len()].clone();
                            r.isotopes.push(i);
                        }
                        "element" => {
                            let mut e = r.element(el)?;
                            e.name = element_unique[r.elements.len()].clone();
                            r.elements.push(e);
                        }
                        "material" => {
                            let mut m = r.material(el)?;
                            m.name = r.material_unique[r.materials.len()].clone();
                            r.materials.push(m);
                        }
                        _ => {
                            return err(
                                el.span.start,
                                format!("unsupported <materials> element {}", label(el)),
                            );
                        }
                    }
                }
            }
            "solids" => {
                for el in &top.children {
                    if ignored_in_solids(el.name) {
                        r.notice(el, format!("{} is read and ignored", label(el)));
                        continue;
                    }
                    let shape = r.shape(el)?;
                    let name = solid_unique[r.solids.len()].clone();
                    r.solids.push(Solid {
                        name,
                        file_name: required_name(el)?.to_string(),
                        shape,
                        src: src_of(el),
                    });
                }
            }
            "structure" => {
                for el in &top.children {
                    match el.name {
                        "volume" | "assembly" => {
                            let mut v = r.volume(el)?;
                            v.name = volume_unique[r.volumes.len()].clone();
                            r.volumes.push(v);
                        }
                        "skinsurface" | "bordersurface" => {
                            r.notice(el, format!("{} is read and ignored", label(el)));
                        }
                        _ => {
                            return err(
                                el.span.start,
                                format!("unsupported <structure> element {}", label(el)),
                            );
                        }
                    }
                }
            }
            "setup" => {
                if world_ref.is_some() {
                    r.notice(
                        top,
                        format!("{}: only the first <setup> is used", label(top)),
                    );
                    continue;
                }
                world_ref = Some(top.child("world").ok_or(E {
                    message: format!("{} has no <world>", label(top)),
                    at: top.span.start,
                })?);
            }
            "userinfo" => r.notice(top, "<userinfo> is read and ignored"),
            _ => {
                return err(
                    top.span.start,
                    format!("unsupported element {} in <gdml>", label(top)),
                );
            }
        }
    }

    let world_el = world_ref.ok_or(E {
        message: "no <setup><world ref=...>".into(),
        at: root.span.start,
    })?;
    let world_name = attr_ref(world_el)?;
    let world = r.volume_names.resolve(world_name, usize::MAX).ok_or(E {
        message: format!("<world ref='{world_name}'> names no volume"),
        at: world_el.span.start,
    })?;
    // ROOT takes an assembly as its top volume; Geant4 refuses it (design.md, section 6).
    if r.volumes[world].kind == VolumeKind::Assembly {
        r.notice(
            world_el,
            format!(
                "<world ref='{world_name}'> is an <assembly>: read as ROOT does, with no \
                 world solid (outside every daughter is outside the geometry); Geant4 \
                 refuses it"
            ),
        );
    }
    r.check_cycles()?;
    r.check_divisions()?;
    r.repeated_names();
    Ok(Document {
        solids: r.solids,
        volumes: r.volumes,
        isotopes: r.isotopes,
        elements: r.elements,
        materials: r.materials,
        world,
        notices: r.notices,
    })
}

fn required_name<'a>(el: &'a Element) -> Result<&'a str, E> {
    match el.value("name") {
        Some(n) if !n.is_empty() => Ok(n),
        _ => err(el.span.start, format!("<{}> has no name", el.name)),
    }
}

fn attr_ref<'a>(el: &'a Element) -> Result<&'a str, E> {
    match el.value("ref") {
        Some(n) if !n.is_empty() => Ok(n),
        _ => err(el.span.start, format!("<{}> has no ref", el.name)),
    }
}

impl Reader {
    fn notice(&mut self, el: &Element, message: impl Into<String>) {
        self.notices.push(Notice {
            message: message.into(),
            span: el.span.clone(),
        });
    }

    // -- values ------------------------------------------------------------------------

    /// Attribute `name` evaluated and multiplied by `unit`, or `None` when absent.
    fn num(&self, el: &Element, name: &str, unit: f64) -> Result<Option<f64>, E> {
        let Some(a) = el.attr(name) else {
            return Ok(None);
        };
        match self.scope.eval(&a.value) {
            Ok(v) => Ok(Some(v * unit)),
            Err(e) => err(
                a.span.start,
                format!("{} {name}=\"{}\": {e}", label(el), a.value),
            ),
        }
    }

    fn num_or(&self, el: &Element, name: &str, default: f64, unit: f64) -> Result<f64, E> {
        Ok(self.num(el, name, unit)?.unwrap_or(default))
    }

    fn req(&self, el: &Element, name: &str, unit: f64) -> Result<f64, E> {
        self.num(el, name, unit)?.ok_or_else(|| E {
            message: format!("{} has no {name}", label(el)),
            at: el.span.start,
        })
    }

    /// Attribute `name`, required, a whole number ≥ 1.
    fn count(&self, el: &Element, name: &str) -> Result<u32, E> {
        let v = self.req(el, name, 1.0)?;
        if v.fract() != 0.0 || !(1.0..=u32::MAX as f64).contains(&v) {
            return err(
                el.span.start,
                format!("{} {name} {v} is not a whole number ≥ 1", label(el)),
            );
        }
        Ok(v as u32)
    }

    /// The unit attribute `attr` (`lunit`, `aunit`, `unit`) of the given kind.
    fn unit(&self, el: &Element, attr: &str, dim: Dim, default: &str) -> Result<f64, E> {
        let (name, at) = match el.attr(attr) {
            Some(a) => (&*a.value, a.span.start),
            None => (default, el.span.start),
        };
        unit(name.trim(), dim).map_err(|e| E {
            message: format!("{} {attr}: {e}", label(el)),
            at,
        })
    }

    /// x, y, z of a `position`, `rotation` or `scale` element.
    fn xyz(&self, el: &Element, default: f64, u: f64) -> Result<Vec3, E> {
        Ok([
            self.num_or(el, "x", default, u)?,
            self.num_or(el, "y", default, u)?,
            self.num_or(el, "z", default, u)?,
        ])
    }

    fn position(&self, el: &Element) -> Result<Vec3, E> {
        let u = self.unit(el, "unit", Dim::Length, "mm")?;
        self.xyz(el, 0.0, u)
    }

    fn rotation(&self, el: &Element) -> Result<Vec3, E> {
        let u = self.unit(el, "unit", Dim::Angle, "rad")?;
        self.xyz(el, 0.0, u)
    }

    // -- define ------------------------------------------------------------------------

    fn defines(&mut self, define: &Element) -> Result<(), E> {
        for el in &define.children {
            let tag = el.name;
            if tag == "matrix" {
                self.notice(el, format!("{} is read and ignored", label(el)));
                continue;
            }
            let name = required_name(el)?.to_string();
            match tag {
                "constant" | "variable" => {
                    let v = self.req(el, "value", 1.0)?;
                    self.define(el, &name, v)?;
                }
                "quantity" => {
                    let u = match el.attr("unit") {
                        Some(a) => self.scope.eval(&a.value).map_err(|e| E {
                            message: format!("{} unit: {e}", label(el)),
                            at: a.span.start,
                        })?,
                        None => 1.0,
                    };
                    let v = self.req(el, "value", u)?;
                    self.define(el, &name, v)?;
                }
                "expression" => {
                    let v = self.scope.eval(&el.text).map_err(|e| E {
                        message: format!("{}: {e}", label(el)),
                        at: el.span.start,
                    })?;
                    self.define(el, &name, v)?;
                }
                "position" => {
                    let v = self.position(el)?;
                    self.store(el, &name, v, Table::Position);
                }
                "rotation" => {
                    let v = self.rotation(el)?;
                    self.store(el, &name, v, Table::Rotation);
                }
                "scale" => {
                    let v = self.xyz(el, 1.0, 1.0)?;
                    self.store(el, &name, v, Table::Scale);
                }
                _ => {
                    return err(
                        el.span.start,
                        format!("unsupported <define> element {}", label(el)),
                    );
                }
            }
        }
        Ok(())
    }

    fn define(&mut self, el: &Element, name: &str, v: f64) -> Result<(), E> {
        match self.scope.define(name, v) {
            Ok(Some(old)) if old != v => {
                self.notice(
                    el,
                    format!(
                        "'{name}' is defined again, {old} then {v}: the latest value read is used"
                    ),
                );
                Ok(())
            }
            Ok(_) => Ok(()),
            Err(e) => err(el.span.start, format!("{}: {e}", label(el))),
        }
    }

    fn store(&mut self, el: &Element, name: &str, v: Vec3, table: Table) {
        let (map, what) = match table {
            Table::Position => (&mut self.positions, "position"),
            Table::Rotation => (&mut self.rotations, "rotation"),
            Table::Scale => (&mut self.scales, "scale"),
        };
        if let Some(old) = map.insert(name.to_string(), (v, src_of(el)))
            && old.0 != v
        {
            self.notice(el, format!("{what} '{name}' is defined again with other values: the latest one read is used"));
        }
    }

    fn lookup(&self, el: &Element, table: Table) -> Result<(Vec3, Src), E> {
        let name = attr_ref(el)?;
        let map = match table {
            Table::Position => &self.positions,
            Table::Rotation => &self.rotations,
            Table::Scale => &self.scales,
        };
        map.get(name).cloned().ok_or_else(|| E {
            message: format!("<{} ref='{name}'> names nothing in <define>", el.name),
            at: el.span.start,
        })
    }

    // -- solids ------------------------------------------------------------------------

    fn shape(&mut self, el: &Element) -> Result<Shape, E> {
        let l = self.unit(el, "lunit", Dim::Length, "mm")?;
        let a = self.unit(el, "aunit", Dim::Angle, "rad")?;
        let full = 2.0 * std::f64::consts::PI;
        let shape = match el.name {
            "box" => Shape::Box {
                x: self.req(el, "x", l)?,
                y: self.req(el, "y", l)?,
                z: self.req(el, "z", l)?,
            },
            "tube" => {
                let (rmin, rmax) = (self.num_or(el, "rmin", 0.0, l)?, self.req(el, "rmax", l)?);
                let z = self.req(el, "z", l)?;
                if rmin >= rmax || z == 0.0 {
                    self.notice(
                        el,
                        format!(
                            "tube rmin {rmin}, rmax {rmax}, z {z}: an empty solid, as ROOT \
                             reads it (Geant4 refuses it)"
                        ),
                    );
                }
                Shape::Tube {
                    rmin,
                    rmax,
                    z,
                    startphi: self.num_or(el, "startphi", 0.0, a)?,
                    deltaphi: self.full_turn_default(el, a, full)?,
                }
            }
            "cone" => Shape::Cone {
                rmin1: self.num_or(el, "rmin1", 0.0, l)?,
                rmax1: self.req(el, "rmax1", l)?,
                rmin2: self.num_or(el, "rmin2", 0.0, l)?,
                rmax2: self.req(el, "rmax2", l)?,
                z: self.req(el, "z", l)?,
                startphi: self.num_or(el, "startphi", 0.0, a)?,
                deltaphi: self.full_turn_default(el, a, full)?,
            },
            "cutTube" => Shape::CutTube {
                rmin: self.num_or(el, "rmin", 0.0, l)?,
                rmax: self.req(el, "rmax", l)?,
                z: self.req(el, "z", l)?,
                startphi: self.num_or(el, "startphi", 0.0, a)?,
                deltaphi: self.full_turn_default(el, a, full)?,
                low: self.cut_normal(el, "low", -1.0)?,
                high: self.cut_normal(el, "high", 1.0)?,
            },
            // ROOT reads a sphere or a torus with no deltaphi (or deltatheta) as invalid or
            // empty, but a tube or cone as a full turn: these two must say it.
            "sphere" => Shape::Sphere {
                rmin: self.num_or(el, "rmin", 0.0, l)?,
                rmax: self.req(el, "rmax", l)?,
                startphi: self.num_or(el, "startphi", 0.0, a)?,
                deltaphi: self.req(el, "deltaphi", a)?,
                starttheta: self.num_or(el, "starttheta", 0.0, a)?,
                deltatheta: self.req(el, "deltatheta", a)?,
            },
            "torus" => {
                let (rmin, rmax) = (self.num_or(el, "rmin", 0.0, l)?, self.req(el, "rmax", l)?);
                if rmin >= rmax {
                    self.notice(
                        el,
                        format!(
                            "torus rmin {rmin} ≥ rmax {rmax}: an empty solid, as ROOT reads it \
                             (Geant4 refuses it)"
                        ),
                    );
                }
                Shape::Torus {
                    rmin,
                    rmax,
                    rtor: self.req(el, "rtor", l)?,
                    startphi: self.num_or(el, "startphi", 0.0, a)?,
                    deltaphi: self.req(el, "deltaphi", a)?,
                }
            }
            "eltube" => Shape::Eltube {
                dx: self.req(el, "dx", l)?,
                dy: self.req(el, "dy", l)?,
                dz: self.req(el, "dz", l)?,
            },
            "ellipsoid" => {
                let (zcut1, zcut2) = (self.num(el, "zcut1", l)?, self.num(el, "zcut2", l)?);
                if zcut1 == Some(0.0) && zcut2 == Some(0.0) {
                    self.notice(
                        el,
                        format!(
                            "{}: zcut1 and zcut2 both 0: no cut, as Geant4 reads it (ROOT \
                             reads an empty solid)",
                            label(el)
                        ),
                    );
                }
                Shape::Ellipsoid {
                    ax: self.req(el, "ax", l)?,
                    by: self.req(el, "by", l)?,
                    cz: self.req(el, "cz", l)?,
                    zcut1,
                    zcut2,
                }
            }
            "trd" => Shape::Trd {
                x1: self.req(el, "x1", l)?,
                x2: self.req(el, "x2", l)?,
                y1: self.req(el, "y1", l)?,
                y2: self.req(el, "y2", l)?,
                z: self.req(el, "z", l)?,
            },
            "para" => Shape::Para {
                x: self.req(el, "x", l)?,
                y: self.req(el, "y", l)?,
                z: self.req(el, "z", l)?,
                alpha: self.num_or(el, "alpha", 0.0, a)?,
                theta: self.num_or(el, "theta", 0.0, a)?,
                phi: self.num_or(el, "phi", 0.0, a)?,
            },
            "trap" => Shape::Trap {
                z: self.req(el, "z", l)?,
                theta: self.num_or(el, "theta", 0.0, a)?,
                phi: self.num_or(el, "phi", 0.0, a)?,
                y1: self.req(el, "y1", l)?,
                x1: self.req(el, "x1", l)?,
                x2: self.req(el, "x2", l)?,
                alpha1: self.num_or(el, "alpha1", 0.0, a)?,
                y2: self.req(el, "y2", l)?,
                x3: self.req(el, "x3", l)?,
                x4: self.req(el, "x4", l)?,
                alpha2: self.num_or(el, "alpha2", 0.0, a)?,
            },
            "arb8" => {
                let mut vertices = [[0.0; 2]; 8];
                for (i, v) in vertices.iter_mut().enumerate() {
                    *v = [
                        self.req(el, &format!("v{}x", i + 1), l)?,
                        self.req(el, &format!("v{}y", i + 1), l)?,
                    ];
                }
                Shape::Arb8 {
                    vertices,
                    dz: self.req(el, "dz", l)?,
                }
            }
            // ROOT reads a missing deltaphi as 0 and Geant4 as a full turn: it must be given.
            "polycone" => Shape::Polycone {
                startphi: self.num_or(el, "startphi", 0.0, a)?,
                deltaphi: self.req(el, "deltaphi", a)?,
                planes: self.zplanes(el, l)?,
            },
            // As a polycone; numsides has no default (Geant4 0, an error; ROOT 1).
            "polyhedra" => Shape::Polyhedra {
                startphi: self.num_or(el, "startphi", 0.0, a)?,
                deltaphi: self.req(el, "deltaphi", a)?,
                numsides: self.count(el, "numsides")?,
                planes: self.zplanes(el, l)?,
            },
            "xtru" => self.xtru(el, l)?,
            "orb" => {
                let r = self.req(el, "r", l)?;
                self.positive(el, &[("r", r)])?;
                Shape::Orb { r }
            }
            "hype" => self.hype(el, l, a)?,
            "paraboloid" => {
                let (rlo, rhi, dz) = (
                    self.req(el, "rlo", l)?,
                    self.req(el, "rhi", l)?,
                    self.req(el, "dz", l)?,
                );
                self.positive(el, &[("dz", dz)])?;
                if rlo < 0.0 || rhi < 0.0 || rlo == rhi {
                    return err(
                        el.span.start,
                        format!(
                            "{}: rlo {rlo} and rhi {rhi} must be ≥ 0 and differ (ROOT)",
                            label(el)
                        ),
                    );
                }
                if rlo > rhi {
                    self.notice(
                        el,
                        format!(
                            "{}: rlo {rlo} > rhi {rhi}, read as ROOT does (Geant4 refuses it)",
                            label(el)
                        ),
                    );
                }
                Shape::Paraboloid { rlo, rhi, dz }
            }
            // dx and dy are ratios, without lunit (Geant4 and ROOT).
            "elcone" => {
                let (dx, dy) = (self.req(el, "dx", 1.0)?, self.req(el, "dy", 1.0)?);
                let (zmax, zcut) = (self.req(el, "zmax", l)?, self.req(el, "zcut", l)?);
                self.positive(
                    el,
                    &[("dx", dx), ("dy", dy), ("zmax", zmax), ("zcut", zcut)],
                )?;
                if zcut > zmax {
                    self.notice(
                        el,
                        format!(
                            "{}: zcut {zcut} > zmax {zmax}: kept as written; Geant4 and ROOT \
                             cut at zmax",
                            label(el)
                        ),
                    );
                }
                Shape::Elcone { dx, dy, zmax, zcut }
            }
            // ROOT does not read it; Geant4 takes a missing deltaphi as a full turn, which
            // ROOT does not for a polycone: it must be given, as there.
            "genericPolycone" => Shape::GenericPolycone {
                startphi: self.num_or(el, "startphi", 0.0, a)?,
                deltaphi: self.req(el, "deltaphi", a)?,
                points: self.rzpoints(el, l)?,
            },
            "scaledSolid" => self.scaled(el)?,
            "reflectedSolid" => self.reflected(el, l, a)?,
            "union" => Shape::Boolean(Box::new(self.boolean(el, BoolOp::Union)?)),
            "subtraction" => Shape::Boolean(Box::new(self.boolean(el, BoolOp::Subtraction)?)),
            "intersection" => Shape::Boolean(Box::new(self.boolean(el, BoolOp::Intersection)?)),
            "multiUnion" => Shape::MultiUnion(self.multi_union(el)?),
            _ => return err(el.span.start, format!("unsupported solid {}", label(el))),
        };
        Ok(shape)
    }

    /// The `<zplane>`s of a polycone or polyhedra, lengths in `l` (z is not halved). rmin defaults to 0
    /// as in Geant4 (ROOT leaves it unset); rmax and z are required. The checks are those
    /// both ROOT and Geant4 make: at least two planes, rmin ≤ rmax, and z never turning
    /// back (ROOT's "Wrong section order"). Order is kept as written, increasing or not.
    fn zplanes(&self, el: &Element, l: f64) -> Result<Vec<ZPlane>, E> {
        let mut planes = Vec::with_capacity(el.children.len());
        for c in &el.children {
            if c.name != "zplane" {
                return err(
                    c.span.start,
                    format!("unsupported {} in {}", label(c), label(el)),
                );
            }
            let p = ZPlane {
                z: self.req(c, "z", l)?,
                rmin: self.num_or(c, "rmin", 0.0, l)?,
                rmax: self.req(c, "rmax", l)?,
                src: src_of(c),
            };
            if p.rmin > p.rmax {
                return err(
                    c.span.start,
                    format!("{}: zplane rmin {} > rmax {}", label(el), p.rmin, p.rmax),
                );
            }
            planes.push(p);
        }
        if planes.len() < 2 {
            return err(
                el.span.start,
                format!(
                    "{} needs at least 2 zplanes, has {}",
                    label(el),
                    planes.len()
                ),
            );
        }
        let (first, last) = (planes[0].z, planes[planes.len() - 1].z);
        if first == last {
            return err(
                el.span.start,
                format!("{}: all zplanes have the same z", label(el)),
            );
        }
        let up = last > first;
        for w in planes.windows(2) {
            if (up && w[1].z < w[0].z) || (!up && w[1].z > w[0].z) {
                return err(
                    w[1].src.span.start,
                    format!(
                        "{}: zplane z {} after {} turns back (ROOT: wrong section order)",
                        label(el),
                        w[1].z,
                        w[0].z
                    ),
                );
            }
        }
        Ok(planes)
    }

    /// Each value must be > 0.
    fn positive(&self, el: &Element, values: &[(&str, f64)]) -> Result<(), E> {
        for (name, v) in values {
            if !(*v > 0.0) {
                return err(
                    el.span.start,
                    format!("{} {name} {v} must be > 0", label(el)),
                );
            }
        }
        Ok(())
    }

    /// A `<hype>`, with Geant4's checks: z > 0, 0 ≤ rmin < rmax, and the inner surface
    /// inside the outer one at the ends (ROOT checks the last two as well, allowing
    /// rmin = rmax).
    fn hype(&self, el: &Element, l: f64, a: f64) -> Result<Shape, E> {
        let (rmin, rmax) = (self.num_or(el, "rmin", 0.0, l)?, self.req(el, "rmax", l)?);
        let (inst, outst) = (
            self.num_or(el, "inst", 0.0, a)?,
            self.num_or(el, "outst", 0.0, a)?,
        );
        let z = self.req(el, "z", l)?;
        self.positive(el, &[("z", z)])?;
        if rmin < 0.0 || rmin >= rmax {
            return err(
                el.span.start,
                format!(
                    "{}: radii must be 0 ≤ rmin < rmax, are {rmin} and {rmax}",
                    label(el)
                ),
            );
        }
        let end = |r: f64, st: f64| r * r + (st.tan() * z / 2.0).powi(2);
        if end(rmin, inst) > end(rmax, outst) {
            return err(
                el.span.start,
                format!(
                    "{}: the inner surface passes the outer one at the ends (stereo angles)",
                    label(el)
                ),
            );
        }
        Ok(Shape::Hype {
            rmin,
            rmax,
            inst,
            outst,
            z,
        })
    }

    /// The `<rzpoint>`s of a genericPolycone, with Geant4's checks: at least 3 points, no
    /// r < 0, an outline of some area that does not cross itself. Kept in file order
    /// (Geant4 reverses a clockwise outline).
    fn rzpoints(&self, el: &Element, l: f64) -> Result<Vec<RzPoint>, E> {
        let mut points = Vec::with_capacity(el.children.len());
        for c in &el.children {
            if c.name != "rzpoint" {
                return err(
                    c.span.start,
                    format!("unsupported {} in {}", label(c), label(el)),
                );
            }
            let p = RzPoint {
                r: self.num_or(c, "r", 0.0, l)?,
                z: self.num_or(c, "z", 0.0, l)?,
                src: src_of(c),
            };
            if p.r < 0.0 {
                return err(
                    c.span.start,
                    format!("{}: rzpoint r {} < 0", label(el), p.r),
                );
            }
            points.push(p);
        }
        if points.len() < 3 {
            return err(
                el.span.start,
                format!(
                    "{} needs at least 3 rzpoints, has {}",
                    label(el),
                    points.len()
                ),
            );
        }
        let outline: Vec<[f64; 2]> = points.iter().map(|p| [p.r, p.z]).collect();
        if let Some((i, j)) = crossing(&outline) {
            return err(
                el.span.start,
                format!(
                    "{}: outline side {i} crosses side {j} (Geant4: R/Z segments cross)",
                    label(el)
                ),
            );
        }
        let n = outline.len();
        let area: f64 = (0..n)
            .map(|i| {
                let (a, b) = (outline[i], outline[(i + 1) % n]);
                a[0] * b[1] - b[0] * a[1]
            })
            .sum();
        if area == 0.0 {
            return err(
                el.span.start,
                format!("{}: the outline has no area", label(el)),
            );
        }
        Ok(points)
    }

    /// A `<scaledSolid>`: a `<solidref>` and a `<scale>` or `<scaleref>` (1, 1, 1 when
    /// absent, as in Geant4), no factor 0.
    fn scaled(&self, el: &Element) -> Result<Shape, E> {
        let (mut solid, mut scale, mut scale_src) = (None, [1.0; 3], None);
        for c in &el.children {
            match c.name {
                "solidref" => solid = Some(self.solid_ref(c)?),
                "scale" => {
                    scale = self.xyz(c, 1.0, 1.0)?;
                    scale_src = Some(src_of(c));
                }
                "scaleref" => {
                    let (v, src) = self.lookup(c, Table::Scale)?;
                    (scale, scale_src) = (v, Some(src));
                }
                _ => {
                    return err(
                        c.span.start,
                        format!("unsupported {} in {}", label(c), label(el)),
                    );
                }
            }
        }
        if scale.contains(&0.0) {
            return err(
                el.span.start,
                format!("{}: scale {scale:?} has a factor 0", label(el)),
            );
        }
        Ok(Shape::Scaled {
            solid: solid.ok_or_else(|| E {
                message: format!("{} has no <solidref>", label(el)),
                at: el.span.start,
            })?,
            scale,
            scale_src,
        })
    }

    /// A `<reflectedSolid>` as Geant4 reads it: `solid`, sx sy sz (±1), rx ry rz in aunit,
    /// dx dy dz in lunit. ROOT calls it obsolete, ignores the units and inverts the
    /// rotation; Geant4's reading is kept.
    fn reflected(&self, el: &Element, l: f64, a: f64) -> Result<Shape, E> {
        let name = match el.value("solid") {
            Some(n) if !n.is_empty() => n,
            _ => return err(el.span.start, format!("{} has no solid", label(el))),
        };
        let solid = self
            .solid_names
            .resolve(name, el.span.start)
            .ok_or_else(|| E {
                message: format!("{}: solid '{name}' names no solid", label(el)),
                at: el.span.start,
            })?;
        let three = |names: [&str; 3], default: f64, u: f64| -> Result<Vec3, E> {
            Ok([
                self.num_or(el, names[0], default, u)?,
                self.num_or(el, names[1], default, u)?,
                self.num_or(el, names[2], default, u)?,
            ])
        };
        let scale = three(["sx", "sy", "sz"], 1.0, 1.0)?;
        if scale.iter().any(|s| s.abs() != 1.0) {
            return err(
                el.span.start,
                format!("{}: sx, sy, sz must be ±1, are {scale:?}", label(el)),
            );
        }
        let placement = Placement {
            position: three(["dx", "dy", "dz"], 0.0, l)?,
            rotation: three(["rx", "ry", "rz"], 0.0, a)?,
            scale,
            ..Placement::default()
        };
        Ok(Shape::Reflected { solid, placement })
    }

    /// An `<xtru>`: its `<twoDimVertex>`s and `<section>`s, lengths in `l`. Missing values
    /// are 0 and a missing scalingFactor is 1, as in Geant4 (ROOT leaves them unset or 0).
    /// The checks are those of ROOT and Geant4: 3 vertices and 2 sections at least, no two
    /// vertices equal (ROOT), z never decreasing, scale > 0. Equal z (a step) is kept with
    /// a notice: ROOT reads it, Geant4 refuses it. Sections stay in file order, as Geant4
    /// takes them; ROOT stores each at its `zOrder`, so a zOrder out of order is noticed.
    fn xtru(&mut self, el: &Element, l: f64) -> Result<Shape, E> {
        let (mut vertices, mut sections) = (Vec::new(), Vec::<Section>::new());
        for c in &el.children {
            match c.name {
                "twoDimVertex" => vertices.push(Vertex2 {
                    x: self.num_or(c, "x", 0.0, l)?,
                    y: self.num_or(c, "y", 0.0, l)?,
                    src: src_of(c),
                }),
                "section" => {
                    let s = Section {
                        z: self.num_or(c, "zPosition", 0.0, l)?,
                        offset: [
                            self.num_or(c, "xOffset", 0.0, l)?,
                            self.num_or(c, "yOffset", 0.0, l)?,
                        ],
                        scale: self.num_or(c, "scalingFactor", 1.0, 1.0)?,
                        src: src_of(c),
                    };
                    if !(s.scale > 0.0) {
                        return err(
                            c.span.start,
                            format!("{}: section scalingFactor {} ≤ 0", label(el), s.scale),
                        );
                    }
                    if let Some(prev) = sections.last() {
                        if s.z < prev.z {
                            return err(
                                c.span.start,
                                format!(
                                    "{}: section z {} after {} decreases (sections go up in z)",
                                    label(el),
                                    s.z,
                                    prev.z
                                ),
                            );
                        }
                        if s.z == prev.z {
                            self.notice(
                                c,
                                format!(
                                    "{}: two sections at z {}: kept as a step, as ROOT reads \
                                     it (Geant4 refuses it)",
                                    label(el),
                                    s.z
                                ),
                            );
                        }
                    }
                    if let Some(order) = self.num(c, "zOrder", 1.0)?
                        && order != sections.len() as f64
                    {
                        self.notice(
                            c,
                            format!(
                                "{}: section {} has zOrder {order}: file order kept, as \
                                     Geant4 does (ROOT stores it at its zOrder)",
                                label(el),
                                sections.len()
                            ),
                        );
                    }
                    sections.push(s);
                }
                _ => {
                    return err(
                        c.span.start,
                        format!("unsupported {} in {}", label(c), label(el)),
                    );
                }
            }
        }
        if vertices.len() < 3 || sections.len() < 2 {
            return err(
                el.span.start,
                format!(
                    "{} needs at least 3 twoDimVertex and 2 sections, has {} and {}",
                    label(el),
                    vertices.len(),
                    sections.len()
                ),
            );
        }
        for (i, a) in vertices.iter().enumerate() {
            if let Some(b) = vertices[i + 1..].iter().find(|b| a.x == b.x && a.y == b.y) {
                return err(
                    b.src.span.start,
                    format!(
                        "{}: twoDimVertex ({}, {}) is given twice (ROOT: 2 vertices cannot \
                         be identical)",
                        label(el),
                        a.x,
                        a.y
                    ),
                );
            }
        }
        let polygon: Vec<[f64; 2]> = vertices.iter().map(|v| [v.x, v.y]).collect();
        if let Some((i, j)) = crossing(&polygon) {
            self.notice(
                el,
                format!(
                    "{}: polygon side {i} crosses side {j} (ROOT: illegal polygon)",
                    label(el)
                ),
            );
        }
        if sections[0].z == sections[sections.len() - 1].z {
            return err(
                el.span.start,
                format!("{}: all sections have the same z", label(el)),
            );
        }
        Ok(Shape::Xtru { vertices, sections })
    }

    /// A cut tube's `lowX/Y/Z` or `highX/Y/Z` normal, unitless as in Geant4 (ROOT multiplies
    /// it by lunit, which keeps its direction). Missing components are 0, and a zero normal
    /// is the z axis (`side` = ∓1), as in Geant4; it must point out of the end it cuts.
    fn cut_normal(&mut self, el: &Element, end: &str, side: f64) -> Result<Vec3, E> {
        let mut n = [0.0; 3];
        for (v, c) in n.iter_mut().zip(["X", "Y", "Z"]) {
            *v = self.num_or(el, &format!("{end}{c}"), 0.0, 1.0)?;
        }
        if n == [0.0; 3] {
            self.notice(
                el,
                format!(
                    "{} has no {end} normal: taken as (0, 0, {side}), as Geant4 does",
                    label(el)
                ),
            );
            n[2] = side;
        }
        if n[2] * side <= 0.0 {
            return err(
                el.span.start,
                format!(
                    "{}: the {end} normal {n:?} must point {} along z",
                    label(el),
                    if side < 0.0 { "down" } else { "up" }
                ),
            );
        }
        Ok(n)
    }

    /// `deltaphi` of a tube or cone: a full turn when absent, as ROOT reads it.
    fn full_turn_default(&mut self, el: &Element, a: f64, full: f64) -> Result<f64, E> {
        match self.num(el, "deltaphi", a)? {
            Some(v) => Ok(v),
            None => {
                self.notice(
                    el,
                    format!(
                        "{} has no deltaphi: taken as a full turn, as ROOT does",
                        label(el)
                    ),
                );
                Ok(full)
            }
        }
    }

    fn boolean(&self, el: &Element, op: BoolOp) -> Result<Boolean, E> {
        let (mut first, mut second) = (None, None);
        let mut fp = Placement::default();
        let mut sp = Placement::default();
        for c in &el.children {
            match c.name {
                "first" => first = Some(self.solid_ref(c)?),
                "second" => second = Some(self.solid_ref(c)?),
                "position" => self.set_position(&mut sp, c, false)?,
                "positionref" => self.set_position(&mut sp, c, true)?,
                "rotation" => self.set_rotation(&mut sp, c, false)?,
                "rotationref" => self.set_rotation(&mut sp, c, true)?,
                "firstposition" => self.set_position(&mut fp, c, false)?,
                "firstpositionref" => self.set_position(&mut fp, c, true)?,
                "firstrotation" => self.set_rotation(&mut fp, c, false)?,
                "firstrotationref" => self.set_rotation(&mut fp, c, true)?,
                _ => {
                    return err(
                        c.span.start,
                        format!("unsupported {} in {}", label(c), label(el)),
                    );
                }
            }
        }
        let missing = |what: &str| E {
            message: format!("{} has no <{what}>", label(el)),
            at: el.span.start,
        };
        Ok(Boolean {
            op,
            first: first.ok_or_else(|| missing("first"))?,
            second: second.ok_or_else(|| missing("second"))?,
            first_placement: fp,
            second_placement: sp,
        })
    }

    fn multi_union(&self, el: &Element) -> Result<Vec<MultiUnionNode>, E> {
        let mut nodes = Vec::with_capacity(el.children.len());
        for c in &el.children {
            if c.name != "multiUnionNode" {
                return err(
                    c.span.start,
                    format!("unsupported {} in {}", label(c), label(el)),
                );
            }
            let name = c.attr("name").map_or("", |a| &a.value).to_string();
            let mut solid = None;
            let mut p = Placement::default();
            for gc in &c.children {
                match gc.name {
                    "solid" => solid = Some(self.solid_ref(gc)?),
                    "position" => self.set_position(&mut p, gc, false)?,
                    "positionref" => self.set_position(&mut p, gc, true)?,
                    "rotation" => self.set_rotation(&mut p, gc, false)?,
                    "rotationref" => self.set_rotation(&mut p, gc, true)?,
                    _ => {
                        return err(
                            gc.span.start,
                            format!("unsupported {} in {}", label(gc), label(c)),
                        );
                    }
                }
            }
            let solid = solid.ok_or_else(|| E {
                message: format!("{} has no <solid>", label(c)),
                at: c.span.start,
            })?;
            nodes.push(MultiUnionNode {
                name,
                solid,
                placement: p,
                src: src_of(c),
            });
        }
        if nodes.is_empty() {
            return err(el.span.start, format!("{} has no <multiUnionNode>", label(el)));
        }
        Ok(nodes)
    }

    fn solid_ref(&self, el: &Element) -> Result<usize, E> {
        let name = attr_ref(el)?;
        self.solid_names
            .resolve(name, el.span.start)
            .ok_or_else(|| E {
                message: format!("<{} ref='{name}'> names no solid", el.name),
                at: el.span.start,
            })
    }

    fn set_position(&self, p: &mut Placement, el: &Element, is_ref: bool) -> Result<(), E> {
        let (v, src) = if is_ref {
            self.lookup(el, Table::Position)?
        } else {
            (self.position(el)?, src_of(el))
        };
        p.position = v;
        p.position_src = Some(src);
        Ok(())
    }

    fn set_rotation(&self, p: &mut Placement, el: &Element, is_ref: bool) -> Result<(), E> {
        let (v, src) = if is_ref {
            self.lookup(el, Table::Rotation)?
        } else {
            (self.rotation(el)?, src_of(el))
        };
        p.rotation = v;
        p.rotation_src = Some(src);
        Ok(())
    }

    // -- materials ---------------------------------------------------------------------

    /// A `value`/`unit` element (`D`, `atom`, `T`…) or its `…ref` naming a `<define>`
    /// quantity, in units of `out` (an expression such as `g/cm3`).
    fn measure(&self, el: &Element, default_unit: &str, out: &str) -> Result<f64, E> {
        let out = self.scope.eval(out).expect("a built-in unit");
        if el.name.ends_with("ref") {
            let name = attr_ref(el)?;
            return match self.scope.get(name) {
                Some(v) => Ok(v / out),
                None => err(
                    el.span.start,
                    format!("<{} ref='{name}'> names nothing in <define>", el.name),
                ),
            };
        }
        let u = match el.attr("unit") {
            Some(a) => self.scope.eval(&a.value).map_err(|e| E {
                message: format!("{} unit: {e}", label(el)),
                at: a.span.start,
            })?,
            None => self.scope.eval(default_unit).expect("a built-in unit"),
        };
        // The ratio first, so that a value already in `out` is read back exactly.
        self.req(el, "value", u / out)
    }

    /// The molar mass of an `<atom>`, in g/mole.
    fn molar_mass(&self, el: &Element) -> Result<f64, E> {
        if let Some(t) = el.value("type")
            && t != "A"
        {
            return err(
                el.span.start,
                format!("<atom type='{t}'>: only type 'A' (a molar mass) is known"),
            );
        }
        self.measure(el, "g/mole", "g/mole")
    }

    fn isotope(&self, el: &Element) -> Result<Isotope, E> {
        let atom = el.child("atom").ok_or_else(|| E {
            message: format!("{} has no <atom>", label(el)),
            at: el.span.start,
        })?;
        Ok(Isotope {
            name: String::new(), // set by the caller, from pass 1
            file_name: required_name(el)?.to_string(),
            z: self.req(el, "Z", 1.0)?,
            n: self.req(el, "N", 1.0)?,
            a: self.molar_mass(atom)?,
            src: src_of(el),
        })
    }

    fn element(&self, el: &Element) -> Result<GdmlElement, E> {
        let mut a = None;
        let mut isotopes = Vec::new();
        for c in &el.children {
            match c.name {
                "atom" => a = Some(self.molar_mass(c)?),
                "fraction" => {
                    let name = attr_ref(c)?;
                    let i = self
                        .isotope_names
                        .resolve_before(name, c.span.start)
                        .ok_or_else(|| E {
                            message: format!(
                                "<fraction ref='{name}'> in {} names no earlier <isotope>",
                                label(el)
                            ),
                            at: c.span.start,
                        })?;
                    isotopes.push((i, self.req(c, "n", 1.0)?));
                }
                _ => {
                    return err(
                        c.span.start,
                        format!("unsupported {} in {}", label(c), label(el)),
                    );
                }
            }
        }
        let kind = match (a, isotopes.is_empty()) {
            (Some(a), true) => ElementKind::Simple { a },
            (None, false) => ElementKind::Isotopes(isotopes),
            (None, true) => {
                return err(
                    el.span.start,
                    format!("{} has neither <atom> nor <fraction>", label(el)),
                );
            }
            (Some(_), false) => {
                return err(
                    el.span.start,
                    format!("{} has both <atom> and <fraction>", label(el)),
                );
            }
        };
        if matches!(kind, ElementKind::Simple { .. }) && el.attr("Z").is_none() {
            return err(el.span.start, format!("{} has <atom> but no Z", label(el)));
        }
        Ok(GdmlElement {
            name: String::new(), // set by the caller, from pass 1
            file_name: required_name(el)?.to_string(),
            formula: el.value("formula").map(str::to_string),
            z: self.num(el, "Z", 1.0)?,
            n: self.num(el, "N", 1.0)?,
            kind,
            src: src_of(el),
        })
    }

    fn material(&mut self, el: &Element) -> Result<Material, E> {
        let (mut density, mut temperature, mut pressure, mut mee, mut a) =
            (None, None, None, None, None);
        let mut fractions = Vec::new();
        let mut atoms = Vec::new();
        for c in &el.children {
            match c.name {
                "D" | "Dref" => density = Some(self.measure(c, "g/cm3", "g/cm3")?),
                "T" | "Tref" => temperature = Some(self.measure(c, "K", "K")?),
                "P" | "Pref" => pressure = Some(self.measure(c, "pascal", "pascal")?),
                "MEE" | "MEEref" => mee = Some(self.measure(c, "eV", "eV")?),
                "atom" => a = Some(self.molar_mass(c)?),
                "fraction" => {
                    let component = self.component(c, el)?;
                    fractions.push((component, self.req(c, "n", 1.0)?));
                }
                "composite" => {
                    let Component::Element(e) = self.component(c, el)? else {
                        return err(
                            c.span.start,
                            format!(
                                "<composite ref='{}'> in {} names a material, not an <element>",
                                c.value("ref").unwrap_or_default(),
                                label(el)
                            ),
                        );
                    };
                    let n = self.req(c, "n", 1.0)?;
                    if n.fract() != 0.0 || !(1.0..=u32::MAX as f64).contains(&n) {
                        return err(
                            c.span.start,
                            format!(
                                "{} in {}: n = {n} is not a positive whole number of atoms",
                                label(c),
                                label(el)
                            ),
                        );
                    }
                    atoms.push((e, n as u32));
                }
                "property" => self.notice(
                    c,
                    format!("{} in {} is read and ignored", label(c), label(el)),
                ),
                _ => {
                    return err(
                        c.span.start,
                        format!("unsupported {} in {}", label(c), label(el)),
                    );
                }
            }
        }
        let density = density.ok_or_else(|| E {
            message: format!("{} has no <D> (density)", label(el)),
            at: el.span.start,
        })?;
        let z = self.num(el, "Z", 1.0)?;
        let composition = match (z, a, fractions.is_empty(), atoms.is_empty()) {
            (Some(z), Some(a), true, true) => Composition::Simple { z, a },
            (Some(_), None, true, true) => {
                return err(el.span.start, format!("{} has Z but no <atom>", label(el)));
            }
            (None, Some(_), true, true) => {
                return err(el.span.start, format!("{} has <atom> but no Z", label(el)));
            }
            (None, None, false, true) => Composition::Fractions(fractions),
            (None, None, true, false) => Composition::Atoms(atoms),
            (None, None, true, true) => {
                self.notice(
                    el,
                    format!(
                        "{} has no Z, <fraction> or <composite>: only its density is known",
                        label(el)
                    ),
                );
                Composition::Unknown
            }
            _ => {
                return err(
                    el.span.start,
                    format!(
                        "{} mixes ways of giving its composition: use Z with <atom>, \
                         or <fraction>s, or <composite>s",
                        label(el)
                    ),
                );
            }
        };
        let state = match el.value("state") {
            None | Some("undefined") => State::Undefined,
            Some("solid") => State::Solid,
            Some("liquid") => State::Liquid,
            Some("gas") => State::Gas,
            Some(s) => {
                return err(
                    el.attr("state").unwrap().span.start,
                    format!(
                        "{} state '{s}': expected solid, liquid, gas or undefined",
                        label(el)
                    ),
                );
            }
        };
        Ok(Material {
            name: String::new(), // set by the caller, from pass 1
            file_name: required_name(el)?.to_string(),
            formula: el.value("formula").map(str::to_string),
            density,
            state,
            temperature,
            pressure,
            mee,
            composition,
            src: src_of(el),
        })
    }

    /// What a `<fraction>` or `<composite>` of `material` names: an earlier element, else
    /// an earlier material, in Geant4's order.
    fn component(&self, c: &Element, material: &Element) -> Result<Component, E> {
        let name = attr_ref(c)?;
        if let Some(e) = self.element_names.resolve_before(name, c.span.start) {
            return Ok(Component::Element(e));
        }
        if let Some(m) = self.material_names.resolve_before(name, c.span.start) {
            return Ok(Component::Material(m));
        }
        err(
            c.span.start,
            format!(
                "<{} ref='{name}'> in {} names no earlier <element> or <material>",
                c.name,
                label(material)
            ),
        )
    }

    // -- structure ---------------------------------------------------------------------

    fn volume(&mut self, el: &Element) -> Result<Volume, E> {
        let assembly = el.name == "assembly";
        let (mut solid, mut material) = (None, None);
        let mut physvols = Vec::new();
        let mut divisions = Vec::new();
        for c in &el.children {
            match c.name {
                "physvol" => physvols.push(self.physvol(c)?),
                "divisionvol" => divisions.push(self.division(c)?),
                "replicavol" => divisions.push(self.replica(c)?),
                "solidref" if !assembly => {
                    let name = attr_ref(c)?;
                    solid = Some(self.solid_names.resolve(name, c.span.start).ok_or_else(
                        || E {
                            message: format!("<solidref ref='{name}'> names no solid"),
                            at: c.span.start,
                        },
                    )?);
                }
                "materialref" if !assembly => {
                    let name = attr_ref(c)?;
                    material = Some(match self.material_names.resolve(name, c.span.start) {
                        Some(i) => self.material_unique[i].clone(),
                        None => {
                            self.notice(
                                c,
                                format!(
                                    "<materialref ref='{name}'> in {} names no <material>: \
                                     the name is kept as it is",
                                    label(el)
                                ),
                            );
                            name.to_string()
                        }
                    });
                }
                "auxiliary" => self.notice(
                    c,
                    format!("<auxiliary> in {} is read and ignored", label(el)),
                ),
                "paramvol" => {
                    return err(
                        c.span.start,
                        format!("<{}> in {} is not supported yet", c.name, label(el)),
                    );
                }
                _ => {
                    return err(
                        c.span.start,
                        format!("unsupported {} in {}", label(c), label(el)),
                    );
                }
            }
        }
        // Geant4 and ROOT both make the division the divided volume's only content.
        if !divisions.is_empty() && (divisions.len() > 1 || !physvols.is_empty() || assembly) {
            return err(
                el.span.start,
                format!(
                    "{} has a <divisionvol> or <replicavol> and other content: a divided \
                     volume holds only its division, and cannot be an <assembly>",
                    label(el)
                ),
            );
        }
        let kind = if assembly {
            VolumeKind::Assembly
        } else {
            let missing = |what: &str| E {
                message: format!("{} has no <{what}>", label(el)),
                at: el.span.start,
            };
            VolumeKind::Volume {
                solid: solid.ok_or_else(|| missing("solidref"))?,
                material: material.ok_or_else(|| missing("materialref"))?,
            }
        };
        Ok(Volume {
            name: String::new(), // set by the caller, from pass 1
            file_name: required_name(el)?.to_string(),
            kind,
            physvols,
            divisions,
            src: src_of(el),
        })
    }

    /// A `<divisionvol>` as written. `unit` is required, as in Geant4 (ROOT takes its
    /// default length unit even for φ), and must suit the axis.
    fn division(&self, el: &Element) -> Result<Division, E> {
        let axis = match el.value("axis") {
            Some("kXAxis") => Axis::X,
            Some("kYAxis") => Axis::Y,
            Some("kZAxis") => Axis::Z,
            Some("kRho") => Axis::Rho,
            Some("kPhi") => Axis::Phi,
            Some(a) => {
                return err(
                    el.span.start,
                    format!("{} has an unknown axis '{a}'", label(el)),
                );
            }
            None => return err(el.span.start, format!("{} has no axis", label(el))),
        };
        if el.attr("unit").is_none() {
            return err(el.span.start, format!("{} has no unit", label(el)));
        }
        let dim = if axis == Axis::Phi {
            Dim::Angle
        } else {
            Dim::Length
        };
        let u = self.unit(el, "unit", dim, "")?;
        let number = match self.num(el, "number", 1.0)? {
            None => 0,
            Some(v) if v.fract() == 0.0 && (0.0..9.0e15).contains(&v) => v as i64,
            Some(v) => {
                return err(
                    el.span.start,
                    format!("{} number {v} is not a whole number ≥ 0", label(el)),
                );
            }
        };
        let mut volume = None;
        for c in &el.children {
            match c.name {
                "volumeref" => {
                    let name = attr_ref(c)?;
                    volume = Some(self.volume_names.resolve(name, c.span.start).ok_or_else(
                        || E {
                            message: format!("<volumeref ref='{name}'> names no volume"),
                            at: c.span.start,
                        },
                    )?);
                }
                _ => {
                    return err(
                        c.span.start,
                        format!("unsupported {} in {}", label(c), label(el)),
                    );
                }
            }
        }
        Ok(Division {
            name: el.value("name").map(str::to_string),
            volume: volume.ok_or_else(|| E {
                message: format!("{} has no <volumeref>", label(el)),
                at: el.span.start,
            })?,
            axis,
            number,
            width: self.num_or(el, "width", 0.0, u)?,
            offset: self.num_or(el, "offset", 0.0, u)?,
            replica: false,
            src: src_of(el),
        })
    }

    /// A `<replicavol number="n">` with a `<volumeref>` and a `<replicate_along_axis>`
    /// holding `<direction>` (one of x, y, z, rho, phi set to 1), `<width>` and `<offset>`
    /// (each a `value` and a `unit`, which must be given: Geant4 reads a missing unit as 0).
    /// Read as a division of Geant4's replica: see [`Division::offset`].
    fn replica(&mut self, el: &Element) -> Result<Division, E> {
        let number = match self.num(el, "number", 1.0)? {
            Some(v) if v.fract() == 0.0 && (1.0..9.0e15).contains(&v) => v as i64,
            Some(v) => {
                return err(
                    el.span.start,
                    format!("{} number {v} is not a whole number ≥ 1", label(el)),
                );
            }
            None => return err(el.span.start, format!("{} has no number", label(el))),
        };
        let (mut volume, mut along) = (None, None);
        for c in &el.children {
            match c.name {
                "volumeref" => {
                    let name = attr_ref(c)?;
                    volume = Some(self.volume_names.resolve(name, c.span.start).ok_or_else(
                        || E {
                            message: format!("<volumeref ref='{name}'> names no volume"),
                            at: c.span.start,
                        },
                    )?);
                }
                "replicate_along_axis" => along = Some(c),
                _ => {
                    return err(
                        c.span.start,
                        format!("unsupported {} in {}", label(c), label(el)),
                    );
                }
            }
        }
        let missing = |what: &str| E {
            message: format!("{} has no <{what}>", label(el)),
            at: el.span.start,
        };
        let along = along.ok_or_else(|| missing("replicate_along_axis"))?;
        let (mut axis, mut width, mut offset) = (None, None, 0.0);
        for c in &along.children {
            match c.name {
                "direction" => {
                    let mut set = Vec::new();
                    for (name, a) in [
                        ("x", Axis::X),
                        ("y", Axis::Y),
                        ("z", Axis::Z),
                        ("rho", Axis::Rho),
                        ("phi", Axis::Phi),
                    ] {
                        if self.num(c, name, 1.0)? == Some(1.0) {
                            set.push(a);
                        }
                    }
                    let [a] = set[..] else {
                        return err(
                            c.span.start,
                            "<direction> must set one of x, y, z, rho, phi to 1".to_string(),
                        );
                    };
                    axis = Some(a);
                }
                "width" | "offset" => {
                    if c.attr("unit").is_none() {
                        return err(c.span.start, format!("<{}> has no unit", c.name));
                    }
                    let u = match self.unit(c, "unit", Dim::Length, "") {
                        Ok(u) => u,
                        Err(_) => self.unit(c, "unit", Dim::Angle, "")?,
                    };
                    let v = self.req(c, "value", u)?;
                    if c.name == "width" {
                        width = Some(v);
                    } else {
                        offset = v;
                    }
                }
                "position" | "positionref" | "rotation" | "rotationref" => self.notice(
                    c,
                    format!(
                        "<{}> in <replicate_along_axis> is read and ignored, as Geant4 \
                             does",
                        c.name
                    ),
                ),
                _ => {
                    return err(
                        c.span.start,
                        format!("unsupported {} in <replicate_along_axis>", label(c)),
                    );
                }
            }
        }
        let axis = axis.ok_or_else(|| missing("direction"))?;
        let width = width.ok_or_else(|| missing("width"))?;
        if !(width > 0.0) {
            return err(
                el.span.start,
                format!("{} width {width} must be > 0", label(el)),
            );
        }
        if matches!(axis, Axis::X | Axis::Y | Axis::Z) && offset != 0.0 {
            self.notice(
                el,
                format!(
                    "{}: the offset {offset} along {axis:?} is ignored, as Geant4 does (the \
                     copies are centred); ROOT would shift them",
                    label(el)
                ),
            );
        }
        Ok(Division {
            name: el.value("name").map(str::to_string),
            volume: volume.ok_or_else(|| missing("volumeref"))?,
            axis,
            number,
            width,
            offset,
            replica: true,
            src: src_of(el),
        })
    }

    /// Every division expands against its volume's solid (once all solids are read).
    fn check_divisions(&mut self) -> Result<(), E> {
        let mut notices = Vec::new();
        for v in &self.volumes {
            let VolumeKind::Volume { solid, .. } = v.kind else {
                continue;
            };
            for d in &v.divisions {
                let at = d.src.span.start;
                match d.expand(&self.solids[solid].shape) {
                    Err(m) => {
                        return err(
                            at,
                            format!("<divisionvol> in <volume name='{}'>: {m}", v.file_name),
                        );
                    }
                    Ok(e) if e.overrun > 0.0 => notices.push(Notice {
                        message: format!(
                            "<divisionvol> in <volume name='{}'>: the copies go {} past the \
                             end of the axis (mm or rad); kept as written, as ROOT builds them",
                            v.file_name, e.overrun
                        ),
                        span: d.src.span.clone(),
                    }),
                    Ok(_) => {}
                }
            }
        }
        self.notices.extend(notices);
        Ok(())
    }

    fn physvol(&self, el: &Element) -> Result<Physvol, E> {
        let mut volume = None;
        let mut p = Placement::default();
        for c in &el.children {
            match c.name {
                "volumeref" => {
                    let name = attr_ref(c)?;
                    volume = Some(self.volume_names.resolve(name, c.span.start).ok_or_else(
                        || E {
                            message: format!("<volumeref ref='{name}'> names no volume"),
                            at: c.span.start,
                        },
                    )?);
                }
                "position" => self.set_position(&mut p, c, false)?,
                "positionref" => self.set_position(&mut p, c, true)?,
                "rotation" => self.set_rotation(&mut p, c, false)?,
                "rotationref" => self.set_rotation(&mut p, c, true)?,
                "scale" | "scaleref" => {
                    let (v, src) = if c.name == "scaleref" {
                        self.lookup(c, Table::Scale)?
                    } else {
                        (self.xyz(c, 1.0, 1.0)?, src_of(c))
                    };
                    // ROOT keeps another scale in its rotation matrix, gives inconsistent
                    // positions with it and loses it on export (measured in SHAPER).
                    if v.iter().any(|s| (s.abs() - 1.0).abs() > 1e-9) {
                        return err(
                            c.span.start,
                            format!(
                                "{} has a scale of {v:?}: only 1 or -1 (a mirror) is supported",
                                label(el)
                            ),
                        );
                    }
                    p.scale = v.map(f64::signum);
                    p.scale_src = Some(src);
                }
                "file" => return err(c.span.start, "<file> (modular GDML) is not supported yet"),
                _ => {
                    return err(
                        c.span.start,
                        format!("unsupported {} in {}", label(c), label(el)),
                    );
                }
            }
        }
        let copy_number = match self.num(el, "copynumber", 1.0)? {
            None => 0,
            Some(v) if v.fract() == 0.0 && v.abs() < 9.0e15 => v as i64,
            Some(v) => {
                return err(
                    el.span.start,
                    format!("{} copynumber {v} is not an integer", label(el)),
                );
            }
        };
        Ok(Physvol {
            name: el.value("name").map(str::to_string),
            volume: volume.ok_or_else(|| E {
                message: format!("{} has no <volumeref>", label(el)),
                at: el.span.start,
            })?,
            copy_number,
            placement: p,
            src: src_of(el),
        })
    }

    // -- checks ------------------------------------------------------------------------

    /// A volume placed inside itself, or a boolean using itself, through names resolved
    /// forward.
    fn check_cycles(&self) -> Result<(), E> {
        let solid_deps = |i: usize| match &self.solids[i].shape {
            Shape::Boolean(b) => vec![b.first, b.second],
            Shape::MultiUnion(nodes) => nodes.iter().map(|n| n.solid).collect(),
            Shape::Scaled { solid, .. } | Shape::Reflected { solid, .. } => vec![*solid],
            _ => Vec::new(),
        };
        if let Some(i) = find_cycle(self.solids.len(), solid_deps) {
            let s = &self.solids[i];
            return err(
                s.src.span.start,
                format!("solid '{}' uses itself", s.file_name),
            );
        }
        let volume_deps = |i: usize| {
            let v = &self.volumes[i];
            let placed = v.physvols.iter().map(|p| p.volume);
            placed.chain(v.divisions.iter().map(|d| d.volume)).collect()
        };
        if let Some(i) = find_cycle(self.volumes.len(), volume_deps) {
            let v = &self.volumes[i];
            return err(
                v.src.span.start,
                format!("volume '{}' is placed inside itself", v.file_name),
            );
        }
        Ok(())
    }

    fn repeated_names(&mut self) {
        let mut notes = Vec::new();
        for (name, idx) in self.solid_names.repeated() {
            let first = &self.solids[idx[0]].shape;
            if idx.iter().any(|&i| self.solids[i].shape != *first) {
                notes.push((
                    self.solids[idx[1]].src.span.clone(),
                    format!(
                        "solid '{name}' is defined {} times with different values: each reference \
                         uses the latest definition before it, as ROOT does",
                        idx.len()
                    ),
                ));
            }
        }
        for (name, idx) in self.volume_names.repeated() {
            notes.push((
                self.volumes[idx[1]].src.span.clone(),
                format!(
                    "volume '{name}' is defined {} times: each reference uses the latest \
                     definition before it, as ROOT does",
                    idx.len()
                ),
            ));
        }
        let kinds: [(&Names, &str, Vec<Span>); 3] = [
            (
                &self.isotope_names,
                "isotope",
                self.isotopes.iter().map(|x| x.src.span.clone()).collect(),
            ),
            (
                &self.element_names,
                "element",
                self.elements.iter().map(|x| x.src.span.clone()).collect(),
            ),
            (
                &self.material_names,
                "material",
                self.materials.iter().map(|x| x.src.span.clone()).collect(),
            ),
        ];
        for (names, what, spans) in kinds {
            for (name, idx) in names.repeated() {
                notes.push((
                    spans[idx[1]].clone(),
                    format!(
                        "{what} '{name}' is defined {} times: each reference uses the latest \
                         definition before it",
                        idx.len()
                    ),
                ));
            }
        }
        for (span, message) in notes {
            self.notices.push(Notice { message, span });
        }
    }
}

#[derive(Clone, Copy)]
enum Table {
    Position,
    Rotation,
    Scale,
}

/// A node on a cycle of the graph `deps`, if any.
fn find_cycle(n: usize, deps: impl Fn(usize) -> Vec<usize>) -> Option<usize> {
    // 0: not seen, 1: on the current path, 2: done.
    let mut state = vec![0u8; n];
    for start in 0..n {
        if state[start] != 0 {
            continue;
        }
        let mut stack = vec![(start, deps(start), 0usize)];
        state[start] = 1;
        while let Some((node, d, i)) = stack.last_mut() {
            if *i < d.len() {
                let next = d[*i];
                *i += 1;
                match state[next] {
                    0 => {
                        state[next] = 1;
                        let nd = deps(next);
                        stack.push((next, nd, 0));
                    }
                    1 => return Some(next),
                    _ => {}
                }
            } else {
                state[*node] = 2;
                stack.pop();
            }
        }
    }
    None
}
