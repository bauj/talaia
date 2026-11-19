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

use csgr::Vec3;

use crate::eval::{Dim, Scope, unit};
use crate::model::{
    BoolOp, Boolean, Document, Notice, Physvol, Placement, Shape, Solid, Src, Volume, VolumeKind,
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
            .map(|a| (a.name.clone(), a.span.clone()))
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

// ---------------------------------------------------------------------------------------
// The reader

struct Reader {
    scope: Scope,
    positions: HashMap<String, (Vec3, Src)>,
    rotations: HashMap<String, (Vec3, Src)>,
    scales: HashMap<String, (Vec3, Src)>,
    solid_names: Names,
    volume_names: Names,
    solids: Vec<Solid>,
    volumes: Vec<Volume>,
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
        solids: Vec::new(),
        volumes: Vec::new(),
        notices: Vec::new(),
    };

    // Pass 1: declare every solid and volume, so that references resolve by position in
    // the file whatever the order.
    let (mut ns, mut nv) = (0, 0);
    let mut solid_unique = Vec::new();
    let mut volume_unique = Vec::new();
    for top in &root.children {
        match top.name.as_str() {
            "solids" => {
                for el in top.children.iter().filter(|c| !ignored_in_solids(&c.name)) {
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
        match top.name.as_str() {
            "define" => r.defines(top)?,
            "materials" => r.notice(
                top,
                "<materials> is not read yet: volumes keep the material names only",
            ),
            "solids" => {
                for el in &top.children {
                    if ignored_in_solids(&el.name) {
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
                    match el.name.as_str() {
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
    if r.volumes[world].kind == VolumeKind::Assembly {
        return err(
            world_el.span.start,
            format!("<world ref='{world_name}'> is an <assembly>: the world needs a solid"),
        );
    }
    r.check_cycles()?;
    r.repeated_names();
    Ok(Document {
        solids: r.solids,
        volumes: r.volumes,
        world,
        notices: r.notices,
    })
}

fn required_name(el: &Element) -> Result<&str, E> {
    match el.value("name") {
        Some(n) if !n.is_empty() => Ok(n),
        _ => err(el.span.start, format!("<{}> has no name", el.name)),
    }
}

fn attr_ref(el: &Element) -> Result<&str, E> {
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

    /// The unit attribute `attr` (`lunit`, `aunit`, `unit`) of the given kind.
    fn unit(&self, el: &Element, attr: &str, dim: Dim, default: &str) -> Result<f64, E> {
        let (name, at) = match el.attr(attr) {
            Some(a) => (a.value.as_str(), a.span.start),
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
            let tag = el.name.as_str();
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
        let shape = match el.name.as_str() {
            "box" => Shape::Box {
                x: self.req(el, "x", l)?,
                y: self.req(el, "y", l)?,
                z: self.req(el, "z", l)?,
            },
            "tube" => Shape::Tube {
                rmin: self.num_or(el, "rmin", 0.0, l)?,
                rmax: self.req(el, "rmax", l)?,
                z: self.req(el, "z", l)?,
                startphi: self.num_or(el, "startphi", 0.0, a)?,
                deltaphi: self.full_turn_default(el, a, full)?,
            },
            "cone" => Shape::Cone {
                rmin1: self.num_or(el, "rmin1", 0.0, l)?,
                rmax1: self.req(el, "rmax1", l)?,
                rmin2: self.num_or(el, "rmin2", 0.0, l)?,
                rmax2: self.req(el, "rmax2", l)?,
                z: self.req(el, "z", l)?,
                startphi: self.num_or(el, "startphi", 0.0, a)?,
                deltaphi: self.full_turn_default(el, a, full)?,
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
            "torus" => Shape::Torus {
                rmin: self.num_or(el, "rmin", 0.0, l)?,
                rmax: self.req(el, "rmax", l)?,
                rtor: self.req(el, "rtor", l)?,
                startphi: self.num_or(el, "startphi", 0.0, a)?,
                deltaphi: self.req(el, "deltaphi", a)?,
            },
            "eltube" => Shape::Eltube {
                dx: self.req(el, "dx", l)?,
                dy: self.req(el, "dy", l)?,
                dz: self.req(el, "dz", l)?,
            },
            "ellipsoid" => Shape::Ellipsoid {
                ax: self.req(el, "ax", l)?,
                by: self.req(el, "by", l)?,
                cz: self.req(el, "cz", l)?,
                zcut1: self.num(el, "zcut1", l)?,
                zcut2: self.num(el, "zcut2", l)?,
            },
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
            "union" => Shape::Boolean(Box::new(self.boolean(el, BoolOp::Union)?)),
            "subtraction" => Shape::Boolean(Box::new(self.boolean(el, BoolOp::Subtraction)?)),
            "intersection" => Shape::Boolean(Box::new(self.boolean(el, BoolOp::Intersection)?)),
            _ => return err(el.span.start, format!("unsupported solid {}", label(el))),
        };
        Ok(shape)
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
            match c.name.as_str() {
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

    // -- structure ---------------------------------------------------------------------

    fn volume(&mut self, el: &Element) -> Result<Volume, E> {
        let assembly = el.name == "assembly";
        let (mut solid, mut material) = (None, None);
        let mut physvols = Vec::new();
        for c in &el.children {
            match c.name.as_str() {
                "physvol" => physvols.push(self.physvol(c)?),
                "solidref" if !assembly => {
                    let name = attr_ref(c)?;
                    solid = Some(self.solid_names.resolve(name, c.span.start).ok_or_else(
                        || E {
                            message: format!("<solidref ref='{name}'> names no solid"),
                            at: c.span.start,
                        },
                    )?);
                }
                "materialref" if !assembly => material = Some(attr_ref(c)?.to_string()),
                "auxiliary" => self.notice(
                    c,
                    format!("<auxiliary> in {} is read and ignored", label(el)),
                ),
                "replicavol" | "divisionvol" | "paramvol" => {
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
            src: src_of(el),
        })
    }

    fn physvol(&self, el: &Element) -> Result<Physvol, E> {
        let mut volume = None;
        let mut p = Placement::default();
        for c in &el.children {
            match c.name.as_str() {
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
            _ => Vec::new(),
        };
        if let Some(i) = find_cycle(self.solids.len(), solid_deps) {
            let s = &self.solids[i];
            return err(
                s.src.span.start,
                format!("solid '{}' uses itself", s.file_name),
            );
        }
        let volume_deps = |i: usize| self.volumes[i].physvols.iter().map(|p| p.volume).collect();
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
