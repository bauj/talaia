//! What the reader gives: a GDML document as plain data.
//!
//! Every value is evaluated, in mm and radians, with no `<define>` reference left.
//! Every element keeps where it came from in the file ([`Src`]), for write-back
//! (design.md, section 8.6). References between solids and volumes are indices.

use std::borrow::Cow;
use std::ops::Range;

use talaia::{Affine, TransformError, Vec3};

use crate::convention;

/// Bytes of the source file.
pub type Span = Range<usize>;

/// Where an element and its attribute values are in the file.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Src {
    /// From `<` to the end of the element.
    pub span: Span,
    /// The raw value of each attribute, between the quotes. Names are borrowed from
    /// [`ATTR_NAMES`] when listed there, so that a large file does not copy them all.
    pub attrs: Vec<(Cow<'static, str>, Span)>,
}

/// The attribute names GDML defines, sorted, for [`Src::attrs`].
pub const ATTR_NAMES: &[&str] = &[
    "A",
    "D",
    "MEE",
    "N",
    "P",
    "T",
    "Z",
    "alpha",
    "alpha1",
    "alpha2",
    "aunit",
    "ax",
    "axis",
    "by",
    "copynumber",
    "cz",
    "deltaphi",
    "deltatheta",
    "dx",
    "dy",
    "dz",
    "formula",
    "inst",
    "lunit",
    "n",
    "name",
    "number",
    "numsides",
    "offset",
    "outst",
    "phi",
    "r",
    "ref",
    "rhi",
    "rlo",
    "rmax",
    "rmax1",
    "rmax2",
    "rmin",
    "rmin1",
    "rmin2",
    "rtor",
    "scale",
    "scalingFactor",
    "startphi",
    "starttheta",
    "state",
    "theta",
    "type",
    "unit",
    "v1x",
    "v1y",
    "v2x",
    "v2y",
    "v3x",
    "v3y",
    "v4x",
    "v4y",
    "v5x",
    "v5y",
    "v6x",
    "v6y",
    "v7x",
    "v7y",
    "v8x",
    "v8y",
    "value",
    "width",
    "x",
    "x1",
    "x2",
    "x3",
    "x4",
    "xOffset",
    "y",
    "y1",
    "y2",
    "yOffset",
    "z",
    "zOrder",
    "zPosition",
    "zcut",
    "zmax",
];

/// `name` as stored in [`Src::attrs`]: borrowed from [`ATTR_NAMES`], or copied.
pub fn attr_name(name: &str) -> Cow<'static, str> {
    match ATTR_NAMES.binary_search(&name) {
        Ok(i) => Cow::Borrowed(ATTR_NAMES[i]),
        Err(_) => Cow::Owned(name.to_string()),
    }
}

impl Src {
    pub fn attr(&self, name: &str) -> Option<&Span> {
        self.attrs.iter().find(|a| a.0 == name).map(|a| &a.1)
    }
}

/// A GDML file.
#[derive(Clone, Debug)]
pub struct Document {
    /// In file order. Booleans refer to earlier entries.
    pub solids: Vec<Solid>,
    /// `volume`s and `assembly`s, in file order.
    pub volumes: Vec<Volume>,
    /// `<materials>`, each kind in file order. A component refers to an earlier entry.
    pub isotopes: Vec<Isotope>,
    pub elements: Vec<Element>,
    pub materials: Vec<Material>,
    /// Index in `volumes` of the volume `<setup><world>` names: a volume, or an assembly
    /// as ROOT allows (then the geometry has no world solid).
    pub world: usize,
    /// What the reader did not take as it is: elements read and ignored, defaults it
    /// chose, names defined twice. Never errors: those stop the reading.
    pub notices: Vec<Notice>,
}

#[derive(Clone, Debug, PartialEq)]
pub struct Notice {
    pub message: String,
    pub span: Span,
}

#[derive(Clone, Debug, PartialEq)]
pub struct Solid {
    /// Unique in the document: the name in the file, or `<name>_2`, `<name>_3`… when the
    /// file defines it again.
    pub name: String,
    /// The name in the file.
    pub file_name: String,
    pub shape: Shape,
    pub src: Src,
}

/// A solid's parameters, as GDML gives them (full or half lengths as in the file), in mm
/// and radians.
#[derive(Clone, Debug, PartialEq)]
pub enum Shape {
    /// Full lengths.
    Box { x: f64, y: f64, z: f64 },
    /// `z` is the full length.
    Tube {
        rmin: f64,
        rmax: f64,
        z: f64,
        startphi: f64,
        deltaphi: f64,
    },
    /// `z` is the full length.
    Cone {
        rmin1: f64,
        rmax1: f64,
        rmin2: f64,
        rmax2: f64,
        z: f64,
        startphi: f64,
        deltaphi: f64,
    },
    /// A tube cut by two planes through (0, 0, ∓z/2) with outward normals `low` and
    /// `high`, unitless and as written, not normalised (low z < 0, high z > 0). `z` is the
    /// full length.
    CutTube {
        rmin: f64,
        rmax: f64,
        z: f64,
        startphi: f64,
        deltaphi: f64,
        low: Vec3,
        high: Vec3,
    },
    Sphere {
        rmin: f64,
        rmax: f64,
        startphi: f64,
        deltaphi: f64,
        starttheta: f64,
        deltatheta: f64,
    },
    Torus {
        rmin: f64,
        rmax: f64,
        rtor: f64,
        startphi: f64,
        deltaphi: f64,
    },
    /// Half-axes and half length.
    Eltube { dx: f64, dy: f64, dz: f64 },
    /// Semi-axes; a cut is `None` when the file has no such attribute (no cut, the
    /// schema's default).
    Ellipsoid {
        ax: f64,
        by: f64,
        cz: f64,
        zcut1: Option<f64>,
        zcut2: Option<f64>,
    },
    /// Full lengths.
    Trd {
        x1: f64,
        x2: f64,
        y1: f64,
        y2: f64,
        z: f64,
    },
    /// Full lengths.
    Para {
        x: f64,
        y: f64,
        z: f64,
        alpha: f64,
        theta: f64,
        phi: f64,
    },
    /// Full lengths.
    Trap {
        z: f64,
        theta: f64,
        phi: f64,
        y1: f64,
        x1: f64,
        x2: f64,
        alpha1: f64,
        y2: f64,
        x3: f64,
        x4: f64,
        alpha2: f64,
    },
    /// The (x, y) vertices v1…v8 (v1–v4 at −dz) and the half height.
    Arb8 { vertices: [[f64; 2]; 8], dz: f64 },
    /// `<zplane>`s in file order: at least two, z monotonic (increasing or decreasing),
    /// rmin ≤ rmax on each. Consecutive planes may share a z (a step in radius).
    Polycone {
        startphi: f64,
        deltaphi: f64,
        planes: Vec<ZPlane>,
    },
    /// A polycone whose sections are regular polygons of `numsides` equal sides between
    /// `startphi` and `startphi + deltaphi`, the first corner at `startphi`. A plane's rmin
    /// and rmax are the distances from the axis to the sides (apothems, not corner radii),
    /// as Geant4 and ROOT read them. The planes follow the polycone's rules.
    Polyhedra {
        startphi: f64,
        deltaphi: f64,
        numsides: u32,
        planes: Vec<ZPlane>,
    },
    /// A polygon extruded through z sections, each a copy of it scaled about the origin
    /// and shifted: at least 3 vertices, at least 2 sections, z never decreasing. The
    /// vertices are as written, clockwise or not (Geant4 reverses an anticlockwise
    /// polygon, ROOT reads both).
    Xtru {
        vertices: Vec<Vertex2>,
        sections: Vec<Section>,
    },
    /// A full sphere.
    Orb { r: f64 },
    /// A tube whose inner and outer surfaces are hyperboloids: radius `rmin` (`rmax`) at
    /// z = 0, opening at the stereo angle `inst` (`outst`) to the z axis, as written (the
    /// sign does not matter). `z` is the full length.
    Hype {
        rmin: f64,
        rmax: f64,
        inst: f64,
        outst: f64,
        z: f64,
    },
    /// A paraboloid of revolution, radius `rlo` at z = −dz and `rhi` at z = +dz (`dz` is
    /// the half length).
    Paraboloid { rlo: f64, rhi: f64, dz: f64 },
    /// An elliptical cone with its apex at z = zmax: the semi-axes at height z are
    /// `dx·(zmax − z)` and `dy·(zmax − z)` (`dx`, `dy` unitless), cut at z = ±zcut. `zcut`
    /// is as written; Geant4 and ROOT take it as at most zmax.
    Elcone {
        dx: f64,
        dy: f64,
        zmax: f64,
        zcut: f64,
    },
    /// A polycone given by its (r, z) outline, as written: at least 3 points, r ≥ 0, the
    /// outline not crossing itself.
    GenericPolycone {
        startphi: f64,
        deltaphi: f64,
        points: Vec<RzPoint>,
    },
    /// Another solid (index in [`Document::solids`]) scaled along x, y, z
    /// about its origin; a negative factor mirrors it.
    Scaled {
        solid: usize,
        scale: Vec3,
        scale_src: Option<Src>,
    },
    /// Another solid (index in [`Document::solids`]) scaled (±1 mirrors), rotated and
    /// moved: see [`Placement::reflected_transform`]. GDML's older way to mirror a solid.
    Reflected { solid: usize, placement: Placement },
    /// Boxed: two placements with their sources make it far larger than the others.
    Boolean(Box<Boolean>),
    /// GDML `<multiUnion>` (Geant4 `G4MultiUnion`): union of positioned/rotated nodes.
    MultiUnion(Vec<MultiUnionNode>),
}

/// A `<zplane>` of a polycone or polyhedra, in mm.
#[derive(Clone, Debug, PartialEq)]
pub struct ZPlane {
    pub z: f64,
    pub rmin: f64,
    pub rmax: f64,
    pub src: Src,
}

/// An `<rzpoint>` of a genericPolycone, in mm.
#[derive(Clone, Debug, PartialEq)]
pub struct RzPoint {
    pub r: f64,
    pub z: f64,
    pub src: Src,
}

/// A `<twoDimVertex>` of an xtru, in mm.
#[derive(Clone, Debug, PartialEq)]
pub struct Vertex2 {
    pub x: f64,
    pub y: f64,
    pub src: Src,
}

/// A `<section>` of an xtru: at `z`, the polygon is scaled by `scale` (> 0) about the
/// origin and then shifted by `offset`. Lengths in mm.
#[derive(Clone, Debug, PartialEq)]
pub struct Section {
    pub z: f64,
    pub offset: [f64; 2],
    pub scale: f64,
    pub src: Src,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BoolOp {
    Union,
    Subtraction,
    Intersection,
}

#[derive(Clone, Debug, PartialEq)]
pub struct Boolean {
    pub op: BoolOp,
    /// Indices in [`Document::solids`].
    pub first: usize,
    pub second: usize,
    /// `firstposition`/`firstrotation`; identity when absent.
    pub first_placement: Placement,
    pub second_placement: Placement,
}

/// One `<multiUnionNode>` child of a `<multiUnion>` solid.
#[derive(Clone, Debug, PartialEq)]
pub struct MultiUnionNode {
    pub name: String,
    /// Index in [`Document::solids`].
    pub solid: usize,
    /// `position`/`rotation` (operand convention, same as a boolean's `second`); identity when absent.
    pub placement: Placement,
    pub src: Src,
}

/// A position, rotation and scale as GDML gives them. What they mean depends on where
/// they are (design.md, section 5): see [`Placement::physvol_transform`] and
/// [`Placement::operand_transform`].
#[derive(Clone, Debug, PartialEq)]
pub struct Placement {
    /// mm.
    pub position: Vec3,
    /// The GDML angles, in radians.
    pub rotation: Vec3,
    /// 1 or −1 per axis (a mirror); only a `physvol` or a `reflectedSolid` has one.
    pub scale: Vec3,
    /// The elements holding the values: inline, or the `<define>` entry a ref names.
    pub position_src: Option<Src>,
    pub rotation_src: Option<Src>,
    pub scale_src: Option<Src>,
}

impl Default for Placement {
    fn default() -> Placement {
        Placement {
            position: [0.0; 3],
            rotation: [0.0; 3],
            scale: [1.0; 3],
            position_src: None,
            rotation_src: None,
            scale_src: None,
        }
    }
}

impl Placement {
    /// The engine transform (mother → daughter) of a `physvol` placed this way.
    pub fn physvol_transform(&self) -> Result<Affine, TransformError> {
        convention::physvol_transform(self.position, self.rotation, self.scale)
    }

    /// The engine transform (boolean → operand) of a boolean operand placed this way.
    pub fn operand_transform(&self) -> Result<Affine, TransformError> {
        convention::operand_transform(self.position, self.rotation)
    }

    /// The engine transform (reflected solid → its solid) of a `reflectedSolid`: the
    /// solid's point q is at `R·S·q + pos`, as Geant4 builds it (`G4Transform3D(R, pos) *
    /// G4Scale3D(S)`, the rotation not inverted, as for a boolean operand).
    pub fn reflected_transform(&self) -> Result<Affine, TransformError> {
        convention::reflected_transform(self.position, self.rotation, self.scale)
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct Volume {
    /// Unique in the document, as [`Solid::name`].
    pub name: String,
    pub file_name: String,
    pub kind: VolumeKind,
    pub physvols: Vec<Physvol>,
    /// `<divisionvol>`s, as written: at most one, and then no `physvol`. Their copies come
    /// from [`Division::expand`].
    pub divisions: Vec<Division>,
    pub src: Src,
}

#[derive(Clone, Debug, PartialEq)]
pub struct Isotope {
    /// Unique in the document, as [`Solid::name`].
    pub name: String,
    pub file_name: String,
    pub z: f64,
    /// Number of nucleons.
    pub n: f64,
    /// Molar mass, g/mole.
    pub a: f64,
    pub src: Src,
}

#[derive(Clone, Debug, PartialEq)]
pub struct Element {
    pub name: String,
    pub file_name: String,
    pub formula: Option<String>,
    pub z: Option<f64>,
    pub n: Option<f64>,
    pub kind: ElementKind,
    pub src: Src,
}

#[derive(Clone, Debug, PartialEq)]
pub enum ElementKind {
    /// `<atom>`: molar mass in g/mole.
    Simple { a: f64 },
    /// `<fraction>`s: (index in [`Document::isotopes`], abundance) as the file gives them.
    Isotopes(Vec<(usize, f64)>),
}

#[derive(Clone, Debug, PartialEq)]
pub struct Material {
    pub name: String,
    pub file_name: String,
    pub formula: Option<String>,
    /// g/cm3.
    pub density: f64,
    pub state: State,
    /// K, when given.
    pub temperature: Option<f64>,
    /// Pa, when given.
    pub pressure: Option<f64>,
    /// Mean excitation energy, eV, when given.
    pub mee: Option<f64>,
    pub composition: Composition,
    pub src: Src,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum State {
    #[default]
    Undefined,
    Solid,
    Liquid,
    Gas,
}

/// What a material is made of, as the file gives it: nothing is normalised.
#[derive(Clone, Debug, PartialEq)]
pub enum Composition {
    /// `Z` and `<atom>` on the material itself; molar mass in g/mole.
    Simple { z: f64, a: f64 },
    /// `<fraction>`s: (component, mass fraction).
    Fractions(Vec<(Component, f64)>),
    /// `<composite>`s: (index in [`Document::elements`], number of atoms per molecule).
    Atoms(Vec<(usize, u32)>),
    /// Only a density (ROOT writes these for a TGeoMaterial with no element).
    Unknown,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Component {
    /// Index in [`Document::elements`].
    Element(usize),
    /// Index in [`Document::materials`], an earlier one.
    Material(usize),
}

#[derive(Clone, Debug, PartialEq)]
pub enum VolumeKind {
    /// A `volume`: a solid (index in [`Document::solids`]) and a material name: the unique
    /// name of the material `<materialref>` names, or the name as written when
    /// `<materials>` defines none (a Geant4 NIST name such as `G4_AIR`).
    Volume { solid: usize, material: String },
    /// An `assembly`: no solid, no material.
    Assembly,
}

/// A `<divisionvol>`: its volume is cut along `axis` into copies of `volume`, whose
/// daughters and material each copy takes, and whose solid is replaced by the cell shape
/// computed from the divided volume's (as Geant4 and ROOT do).
#[derive(Clone, Debug, PartialEq)]
pub struct Division {
    pub name: Option<String>,
    /// Index in [`Document::volumes`].
    pub volume: usize,
    pub axis: Axis,
    /// 0 when absent; then `width` gives the count.
    pub number: i64,
    /// mm or rad; 0 when absent, and then `number` gives the width.
    pub width: f64,
    /// From the low end of the axis (−half length, rmin, startphi); mm or rad. For a
    /// replica, as Geant4 takes it: unused along x, y, z (the copies are centred), from
    /// the axis (r = 0, φ = 0) along ρ and φ.
    pub offset: f64,
    /// A `<replicavol>`: Geant4's replica, read as a division with the offset above. Its
    /// number and width are both given.
    pub replica: bool,
    pub src: Src,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Axis {
    X,
    Y,
    Z,
    Rho,
    Phi,
}

#[derive(Clone, Debug, PartialEq)]
pub struct Physvol {
    pub name: Option<String>,
    /// Index in [`Document::volumes`].
    pub volume: usize,
    pub copy_number: i64,
    pub placement: Placement,
    pub src: Src,
}
