//! The exporter's file as written (`tools/root-export/export.py`, format "talaia-root"
//! version 1): ROOT's own values, lengths in cm, angles in degrees, densities in g/cm3.

use serde::Deserialize;

/// The format version this reader reads.
pub const VERSION: u32 = 1;

#[derive(Clone, Debug, Deserialize)]
pub struct Document {
    pub format: String,
    pub version: u32,
    /// The ROOT version that exported it.
    pub root: String,
    /// The input file's name.
    pub source: String,
    pub units: Units,
    /// Index in [`Document::volumes`].
    pub top: usize,
    pub shapes: Vec<Shape>,
    pub materials: Vec<Material>,
    pub volumes: Vec<Volume>,
}

#[derive(Clone, Debug, Deserialize, PartialEq)]
pub struct Units {
    pub length: String,
    pub angle: String,
    pub density: String,
}

/// A local → mother map: a point q is at `r·q + t` (r row by row).
#[derive(Clone, Copy, Debug, Deserialize, PartialEq)]
pub struct Matrix {
    pub r: [f64; 9],
    pub t: [f64; 3],
}

#[derive(Clone, Debug, Deserialize)]
pub struct Shape {
    pub name: String,
    /// The TGeo class it came from.
    pub root_class: String,
    /// A run-time shape (parameters taken from the mother; ROOT resolves them per node).
    #[serde(default)]
    pub runtime: bool,
    #[serde(flatten)]
    pub kind: ShapeKind,
}

#[derive(Clone, Copy, Debug, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "lowercase")]
pub enum BoolOp {
    Union,
    Subtraction,
    Intersection,
}

/// Half lengths, as ROOT keeps them.
#[derive(Clone, Debug, Deserialize, PartialEq)]
#[serde(tag = "kind", rename_all = "lowercase")]
pub enum ShapeKind {
    /// TGeoBBox, centred on `origin`.
    Box {
        dx: f64,
        dy: f64,
        dz: f64,
        origin: [f64; 3],
    },
    /// TGeoTube, TGeoTubeSeg.
    Tube {
        rmin: f64,
        rmax: f64,
        dz: f64,
        phi1: f64,
        phi2: f64,
    },
    Ctub {
        rmin: f64,
        rmax: f64,
        dz: f64,
        phi1: f64,
        phi2: f64,
        nlow: [f64; 3],
        nhigh: [f64; 3],
    },
    /// TGeoCone, TGeoConeSeg.
    Cone {
        dz: f64,
        rmin1: f64,
        rmax1: f64,
        rmin2: f64,
        rmax2: f64,
        phi1: f64,
        phi2: f64,
    },
    Sphere {
        rmin: f64,
        rmax: f64,
        theta1: f64,
        theta2: f64,
        phi1: f64,
        phi2: f64,
    },
    Torus {
        r: f64,
        rmin: f64,
        rmax: f64,
        phi1: f64,
        dphi: f64,
    },
    Eltu {
        a: f64,
        b: f64,
        dz: f64,
    },
    Para {
        x: f64,
        y: f64,
        z: f64,
        alpha: f64,
        theta: f64,
        phi: f64,
    },
    Trd1 {
        dx1: f64,
        dx2: f64,
        dy: f64,
        dz: f64,
    },
    Trd2 {
        dx1: f64,
        dx2: f64,
        dy1: f64,
        dy2: f64,
        dz: f64,
    },
    /// TGeoTrap (half lengths in cm, angles in degrees).
    Trap {
        dz: f64,
        theta: f64,
        phi: f64,
        h1: f64,
        bl1: f64,
        tl1: f64,
        alpha1: f64,
        h2: f64,
        bl2: f64,
        tl2: f64,
        alpha2: f64,
    },
    /// TGeoArb8, TGeoGtra (and older TGeoTrap exports): vertices 0–3 at −dz, 4–7 at +dz.
    Arb8 {
        dz: f64,
        vertices: [[f64; 2]; 8],
    },
    Pcon {
        phi1: f64,
        dphi: f64,
        z: Vec<f64>,
        rmin: Vec<f64>,
        rmax: Vec<f64>,
    },
    Pgon {
        phi1: f64,
        dphi: f64,
        nedges: u32,
        z: Vec<f64>,
        rmin: Vec<f64>,
        rmax: Vec<f64>,
    },
    Xtru {
        x: Vec<f64>,
        y: Vec<f64>,
        z: Vec<f64>,
        x0: Vec<f64>,
        y0: Vec<f64>,
        scale: Vec<f64>,
    },
    Paraboloid {
        rlo: f64,
        rhi: f64,
        dz: f64,
    },
    /// Stereo angles in degrees.
    Hype {
        rmin: f64,
        rmax: f64,
        stin: f64,
        stout: f64,
        dz: f64,
    },
    Halfspace {
        point: [f64; 3],
        normal: [f64; 3],
    },
    /// Operands are indices in [`Document::shapes`]; their matrices map the operand's
    /// frame into the composite's.
    Composite {
        op: BoolOp,
        left: usize,
        right: usize,
        left_matrix: Option<Matrix>,
        right_matrix: Option<Matrix>,
    },
    /// TGeoScaledShape: the point q of `shape` is at `scale·q`.
    Scaled {
        shape: usize,
        scale: [f64; 3],
    },
    /// A class the format does not describe, by its box.
    Unsupported {
        dx: f64,
        dy: f64,
        dz: f64,
        origin: [f64; 3],
    },
}

#[derive(Clone, Debug, Deserialize)]
pub struct Material {
    pub name: String,
    pub density: f64,
    pub a: f64,
    pub z: f64,
    /// TGeoMaterial's EGeoMaterialState.
    pub state: i32,
    pub temperature: f64,
    /// For a mixture: its elements and their mass fractions.
    pub elements: Vec<Element>,
}

#[derive(Clone, Debug, Deserialize)]
pub struct Element {
    pub name: String,
    pub z: f64,
    pub a: f64,
    pub w: f64,
}

#[derive(Clone, Debug, Deserialize)]
pub struct Volume {
    pub name: String,
    /// `None` for an assembly.
    pub shape: Option<usize>,
    pub material: Option<usize>,
    pub medium: Option<String>,
    /// In the mother's order, which decides MANY priorities.
    pub nodes: Vec<Node>,
    pub division: Option<Division>,
}

#[derive(Clone, Debug, Deserialize)]
pub struct Node {
    pub name: String,
    pub copy: i64,
    pub volume: usize,
    /// `None`: the identity.
    pub matrix: Option<Matrix>,
    /// Placed with AddNodeOverlap.
    pub many: bool,
}

/// How ROOT divided a volume (information only: the copies are plain nodes).
#[derive(Clone, Debug, Deserialize)]
pub struct Division {
    pub finder: String,
    pub axis: i32,
    pub ndiv: i32,
    pub start: f64,
    pub step: f64,
}
