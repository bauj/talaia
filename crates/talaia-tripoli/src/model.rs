//! Plain-data TRIPOLI-4 v12 geometry & composition document model.
//!
//! Values are stored in TRIPOLI-4's native units (cm, degrees) as written in the input
//! deck; conversion to Talaia's mm / radians happens in [`crate::build`].

use std::collections::BTreeMap;

use crate::lexer::Span;

/// A non-fatal notice emitted while reading or building a TRIPOLI-4 deck.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Notice {
    pub message: String,
}

/// Complete parsed TRIPOLI-4 geometry and material document.
#[derive(Clone, Debug, Default)]
pub struct Document {
    pub title: String,
    pub transforms: BTreeMap<i64, SurfaceTransform>,
    pub surfaces: BTreeMap<i64, Surface>,
    pub types: BTreeMap<i64, ShapeType>,
    /// Volumes in declaration order (declaration order matters for operators and lattices).
    pub volumes: Vec<Volume>,
    /// `COPY` directives in declaration order.
    pub copies: Vec<CopyDirective>,
    /// Material compositions keyed by uppercase name (original name stored in [`Composition`]).
    pub compositions: BTreeMap<String, Composition>,
    /// Volume-to-composition mapping (`GEOMCOMP`).
    pub geomcomp: GeomComp,
    pub notices: Vec<Notice>,
}

/// `TRANSFORM id MATRIX x0 y0 z0 m11..m33` (§7.5.16).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SurfaceTransform {
    pub id: i64,
    /// Pivot / change-of-origin `(x0, y0, z0)` in cm.
    pub origin: [f64; 3],
    /// Row-major orthogonal matrix `M`: `p_local = M^T * (p_world - origin) + origin`.
    pub matrix: [[f64; 3]; 3],
}

/// A `SURF` declaration (§7.5).
#[derive(Clone, Debug, PartialEq)]
pub struct Surface {
    pub id: i64,
    pub transform_id: Option<i64>,
    pub kind: SurfaceKind,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum SurfaceKind {
    PlaneX(f64),
    PlaneY(f64),
    PlaneZ(f64),
    /// `a*x + b*y + c*z + d = 0`, positive where `> 0`.
    Plane([f64; 4]),
    Sphere {
        center: [f64; 3],
        radius: f64,
    },
    CylX {
        y0: f64,
        z0: f64,
        radius: f64,
    },
    CylY {
        x0: f64,
        z0: f64,
        radius: f64,
    },
    CylZ {
        x0: f64,
        y0: f64,
        radius: f64,
    },
    Cyl {
        origin: [f64; 3],
        radius: f64,
        axis: [f64; 3],
    },
    ConeX {
        apex: [f64; 3],
        /// Half-apex angle in degrees.
        theta_deg: f64,
    },
    ConeY {
        apex: [f64; 3],
        theta_deg: f64,
    },
    ConeZ {
        apex: [f64; 3],
        theta_deg: f64,
    },
    Cone {
        apex: [f64; 3],
        theta_deg: f64,
        axis: [f64; 3],
    },
    /// Elliptic torus along X, Y, or Z (§7.5.14): `a` perpendicular to R, `b` parallel to R.
    Torus {
        axis: Axis,
        center: [f64; 3],
        r_major: f64,
        a: f64,
        b: f64,
    },
    /// `a*x² + b*y² + c*z² + d*xy + e*yz + f*xz + g*x + h*y + i*z + j = 0`.
    Quad([f64; 10]),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Axis {
    X,
    Y,
    Z,
}

/// Syntactic alias variant of a `TYPE` declaration needed for lossless write-back.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum TypeSyntax {
    #[default]
    Standard,
    /// `CYLINDRE` / `CYLINDER`: second parameter is full height (`2 * half_height`).
    CylinderFullHeight,
    /// `HEXAG` / `HEX`: first parameter is apothem (`0.5 * diameter`), no `theta_deg`.
    HexaApothem,
}

/// Source spans for a `TYPE` declaration, used for lossless byte-span patching.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct TypeSpans {
    /// Span covering the full `TYPE <id> <kw> <params...>` declaration.
    pub decl: Span,
    /// Span of the `<id>` token.
    pub id: Span,
    /// Span of the shape keyword token.
    pub keyword: Span,
    /// Spans of the numeric parameters in source order.
    pub params: Vec<Span>,
    /// Syntactic alias variant (`Standard`, `CylinderFullHeight`, `HexaApothem`).
    pub syntax: TypeSyntax,
}

/// A `TYPE` combinatorial shape template (§7.4).
#[derive(Clone, Debug, PartialEq)]
pub struct ShapeType {
    pub id: i64,
    pub kind: ShapeTypeKind,
    pub spans: TypeSpans,
}

#[derive(Clone, Debug, PartialEq)]
pub enum ShapeTypeKind {
    Sphere {
        radius: f64,
    },
    /// Full side lengths `hx, hy, hz` in cm.
    Box {
        hx: f64,
        hy: f64,
        hz: f64,
    },
    /// Cylinder along X/Y/Z: radius and **half-height** `h/2` in cm (§7.4.3).
    CylAxis {
        axis: Axis,
        radius: f64,
        half_height: f64,
    },
    /// Arbitrary-axis cylinder: radius, **half-height** `h/2`, axis vector (§7.4.4).
    Cyl {
        radius: f64,
        half_height: f64,
        axis: [f64; 3],
    },
    /// Cone: apex half-angle `theta_deg` and axis from apex to base (§7.4.5).
    /// Height is supplied on each `VOLU ... COMBI`.
    Cone {
        theta_deg: f64,
        axis: [f64; 3],
    },
    /// Generic parallelepiped: full lengths `(lu, lv, lw)` along vectors `(u, v, w)` (§7.4.6).
    Parallelepiped {
        lengths: [f64; 3],
        u: [f64; 3],
        v: [f64; 3],
        w: [f64; 3],
    },
    /// Hexagonal prism: inscribed diameter `diameter` (flat-to-flat), full `height`,
    /// orientation `theta_deg` (0 or 90) (§7.4.7).
    Hexa {
        axis: Axis,
        diameter: f64,
        height: f64,
        theta_deg: f64,
    },
    /// Circular torus: axis vector, major radius `r_major`, minor radius `r_minor` (§7.4.8).
    Torus {
        axis: [f64; 3],
        r_major: f64,
        r_minor: f64,
    },
    /// Legacy shorthand `TYPE id COMBI n s1 ... sn` (seen in minimal test decks).
    CombiSurfs(Vec<i64>),
}

/// Optional relative origin for a `COMBI` volume (§7.6.1.1).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum OriginRef {
    Absolute,
    Volume(i64),
    LatticeCell { lattice: i64, cell: [i64; 3] },
}

/// Left-to-right volume boolean operator (§7.8–7.9).
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum VolOp {
    Inte(Vec<i64>),
    Union(Vec<i64>),
    VMinus(Vec<i64>),
}

/// Lattice kind: `RESC` (parallelepiped) or `RESH` (hexagonal).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LatticeKind {
    Resc,
    Resh,
}

/// One level in a `LOWER_CELL` specification (§7.10.7.3).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LowerCellLevel {
    pub lattice: i64,
    pub volu: i64,
    pub cell: [i64; 3],
}

/// The body of a `VOLU` definition (§7.3–7.10).
#[derive(Clone, Debug, PartialEq)]
pub enum VolumeBody {
    Combi {
        type_id: i64,
        /// Center (or cone apex) in cm, relative to `origin_ref`.
        center: [f64; 3],
        /// Only present when `type_id` is a `CONE`.
        cone_height: Option<f64>,
        origin_ref: OriginRef,
    },
    Equa {
        plus: Vec<i64>,
        minus: Vec<i64>,
    },
    Rotation {
        source_vol: i64,
        axis: [f64; 3],
        angle_deg: f64,
        center: [f64; 3],
    },
    Lattice {
        kind: LatticeKind,
        ref_vol: i64,
        /// Repetitions `(ni, nj, nk)` (for `RESH`, `nj == ni`).
        counts: [i64; 3],
        /// 1-based indices of the reference cell (default `[1, 1, 1]`).
        basis: [i64; 3],
        except: Vec<[i64; 3]>,
        keep: Option<Vec<[i64; 3]>>,
        /// Hexagonal `MATCH` keyword (keep exact cell bounds instead of clipping to outer hex).
        hex_match: bool,
    },
    CellReplace {
        cell: [i64; 3],
        lattice: i64,
        replace_vol: i64,
    },
    LowerCell {
        /// Ordered from innermost lattice to outermost lattice, as written in the deck.
        levels: Vec<LowerCellLevel>,
    },
}

/// Source spans for a `VOLU ... COMBI` declaration, used for lossless write-back.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct CombiVolSpans {
    /// Span of the `<type_id>` token after `COMBI`.
    pub type_id: Span,
    /// Spans of the `[x, y, z]` coordinate tokens, or `None` if shorthand omitted them.
    pub center: Option<[Span; 3]>,
    /// Zero-width span right after `type_id` where ` x y z` can be inserted for shorthand `VOLU`s.
    pub center_insert: Span,
    /// Span of the cone height token when `type_id` is a `CONE`.
    pub cone_height: Option<Span>,
    /// Span of the `V_ORIGIN` target volume ID token, if present.
    pub v_origin_id: Option<Span>,
}

/// A `VOLU` declaration (§7.3.6).
#[derive(Clone, Debug, PartialEq)]
pub struct Volume {
    pub id: i64,
    pub name: Option<String>,
    pub body: VolumeBody,
    /// `INTE`, `UNION`, `VMINUS` in left-to-right source order (§7.9.1).
    pub ops: Vec<VolOp>,
    /// `SMASH` / `ECRASE` target volume IDs (evaluated last, §7.9.2).
    pub smash: Vec<i64>,
    pub fictive: bool,
    pub vol_except: bool,
    pub combi_spans: Option<CombiVolSpans>,
}

/// `COPY vol X Y Z PLUS inc ... ENDC` (§7.11).
#[derive(Clone, Debug, PartialEq)]
pub struct CopyDirective {
    pub source_vol: i64,
    pub copies: Vec<CopyTarget>,
}

#[derive(Clone, Debug, PartialEq)]
pub struct CopyTarget {
    pub center: [f64; 3],
    pub increment: i64,
    pub center_spans: [Span; 3],
}

/// A material composition from `COMPOSITION` (Ch. 10).
#[derive(Clone, Debug, PartialEq)]
pub struct Composition {
    pub name: String,
    pub temperature_k: f64,
    pub kind: CompositionKind,
}

#[derive(Clone, Debug, PartialEq)]
pub enum CompositionKind {
    /// `DENSITY`: density in g/cm³, with mass fractions (`nb_atom == false`) or
    /// molecular atom counts (`nb_atom == true`).
    Density {
        density: f64,
        nb_atom: bool,
        nuclides: Vec<(String, f64)>,
    },
    /// `POINT_WISE` or `MULTIGROUP`: atoms per `1e-24 cm³` (atoms / (barn·cm)).
    PointWise { nuclides: Vec<(String, f64)> },
    /// `MULTIGROUP_HOMOGENEOUS` (no explicit isotopic composition in deck).
    Homogeneous,
}

/// Volume-to-composition associations from `GEOMCOMP` (Ch. 11).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub enum GeomComp {
    #[default]
    Empty,
    AllVolumes(String),
    ByVolume(BTreeMap<i64, String>),
}
