# Talaia: design note

Status: draft, 2026-11-19 (third version: after a review focused on ROOT support, then
refocused on interactivity and editing, with no tie to any particular CAD tool). This note
fixes the scope, the data model, the tracing contract, the interactive editing and what is
taken from llevant. Updated 2026-11-20 as milestones 1 and most of 2 were built; what is
built so far is listed in section 12.

Statements marked *(to verify)* come from the review without having been checked in source.

## 1. What it is

A fast, exact geometry engine and renderer for **CSG geometries from GDML and ROOT**, written
in Rust:

- 2D slices with exact boundaries, and 3D views (CPU and GPU), in a desktop viewer and as PNG;
- which volume is at a point, and what a line crosses, with full placement paths;
- **geometry checks**: daughters that overlap each other, and daughters that stick out of
  their mother. Two methods:
  - exact along lines;
  - a conservative box pass that proves a region empty or locates it (section 7);
- **an interactive viewer with editing**, with llevant's interactivity:
  - 3D and an exact slice side by side;
  - selection rules, hiding, ghosts, cutaways, ruler, inspector, problems list;
  - **live edits**: drag a placement or a boolean operand, scrub a solid's parameters,
    move a surface. Views, and the overlap check of what moved, follow in milliseconds, so
    overlaps can be broken by hand while watching them (section 8);
  - edits written back to the input.

**Later: scores and tallies projected on the geometry.** These are results that a transport
code computed on this geometry: Geant4 scorers and scoring meshes, per-volume scores,
MCNP-style tallies. They will be drawn over it, a value per volume colouring that volume, and
mesh values drawn over the slices and the 3D views. This follows llevant's fields and its
Results workspace (llevant `docs/internals/rendering.md` "Fields", `docs/guide/viewer.md` "Tally
results"). Read those in full before designing it. Not in the first version, but the
data model and the views must not rule it out (section 12, item 8).

Inputs:

- **GDML**, from any producer: Geant4 applications, CAD→CSG converters, hand-written files,
  ROOT's GDML export as a fallback;
- **ROOT geometries**, through a small PyROOT exporter to Talaia's own versioned file
  format (section 3.2), not through ROOT's GDML export. Section 3.3 explains why.

**Inspiration and code source: llevant** (the MCNP geometry engine, `/storage/Projects/llevant`).
Its developers agreed to the reuse, and to the ported code being distributed under
Talaia's licence, LGPL-2.1-or-later (decided 2026-11-19; llevant itself is EUPL-1.2). Talaia is a new project, not a
fork: llevant's data model is MCNP's (half-space cells, universes, fills, lattices), while
this one is GDML/ROOT's (bounded solids, logical and physical volumes, mother material by
default). What is ported is listed in section 9.

### Prior art, and the niche

- **ROOT:**
  - TGeoPainter has a CPU raytracer. TGeoChecker finds overlaps by sampling points.
  - JSROOT draws meshes, with booleans approximated by three.js CSG *(to verify)*.
- **Geant4:**
  - `G4PVPlacement::CheckOverlaps` samples points on daughter surfaces.
  - Before 10.0, a line and grid test existed (`/geometry/test/grid_test`) *(to verify)*. So
    "lines instead of points" alone is not new.
- **VecGeom:** solid-based navigation on CPU and CUDA. Its newer surface model covered few
  solids in 2023. It has a TGeo converter (`RootGeoManager`) whose shape mappings are worth
  reading.
- **Celeritas / ORANGE, the closest prior art:**
  - `g4org` converts Geant4 geometry to surface-based CSG "units", with a background volume
    (mother by default) or an explicit interior.
  - It inlines childless and singleton logical volumes into their parent.
  - It runs on CPU, NVIDIA and AMD GPUs, and has a raytracer.

**Talaia's niche:**
- exact 2D slices;
- a deterministic checker, exact along lines and able to prove regions empty with boxes;
- **interactive repair**: none of the tools above lets you move a volume and watch its
  overlaps appear or vanish live, then write the fix back to the GDML or ROOT input;
- GDML and ROOT in one tool, with a Python module;
- wgpu (Vulkan, Metal, D3D12; no CUDA).

### Out of scope (deliberately)

- **Tessellated solids** (`tessellated`, `tet`, `TGeoTessellated`). The tool is for CSG
  geometry (CAD converted to CSG, for example with GEOUNED, is CSG too). They are reported as
  unsupported, never dropped.
- **Geant4's twisted solids** (`twistedbox`, `twistedtrd`, `twistedtrap`, `twistedtubs`). They
  twist by an angle linear in z, which is not a quadric. They get an "unsupported" status.
  ROOT's TGeoGtra is *not* in this group: it is an arb8 (section 5).
- Transport, and building geometry from scratch (it is not a modeller). Talaia reads,
  shows, checks and **edits** existing geometry: changes to parameters, transforms and
  placements, written back to the input (section 8). Adding and deleting volumes are
  later possibilities.
- **Reading `.root` files natively in Rust.**
  - The Rust ROOT readers (oxyroot, root-io) target TTrees.
  - Decoding TGeo objects from streamers means reimplementing TStreamerInfo decoding,
    compression, references and schema evolution for about 40 classes: months of work.
  - The PyROOT exporter costs about 1–2 weeks.
  - Revisit only if users cannot run Python with ROOT.

## 2. Language and stack

Rust (decided 2026-11-19). The reasons:

- the code worth porting is Rust (section 9);
- wgpu runs one WGSL shader on Vulkan, Metal and D3D12;
- egui is the viewer UI;
- rayon threads share one read-only model (section 7.1);
- PyO3 gives abi3 Python wheels for scripting and notebooks.

ROOT and Geant4 are used only from Python: the ROOT exporter and the oracles (section 11).
Neither is linked.

## 3. Supported input

### 3.1 GDML

The first version takes the common CSG solids below, then the rest of the list after the
table.

| GDML solid | Parameters | Lowered to (section 5) |
|---|---|---|
| `box` | x, y, z (full lengths) | 6 planes |
| `tube` | rmin, rmax, z, startphi, deltaphi | cylinders, 2 z-planes, φ wedge |
| `cone` | rmin1, rmax1, rmin2, rmax2, z, startphi, deltaphi | cones (or cylinders), 2 z-planes, φ wedge |
| `sphere` | rmin, rmax, startphi, deltaphi, starttheta, deltatheta | spheres, θ cones (one nappe; θ = 90° → plane), φ wedge |
| `torus` | rmin, rmax, rtor, startphi, deltaphi | tori, φ wedge |
| `eltube` | dx, dy, dz | elliptic cylinder quadric, 2 planes |
| `ellipsoid` | ax, by, cz, zcut1, zcut2 | ellipsoid quadric, 2 planes |
| `trd` | x1, x2, y1, y2, z | 6 planes |
| `para` | x, y, z, alpha, theta, phi | 6 planes |
| `trap` | z, theta, phi, y1, x1, x2, alpha1, y2, x3, x4, alpha2 | 6 planes |
| `arb8` | 8 (x, y) vertices, dz | 2 z-planes plus 4 lateral faces: planes, or quadrics when twisted (section 5) |
| `union`, `subtraction`, `intersection` | first, second, position/rotation (and first position/rotation) | OR / AND-NOT / AND of programs |

An ellipsoid's missing `zcut1` or `zcut2` is no cut: the schema's defaults (∓1e6), which
ROOT uses and Geant4 gets when it validates against the schema (its reader alone starts
both at 0). A cut written as 0 is a plane at z = 0, in both. Both written as 0 is no cut,
as `G4Ellipsoid` reads it, with a notice: ROOT reads only the plane z = 0, an empty
solid (decided 2026-11-20, after measuring ROOT on the ten cases of
`crates/talaia-gdml/tests/data/points/ellipsoids.gdml`; the both-0 case is left out of it).

Structure:

- `define`: constants, variables, positions, rotations, quantities, expressions;
- `materials` (isotopes, elements, materials by fraction or by atom count, density);
- `solids`, `structure` (`volume` with `materialref`, `solidref`, `physvol` with
  `volumeref`, `position`/`rotation` or their refs, `copynumber`);
- `setup` (world volume).

Then, sharing their lowering with ROOT (section 3.2):

- `cutTube`, `hype`, `paraboloid`, `elcone`, `orb`;
- `polycone`, `genericPolycone`, `polyhedra`, `xtru`;
  - a polyhedra's zplane radii are distances to the sides (apothems), its first corner at
    startphi (Geant4 and ROOT); `numsides` is required;
  - an xtru keeps its vertices and sections as written, in file order (Geant4; ROOT
    stores each section at its `zOrder`), clockwise or not; equal section z is a step
    (ROOT reads it, Geant4 refuses it); a self-crossing polygon is a notice, as in ROOT;
  - a genericPolycone (Geant4 only: ROOT does not read it) must not cross itself; it is
    lowered as z slabs (section 5);
- `scaledSolid`, `reflectedSolid`;
  - `reflectedSolid` follows Geant4: the solid's point q is at `R·S·q + pos`, the rotation
    not inverted (as for a boolean operand). ROOT calls it obsolete, ignores its units and
    inverts the rotation;
- `assembly`;
- `divisionvol` and `replicavol`, expanded;
  - a `divisionvol` is kept as written, and `Division::expand` gives its copies, as
    Geant4's division parameterisations and ROOT's `Divide` build them: the cell is the
    divided volume's solid cut to its range (the `volumeref`'s own solid is replaced; its
    daughters and material are kept), the offset is measured from the axis's low end
    (−half length, rmin, startphi), copies are numbered from 0 as in Geant4;
  - a tube, cone or polycone over a full turn divides along φ from 0°, whatever its
    startphi: Geant4 resets it, and ROOT reads such a tube or cone without one (ROOT keeps
    a polycone's; geomD0's UCHT is the one place it shows). Over a full turn the copies may
    wrap past 360°;
  - copies that run past the end of the axis are kept as written, with a notice: ROOT
    builds them (geomD0 has a 4 µm overrun), and the checker reports them as protrusions;
  - supported: box along x, y, z; tube along z, ρ, φ; cone along z, φ; polycone and
    polyhedra along z (within two consecutive planes, as ROOT asks; radii interpolated)
    and φ (a polyhedra into cells of whole sides). Cones, polycones and polyhedra along ρ
    are refused, by ROOT too;
  - a `replicavol` is Geant4's replica, read as a division with Geant4's offset: along
    x, y, z the copies are centred (the offset is unused, with a notice; ROOT would shift
    them); along ρ and φ it is measured from r = 0 and φ = 0. `number`, `<width>` and a
    `unit` on each value are required;
  - a divided volume holds nothing else; `unit` is required (Geant4);
- `physvol` with `scale` (±1 on each axis, so a mirror at most);
  - a mirror applies wherever the `physvol` is, in a `<volume>` or in an `<assembly>`, as
    in Geant4. ROOT 6.40.02 drops it inside an `<assembly>` (the node matrix is the
    identity, with no reflection) and keeps it inside a `<volume>`: a ROOT bug, measured
    2026-11-20 on a minimal case (a box and an xtru in an assembly, scale z = −1). It is
    the only place where our points disagree with ROOT's (section 12: geomAlice has 559
    such mirrors, geomAlice_itsv 2).

Read and ignored: `<matrix>`, optical surfaces, auxiliary data. Later: `<file>` (modular
GDML), `<loop>`, `paramvol`, `multiUnion`. Every element that is not read is reported, never
silently dropped.

**Expressions and units:**
- GDML attribute values are CLHEP expressions: arithmetic, `pi`, `sin`/`cos`/`tan`/`sqrt`/`pow`,
  references to `define` names, unit names (`mm`, `cm`, `m`, `deg`, `rad`, `g/cm3`, …).
- Default units are `lunit="mm"` and `aunit="rad"`.
- A small hand-written evaluator handles them.
- **Internal units are mm.** Every reader converts once, at read time.

### 3.2 ROOT: PyROOT exporter → `.talaia.json` (or CBOR)

`tools/root-export/export.py` opens a `.root` file, a `.gdml` file (through ROOT's own
GDML reader) or runs a `.C` macro, takes `gGeoManager` and walks it through ROOT's
**public API**, from the top volume. It writes one versioned JSON file
(`{"format": "talaia-root", "version": 1, "units": {"length": "cm", "angle": "deg",
"density": "g/cm3"}, ...}`), which `talaia-root` reads with serde (a Rust library that
generates the reading code from the structs that describe the file). The values are
ROOT's own (cm, degrees, raw matrices); `talaia-root` converts them to mm and radians.
Built 2026-11-20; the docstring of `export.py` is the format's reference.

**What it writes:**
- **Shapes:** the class name and its parameters through the getters (`GetRmin`, `GetDz`,
  `GetVertices`, `GetZ`, …), not private members.
- **Composite shapes:** the boolean tree, with each operand's matrix.
- **Matrices:** raw 3×3 matrix plus translation (`GetRotationMatrix`, `GetTranslation`), plus
  `IsReflection` and the scale. Never Euler angles.
- **Volumes:** name, shape, medium/material, `IsAssembly`.
- **Nodes:** name, copy number, volume, matrix, `IsOverlapping` (MANY), and their order in the
  mother, which matters for MANY priorities.
- **Divisions:** expanded into explicit nodes, each with its own shape when the slices
  differ (TGeoVolumeMulti). The finder type is kept as information.
- **Materials:** name, density, elements and fractions.
- **Unsupported shapes:** listed loudly, and the export fails unless `--allow-unsupported`.
  With it, each is written with its class and its box only, and the engine keeps it as an
  unsupported solid: points it may hold are `Unsupported` (section 6), never inside a box.

As built:

- **Shapes and volumes are told apart by object** (`ROOT.addressof`), not by name or
  number: the cells of a TGeoVolumeMulti share both.
- **Shape kinds:** each shape is written with its `root_class` and a `kind`. TGeoTube and
  TGeoTubeSeg are both `tube`, TGeoCone and TGeoConeSeg both `cone` (φ 0 to 360 when
  whole); TGeoArb8, TGeoTrap and TGeoGtra are all `arb8`, by their 8 vertices
  (`GetVertices`), since ROOT's `Contains` uses only those.
- **A TGeoBBox keeps its origin:** a box built with an origin is centred there, and
  `Contains` uses it. Other classes compute their origin from their box and ignore it.
- **Matrices** are `GetRotationMatrix` and `GetTranslation` (local → mother), `null` for
  the identity. A matrix with a scale is written from the images of the basis through
  `LocalToMaster`, the map navigation uses.
- **Divisions:** each copy (TGeoNodeOffset) is a plain node; its `GetMatrix()` is that
  copy's matrix, and its volume is its own cell when the cells differ.
- **Run-time shapes** (negative parameters, taken from the mother) are marked
  `"runtime": true`. ROOT resolves them into a copy per node where it can; robot.C's 9
  "Effect" cones are ones ROOT cannot resolve ("invalid mother"), so they stay
  unsupported, as undefined geometry.
- **Speed:** 1.4–3 s per file, mostly ROOT's start-up; ATLAS from its GDML in 7.8 s.

pyg4ometry's `io/ROOTTGeo.py` is a checklist of TGeo classes and their getters, not a
dependency. It replaces unknown shapes with their bounding box, has a TODO on boolean units,
and can skip overlap nodes.

The exporter runs with the same ROOT installation as the ROOT oracle, so paths match
`FindNode` exactly.

**ROOT shapes in version 1:**

| TGeo class | Lowered to |
|---|---|
| TGeoBBox, TGeoTube(Seg), TGeoCone(Seg), TGeoSphere, TGeoTorus, TGeoPara, TGeoTrd1/2, TGeoTrap | as their GDML counterparts |
| TGeoArb8, **TGeoGtra** | arb8: ruled faces, quadrics (section 5). TGeoArb8 interpolates its vertices linearly in z; TGeoGtra is a TGeoArb8 subclass |
| TGeoCtub | tube with two arbitrary cut planes |
| TGeoEltu | elliptic cylinder quadric |
| TGeoParaboloid, TGeoHype | quadrics plus planes |
| TGeoHalfSpace | one plane; only as a boolean operand (it is unbounded) |
| TGeoCompositeShape | boolean tree |
| TGeoPcon, TGeoPgon | union of cone or prism pieces, one per z section (section 5) |
| TGeoXtru | lateral faces are planar; non-convex polygon split into convex pieces |
| TGeoScaledShape | general affine map (section 4); tori under non-uniform scale unsupported |
| TGeoVolumeAssembly | assembly volume (section 4) |

### 3.3 Why not ROOT's GDML export

Checked in ROOT's `geom/gdml/src/TGDMLWrite.cxx` (master, 2026-11-19):

- **Unsupported shape → the volume and its subtree vanish.** `ChooseObject` logs with `Info`
  that the solid "is NOT supported" (line 2292), and `ExtractVolumes` skips the volume
  (line 637). The region then reads as mother material, which is wrong for a checker.
- **MANY flags are lost.** Legal overlaps come back as errors.
- **TGeoGtra becomes `<twistedtrap>`,** a different surface (Geant4's linear twist).
- **Divisions:** with the Geant4-compatibility option the width is rounded down to 1e-4
  (`width = floor(width*1E4)*1E-4`, line 2205), an error far above any tolerance.
- **Reflections:** before the current master, reflections other than diagonal ones were
  exported through Euler angles of an improper matrix, which is wrong *(fix seen in master,
  older branches to verify)*.
- **Placement names are mangled** (`…in<volume>`), so paths no longer match ROOT's.
- **Matrices go through Euler angles in degrees,** which adds rounding noise. That noise
  creates sub-tolerance "overlaps" between touching daughters.

GDML files exported from ROOT can still be read, as a convenience, with a warning that they
may have lost volumes.

## 4. Data model

```
Geometry
  shapes:     Vec<Shape>          Plane | Quadric | Cone (one nappe) | Torus (any frame)
  code:       Vec<u32>            solid programs (llevant's encoding, section 5)
  solids:     Vec<Solid>          name, program span, local bbox, unsupported reason
  volumes:    Vec<Volume>         logical volumes
  placements: Vec<Placement>      physical volumes (nodes)
  materials:  Vec<Material>
  world:      VolumeId
  tolerance:  f64                 navigation tolerance (mm)

Volume     { name, kind: Solid { solid, material } | Assembly,
             placements: span (in definition order), bvh over placement boxes,
             depth (max levels below) }
Placement  { name, copy_number, volume, transform: Affine (mother → daughter),
             many: bool, bbox in the mother frame }
Affine     { linear: 3×3, translation, inverse linear: 3×3, kind: Rigid | Reflection | General }
Material   { name, density (g/cm3), composition: Vec<(element or isotope, mass fraction)>,
             state, temperature }
```

- **Material composition** *(decided 2026-11-19)*: readers keep it as the file gives it
  (atom counts, mass fractions of elements or of other materials), so that write-back
  leaves unchanged materials as they were. The engine flattens it into the mass fractions
  of elements above when it builds its material table.
  - **Built** (2026-11-23): `Material::elements`, `(Z, mass fraction)` by ascending Z,
    summing to 1. GDML: `<fraction>`s of elements and of earlier materials (scaled by
    the fraction), `<composite>` atom counts by the elements' molar masses (an element of
    `<fraction>`s of isotopes takes their abundance-weighted molar mass), `Z` with
    `<atom>`. ROOT: a mixture's element weights, else the material's Z.
  - Empty, meaning unknown, for a density alone, a NIST name the file only refers to, a
    component whose own composition is unknown, ROOT's vacuum (Z 0), and a fractional Z.
    A fractional Z is an average over elements the file does not give: ROOT writes
    `AIR` with Z 7.3, and rounding would read foams and rubber as single elements (5
    such materials in `atlas.root`).
- **Shapes are built once per solid, in the solid's own frame.** A logical volume placed
  10 000 times is compiled once (instancing). Placement transforms are applied to the ray
  at trace time, as llevant does for fills.
- **Assemblies** have no solid and no material. They are a level of the path, as in ROOT,
  but transparent: their region is the union of their daughters. A point in none of the
  daughters belongs to the nearest non-assembly ancestor. Overlaps are checked across the
  assembly's daughters *and* the siblings of the assembly.
  - Geant4 instead imprints GDML assemblies into the parent and renames the placements, so
    paths differ between the two oracles *(to verify)*.
- **Transforms:**
  - **Direction (pinned 2026-11-19):** a placement's transform maps the mother frame into
    the daughter's, `local = linear · p + translation`, as llevant's do; this is the
    direction tracing uses. Both formats give the other direction (ROOT's
    `LocalToMaster`, Geant4's `G4Transform3D` of a `physvol`), so readers build it with
    `Affine::from_local_to_parent`, which inverts it. Boolean operand transforms follow
    the same rule: they map the first solid's frame into the second's.
  - Every transform stores the inverse of its linear part. For rigid and reflection
    transforms it is the transpose (llevant's fast inverse), so it stays exact.
  - Under general transforms (scaled shapes) the ray parameter t is mapped between
    frames.
  - Quadrics and planes are closed under any affine map. A torus is closed only under
    rigid maps and reflections.
- **Divisions and replicas** are expanded into explicit placements at import. A
  lattice-like implicit form (llevant's `lattice.rs`) is a later optimisation, if memory
  calls for it.
- **Identity:**
  - **Internally by index.** Placement and volume indices, and dense instance numbers
    (llevant's `instance.rs` scheme).
  - **Displayed by name.** Paths are written ROOT-style (`/world_1/cave_1/ITS_1`) for ROOT
    inputs and as `pv_name#copy` for GDML.
  - Names are not assumed unique: GDML allows duplicates, and Geant4 renames on reflection
    (`_refl`).
- **The model is read-only after building,** as in llevant. View state (visibility,
  colours, cameras) belongs to the frontends. An edit makes a new model, rebuilt against
  the old one; while an edit is dragged, a draft previews it (section 8).
- **Readers keep where things come from:** for GDML, the byte span of each element and
  attribute; for ROOT, the node path. This lets edits be written back (section 8.6). It is
  kept beside the model, not in it, as llevant keeps its `Source` apart from its `Model`.
- **Level collapsing** (from ORANGE): a placement of a childless volume with a rigid
  transform can be inlined as a leaf. Its shapes stay shared; only the descent is avoided.
  This cuts the depth the GPU must handle. Paths still show the real level.

## 5. Solids → programs

A solid is lowered to a **program**: the same encoding as llevant.

- `u32` words in prefix order: leaves are (shape index, side); nodes are AND/OR with a skip
  length and a box word.
- Evaluation uses three-valued (Kleene) logic and short-circuits.
- NOT is pushed down to the leaves at compile time (De Morgan).

Lowering rules:

- **Primitives** are an AND of half-spaces. For example, a tube is
  `-cyl(rmax) & +cyl(rmin) & +z(-dz) & -z(+dz) & wedge`.
- **φ wedges**, from startphi to startphi + deltaphi:
  - deltaphi ≥ 360° adds nothing;
  - deltaphi ≤ 180° is the AND of two half-planes through the axis;
  - deltaphi > 180° is their OR.

  The same rule applies to tori, spheres, polycones and polyhedra.
- **θ ranges** of a sphere use one-nappe cones about z at starttheta and starttheta +
  deltatheta. θ = 90° is the plane z = 0, and θ = 0 or 180° adds nothing.
- **`rmin` = 0** leaves the inner surface out. The rmin of a torus is a second torus with the
  same major radius.
- **A torus with rmin ≥ rmax, or a tube with rmin ≥ rmax or a zero length,** is empty, as
  ROOT reads it (`TGeoTorus::Contains`, `TGeoTube::Contains`; Geant4 refuses them). Both
  readers give a notice. station1 has 13 such tori, atlas.root 17 tubes of zero length and
  d0.root one tube with rmin > rmax; with them empty, all their points agree with ROOT
  (2026-11-20).
- **`cutTube` / TGeoCtub:** a tube whose end planes are replaced by the cut planes through
  (0, 0, ∓dz), normals normalised by the engine. The reader keeps the normals as written and
  unitless; ROOT's GDML reader multiplies them by lunit, which keeps their direction.
  Geant4 refuses cut planes that cross inside the outer cylinder; check the same when
  lowering (the two planes' line against the cylinder rmax), as an error.
- **`arb8` / TGeoArb8 / TGeoGtra, lateral faces.** Each face is ruled between an edge at −dz
  and the matching edge at +dz, its vertices interpolated linearly in z. Its implicit equation
  `(x − xa(z))(yb(z) − ya(z)) − (y − ya(z))(xb(z) − xa(z)) = 0` has only x·z, y·z, z² and
  linear terms, so it is a quadric (a plane when the face is planar).
  - Inside is the AND of the faces **only if every z cross-section in [−dz, dz] is convex**.
    Ends that are convex are not enough: the cross product of consecutive edges is
    quadratic in z, so solve it for sign changes over the whole range.
  - Non-convex sections are unsupported at first; split into two pieces later.
  - A **degenerate edge** (equal vertices at both ends, as when an arb8 degenerates to a
    wedge or a tetrahedron) makes the face equation vanish identically: drop that face.
  - Repeated vertices also reduce the number of faces.
  - `trd`, `para` and `trap` are lowered as arb8s with their own vertices (Geant4's
    `G4Trap` formulas), as ROOT stores a TGeoTrap. A face is a plane when its four
    corners are coplanar (relative 1e-9), else the quadric above.
- **Polycone / polyhedra (TGeoPcon, TGeoPgon):**
  - one piece per z section: a cone or cylinder frustum (polycone), or a prism of n
    planar sides (polyhedra), with inner surfaces when rmin > 0;
    - a polyhedra piece is the AND of its outer side planes, and, when rmin > 0, the OR
      of its inner ones. Each side must span less than 180°;
    - a polyhedra over a full turn needs no wedge: its sides already close it;
  - the pieces' union, ANDed with the φ wedge.

  Internal seams between pieces are harmless, because segments are labelled at midpoints.
- **genericPolycone:** the (r, z) outline is cut into z slabs at its vertices. In a slab,
  the edges crossing it never cross each other (the outline is simple), so sorted by
  radius they pair into rings, inner edge then outer edge; each ring is lowered as a
  polycone section, and the rings' union is ANDed with the φ wedge. ORANGE's
  `RevolvedPolygon` (convex hull minus its concave pockets, recursively; Tor 1984) uses
  each edge's surface once and no slab planes; the slabs were kept for being the
  polycone's method (decided 2026-11-20), the repeated surfaces to be merged by interning
  (milestone 3).
- **Cones** are written about the point (0, 0, z0) of each section, so that small slopes
  keep their precision.
- **xtru:** planar lateral faces; the polygon is split into convex pieces (ear clipping,
  then Hertel–Mehlhorn merging), and each piece is an AND. The solid is their OR. A
  self-crossing polygon cannot be split and is an unsupported solid.
- **Built in** `talaia::solid` (2026-11-20): `Solid` holds each solid in the engine's terms
  (half lengths in mm, radians), `lower` gives its program and `bbox` its box. The GDML
  reader converts to it, and so will the ROOT reader. Booleans, `scaledSolid` and
  `reflectedSolid` are lowered by `talaia::geometry::Builder`, which moves the operand's
  shapes with `Shape::to_parent`. A solid that cannot be lowered keeps its reason and is
  reported; points it may decide are `Unsupported` (section 6).
- **Booleans:**
  - `union(A, B)` = `A | B'`;
  - `intersection(A, B)` = `A & B'`;
  - `subtraction(A, B)` = `A & !B'`.

  B' is B's shapes moved into A's frame by the boolean's transform. Moved copies of a
  shape are shared when the transform is bit-identical (llevant's `transform_key`).
  TGeoHalfSpace is allowed only as an operand.
- **Transform conventions:**
  - **GDML (pinned 2026-11-19):** let `R = Rz(z)·Ry(y)·Rx(x)` be the right-handed
    rotation built from the GDML angles: x first, then y, then z. This is CLHEP's
    `rotateX; rotateY; rotateZ`, where each call multiplies on the left. A `physvol` and
    a boolean operand use **opposite** directions:

    | GDML | daughter → mother | engine (mother → daughter) |
    |---|---|---|
    | `physvol` position/rotation, `scale` S | `p = Rᵀ·S·q + pos` | `q = S·R·(p − pos)` |
    | boolean `second` position/rotation | `p = R·q + pos` | `q = Rᵀ·(p − pos)` |
    | boolean `firstposition`/`firstrotation` | `p = R·q + pos` (the first operand) | `q = Rᵀ·(p − pos)` |

    Readers pass the daughter → mother column to `Affine::from_local_to_parent`: for a
    `physvol`, the linear part `Rᵀ·S`; for a boolean operand, `R`.
    - S is applied in the daughter frame, before the rotation (Geant4: `transform * G4Scale3D`).
    - Sources:
      - Geant4 master `G4GDMLReadStructure::PhysvolRead`:
        `G4Transform3D(GetRotationMatrix(rot).inverse(), pos)`.
      - Geant4 `G4GDMLReadSolids::BooleanRead`: `G4Transform3D(GetRotationMatrix(rot), pos)`,
        with no inverse; the first operand goes through a `G4DisplacedSolid`.
      - ROOT 6.40.02: measured with PyROOT on angles (30°, 40°, 50°). The physvol node
        matrix is `Rᵀ`; the `TGeoBoolNode` right matrix is `R`, and the left matrix is `R`
        for a `firstrotation`.
      - SHAPER's GDML reader: `GDMLPlugin_Tools::getPhysVolTransform` negates the angles
        for physvols only.
    - Tested in `crates/talaia-gdml/tests/convention.rs` against ROOT golden data written
      by `tools/oracle/gdml_convention.py`. There are 11 asymmetric scenes:
      - physvol rotations about each axis and about all three;
      - refs, and units in cm and rad;
      - a mirror;
      - nesting;
      - union and subtraction operands;
      - `firstrotation`;
      - a boolean inside a rotated physvol.

      For each scene the test checks the node matrices and 2000 located points. A guard
      checks that the swapped convention fails every case. The same files go through the
      reader (since 2026-11-19), and through the reader, the engine build, the lowering
      and the brute-force `locate` (`engine_locates_as_root`, since 2026-11-20).
    - Still to do:
      - the Geant4 oracle, which is not installed yet;
      - physvol scales other than ±1, which ROOT handles inconsistently (per SHAPER).
  - **ROOT exporter:** raw matrices, so there is no convention to guess. Test that a node's
    matrix maps daughter to mother, as `TGeoMatrix::LocalToMaster` does, before
    `Affine::from_local_to_parent` inverts it (section 4).

**Boxes** come from the solid's parameters and are exact and cheap, so llevant's LP is not
needed at first:

- a primitive's box from its own parameters;
- a union: the union of the boxes;
- an intersection: the intersection of the boxes;
- a subtraction: the box of A;
- a transformed box: the box of its 8 corners, padded outward by the tolerance.

Boxes must stay **conservative** (never smaller than the solid). A placed instance's box is
made again where it is placed (section 7, "Placed boxes"), with llevant's `bbox.rs`/`lp.rs`
or the solid's hull.

## 6. Semantics and tracing contract

Navigation follows Geant4 and ROOT, for non-overlapping (ONLY) placements:

- A point in a logical volume (in its frame) is **in the daughter whose solid contains it**,
  recursively. Assemblies are transparent (section 4).
- Otherwise it is in the volume itself: the **mother material fills what the daughters do
  not**. There are no gaps, and no generated "rest" cells.
- The world volume's solid bounds the geometry. A point outside it is `Outside`.
- The world may be an assembly, as ROOT allows (Geant4 does not; geomAlice_itsv's world
  is one; decided 2026-11-20). It has no solid: a point outside all its daughters is
  `Outside`, and the reader gives a notice.

**MANY placements** (ROOT's `AddNodeOverlap`), with ROOT's rules (`TGeoVolume.cxx`, class
documentation):

1. The part of a MANY placement outside its mother is never seen. This is the same clipping
   as for any daughter.
2. Where an ONLY placement and a MANY placement overlap, the ONLY one wins.
3. Where two MANY placements overlap, the one defined first wins.
4. Overall, the deepest placement containing the point has priority.

Rules 1–3 are local to one level and are applied by the tracer at every level. Rule 4 means
descending into every overlapping MANY candidate and comparing depths.

**ROOT's own tie-break depends on history** (measured 2026-11-20 on tank.C, read in
`TGeoNavigator::FindInCluster`). Between MANY candidates of equal depth, `FindNode` gives
priority to the node the navigator found last, or went down into last (`fLastNode`,
`fNextNode`), which `ResetState` does not clear. A point in both tp and tp1 is in tp, the
first defined, on a fresh navigator, and in tp1 after any point found in tp1. ROOT also
compares depth as "virtual" depth first (levels minus those sharing the mother's
medium). We keep rule 3 as written, which is ROOT's answer without history, and the oracle
resets the navigator before each point (section 11).

**ROOT's choice is not rule 4 either** (read in `FindInCluster` and `GetVirtualLevel`,
measured on atlas.root, 2026-11-20). ROOT searches the overlapping MANY candidates in the
order of its voxel check list and their precomputed overlap lists; the first one whose
descent enters an ONLY placement holding the point wins outright, and only the others are
compared, by virtual depth, then depth, then order. On 20,000 points of atlas.root, the
deepest-wins rule picks another node than ROOT for 227 points (1.1 %), and in every one
ROOT's node holds the point in our geometry too: the geometry agrees, only the choice
differs. An emulation of ROOT's rule in definition order did worse (306 such points and
one real mismatch), because ROOT's order is its voxel grid's, not the geometry's. Decided
2026-11-20 (user): **rules 1–4 stay as written**; the oracle counts these points as a
"MANY choice", checked as above (section 11).
- **CPU:** all four rules.
- **GPU:** rules 1–2, then, in place of rules 3–4, **the MANY daughter whose subtree
  reaches deepest** (its chain plus the deepest path below its volume, computed once per
  entry), the first defined on a tie. How deep a point goes depends on the point, so
  this is a stand-in for rule 4 (decided 2026-11-24, user, after measuring). On
  atlas.root at 960×540 the pixels that differ from the CPU's rule 4 went from 18,964 to
  5,135 on the whole view and from 18,613 to 12,500 on a quarter cut, frame time
  unchanged; "last defined wins" was measured too and did worse than rule 3 (22,536).
  The override constant `MANY_DEEPEST = false` gives rule 3 back.

The difference shows only where MANY placements overlap. It is reported as a known GPU
approximation, in the spirit of llevant's decision 0001.

Statuses of a point (at the deepest level reached, with the full path):

| Status | Meaning |
|---|---|
| `Inside` | in exactly one daughter at every level, or in the mother's own material, after the MANY rules |
| `Overlap` | in two or more **ONLY** daughters of the same mother. An error in Geant4 and ROOT; reported with the daughters involved |
| `OnSurface` | within the tolerance of a surface that decides the point |
| `Outside` | outside the world solid |
| `Unsupported` | a solid that would decide the point is unsupported |
| `TooDeep` | nesting beyond the limit (cycle, absurd input) |

**Overlaps in views** (decided 2026-11-22, user, as llevant's renders; this replaces
"descend into the first placement and show it by an overlay"). Labels report `Overlap`.
- **On the CPU** (slices, `talaia render`, `first_hits`, the viewer's CPU backend), an
  overlap is drawn where it is met, as its own pattern: llevant's magenta stripes fixed
  to the image's pixels, which no volume colour can be mistaken for. A ray stops at the
  first overlap it meets in front of anything visible.
- **On the GPU**, rays cannot see overlaps (llevant's `find_cell` takes the first
  candidate whose program is true, `cells.wgsl`). They descend into the **first
  placement in definition order**, the same choice as MANY rule 3. CPU and GPU images
  therefore differ where an overlap is seen; the GPU-against-CPU tests leave those rays
  out (section 11).
- **The check's results drawn on top** (milestone 6, viewer), as llevant's "problems
  found, on top": the boxes and points of the overlaps and protrusions the last check
  found, through whatever hides them, whatever the backend. Off by default.

Task #39 asked whether llevant's GPU 3D view shows overlaps. Its rays do not; its view
shows them through the CPU backend and through that overlay.

**Protrusions**, the part of a daughter outside its mother, are not part of point
classification: views clip each daughter to its mother, as navigation does. They are found
by the check query (section 7).

Lines:

- **Segments** carry `t0`, `t1`, the label (status + path), and the surface entered and
  left (shape index → solid → name).
  - A surface is named by the **primitive solid** whose lowering made it and its
    **face**: the number of that surface among the ones the lowering made, in the order
    of this section (built 2026-11-20, `Geometry::faces`).
    - A box gives −x, +x, −y, +y, −z, +z (faces 0 to 5).
    - A tube gives −z, +z, then rmax, rmin, then the wedge's planes.
  - A shape moved into a boolean, a scaled or a reflected solid keeps its origin. So
    the surface of a subtraction's hole names the hole's solid, not the boolean. Moved
    copies are shared by transform, and every copy comes from one primitive surface, so
    each shape has exactly one name.
- **Crossings:** each shape is intersected once per line per level, with exact roots (the
  torus by a quartic, as in llevant).
- **Segment labels** are decided at **midpoints** between crossings, never by sign flips. A
  segment through an internal surface of a solid (a union's seam, a polycone's section
  boundary) therefore stays one cell, and tangent lines are safe.
- **Ends** within the tolerance of each other are snapped together.
- **Breaks are crossings only** (decided 2026-11-20, `talaia::trace`). A daughter's range
  along the line is the line clipped to its solid's box widened by 1e-6 mm, well beyond
  the tolerance, so a box's end (padded by about the tolerance) is never a break of its
  own. Otherwise every face entered at normal incidence showed a 1e-7 mm on-surface
  sliver. The BVH and octree only choose the candidates; each then takes the range brute
  force gives it, so their boxes end no run either.
- **MANY along a line.** Where only MANY daughters hold a stretch, each is traced on it,
  and piece by piece the deepest path wins, the first defined on a tie: rule 4 as each
  point there gets it.
- **Scaling placements** (ROOT matrices with a scale) give the daughter's frame a
  direction of another length: it is normalised there, with the parameter `k·t`, so `t`
  is the same at every level. Rigid and mirror placements keep `k = 1` exactly.
- **Results are identical for any thread count:** written by index, labels interned and then
  renumbered by first occurrence.

Fast path versus brute force (llevant's contract, kept):

- **Points:** the fast path gives exactly the labels of the brute-force reference, which
  evaluates every daughter at every level with the same MANY rules.
- **Lines:** they agree as `traces_agree` says. On-surface slivers up to the tolerance may
  differ, and so may which of several surfaces within the tolerance is named at an end.
- **Boxes:** they are conservative.

**Two thresholds, never mixed:**

- **Navigation tolerance:** one value for the geometry, in mm, in each solid's local frame.
  - Default to be measured. llevant uses 1e-8 cm = 1e-7 mm, and GEOUNED output has
    near-coincident planes about 1.35e-8 cm apart. Geant4's `kCarTolerance` is 1e-9 mm.
  - Under a general (scaled) transform the local tolerance is scaled by the transform's
    smallest singular value, so it stays conservative in the mother frame.
- **Overlap report threshold:** a separate, larger value given by the user (like
  TGeoChecker's `ovlp`). **Default 1e-3 mm** (user decision 2026-11-20): well above the
  tolerance and rounding noise, well below real faults; ROOT's default is 1 mm.
  - Overlaps thinner than it are counted but not reported as errors. This absorbs rounding
    noise between touching daughters.
  - Thickness is measured **along the surface normal**, not as length along the line,
    because grazing lines inflate length: the problem region's thickness, twice the radius
    of the largest ball found in it (section 7, "Built: the lines").

## 7. Queries, checks and views

- `locate(points)` → labels (numpy columns in Python).
- `trace(lines, depth)` → segments. `depth` is either all levels or level n (like ROOT's
  `SetVisLevel` and MCNP's `LEVEL n`).
- `first_hits(lines, visibility)`, for 3D views: the first visible volume along each ray
  (llevant `hit.rs`, `engine.md` "First hits"; plan in section 12, milestone 5).
  - Per ray: where it enters its first visible segment, `t`, label, the surface there
    and its unit normal in the world frame, facing the ray. On-surface stretches never
    show. Overlaps, unsupported solids and too-deep nesting stop the ray (section 6).
  - Visibility: hide or ghost volumes, placements or materials by name pattern; level limit;
    cutaways (clip planes and boxes); air and vacuum hidden by default (by material).
  - llevant's growing windows from the ray origin are kept.
- `slice(plane, extent, resolution, depth)`: exact 2D boundaries, coloured by material,
  volume or instance.
- **`check`: exact along lines**, as llevant finds gaps and overlaps: the lattices of
  lines (`--h`, `--probes`, `--seed`) traced over the daughters' placed boxes, each
  stretch claimed by two daughters an overlap, each stretch of a daughter outside its
  mother a protrusion, with volume ± sigma, depth, reach and a point. Compared with
  TGeoChecker and Geant4's `CheckOverlaps`, which test points on the solids' surfaces
  instead (section 12, milestone 4).
  - **Tried and dropped: a proof by boxes first** (built 2026-11-21, removed the same
    day, user decision). For each pair of daughters whose boxes meet, and each daughter
    against its mother, the pair's program was evaluated over boxes cut smaller and
    smaller, ending proved empty, found, or undecided at a resolution limit; the lines
    then ran only in the boxes left. It proved 72 % of ATLAS's 546,921 pairs empty, but
    made the check slower: on atlas.root at h = 30 mm, 12 threads, 97 s and 3.7 GB
    against 37 s and 0.7 GB for the lines alone (31 s with a 300 mm resolution limit,
    same problems). Daughters touching along a shared curved or tilted face can never be
    settled that way: each surface's range over a box is taken on its own, so a box
    across the shared face always lets both be inside (the dependency problem of
    interval arithmetic), however small the box. Almost every ATLAS volume touches a
    neighbour or its mother, so almost every daughter's box still needed its lines.
    Splitting into cases on a shared surface (opposite sides inside: empty; the same
    side: found) could settle them; not pursued, since the lines alone give the answers.
  - **Each logical volume is checked once, not once per instance.** Its daughters and
    their transforms are in its own frame, so a problem found there is the same in every
    instance of it. It is reported once, with how many instances it affects. On ATLAS
    that means 9,459 volumes to check, not 29·10⁶ instances.
  - **Built: the lines** (2026-11-21, `talaia::check`, `talaia::lattice`; `talaia check`), over
    every daughter's whole box:
    - Volumes sharing their daughters and their solid (division cells) are checked once
      together; an assembly's daughters are checked in the volume holding it (assemblies
      are opened, as for points); the world assembly's against each other.
    - The lines are llevant's lattices (`volume/grid.rs`, ported as `talaia::lattice`):
      `probes` lattices of parallel lines in random directions, `h` setting the spacing
      (as many lines as three axis-parallel families `h` apart). In a volume they are
      traced over the union of its daughters' placed boxes alone (llevant's
      `union_pieces`, each stretch once), at that one level: the runs of each daughter's
      solid and of the volume's own solid, as the tracer makes them, snapped together.
      A protrusion lies inside its daughter, and an overlap inside both daughters, so
      the union of the daughters' boxes holds every problem.
    - Along a line, a stretch is an **overlap** of `a` and `b` where both are inside and
      neither is MANY (with a MANY placement it is legal, section 6), a **protrusion**
      of `d` where `d` is inside and the volume's solid outside. Within the tolerance of
      a surface nothing is reported, so touching daughters make no problem. Stretches an
      unsupported solid decides are left undecided, and the volume is named.
    - **Protrusions of MANY daughters are listed apart** (`many-protrusion`), counted but
      not setting exit status 1 unless `--many` is given (user decision 2026-11-21):
      TGeoChecker does not check MANY nodes for extrusion, and on atlas.root they are
      22,386 of 27,095 problems.
    - Each problem's **volume** is llevant's estimator: lengths times the area per line,
      per probe; the mean over probes and its standard error as sigma (lengths added as
      integers, so results are the same for any thread count).
    - Its **depth** is the region's thickness, twice the radius of the largest ball found
      in it. Candidates are the middles of its segments: the 32 likeliest first (segments
      from one solid's surface to the other's, by their length along the normals at the
      ends), then the 64 longest, longest first, stopping once no segment left is longer
      than the thickest found (a middle's thickness is at most its segment's length). A
      middle's distance to the region's boundary is the nearer of the two surfaces, by
      rays in 128 directions and then along the normal at the nearest hit while that is
      shorter. A segment across a slab has its middle on the slab's mid-plane, so slabs
      come out exact. The threshold applies to the depth.
    - Its **reach** is TGeoChecker's measure: how far a point of one solid's surface is
      inside the other (out of the mother, for a protrusion), from the segment ends lying
      on one solid alone. Bounds: an end is at most its segment's length from the other
      solid when the segment ends on it, and, inside the other's box, no farther from its
      surface than from the box's faces; outside the mother's box at least as far as from
      it, which ranks the likeliest first. A plate 1 mm thick sticking 15 mm out has
      depth 1 and reach 15.
    - The report gives the kind, the volume and the daughters' placements from it, the
      depth, reach, volume ± sigma, a point (the centre of the largest ball, in the
      volume's frame and in the world through one instance), the box of its segments and
      the instances it repeats in.
  - **Built: edges, then finer lines around what they find** (user decision
    2026-11-21, built 2026-11-22, `talaia::edges`, `talaia::check` passes 2–3; milestone 4). Lines miss what is smaller than about a spacing across:
    at h = 30 mm TGeoChecker finds 2,919 problems on atlas.root that the lines do not,
    small in every direction (`EZ14_6` out of `ES11`: 2.9 mm thick, about 15 × 15 mm,
    under one expected line over all 12 probes at a 60 mm spacing per probe).
    TGeoChecker finds them from points on its meshes' edges and corners.
    - **Why edges.** Lines in a band around the surfaces would not save anything: a
      line's cost is its crossings and a region needs lines by its projected area, which
      a thin band around a solid shares with the solid. At zero thickness the band is the
      surface (TGeoChecker's and Geant4's points), which needs a point density set by the
      smallest problem wanted. One step further are the edges, and for flat faces they
      are enough: the overlap of two convex polyhedra is a convex polyhedron, each of
      whose corners is a corner of one inside the other or an edge of one through a face
      of the other, so some edge of one runs through the inside of the other, however
      small the overlap. Non-convex flat solids are unions of convex pieces, so the same
      holds. Smooth curved surfaces crossing with no edge near (two tube sides making a
      thin lens) have no such guarantee: the lines on curved surfaces below help, finer
      lines settle them. Twisted arb8 faces are curved in this sense.
    - **Edge segments** (`talaia::edges`, per solid kind, in the solid's frame): segments
      lying in the solid's closure (the solid with its surface).
      - Box, arb8 (trd, para, trap): the 12 edges.
      - Polycone, polyhedra, xtru, genericPolycone: the edges of each section and
        between sections.
      - Tube, cone, cutTube, eltube, elcone, torus, hype, paraboloid: chords of every
        circle or ellipse at their ends and section changes, 60 per full turn as
        TGeoChecker (`SetNsegments(60)`), the straight edges of φ cuts, and the
        surface's own lines at the chords' corners (generators of tube and cone sides,
        60 per turn, as TGeoChecker's mesh has).
      - Sphere and ellipsoid: the edges of their cuts (θ, φ, z) as chords, and 60
        meridians of 30 chords per half turn (as hype and paraboloid).
      - Booleans and moved solids: their operands' segments carried to the solid's
        frame and clipped to the stretches inside or on the whole solid (a subtraction's
        or an intersection's operand edges can lie outside it). Half-spaces give none;
        unsupported solids give none and keep their notice.
      Segments are kept unclipped in `SolidInfo::edges` (saved FORMAT_VERSION 3) and
      clipped to the solid's closure when the check runs, for every kind: a chord of an
      inner radius crosses the hole, a hyperboloid's meridian chord bulges out, a
      boolean's operand edges can lie outside it. Every segment used is then a set of
      points of the solid.
    - **Pass 2, edges** (only for pairs pass 1 found nothing for: a pair is one problem,
      and its volume then comes from one spacing): for each pair whose placed boxes meet,
      each solid's segments in the volume's frame are traced against the other solid,
      each daughter's against the mother's solid and the mother's against each daughter.
      A stretch of a's segment strictly inside b (beyond the tolerance) is an overlap
      seed: points of a's closure inside b's interior, so a's interior next to them is
      inside b too, and the overlap has volume. A daughter's stretch outside the mother,
      or the mother's inside a daughter, is a protrusion seed (TGeoChecker's two
      extrusion loops). Traced exactly, not sampled: nothing between two points is
      skipped.
    - **Pass 3, finer lines around each seed** (llevant's refining): one box per pair
      around the seed's stretches (a stretch: the piece of a segment inside the other
      solid, or out of the mother), padded by the longest stretch (at least 1e-3 mm),
      clipped to where the pair's boxes meet. There the same lattices as pass 1, at the
      spacing that puts 8 lines across the box's longest side (llevant's
      `START_LINES_ACROSS`; at most h / 2), halved while no line meets the problem,
      down to 32 lines across (llevant's `UNMET_LINES_ACROSS`). No fixed `--h-min`, as
      first planned: the spacing follows the box, so a small problem in a small box is
      met at a fine spacing for the same cost as a large one. While the problem's
      segments reach the box's sides (other than the clip's), those sides are pushed
      out by the box's size and the lines traced again (at most 2²² lines a seed), so
      the region is enclosed and its volume ± sigma, depth, reach and point mean what
      they mean in pass 1. Seeds no line meets by then are counted (`Check::unmet`,
      "seeds met by no finer line"), not reported: what they hold is far smaller than
      their box. The threshold still applies to the depth, so a sliver reaching far but
      thinner than 1e-3 mm stays ROOT-only, on purpose (TGeoChecker thresholds a
      distance like the reach).
    - **Tried and dropped: a box per stretch** (2026-11-22, user decision). On ATLAS at
      h = 100, 4,706 of 12,041 seeds had boxes over 1 m (stretches metres apart, up to
      25 m) and took 48 % of pass 3. A box per stretch, merged where they meet, each with
      its own spacing, removed those, but cost more: pass 3 23.4 s and 41 M lines
      against 12.8 s and 28 M (each small box costs at least 8 × 8 lines × 12 probes per
      try, up to three tries), for 6 more of ROOT's problems found (7,403 against
      7,397). Growth was not the cost: 12,032 of 12,041 boxes never grew.
    - Each problem says which pass found it (`lines`, `edges`, or `edges-alone` under
      `--edge-reach`; CSV and JSON `found_by`). `--no-edges` runs pass 1 alone. The CLI
      prints each pass's time; the JSON lists the seeds no finer line met (`unmet`: kind,
      volume, daughters, point, length of the longest stretch).
    - **Built as an option: reach from the edges** (`--edge-reach`,
      `CheckOptions::edge_reach`, 2026-11-22, task #40; off by default, whether it
      becomes the default is task #42). Each seed's reach is also measured from its
      stretches of edge (`Problem::edge_reach`: the farthest a point of them lies inside
      the other solid, out of the mother for a protrusion), but only where that decides
      the report: on ATLAS, measuring every seed cost 52 s (7.6 M distance calls, 92 % on
      seeds already reported), measuring only where it decides 0.55 M calls, about 4 s.
      Seeds no finer line meets are reported as `edges-alone` (reach measured, depth and
      volume not) when their reach is above 0; a seed reaching nowhere (a boolean seam)
      stays unmet. A problem is reported when its depth **or** its reach is at least the
      threshold, and pass-1 pairs measured below the threshold both ways also go through
      passes 2–3, their results merged (the deeper measure, the larger reach). Two false
      seeds found on the way are fixed for the default too: the mother's segments are
      clipped to its boundary (`contains` says Surface on a polycone's inner section
      planes: 18 on ATLAS), and an edge point needs its own solid's inside next to it
      (boolean seams, a box edge along a subtracted surface: 398 on alice2, ROOT
      confirms none).

      | h = 100 (both / ROOT only / talaia only) | default | `--edge-reach` | + shallow pairs through edges |
      |---|---|---|---|
      | ATLAS | 20.4 s, 7,397 / 139 / 160 | 23.9 s, 7,535 / 1 / 160 | 26.3 s, 7,535 / 1 / 160 |
      | d0 | 12.0 s, 4,215 / 294 / 130 | 13.0 s, 4,470 / 39 / 193 | 22.3 s, 4,483 / 26 / 215 |
      | alice2 | 17.6 s, 19 / 4 / 171 | 19.6 s, same | 28.1 s, same |

      (Matched per ROOT row; d0 repeats names, so its numbers differ from the table
      below.) The d0 ROOT-only left are understood: 22 exactly at 1e-3 mm, 4 from the
      tube SSW7, whose Rmin exceeds its Rmax (empty; TGeoChecker meshes it anyway). Open
      (task #41): keep, drop or cheapen sending the shallow pairs through the edges,
      +~10 s on d0 and alice2. Checks were set aside here for milestone 5; why talaia is
      slower than TGeoChecker (26 s against 1.9 s) is written down in task #42.
    - **Results** (2026-11-22, 12 threads, one session; TGeoChecker `CheckOverlaps(1e-4
      cm)` matched by kind, mother and node names):

      | | ATLAS h = 30, lines | ATLAS h = 30 + edges | **ATLAS h = 100 + edges** | ATLAS h = 100, lines |
      |---|---|---|---|---|
      | time (pass 1 / 2 / 3) | 48.4 s | 86.1 s (47.9 / 0.8 / 36.3) | **27.0 s** (12.4 / 1.0 / 12.8) | 12.7 s |
      | memory | 783 MB | 818 MB | 497 MB | 450 MB |
      | found by both | 4,617 | 7,371 | **7,397** | 2,357 |
      | ROOT only | 2,919 | 165 (all < 0.085 mm) | **139** (all < 0.072 mm) | 5,179 |
      | talaia only (all overlaps) | 92 | 171 | 160 | 76 |

      TGeoChecker: 7,536 in 1.9 s. Coarse lines and edges find more of ROOT's problems
      than fine lines and edges, in a third of the time: **h = 100 is the suggested
      spacing with edges.** Pass 2 is cheap (10–11 M segments in about 1 s); pass 3 is
      most of the edges' cost. d0 at h = 30: 32.2 s against 29.7 s for the lines alone,
      both 730 → 751, ROOT only 55 → 34 (30 of them at ROOT's threshold, none ≥ 1 mm).
      alice2 at h = 30: 85.9 s against 71.0 s, both 19 and ROOT only 4 (≤ 0.02 mm)
      unchanged, talaia only 59 → 180. The 121 overlaps the edges add on alice2 all
      involve solids inside assemblies (`TPC_ENDCAP_1/TPC_SECT_2/TPC_IROC_1/TPC_IRF1_1`
      with `TPC_Strip_1`: 68), median 0.1 mm deep; ROOT's `Contains` confirms all 201
      points. TGeoChecker walks into assemblies (`TGeoChecker.cxx`, 6.40.02, lines
      1743–1909); it misses these because its points on edges are sparse:
      `GetPointsOnSegments(1000)` spreads 1,000 points over all of a solid's edges, so
      about 83 per edge of a para, centimetres apart on a 1.7 × 1.7 × 2.5 m pgon.
      Replayed on the TPC pair: no point inside at 1,000, 4 of the strip's inside the
      para at 10,000 (1.95 mm deep; talaia's reach 1.91 mm).
    - Open: a pair pass 1 meets with a single line keeps pass 1's poor measure (a test
      corner 0.41 mm deep came out 0.04 mm, volume ± 100 %), since pass 2 skips pairs
      pass 1 found; refining pairs met by few segments would fix it.
    - Tests: planted faults pass 1 misses at h = 30 (a cube's corner 1 mm and 0.1 mm into
      another cube's, a tube's side 0.1 mm into a box's face, a turned cube's edge 0.2 mm
      out of its mother, one pair overlapping at two corners 34 mm apart), found by the
      edges with their depth within 15 % (a maximum over sampled middles, so never
      above the truth) and their volume within 5 sigma; touching solids and solids
      sharing an edge seed nothing; on 30 random scenes passes 1–3 keep every problem
      pass 1 finds, fast equals brute force, and every point is inside what it names.
      Inverting pass 2's inside test fails two of them. Still to do: sort the ROOT-only
      problems left by cause.
- Later: volumes per volume or material (llevant's line-based estimator with an honest
  sigma), and fingerprints to diff two versions of a geometry.

**Search structures:**

- One BVH per logical volume over its placements' boxes, in the volume's frame. Assemblies
  are flattened into their nearest non-assembly ancestor's BVH, with their level kept in
  paths.
- **Sometimes an octree as well: chosen per volume when it is built, as llevant chooses per
  universe** (its `docs/internals/engine.md`, "Octrees of candidate cells"):
  - The BVH is always built and always complete. An octree is only an accelerator on top
    of it.
  - A volume gets an octree only where its candidates' boxes overlap a lot. llevant's
    threshold is a sampled mean of at least 8 boxes over a point. Candidates are the
    daughters. **Measured on ATLAS, D0 and Alice (2026-11-20), llevant's values are kept**
    (threshold 8, smallest leaf a quarter of the median daughter box's smallest edge):
    lower thresholds or smaller leaves gave at most 3–20 % per point for 3–20× the octree
    memory and up to 8× the load time (section 12, milestone 3).
  - **Boxes of φ-limited solids are their sector's box** (tube, cone, cutTube, sphere,
    torus, polycone, polyhedra, genericPolycone): the extremes at both radii at the
    range's ends and the outer radius at each axis inside it. Before that, the 1024 thin
    φ slices of ATLAS's STAC all had the whole ring's box, and every point of the ring
    was a candidate for each. A box is also part of a solid's definition for points
    (`Geometry::contains` checks it first), so brute force uses the same boxes.
  - The octree is adaptive. Each leaf keeps only the daughters whose program is not false
    over the whole leaf (`eval_box`). Refinement goes best-first by volume × candidates,
    within a memory budget per daughter.
  - It is kept only if it at least halves the sampled candidates; otherwise it is dropped
    and the volume keeps its BVH alone.
  - A query uses the octree leaf when the point is inside the octree's root box, and the
    BVH everywhere else. The CPU engine and the GPU renderer make the same choice from
    the same exported structures. The octree's candidate lists are proven in f64, so the
    f32 renderer can use them as they are.
  - `GridMode::{Auto, Always, Off}`. The tests force `Always`, and compare against `Off`
    and against brute force.
  - Octrees are built last, in the background pool (section 7.1). Until a volume's octree
    lands, queries there go through the BVH: exact, only slower. A draft drops the
    octrees of the volumes it touches and refits their BVHs (section 8.3).
  - Each daughter found in a BVH leaf or an octree leaf costs a full evaluation of its
    program, which an octree reduces by giving fewer candidates.
- **Large programs.** Detector GDML gives small programs. GEOUNED output can give large
  unions of convex pieces. llevant's residual programs (its decision 0002) stay an option:
  measure on GEOUNED outputs first.

**Placed boxes** (built 2026-11-20, `talaia::placed`, `talaia::hull`, `talaia::bbox`, `talaia::lp`):
the box of one instance in the frame it is placed in (the world for `talaia bbox`, a mother
for the check). After llevant's `volume/placed.rs` and `bbox.rs`, with one change
the user chose:

- **llevant bounds a cell again where each instance is placed**, within the box of what
  holds it (its clip), but in the cell's own frame, then carries that box's corners out.
  A rotated placement still inflates it. Here the solid's shapes are carried to the
  target frame first (`Shape::to_parent`) and the program is bounded there, so a rotated
  solid gets its own box.
- **Clip:** an instance's box is cut by its mother's placed box, which is cut by the
  grandmother's, up to the world. Under section 6 the part of a daughter outside its
  mother belongs to the mother's level, so it is not where the daughter's points are.
  An assembly holds nothing itself and clips nothing. An instance wholly outside its
  mother gets an empty box: it can never be reached.
- **Three ways to bound a solid, cheapest first:**
  1. **Along the axes** (each row of the map has one non-zero entry, a 90° turn or a
     mirror included): the solid's own box carried there is not inflated, cut by the
     clip.
  2. **Hull** (`talaia::hull`, new, not in llevant): points, circles and balls whose
     convex hull holds the solid, made from its parameters when it is added. Box,
     trd, para, trap and arb8: the 8 corners (a twisted face is ruled between its
     edges, so it stays inside their hull). Tube, cone, polycone, generic polycone: the
     outer circle at each z plane (each section is a frustum between two circles).
     Polyhedra: the circle through its corners at each plane. Torus: the two circles of
     radius `rtor + rmax` at `±rmax`. Sphere: a ball. Xtru: the polygon's corners at each
     section. A moved solid moves its hull; a union joins both, a subtraction keeps A's,
     an intersection either one. The placed box is the box of the hull's image: exact
     for boxes, arb8s and full tubes at any angle. A circle of radius r with unit normal
     n reaches r·√(1 − nᵢ²) along axis i. Under a scaling map circles and balls are no
     longer circles or balls, so only point hulls are used there.
  3. **llevant's bounding of the program** (`Bounder`, ported as is): each leaf shrinks
     the box by interval constraint propagation; quadrics are bounded in any
     orientation by their eigen structure; each AND node runs a 3-variable linear
     program (Seidel's algorithm, `lp.rs`) over its planes, with cylinders and cones
     circumscribed by octagonal prisms (so up to 8.2 % of the radius over); AND nodes
     repeat up to 4 rounds while the box shrinks by more than 1 %, OR nodes take the hull
     of their children. For ellipsoids, hyperboloids, paraboloids, elliptical tubes and
     cones, cut tubes, half-spaces, and round solids under a scaling map. A torus under
     a scaling map has no form in the target frame: it is bounded in its own frame and
     carried out, as llevant does.
- **Conservative:** every step rounds outward. Unsupported solids keep their own box
  carried there (`exact: false` in `talaia bbox`).
- **Why the hull:** through llevant's bounding alone, `talaia bbox atlas --select all`
  took 186 s (2.4 s before): 26.4 of ATLAS's 29 million instances are rotated, and the
  LP took 72 % of the time at 6–9 µs per instance. A memo per (solid, rotation) got 66 s
  for 3.4 GB, since nested φ copies make millions of distinct rotations. With the hull
  it takes 3.8 s.

### 7.1 Threads

Taken from llevant (its `docs/internals/engine.md`, "Batches and threads", and decision
0008).

- **One shared geometry.** Once built, the compiled geometry is read-only and shared by
  every thread (an `Arc`). An edit makes a new one, or a draft (section 8.3). No query
  takes a lock.
- **Every query takes arrays.** `locate`, `trace`, `first_hits` and the checker take
  batches. rayon splits a batch into chunks, and each chunk runs on one thread.
  - Lines: chunks of up to 64 lines, fewer for small batches, so that the rows of an
    image still keep every thread busy.
  - Each thread has its own tracer (crossing cache, per-level buffers), made once per
    thread and reused across chunks (`map_init`), never once per line.
  - A single pick is traced on the calling thread, with a tracer kept between calls. In
    llevant a pick takes 0.07 ms this way, and 0.33 ms as a parallel batch, almost all of
    it setting up.
- **Identical results for any thread count** (section 6):
  - results are written by index, never in the order threads finish;
  - labels are interned per thread, merged by hash shards, then numbered by first
    occurrence in input order;
  - sums (volumes, later) are added as integers in fixed units, so their order does not
    matter;
  - the tests run each query on 1 thread and on N, and compare.
- **What runs in parallel:**

  | Work | Split over |
  |---|---|
  | `locate` | chunks of points |
  | `trace` | chunks of lines |
  | 2D slices | chunks of rows: a row is one line; the viewer traces `4 × threads` rows at a time and stops when a newer view is asked for |
  | `first_hits` on the CPU | chunks of rays |
  | check, boxes | pairs (sibling–sibling, daughter–mother), one pair per task, each pair's subdivision sequential; results sorted by pair |
  | check, lines | bands of rows of lattice lines over the boxes left, folded in order |
  | building | solids lowered in parallel; one BVH per logical volume, volumes in parallel; grids and octrees of crowded mothers |
  | readers | not parallel: one file, read in order |

- **Thread pools:**
  - rayon's global pool runs queries and tracing. Its size is set by `--threads n` on the
    CLI (a pool for that run), `set_threads(n)` in Python (before the first query), or
    `RAYON_NUM_THREADS`.
  - In the viewer, the UI thread does no model-sized work (decision 0008).
  - A small UI pool (half the cores, at least 2) does the pixel work a frame waits for,
    such as composing the slice image, so that frames do not queue behind the tracers.
  - A background pool at a lower priority builds what can come later (grids, octrees)
    while the geometry is already shown. The views are slower until those builds land.
- **Cancelling:** long batches take an optional `Progress`, checked between chunks.

### 7.2 Rendering: GPU or CPU

Taken from llevant (decision 0001; its `docs/internals/rendering.md`, "Backends").

There is one compiled geometry and two evaluators:

- **The CPU engine is exact, slower, and the reference.**
  - It works in f64, within the stated tolerance, with all four MANY rules.
  - It answers every query: locate, trace, slices, the checker, picks, CLI renders, and
    the 3D view when there is no GPU.
- **The GPU renderer (`talaia-gpu`) is fast, approximate, and only draws the 3D view.**
  - It works in f32. A pixel may be wrong at an edge, and it does not detect gaps or
    overlaps. It approximates MANY rule 4 (section 6).
  - It reads the engine's export, never GDML or ROOT.
- **Why the engine itself does not run on the GPU** (llevant's figures):
  - an interactive 3D view needs about 1.2·10⁸ rays a second, and the CPU's
    `first_hits` does about 6·10⁵ on 96 threads;
  - checks need f64, which consumer GPUs run at 1/32 to 1/64 of their f32 speed;
  - work per line varies a lot, so GPU threads would diverge;
  - CI runners and many users' machines have no GPU.

**Choosing the 3D backend:** `--backend auto|gpu|cpu`, also offered in the viewer's
settings. `talaia render` defaults to `cpu` (exact, and the same image on every machine);
the viewer defaults to `auto` (decided with the GPU port design, user).

- `auto`:
  - the GPU when the adapter is a hardware one, discrete before integrated, and Vulkan or
    Metal before D3D12;
  - the CPU when the only adapter is a software one (lavapipe, wgpu's `DeviceType::Cpu`)
    or there is none.
- `gpu`: the GPU, even on a software adapter (the CI's GPU tests on lavapipe).
- `cpu`: everything on the CPU, exactly.
- WARP (D3D12's software adapter) is refused unless asked for by name
  (`WGPU_ADAPTER_NAME`): llevant's renders never finished there.

**Whatever the backend:**

- Picks, the inspector, the ruler and the problem overlays are exact CPU queries, drawn
  over the GPU image. The 2D slice is always traced on the CPU.
- With the CPU backend, previews are permissive, like the GPU: they hide gaps and
  problems, and only search where the visibility leaves something to see.
  Full-resolution images are exact for the scene's visibility.
- There is no hybrid with CPU previews and GPU refinement. llevant dropped it: GPU only
  orbited at 19 ms a frame against 25 ms with CPU threads tracing beside the UI, and
  refined a still view in 0.7 s against 2.4 s.
- Both backends take one batch at a time and give up stale ones (decision 0013).
- The GPU is checked against the CPU ray by ray (section 11).
- `auto` and `gpu` fall back to the CPU, with a notice, for what the GPU cannot draw: rules
  whose state along a path needs more than one bit per level, paths deeper than 32 levels,
  a failed upload (and, for `auto`, a software adapter).

The fast path and the brute force of section 6 are a different pair: both run on the CPU,
and brute force is only the tests' reference.

### 7.3 The `talaia` command

Taken from llevant's command (its `docs/guide/cli.md`), adapted to GDML and ROOT: volumes,
placements and paths in place of cells, universes and MCNP numbers; mm in place of cm.

```sh
talaia info   det.gdml                         # sizes, extent, depth, reader notices
talaia bbox   det.gdml --select 'lv "ECAL*"'   # boxes of the matching placements, and around them all
talaia locate det.gdml 0 0 0  120 -3.5 40      # or --points file|-, --format text|csv|json
talaia trace  det.gdml --from -100,0,0 --to 100,0,0   # or --lines file|- (x0 y0 z0 x1 y1 z1)
talaia slice  det.gdml --plane z=37 --px 1200 --colour material -o slice.png
talaia render det.gdml --clip 0,0,0,0,-1,0 --hide 'mat G4_AIR' -o view.png  # cut away y > 0
talaia render det.gdml --backend gpu -o view.png  # on the GPU (section 7.2)
talaia check  det.gdml --h 30                  # exit status 1 if anything is found
talaia check  det.gdml --select 'in path /world/cave/ITS' --h 0.5
talaia materials det.gdml                      # each material's look in realistic images
talaia view   det.gdml                         # the viewer
talaia locate geom.talaia.json 0 0 0             # ROOT, through the exporter (section 3.2)
```

**Commands.**

| Command | What it gives |
|---|---|
| `info` | volumes, solids, placements and instances; depth; extent; materials; the solids not supported, by kind; the reader's notices |
| `bbox` | the box (world frame) of each placement a rule selects, bounded where it is placed and within its mother (section 7, "Placed boxes"), and the one around them all, to frame a view or give `--region` |
| `locate` | per point: the label (status, path, volume, material, density) |
| `trace` | per line: the segments, with their labels and the surfaces entered and left |
| `slice` | the image of a plane: exact boundaries along rows (section 7.1) |
| `render` | a 3D view: the first visible volume along each pixel's ray, shaded; on the CPU, or with `--backend gpu` (or `auto`) on the GPU |
| `check` | overlaps and protrusions (section 7), largest first |
| `materials` | what each material looks like in realistic images, and why (from its composition, section 4) |
| `view` | the viewer (feature `viewer`), at a saved view with `--state` |
| `volume`, `fingerprint` | later, with their queries (section 7) |

**Options shared by the commands.**

- `--threads n` (section 7.1).
- `--format text|csv|json`, for `info`, `bbox`, `locate`, `trace`, `materials` and `check`.
- **Rules** are the viewer's selection language (section 8.1): `--select RULE`,
  `--hide RULE` and `--ghost RULE` (shells with what they hold showing through).
- `--level n` stops at a level of the hierarchy (0 is the world's daughters), as ROOT's
  `SetVisLevel` (built 2026-11-20 for `locate`, `trace` and `slice`; `Depth::Level`):
  - a label at level n is the full label cut after n + 1 placements, and further when
    that would end in an assembly (it holds nothing of its own). The point is then
    inside the volume the path ends at, and problems below it are not seen;
  - shorter paths keep their status;
  - levels below are not searched. Where MANY daughters hold a point, though, each is
    still followed to full depth, so that the deepest full path wins (rule 4) before
    the cut. The result is exactly the full label cut (`Label::at_level`); `--region x0,y0,z0,x1,y1,z1` frames a slice or render, or bounds a check.
- `--volume NAME` opens one logical volume as the geometry, in its own frame, with
  everything it holds. llevant's `--universe` does the same for a universe: much faster
  than hiding everything else.
  - Built 2026-11-20 (`Geometry::open_volume`). The volume becomes the world, and labels
    start below it. Unlike a universe, a volume is bounded by its own solid, so no cut
    box is needed. An assembly opened this way bounds nothing but its daughters, as an
    assembly world does.
  - NAME is matched as written, or else without ROOT's `0x…` suffix. When several
    volumes share the name (division cells, names ROOT repeats), the first is opened
    with a warning.
  - `info` still counts the file's volumes, solids and placements; instances, depth
    and the box are those of the opened volume.
- `--colour volume|material|instance|depth|realistic` for `slice` and `render`;
  `--outline-by volume|material` for slices; `--looks file` and `--look NAME=SPEC` for
  material looks.

**`check`:**
- `--h` (spacing in mm), `--probes` and `--seed` set the lines, as llevant's lattices
  in random directions, traced over every daughter's whole box. *Built 2026-11-21.*
- `--select RULE` limits the check to the volumes of the instances it selects;
  `--depth-min` (default 1e-3 mm) hides problems thinner than that; `--many` counts
  protrusions of MANY daughters as problems.
- Each problem gives its kind (overlap or protrusion), the two placements' paths, its
  depth and reach, its volume ± sigma, a point in it, its box, and whether lines met it
  or only a box found it. Pairs the boxes leave undecided and no line finds anything in
  are listed with `--undecided`.
- Exit status 1 when an overlap or protrusion is found. Undecided pairs alone do not set it.

**Inputs.** `.gdml` goes to the GDML reader, and `.talaia.json` (or `.talaia.cbor`) to the
ROOT exporter's reader. A `.root` file is refused with the command that exports it.

**Scripting.**
- Data goes to stdout. Progress, timings, warnings and the reader's notices go to stderr,
  so `2>/dev/null` leaves only the data.
- `--points` and `--lines` read a file, or stdin with `-`. Each line holds one point or
  one line, as numbers separated by spaces or commas; `#` starts a comment. They are
  answered in one batch, on every core. For many small queries in a row, Python keeps
  the geometry in memory.
- Exit status:

  | Status | Meaning |
  |---|---|
  | 0 | done |
  | 1 | done, and the answer is "no": `check` found an overlap or protrusion, or `bbox` matched nothing |
  | 2 | an error: bad arguments, an unreadable file, an unknown name. The message is on stderr; with JSON output it is also on stdout as `{"error": "..."}` |

- **JSON** describes a label, a surface and a box the same way in every command, with the
  same fields as Python's:
  - a label:
    `{"status": "inside", "path": [{"placement": "ECAL_1", "copy": 3, "volume": "ECAL"}, …],
    "volume": "PbWO4Crystal", "material": "PbWO4", "density": 8.28, "instance": 1041,
    "involved": [], "text": "inside /World/ECAL_1[3]/Crystal_7[12]"}`;
  - `status` is one of section 6's statuses (`inside`, `overlap`, `on-surface`,
    `outside`, `unsupported`, `too-deep`), and `involved` lists the placements of an
    overlap or an on-surface point;
  - a surface: `{"solid": "CrystalTrd", "face": 2}`, or `null` at the ends of a line;
  - a box: `{"lo": [x, y, z], "hi": [x, y, z]}`, or `null` when empty;
  - lengths are in mm, angles in degrees, densities in g/cm3.

**Built so far** (milestone 3): `info`, `locate`, `trace` and `slice`, with `--threads`,
`--format`, `--points`/`--lines` from files or stdin, the exit statuses and the JSON
label above, `--level`, `--volume`, `bbox --select RULE` (`--all` lists every
instance), density and instance ids in labels, and the cache (section 8.7: `TALAIA_CACHE`,
`TALAIA_CACHE_DIR`, `TALAIA_CACHE_GB`). Until materials carry densities and instances are numbered, `density` and
`instance` were `null` (until 2026-11-20); `trace` names the surfaces entered and left (section 6); `slice` takes `--colour
volume|material|depth`.

Not taken from llevant: lattices. Fields and tallies (`--field`, `--tally`) are not taken
yet; they come back with scores and tallies on the geometry (section 1, section 12 item 8).

## 8. Interactivity and editing

The viewer is meant to be as interactive as llevant's, and to go further on editing: the
goal is to **find an overlap, move or reshape what causes it while watching it shrink, and
write the fix back to the input**.

### 8.1 The viewer

Taken from llevant's viewer, adapted to volumes and placements:

- **Views:** 3D and an exact 2D slice side by side, kept in step. The 3D view is traced
  on the GPU or the CPU (`--backend auto|gpu|cpu`, section 7.2).
  - Level shown, cutaways (planes and boxes), ghosts.
  - Realistic shading.
  - **While the camera moves** (milestone 6, after llevant's viewer:
    `docs/internals/rendering.md` "The viewer", decisions 0006 and 0013; read them
    again before building it). Every pixel stays a ray: the CSG is never turned into
    triangles, since tessellation loses thin features and exact trimmed meshes of
    10⁶ solids are a project of their own (llevant's reason). Instead:
    - **previews at a reduced scale**: while the camera moves, the whole view is traced
      at a lower resolution, sized by a scheduler (llevant `view3d/budget.rs`) from a
      cost `fixed + per_ray · rays` measured on the last previews, so a preview fits a
      frame; it is upscaled, each upscaled pixel taking the distance along its own ray
      to the tangent plane of its low-resolution hit;
    - **reprojection** every frame (decision 0006): the hits shown are moved to where
      the camera now is and shaded from there, the nearest winning, holes filled from
      a neighbour, so the window never waits for a trace; new traces replace them as
      they land;
    - **full resolution when the camera stops**, in one batch whose blocks go from the
      centre out and show as they land;
    - one batch at a time, stale batches given up (decision 0013), and each preview
      ray's work bounded (a ray that gives up takes a near neighbour's hit);
    - overlays (picks, pins, the check's results on top) drawn every frame over the
      traced image, so they stay at the window's frame rate.
    - On the CPU backend the same scheme holds, previews permissive (section 7.2).
      ATLAS's CPU figures so far (section 12, milestone 5: 1.6·10⁵ to 1.4·10⁶ rays/s on
      12 threads) mean small previews on the CPU; the GPU is what makes moving smooth.
  - Screenshots.
- **Picking:** a click selects the volume there, exactly (CPU). Box selection. With Alt, the
  surface there instead (which solid face).
- **Selection rules**, as text (llevant's `query.rs` language, by name instead of number):

  | Rule | Selects |
  |---|---|
  | `pv "ECAL*"` | placements by name pattern |
  | `lv "Absorber*"` | volumes by name pattern |
  | `solid …` | volumes by solid name pattern |
  | `mat G4_AIR` | volumes by material |
  | `path /world/cave/ITS` | placements by path, `*` allowed |
  | `in <q>` | `<q>` and everything inside it |
  | `overlapping`, `protruding` | volumes with a problem from the last check |
  | `shown` | what the view shows |
  | `and`, `or`, `not`, `( )` | combinations |

  Hide, isolate and ghost by rule.
  - **Built 2026-11-20** (`talaia-scene::rule`, used by `talaia bbox --select`):
    - A rule selects **instances**, the nodes of the placement tree. The world is one
      and assemblies count, as in ROOT's physical nodes.
    - `pv`, `lv`, `solid` and `mat` take one or more name patterns (`*`, `?`). A
      pattern matches a name as written or without ROOT's `0x…` suffix, and is quoted
      when it holds spaces, operators or a keyword.
    - `path /World/A/B*` has the world volume's name, then one placement per level,
      each `NAME` or `NAME[copy]`.
    - `all` selects everything.
    - A name that matches nothing is an error, since it is most often a typo.
    - `shown`, `overlapping` and `protruding` are read, and are errors until a view
      or a check exists.
    - Walks skip subtrees where nothing can match: each name term knows the volumes
      with a match below them. On atlas.root, `lv INNE` takes under 10 ms, `in pv
      INNE_1` (5.7 M instances) 0.5 s, and `all` (29 M) 2.4 s.
- **Inspector**, for the selection:
  - path, placement transform, volume, material;
  - solid parameters and boolean tree;
  - how many times the volume is placed;
  - its surfaces.
- **Ruler:** between two points, or "through the layers" along a face's normal, with every
  volume crossed and its length.
- **Problems panel:** overlaps and protrusions from the check, sorted by depth. A click
  frames the camera on the problem, highlights both volumes, and draws the overlap region
  (the segments the lines found in it) in both views.
- **Saved views and a view file:** camera, rules, cuts, looks (llevant's view file).
- **Undo and redo** of every edit.
- **Rules kept from llevant:**
  - the UI thread does no model-sized work (decision 0008);
  - tracing aims for low latency, and stale work is given up (decision 0013).
- **First version built (2026-12-07, `crates/talaia-viewer`, `talaia view` behind CLI feature `viewer`):**
  - opens `.gdml`, `.talaia.json`, and `.root` (exported on demand by `talaia_scene::root_export` via isolated `PYTHONSAFEPATH=1 python3 -s`, cached under `exports/`), from the CLI, start screen, File → Open / Open recent, or drag-and-drop;
  - 3D view (`--backend auto|gpu|cpu`, starts on CPU while the GPU shader compiles) with fixed preview scale (0.5 GPU / 0.25 CPU), GPU preview work cap (`PREVIEW_WORK = 2048` with nearest-neighbour give-up fill), full-resolution centre-out 8×8 block landing (`CameraJob`) with immediate abort on newer cameras, flat + realistic colouring, CAD navigation + gizmo;
  - exact 2D slice side by side (x/y/z, pan/zoom, progressive half-res while moving), exact CPU picking in both views (instance box overlay + volume tint in 3D, exact instance outline in slice), inspector with clickable ancestor path, undo/redo history, settings file (`~/.config/talaia/viewer.json`, `TALAIA_VIEWER_SETTINGS`), `--screenshot` and `--orbit` timing hooks.
  - Preview scheduler (`budget.rs`) and reprojection (`reproject.rs`) deferred: ATLAS `--orbit` already gives 36.3 previews/s on the RX 580 and 50.6/s on 12 CPU threads with UI p95 ≤ 1.5 ms (section 12).

### 8.2 What can be edited

| Edit | Through | Affects |
|---|---|---|
| **Placement transform**: translate, rotate | gizmo in 3D, drag in the slice, numeric fields | that one placement (a `physvol`, a ROOT node) and everything inside it |
| **Solid parameters** (rmax, dz, angles, vertices…) | scrub fields in the inspector | every placement of every volume using that solid (the inspector shows how many before the edit) |
| **Boolean operand transform** | gizmo on the operand, fields | that solid, so the same as above |
| **One face of a solid** (a box face, a tube end, a cone radius) | Alt-drag the surface, as in llevant | turned into a parameter change plus a compensating translation of the placement, so the opposite face stays put |
| **Make unique** | inspector | clones a shared volume (and its solid) for one placement, so that it can be edited alone; "along this path" also clones the parent volumes, so that an edit deep in a repeated structure applies to one instance only |
| Material of a volume (later) | inspector | that volume |
| Add, delete or duplicate a placement; change a solid's type (later) | inspector | structure |

**Shared definitions.** In GDML and ROOT a volume and its solid are defined once and placed
many times, so most edits apply to more copies than the one clicked:
- editing a solid changes every placement of every volume using it;
- moving a placement (one `physvol`, one ROOT node) inside a volume that is itself placed
  N times moves it in all N copies. Moving crystal #12 inside `Module`, with `Module`
  placed 100 times, moves it in 100 modules.

Before an edit, the inspector shows **how many placed instances it affects**, and offers
**make unique along this path** to limit it to the instance selected. That clones the
chain of volumes from the edited one up to the first one placed once, with new names
(`Module_u1`, `Crystal_u1`).

Face drags on a shared volume first offer "make unique", because the compensating
translation applies to one placement while the parameter change applies to them all.

**Priority:** editing placements (move and rotate, by gizmo, slice drag and numeric fields)
comes first. Solid parameters, faces and booleans follow.

### 8.3 Drafts: the live preview

Live preview follows llevant's drafts (decision 0011): a draft is a copy of the geometry,
sharing everything that does not change, which answers every query **exactly** while an
edit is dragged, and is never saved.

**Moving a placement:**
1. New transform.
2. New box in the mother frame.
3. Refit the mother's BVH.
4. GPU patch: one placement record plus the BVH nodes changed.

No shape changes: thanks to instancing, this is the cheapest edit, whatever the size of
what moves.

**Changing a solid's parameters:**
1. Rebuild that solid's shapes and box.
2. Update the boxes of its placements in every mother that holds one.
3. Refit those mothers' BVHs.
4. GPU patch of the shapes and boxes.

Most parameter changes keep the program's structure: same shapes, same words. Some change
it: rmin going to or from 0, deltaphi crossing 180° or reaching 360°, a θ cut at 90°. Those
are handled by writing the new program into a slack area reserved at the end of the GPU
pool, as llevant does for moved cells.

**During a draft:**
- the grids and octrees of the mothers touched are switched off (BVH only), so the draft
  stays exact;
- a worker thread owns the draft and runs only the latest step asked for;
- the GPU trace thread writes the latest patch between jobs, so no job mixes two
  geometries;
- the slice view gets a snapshot when no newer step waits.

On release, the edit is written to the input (8.6) and the geometry rebuilt (8.4). The
preview stays until the rebuilt geometry lands. Esc or a failed write reverts.

### 8.4 Rebuilds

As in llevant (decision 0010):
- An edit makes a new geometry, rebuilt against the one shown.
- Volumes whose content is unchanged keep their programs, boxes, BVHs and grids.
- **The contract is byte identity:** a rebuilt geometry saves the same bytes as a fresh
  build of the edited input.
- A miss in the geometry cache (section 8.7) rebuilds against the last entry of the same
  path, as llevant does, so only what changed is rebuilt.

### 8.5 Breaking overlaps

1. **Check** (section 7) fills the problems panel.
2. **Pick a problem:** the camera frames it, both volumes are highlighted, and the overlap
   region is drawn. The panel shows its depth along the normal and an estimate of its
   volume.
3. **Edit while watching.** During a draft, a **local live check** runs on what moved,
   against its siblings and its mother (and its daughters against it):
   lines through the boxes where the pair meets. The overlay and numbers update live, and
   the problem turns to "clear" when no line finds it any more.
4. **Suggestions**, each previewed as a draft and applied with one click:
   - the smallest translation, along the overlap's normal or a chosen axis, that clears it
     (from the depth measured along normals, plus the report threshold);
   - the smallest parameter change (for example rmax reduced by the depth);
   - for a protrusion, shrinking the daughter or growing the mother.

   Suggestions are checked by the same local check before they are offered: a move that
   clears one overlap but creates another is shown as such.
5. **Release:** the edit is written back, and a full check of the mothers concerned runs in
   the background.

### 8.6 Writing edits back

**GDML: lossless edits of the source text.**
- The reader keeps the byte span of every element and attribute. quick-xml gives positions.
- An edit replaces only the attribute values concerned (a `position`'s x, y, z; a solid's
  parameter), keeping formatting, comments, `define`s and everything else byte for byte.
  This is llevant's approach with migjorn's lossless tree and `Source::edit`.
- If the value is a `define` reference or an expression, the user chooses:
  - edit the `define` (the inspector shows everything else that uses it);
  - or replace the expression with a number.
- New elements (a `position` for a `physvol` that had none, a cloned volume for "make
  unique") are inserted with the surrounding indentation.
- Values are written in the element's own `lunit`/`aunit`, with the shortest
  representation that round-trips (at least 15 significant digits).

**ROOT** (decided 2026-11-19: PyROOT to start with):
- Geometry in a `.root` file cannot be edited from Rust.
- Edits are kept as an **edit list**: JSON entries of node path, kind, old value and new
  value, saved next to the input.
- `tools/root-export/apply.py` applies the list with PyROOT (node matrices, shape
  dimensions), checks that every old value matches, and writes a new `.root` file.
- The edited geometry can also be written as GDML, by Talaia's own writer, with its
  losses documented.

**Undo and redo** work on the same edit list, for both formats.

### 8.7 Saved geometries and the cache

Taken from llevant (decision 0004; its `docs/internals/engine.md`, "Compiled model").
The first open of a file reads and builds it; later opens of the same file read the
built geometry back from disk instead.

**Why:**
- the built geometry is read-only, so it can be written out as it is;
- llevant's reference model builds in about 24 s and reads back in about 1.5 s;
- ATLAS (`geomAtlas.gdml`: 9,459 volumes, 29·10⁶ instances, 12 levels) is the kind of
  input this is for, in GDML as much as in ROOT.

**The engine** saves and reads geometries as bytes (`Geometry::save`, `Geometry::read`,
`Geometry::from_bytes`):
- a header: a magic number, `FORMAT_VERSION`, and `ENGINE_HASH`, a digest of the engine's
  source, version and `Cargo.lock` made by `build.rs`;
- then sections, each a `u64` length and bitcode: the geometry without its octrees, then
  each octree's arrays in pieces;
- sections are encoded one at a time as they are written, so saving needs no second copy
  of the geometry;
- reading decodes from a memory map of the file (`memmap2`), never copied to the heap;
- only the build that saved a geometry reads it. Anything else (another build, a file
  cut short, bytes after the end) is refused, and the input is built again.

**The cache policy belongs to the frontends** (`talaia-scene`), not to the engine:
- an entry's key is a BLAKE3 hash of the input's bytes, the build options and
  `ENGINE_HASH`. A ROOT input's key is its `.talaia.json` or `.talaia.cbor` file;
- entries are written to a temporary file and renamed, never changed in place, which is
  what makes the memory map sound;
- the most recently used entries are kept within 8 GB (`TALAIA_CACHE_GB`), in
  `TALAIA_CACHE_DIR` or the user's cache directory;
- `TALAIA_CACHE=off` turns the cache off, and an unreadable cache is ignored;
- no migration code: any engine change gives new keys, and old entries age out;
- `last/` keeps the last entry of each path, so a changed input is rebuilt against it
  (section 8.4).

**Opening a file, start to finish:**
1. Hash the input. On a hit, map the entry: the views can start.
2. On a miss, read and build, show the geometry once its BVHs exist, and build the
   octrees in the background (section 7): an entry is written only once they are done.
3. The reader's document, with its source spans, is not cached. Editing needs it to
   write changes back (section 8.6), so the file is read again when the first edit
   starts. Reading is fast next to building (to measure on ATLAS).
4. The instance numbering and per-view state (visibility skips, looks) are rebuilt on
   first use, in milliseconds. They are not cached.

**Reopening later:**
- the viewer's start screen lists the files opened last, as llevant's does;
- a view file (`--state`, section 8.1) reopens a file at a saved camera, cuts, hidden
  volumes and looks;
- both open through the cache.

**Tests:** a geometry read back answers exactly as the one built (`tests/saved.rs`); a
truncated or foreign entry is refused.

**When:** after the build exists (milestone 3), once a build of ATLAS has been timed.
llevant measured first too; it kept bitcode after trying bincode and postcard.

**Built 2026-11-20.** Loads were timed first: 0.2–0.7 s with no cache, so the cache saves
far less than llevant's 24 s. The user chose to build it as designed.
- The engine has `talaia::saved` (`Geometry::save`, `read`, `from_bytes`), with
  `ENGINE_HASH` from `build.rs`. The cache is `talaia_scene::Store`.
- **Reader hashes.** Here the readers are crates of their own, so a fix to one must
  miss the cache too. `talaia-gdml` and `talaia-root` each carry a `READER_HASH`, made by
  the same helper (`tools/build/source_hash.rs`), and the key holds the reader's name
  and hash beside `ENGINE_HASH`.
- **Notices.** An entry holds the reader's notices, as a section before the saved
  geometry, so a cached load still reports them.
- Building the octrees in the background, and rebuilding against `last/`, wait for the
  viewer and for editing; `last/` is already kept.
- **Checks.**
  - Random scenes with octrees everywhere, every golden file, ATLAS's GDML and the three
    originals answer 0 points or lines differently once read back.
  - Saving again gives the same bytes.
  - Cut, foreign or longer bytes are refused.
  - Store tests cover hits, misses, garbage entries and the budget; a CLI test covers a
    second run.
- **Timings** (`talaia info`, wall time, first run then cached runs, peak memory):

  | Input | Built | From the cache | Entry |
  |---|---|---|---|
  | geomAtlas.gdml | 0.89 s, 284 MB | 0.10 s, 124 MB | 37 MB |
  | geomAlice.gdml | 0.71 s, 198 MB | 0.07 s, 95 MB | 26 MB |
  | atlas.root export | 0.42 s, 163 MB | 0.09 s, 115 MB | 37 MB |
  | d0.root export | 0.28 s, 151 MB | 0.07 s, 94 MB | 26 MB |
  | alice2.root export | 0.51 s, 134 MB | 0.06 s, 87 MB | 26 MB |

  Writing an entry takes 0.04–0.07 s on the first run. Decoding takes 33–43 ms; reading
  and hashing the input, 8–22 ms.

## 9. What is taken from llevant

The port keeps each module's tests (unit tests and property tests against brute force).

| llevant | Talaia | Notes |
|---|---|---|
| `vec3.rs` | as is | |
| `transform.rs` (`Affine`) | extended | rigid, reflection and general kinds (section 4); drop `from_mcnp` |
| `surface.rs` (`Shape`, `Quadric`, `Cone`, `Torus`: sides, ray roots, quartic) | as is | drop MCNP mnemonics, macrobodies, the skew check; quadrics under general maps |
| `expr.rs` (encoding, `eval`, `eval_box`, `Tri`, `negate`, `leaves`, `specialize`) | as is | new lowering from solid trees |
| `bvh.rs` | as is | |
| `intern.rs`, `progress.rs`, `work.rs` (work counters), `error.rs` | as is | |
| `trace.rs` | adapted | crossings cache (`slot[]`), midpoint runs, snapping and sweep, per-thread tracers, label interning. Rewritten: the per-level descent (mother by default, assemblies, MANY rules, placements instead of fills, no lattices) |
| `saved.rs` (sections, bitcode, memory map, `ENGINE_HASH` from `build.rs`) | adapted | section 8.7; the geometry instead of the MCNP model |
| `classify.rs`, `reference.rs` (`traces_agree`) | adapted | same hierarchy change |
| `hit.rs`, `view.rs` (`Camera`, `Slice`, `Hits`, `Visibility`) | adapted | identity by index, shown by name and path |
| `instance.rs` | adapted | instance numbering over placements |
| `grid.rs`, `skip.rs` (octree, residual programs) | kept as an option | many-daughter mothers and large GEOUNED booleans (section 7) |
| `bbox.rs`, `lp.rs` | ported (2026-11-20) | placed boxes (section 7): the program bounded in the frame it is placed in |
| `volume/placed.rs` (`placed_boxes`, clip by what holds a cell) | adapted (2026-11-20) | section 7, "Placed boxes": shapes carried to the target frame first; a hull before the LP |
| `lattice.rs` | later, maybe | implicit divisions if expansion costs too much memory |
| `draft.rs` | adapted | the draft and patch protocol (decision 0011), for placements and solids instead of surface cards |
| `recompile.rs` | adapted | reuse per volume, with the byte-identity contract (decision 0010) |
| `model.rs` compiler, `submodel.rs` | no | MCNP-specific |
| `volume/grid.rs` (`VolumeGrid`, lattices, `union_pieces`) | as is (2026-11-21), `talaia::lattice` | without `spacing_within`; the lines of the check |
| `volume/mod.rs` (estimator: lengths × spacing² per probe, mean and standard error, integer sums) | adapted (2026-11-21), in `talaia::check` | per volume, over its daughters' boxes; problems are overlaps and protrusions, not gaps |
| `volume/` (refinement, instance volumes), `fingerprint.rs` | later | |
| `llevant-gpu`: `device.rs`, `job.rs` (sliced dispatches, decision 0005), `hits.rs`, `pack.rs`, `visibility.rs`, `check.rs` | adapted | export format redone |
| shaders: `prelude`, `camera`, `surfaces` (roots), `cells` (program evaluation), `slices`, `visibility` | adapted | |
| shader `tracking.wgsl`, incl. `exit_bound` (decision 0014), per-level state sized by depth (0015) | rewritten | see "GPU" below |
| shader `lattices.wgsl` | no | |
| `llevant-render`: `colours`, `scale`, `shading` (direct PBR, decision 0007), `png`, `legend`, `labels`, `ghost` | as is or adapted | material looks keyed by name |
| viewer: `view3d` (`backend`, `reproject` (0006), `passes` and its shaders, `budget`), `slice` (`tracer`, `grid`, `labels`), `camera`, `navigation`, `pick`, `cuts`, `theme`, `tasks`/`jobs` | adapted | the UI-thread rule (decision 0008) and the tracing-latency design (0013) kept |
| `llevant-gpu` `patch.rs` | adapted | in-place GPU patches during drafts, with the slack area |
| `llevant-cli`: `info`, `bbox`, `locate`, `trace`, `slice`, `render`, `check`, `materials`, `view`; `common`/`args` (formats, exit status, `--threads`, stdin) | adapted | section 7.3: names and paths for numbers, `--volume` for `--universe`, `check` per volume, with depth and reach; `--field`, `--tally` left for later (section 1) |
| `llevant-scene`: `query.rs`, `hiding.rs`, `index.rs`, `store.rs` | adapted | rules by name instead of number; the cache (section 8.7) |
| viewer: `gizmo.rs`, `app/drag.rs`, `app/editing.rs`, the inspector panels, `selection.rs`, `ruler.rs`, `marks.rs`, undo history, view file | adapted | edit placements and solid parameters instead of card text |
| viewer: MCNP card text, `input_edits`, FMESH `mesh/`, `Source`; `llevant-scene` `source/`, `labels.rs` | no | MCNP |

**GPU** (built 2026-11-23/24, `talaia-gpu`; design note
`docs/superpowers/specs/2026-11-23-gpu-port-design.md`):

- **Export.** `talaia::export` gives a flat copy of the geometry: shapes, programs,
  solids, volumes, a level per volume with daughters, its entries (a placement chain
  through assemblies composed into one transform, in f64, with its box in the level's
  frame), and each level's BVH or octree (the CPU's choice). `talaia-gpu` packs it into
  one pool of words, split into bindings when a device's limit asks.
- **Per-level state** (approach B of the design note): per level of the current path,
  only the entry taken and the cached exit (where its volume can first be left, or a
  daughter that wins over a MANY entry entered, with the surface and its f32 error).
  The ray is carried from the world down the path when needed, never stored per level.
  After a step only the levels whose exit was passed are located again
  (`CACHE_EXITS`, measured below). Depth is capped at 32 levels; deeper geometries
  render on the CPU.
- **Descent.** With the mother as default, the next event at a level is the nearest daughter
  entry or the mother's exit. The GPU's MANY rules apply (section 6). Entry and exit
  are bounded by llevant's `exit_bound` (decision 0014) on the program and on its
  negation (`ENTRY_BOUND`, `EXIT_BOUND`), so a ray stops only where a solid can change.
- **Rays start at the world's box**, 1 mm before it, not at the eye: f32 steps grow with
  `t`, and from an eye 120 m away thin walls (ATLAS's < 0.5 mm skins) were stepped over.
- **Visibility on the GPU**: per entry, bits for its own material drawn, entering a rule's
  set X, worth entering (something drawn may lie in it), shown at the level shown, each
  outside and inside X; so `--hide` and `--isolate` rules are drawn on the GPU when
  their state along a path fits one bit per level. A subtree with nothing drawn is
  skipped both by the next-daughter search and by locate (a ray crosses it in one
  step: isolated ATLAS views went from 0.81 s to 0.013 s a frame, section 12).
- **Shader size.** WGSL compilers inline every call, so the heavy functions (a solid's
  crossing, `exit_bound`) have one call site each where it matters: the next-daughter
  search is one loop over octree leaves, BVH and unbounded entries. ATLAS's shader
  compiles in 3.5 s on RADV (34 s before), once; the driver caches it.
- **Depth.** ATLAS, the reference model (section 12), is 12 levels deep (13 path levels
  with the world). llevant's per-level private state was about 240 words per ray at 8
  levels, held in local memory (decision 0015), which is too much here; talaia keeps
  5 words per level (above). Not built, only if measured to help: a stackless BVH
  traversal, inlining childless volumes (section 4).
- **No per-instance tables.** ATLAS has 29·10⁶ physical instances (ROOT's count), so
  colours and visibility are per volume, per placement or per material, never per
  instance. An instance's number is computed from its path when it is needed (picks, the
  inspector), not stored.

**Decisions carried over:**

- 0001: the CPU is exact and the reference; the GPU only draws (and approximates MANY
  rule 4).
- 0005: sliced GPU dispatches.
- 0006: reprojection, and tracing on the GPU alone.
- 0007: direct shading only.
- 0008: the UI-thread rule.
- 0013: tracing for latency.
- 0014: the exit bound.
- 0015: per-level GPU state and back-to-back timing.

Read each one again before porting the code it governs.

## 10. Crates and tools

```
talaia          engine: geometry model, solid lowering, trace, classify, views, checks
talaia-gdml     GDML reader (XML + expressions + units) → talaia::Geometry, with source
              positions; lossless GDML edits and a GDML writer
talaia-root     reader of the exporter's versioned format (serde) → talaia::Geometry
talaia-oracle   tests and tools only: ROOT points files, compared with the brute-force
              locate by the same rules for GDML and ROOT inputs (section 11)
talaia-render   colours, shading, PNG
talaia-gpu      wgpu first hits
talaia-scene    rules, hiding, looks, edit list and undo history, the geometry cache (8.7)
talaia-viewer   egui viewer and widgets, drafts and editing tools
talaia-cli      `talaia` command (section 7.3): info, bbox, locate, trace, slice, render,
              check, materials, view; text, CSV or JSON output
talaia-py       Python module (PyO3, abi3)
tools/root-export   PyROOT exporter (section 3.2) and edit-list apply script (section 8.6)
tools/oracle        Python: ROOT and Geant4 references
```

Rules taken from llevant:

- the engine does geometry only, with no knowledge of GDML, ROOT, images or UI; drafts are
  an engine feature, editing text is a reader's;
- each reader is the only crate that knows its format;
- frontends use the public API;
- shared frontend code goes down a layer, not sideways.

The crate prefix `talaia` is a proposal.

## 11. Testing

- **Oracle against ROOT:** PyROOT, on the original geometry (the `.root` file or macro, not a
  GDML export).
  - Classify random points with `gGeoManager->FindNode` and compare full node paths, which
    match the exporter's names.
  - Pin a ROOT version that has the reflection fix.
  - Exclude points in MANY overlap regions from exact comparison, or compare them only on
    the CPU with all four rules.
- **Points against ROOT** (built 2026-11-20):
  - `tools/oracle/points.py` loads a GDML file, a `.root` file or a macro into ROOT, as
    the exporter does, and locates random points with `FindNode`. Half are uniform in the
    world's box (×1.05), half in the box of a node reached by a random descent.
  - **The navigator is reset before each point**, so that ties between MANY nodes are
    decided as on a fresh navigator (section 6): `fLastNode` and `fNextNode` are cleared
    through their `TClass` offsets (they have no setter), and a point of the top
    volume's own material is located in between.
  - **`CdTop()` before each `FindNode`.** ROOT searches from the navigator's current
    node, so from inside a daughter it finds the daughter's part outside its mother
    (seen on tank, Alice's HALL, ATLAS's CRYO).
  - Volume names are percent-encoded in the points file (alice2.root has names with
    spaces).
  - `talaia-oracle` compares them with the brute-force `locate`, for both readers
    (`examples/gdml_points` in `talaia-gdml`, `examples/root_points` in `talaia-root`). Where we and ROOT end in
    different MANY placements, the point is a "MANY choice" when ROOT's path, looked up
    by names and copy numbers, holds the point in our geometry too (section 6); otherwise
    it is a mismatch. A point matches when
    the depth and the volume names agree (ROOT's `0x…` suffixes stripped), and the node
    matrices or the copy numbers agree (ROOT numbers division copies from 1). A point in
    an overlap matches when ROOT's node is one of the daughters involved.
  - `crates/talaia-gdml/tests/points.rs` replays 7 golden files of 2000 points each
    (rootgeom, colis_1, parallel_world, tank, station2, lego, testoptical; 1.1 MB). It
    reads the GDML from `TALAIA_TEST_GDML` and is skipped when the files are missing.
  - `crates/talaia-root/tests/points.rs` replays 5 exports with 2000 points each, both
    committed (1.2 MB), so it needs neither ROOT nor the inputs: the zoo, rootgeom, tank
    (MANY), robot (TGeoGtra, run-time shapes) and colis_1 (composites, a `.root` file).
- **ROOT zoo:** `tools/oracle/root_zoo.C` holds every class of section 3.2 (segmented
  where it can be), composites of each operation with a half-space, scaled shapes (one
  mirrored), a reflected node, an assembly placed twice, 12 division patterns (box x, y,
  z; tube ρ, φ, z; cone z, φ; pcon φ, z; pgon φ, z) and MANY nodes over an ONLY one and
  at different depths. All 40,000 points agree with ROOT (2026-11-20).
- **Oracle against Geant4:** geant4_pybind, `G4GDMLParser` +
  `G4Navigator::LocateGlobalPointAndSetup`. This is the reference for GDML's transform
  convention and for assemblies as Geant4 imprints them.
- **Zoo of small models**, as GDML and as ROOT macros:
  - every solid with its parameter edge cases (φ > 180°, θ cuts, rmin = 0, twisted and
    degenerate arb8, arb8 non-convex only at mid-z, polycone with rmin, non-convex xtru);
  - nested booleans; rotations about every axis; reflections; scaled shapes;
  - assemblies; divisions; MANY nodes;
  - planted overlaps and protrusions.

  Points confirmed by the oracles become golden tables that `cargo test` replays, as
  llevant's are.
- **Fast versus brute force:** property tests on random geometries (random solids,
  booleans, placements, assemblies and MANY flags).
- **Between queries:** points along each segment classify to its label; first hits are the
  first visible segments.
- **GPU against CPU** ray by ray (MANY rule 4 and rays meeting an overlap excepted,
  section 6): random scenes (BVH, octrees, hidden, isolated, hiding subtrees, a level),
  `tests/vs_cpu.rs`; whole ATLAS views pixel by pixel with `examples/gpu_check.rs`
  (also slowest rays, paths along a ray, steps against a ray's end); frame times with
  `examples/bench.rs`; viewer images against CLI renders.
- **Checker:** planted faults found with their depth and volume; fast candidates and
  brute force give the same problems on random scenes; ROOT's `Contains` confirms the
  points reported; comparison with TGeoChecker and Geant4 `CheckOverlaps`.
- **Editing:**
  - a draft answers every query exactly as the rebuilt geometry does (points against
    brute force, lines with `traces_agree`), for every kind of edit;
  - rebuilds are byte-identical to fresh builds (llevant's `tests/recompile.rs` approach);
  - a GDML file with no edit writes back byte for byte, and one with edits differs only
    in the attributes edited;
  - the ROOT edit list, applied by PyROOT and exported again, gives the edited geometry;
  - the viewer's editing is driven headlessly (egui_kittest, as in llevant).
- **Real inputs:** CAD→CSG conversions (GEOUNED), ROOT geometries of real experiments, Geant4
  example GDML files.

## 12. Milestones

**Reference model: ATLAS** (decided 2026-11-19), as llevant has its own reference model.
Visualising it is one of the project's goals.

- **The file:** `geomAtlas.gdml`, 26 MB, exported by ROOT. It is kept outside the
  repository (`~/SHAPER_tests/CSG/root_tests`), and tests that need it are skipped when
  `TALAIA_REFERENCE` does not name it.
- **What ROOT 6.40.02 measures on it:**

  | | |
  |---|---|
  | logical volumes | 9,459 |
  | placements | 68,962 `physvol`s and 201 `divisionvol`s |
  | physical instances | 29,046,948 |
  | depth | 12 levels |
  | world | 28 × 28 × 47 m |
  | materials | 170 |
  | solids | trd 2,959, arb8 2,827, tube 1,500, cone 803, trap 559, box 424, para 147, polycone 33, cutTube 6 |

- **Each milestone records its timings on it**, as llevant does, with the machine and
  thread count:
  - read, build, cached load, memory;
  - points and lines per second;
  - a whole-detector slice;
  - CPU and GPU renders, previews and still views;
  - the check, by pass.
- **Correctness on it:** points against ROOT's `FindNode`, and placements against
  ROOT's node matrices, as for the smaller files.
- **It may contain overlaps.** They are findings, not test failures. The checker's report
  on ATLAS is kept, compared with TGeoChecker's, and each difference is explained. The
  planted-fault tests (milestone 4) are what prove the checker; ATLAS shows what it
  finds on a real detector.
- **Smaller files** in `~/SHAPER_tests/CSG/root_tests` and the convention cases cover CI,
  which does not have ATLAS.
- **First step, done 2026-11-20:** the reader reads it whole, with polycone, cutTube and
  divisionvol (task #30): 9,258 volumes, 97,221 placements once divisions are expanded,
  29,046,948 physical instances and depth 12, as ROOT. Its 28,259 division copies match
  ROOT's nodes (cell shapes and matrices, relative 1e-13).
- **Timings on it** (this machine, release build, one thread):

  | date, commit | step | time | peak memory |
  |---|---|---|---|
  | 2026-11-20, before `ca73cef` | GDML read | 1.37–1.5 s | 487 MB |
  | 2026-11-20, `ca73cef` | GDML read (XML tree borrowing from the source) | 0.87–1.0 s | 257 MB |
  | 2026-11-20, `4538c29` | engine build (lowering included) | 0.08 s | |
  | 2026-11-20, `4538c29` | brute-force `locate` | ~1–2 µs per point | |

  The build gives 9,459 solids (none unsupported), 54,907 shapes, 73,965 program words,
  9,459 volumes and 97,221 placements. At 257 MB, the source is 26 MB, the XML tree 107 MB
  (freed after reading) and the reader's document 72 MB. For scale only, PyROOT's
  `TGeoManager.Import` with a small dump takes ~9.5 s wall, Python start-up and
  voxelisation included.
- **Points on it** (`4538c29`, 20,000 points against ROOT's `FindNode`): no mismatch.
  8,074 match, 3,880 are outside, and 8,046 are in overlaps where ROOT's node is one of
  the daughters involved. The main overlapping pairs:
  - MUC1/MUCH with WSEC, in OUTE;
  - CRYO with TILE (and HEND, ACCB, ENDE), in CENT;
  - INAF with XTRT, ZEND and SCTT, in INNE;
  - PIXB with PIXE.

  They are probably MANY envelopes of the original geometry, which GDML cannot carry and
  ROOT's export dropped. They are findings, to compare with TGeoChecker once the checker
  exists.

**Progress on milestone 2** (2026-11-20):

- Done:
  - the GDML reader for every solid of section 3.1, materials, divisions and replicas;
  - lowering (`talaia::solid`), the geometry model (`talaia::geometry`) and the GDML build
    (`talaia_gdml::build`), where a division cell is a clone of the cell volume sharing its
    placements;
  - brute-force `locate` (`talaia::reference`) with the rules of section 6;
  - the ROOT oracle on points, for GDML files, `.root` files and macros (section 11);
  - the PyROOT exporter and `talaia-root` (section 3.2).
- Results on the 22 test files in `~/SHAPER_tests/CSG/root_tests`:
  - 20 read. geomD0 stops on ELA30x1, whose polycone turns back in z, as ROOT does; two
    files hold tessellated solids, which are out of scope;
  - on 20,000 points per file, every point agrees with ROOT, or is in an overlap where
    ROOT's node is one of the daughters, except 28 points on geomAlice and 6 on
    geomAlice_itsv. Those come from ROOT's dropped mirrors inside assemblies (section
    3.1): simulating the bug in the comparison (`ROOT_ASSEMBLY_MIRRORS=drop`) removes
    them all;
  - unsupported solids: three self-crossing xtrus in each Alice file and robot's 9
    cones with negative radii (ROOT run-time shapes it cannot resolve). station1's 13
    tori with rmin ≥ rmax (first written here as tubes) are empty, as in ROOT (section 5).
- Results through the exporter (2026-11-20), 20,000 points per input, 36 inputs: every
  point agrees with ROOT, or is in an overlap of ONLY nodes where ROOT's node is one of
  them, or in an unsupported solid.
  - The 11 ROOT tutorial macros that build their geometry locally (rootgeom, tank,
    station1, station2, robot, lego, mp3player, building, south_gate, cheongwadae,
    parallel_world) and the 3 `.root` test files. The macros place nearly every node
    with `AddNodeOverlap`: their GDML copies lose that, which is why those show
    overlaps that the macros do not.
  - The 22 GDML test files read by ROOT and exported: 21 export (geomD0 makes ROOT abort
    on ELA30x1). Alice agrees with no exception, since ROOT's own matrices carry its
    assembly-mirror reading. ATLAS: read 0.08 s, build 0.05 s, the same 8,046 overlap
    points as the GDML reader. The two tessellated solids are exported by their box with
    `--allow-unsupported`.
- genericPolycone is lowered (z slabs, section 5) and checked against its definition at
  random points; ROOT cannot read it, so it waits for the Geant4 oracle.
- Ellipsoid cuts checked against ROOT (2026-11-20) on `ellipsoids.gdml`, nine cut cases
  (none, one, both, written 0, beyond ±cz, both above 0): 20,000 points, no mismatch, after
  taking a missing cut as no cut (section 3.1). The 2,000-point copy is a golden file.
- Remaining: the Geant4 oracle (Geant4 not installed; postponed by the user).
- Results on the original atlas.root, d0.root and alice2.root (downloaded 2026-11-20 from
  root.cern, as the tutorial macros do, into `~/SHAPER_tests/CSG/root_originals`), 20,000
  points each, no mismatch:

  | | export | read + build | volumes, nodes | match | outside | overlaps | MANY choice | aside |
  |---|---|---|---|---|---|---|---|---|
  | atlas.root | 11.0 s, 17 MB | 0.08 + 0.04 s | 9,275, 97,238 | 15,384 (+17 by copies) | 3,832 | 534 | 227 | 6 on surface |
  | d0.root | 3.6 s, 13 MB | 0.06 + 0.04 s | 19,744, 52,794 | 18,363 | 1,409 | 52 | 0 | 176 unsupported |
  | alice2.root | 3.0 s, 7.5 MB | 0.04 + 0.03 s | 10,883, 33,728 | 13,102 | 6,897 | 0 | 0 | 1 unsupported |

  - **ATLAS's overlaps were mostly lost MANY flags:** 8,046 overlap points through its
    GDML export, 534 through the original. The rest are real overlaps of ONLY nodes.
  - d0.root holds ELA3, the polycone whose z turns back that stops its GDML export: ROOT
    keeps it in the `.root` file; we keep it unsupported, as undefined geometry (its 176
    points). alice2.root's one point is in a self-crossing xtru.
- **Speed against ROOT** (2026-11-20, `ca08f79`, this machine, release build, one
  thread). Same 20,000 points per file. ROOT ran as an ACLiC-compiled C++ macro, not
  PyROOT, timing `TGeoManager::Import` with voxelisation, and `FindNode` after `CdTop`.
  Our load is reading the `.talaia.json` plus building; our locate is the brute-force
  `reference::locate`.

  | | load, ROOT | load, ours | locate per point, ROOT | locate per point, ours | memory, ROOT | memory, ours |
  |---|---|---|---|---|---|---|
  | atlas.root | 2.1 s | 0.24 s (JSON 0.16 + build 0.08) | 0.87 µs | 3–6.5 µs | 530 MB peak, ~280 MB above bare ROOT's 248 MB | 82 MB, whole process |
  | d0.root | 0.32 s | 0.19 s | 0.40 µs | 2.2 µs | | |
  | alice2.root | 0.77 s | 0.12 s | 1.15 µs | 86–130 µs | | |

  - Our load is 1.7–9× faster. Memory was measured on ATLAS only: about a third of
    what ROOT adds.
  - Brute-force locate is 2.5–7× slower than ROOT's voxels on ATLAS and D0, and about
    100× slower on Alice. Alice has mothers with hundreds of daughters, which brute
    force tests one by one. Fast locate, with a BVH or octree per volume, is milestone 3.
  - The machine was noisy, hence the ranges. The ~1–2 µs locate in the ATLAS timings
    above is through the GDML at `4538c29`, a separate run.
  - Superseded for locate by the like-for-like timings under milestone 3 below: this
    ROOT column was one pass over the points, with caches cold.

**Progress on milestone 3** (2026-11-20):

- **Fast `locate`** (`talaia::locate`): one BVH per logical volume over its daughters'
  boxes in its frame, assemblies flattened into it with their chains of placements;
  volumes sharing placements (division cells) share it. Candidates are taken in
  definition order and their points mapped placement by placement, as brute force does,
  so it gives **exactly the brute-force labels**: 60 random scenes × 3,000 points
  (nested envelopes, rotations, mirrors, assemblies placed twice, MANY, overlaps,
  unsupported solids, points bisected onto surfaces), the golden files, the 20 GDML test
  files and the 3 ROOT originals at 20,000 points each. Batches run over rayon's pool;
  labels are interned as in llevant, identical on 1, 4 and 7 threads.
- **Against ROOT, like for like** (`tools/oracle/find_node_bench.C` and
  `talaia-root/examples/bench.rs`: the same 20,000 points × 10 repeats, best of three runs,
  two rounds within 5 %; ROOT's `CdTop` + `FindNode` with one navigator per thread via
  `SetMaxThreads`; ours includes building the interned labels):

  | µs per point | ROOT, 1 thread | ours, 1 thread | ROOT, 12 threads | ours, 12 threads | load, ROOT | load, ours |
  |---|---|---|---|---|---|---|
  | atlas.root | 0.73–0.75 | 2.31–2.42 | 0.12 | 0.40 | 2.1 s | 0.12 s |
  | d0.root | 0.36 | 0.86–0.89 | 0.07–0.08 | 0.16 | 0.32 s | 0.10 s |
  | alice2.root | 0.55 | 0.88–0.90 | 0.10 | 0.15 | 0.38 s | 0.08 s |

  - Alice's brute force was 57 µs a point; the BVH alone brings it to 0.9 µs.
  - Both scale about 5–6× on 12 threads (6 cores): the gap is per point.
  - First guess, at that point: ATLAS needs the octree. Per point, the BVH left ~27
    candidates, ~24 of which hold the point in their own box yet not in their solid.
- **Octrees and sector boxes.** Counting the wasted evaluations per level showed where
  they were: ~40 % in two ATLAS levels of 768 and 1024 φ slices (ECO1, STAC), whose
  slices all had the whole ring's box (`solid::bbox` ignored φ), and most of the rest in
  similar rings. The octree (`talaia::octree`, llevant's, without residual programs;
  `GridMode::{Auto, Always, Off}`) helped Alice; sector boxes (section 7) fixed ATLAS:
  wasted evaluations per point 23.7 → 3.4, candidates 26.8 → 6.6. Both are exact: the
  fast path equals brute force in every grid mode on the random scenes, and all inputs
  above give the same verdicts against ROOT.

  | µs per point | ROOT, 1 thread | BVH | + octree | + sector boxes | ROOT, 12 threads | ours, 12 threads |
  |---|---|---|---|---|---|---|
  | atlas.root | 0.73–0.75 | 2.31–2.42 | 2.24 | 0.96 | 0.12 | 0.16 |
  | d0.root | 0.36 | 0.86–0.89 | 0.83 | 0.68 | 0.07–0.08 | 0.12 |
  | alice2.root | 0.55 | 0.88–0.90 | 0.39 | 0.38 | 0.10 | 0.064 |

  Octrees (Auto): ATLAS 3 levels, 4.4 MB; D0 3, 4.2 MB; Alice 1, 10.7 MB. Load (read +
  build, octrees included, all built before the first query for now): 0.27, 0.18 and
  0.33 s, against ROOT's 2.1, 0.32 and 0.38 s.
  - What remains on ATLAS and D0 is spread over busy shallow levels (each world,
    ATLAS's OUTE) at 0.6–1.4 wasted evaluations per visit, below any octree threshold
    worth its memory, and the cost per level and per evaluation. Not chased yet.
  - **Profile** (perf, one thread, 2026-11-20): on ATLAS, walking the BVH ~15 %,
    evaluating solids ~30 % (the on-surface test after a quadric's square root ~7 %),
    mapping points through placements ~4 %, building labels ~2–5 %; D0 the same with
    evaluation larger. Leads, not done: scan the boxes of levels with few daughters in
    order instead of walking a BVH (ATLAS visits ~2,200 small levels, each its own
    allocation); compare `f²` with `tol²·|∇f|²` instead of taking the square root; build
    label keys without allocating paths.
- **`trace`** (`talaia::trace`, after llevant's tracer; brute force `reference::trace`, the
  same tracer with every daughter a candidate; `reference::traces_agree`, llevant's rule
  with a daughter's surfaces checked in its own frame and the neighbouring segment's).
  Checked:
  - on the random scenes (40 × 300 lines, every grid mode): fast and brute force agree;
    segments cover each line exactly; points inside segments get the segment's label
    from brute-force `locate`, but for the on-surface band next to it at grazing
    incidence; identical on 1, 4 and 7 threads; touching daughters (360 φ slices, 50
    stacked plates) leave no slivers. Mutations of the MANY rule, the octree walk and the
    snapping are each caught;
  - on the 19 readable GDML files (1000 random chords each) and the 3 ROOT originals
    (2000 each): fast and brute force agree on every line, and every point at a segment
    midpoint (1.04 M on ATLAS) gets its segment's label from brute-force `locate`;
  - the golden files trace 300 lines each in `cargo test` the same way.

  | ms per 1000 lines | segments per line | fast, 1 thread | fast, 12 threads | brute force, 12 threads |
  |---|---|---|---|---|
  | atlas.root | 579 | 433 | 87 | 105 |
  | d0.root | 53 | 49 | 9.4 | 11.5 |
  | alice2.root | 17 | 16 | 3.2 | 80 |

  Random chords of the world box. Fast is barely faster than brute force on ATLAS and D0:
  most levels have few daughters, and the solid-box test already skips the others;
  Alice's crowded mothers are where it pays. Per segment on ATLAS: 0.75 µs on one
  thread.
- **Slices and the command** (`talaia::view`, `talaia-render`, `talaia-cli`). `Slice` is
  llevant's: one traced line per image row, each pixel the segment holding its centre (a
  centre exactly on a segment boundary goes to the segment that starts there). Colours
  by volume, material or depth are hashed from names, so they stay the same between
  runs, between the GDML and ROOT forms, and across edits; problems are llevant's
  magenta stripes, outside the world is white; outlines between volumes or materials.
  The `talaia` command has `info`, `locate`, `trace` and `slice` so far, over both
  readers; the region defaults to the world's box (`Geometry::bounds`).
  - Checked: on 30 random scenes every pixel's label is brute-force `locate`'s at its
    centre, but for the on-surface band; the same on whole slices of the originals
    against `talaia locate` on the pixel centres: D0 (x = 3, 1.2 M pixels) and Alice
    (z = 7) all equal, ATLAS y = 1 all but 16 on-surface points, ATLAS z = 1 all but
    408: 56 on-surface and 352 centres lying exactly on the 45° faces where two MANY φ
    sectors (WSEC_11, WSEC_12) touch, which `locate` gives to MUC1, the MANY volume
    holding them outright, and the row to the sector starting there. 10⁻⁴ mm aside,
    both say the sector. As llevant says of slices on a surface: points exactly on a
    surface are a measure-zero choice, and a square view centred on 0 puts pixel
    centres on the diagonals.
  - `info` counts 29,046,948 instances below the world on the ATLAS GDML, depth 12, as
    ROOT; 144 materials used of the 170 the file defines.
  - **What a slice of ATLAS shows.** Through the GDML, 61 % of the z = 1 plane is
    striped: the envelopes whose MANY flags the export lost overlap at the top level,
    so nothing below them is drawn. Through atlas.root no pixel of z = 1 is a problem;
    on y = 1, 89 k of 2.4 M pixels are, nearly all the forward shielding at +z, where
    SHHo and SH15 (ONLY, in OUTE) overlap; its mirror at −z is one volume (SHH8). A
    finding, for the checker and TGeoChecker.

  | ms per slice, 1200 px wide, best of 3 | rows | 1 thread | 12 threads |
  |---|---|---|---|
  | atlas.root z = 1 | 1,200 | 95 | 27 |
  | atlas.root y = 1 | 2,014 | 419 | 100 |
  | d0.root z = 1 | 1,200 | 84 | 26 |
  | d0.root y = 1 | 5,829 | 139 | 61 |
  | alice2.root z = 1 | 1,200 | 40 | 12 |
  | alice2.root y = 1 | 6,364 | 88 | 51 |

  For scale, llevant's reference model takes 800 ms for 1,000 rows on one thread.
- **Surfaces in `trace`** (2026-11-20): each segment end names a primitive solid and its
  face (section 6), in text (`SOLID:FACE`), CSV and JSON.
- **`--level`** (2026-11-20): fast and brute-force `locate_to` and `trace_to` give the
  full labels and segments cut at the level, on random scenes and on every golden file.
  On ATLAS's GDML, Alice's GDML and the three originals, 10,000 points and 1,000 chords
  at every level differ in nothing (`talaia_oracle::check_levels`). An atlas.root y = 1
  slice (1,200 px, 12 threads) takes 6 ms at level 0, 81 ms at level 2 and 92 ms in
  full: the deep parts of ATLAS are few and small.
- **`--volume`** (2026-11-20): on random scenes opened at every volume, fast locate and
  trace still give brute force's labels. `--volume INNE` on atlas.root opens the
  inner detector: 5,730,050 instances, 11 levels.
- **`bbox`** (2026-11-20): the rules of section 8.1 in the new crate `talaia-scene`.
  - At first each instance's box was its volume's box carried to the world frame:
    conservative, and larger than the instance under a rotation. Since then (task #35,
    milestone 4's first step) it is the placed box of section 7.
  - Pruned walks select exactly what full walks do, on every rule combination of the
    tests.
- **Density and instance ids in labels** (2026-11-20):
  - Materials carry their density, `None` for a name the GDML file only refers to (a
    NIST material). Composition was flattened later (section 4, 2026-11-23).
  - Instance ids follow llevant's `instance.rs` (`talaia::instance`). A volume's
    instances are `base(v) .. base(v + 1)`, one block per site. A site is a (mother,
    placement) pair, because division cells share their daughters.
  - Ids are made on first use: dense, and they round-trip with paths (random scenes,
    division cells).
- **Saved geometries and the cache** (2026-11-20): section 8.7, "Built". ATLAS's GDML
  reopens in 0.10 s instead of 0.89 s.
- **Milestone 3 is done.** What is left of it is for the viewer: octrees built in the
  background, and the timings of a 3D view.

**Milestone 4, progress** (from 2026-11-20):

- **Placed boxes** (task #35; section 7, "Placed boxes"), used by `talaia bbox`.
  - Tests: every point inside 15 kinds of solid (booleans, a scaled tube included), under
    random rotations, mirrors and scaling maps, with and without clips, is in its
    placed box; a rod at any angle gets its exact box, where the box of its rotated box
    was up to 41 % of its radius over; llevant's bounding tests, ported. Breaking the
    circle formula or an arb8 corner fails them.
  - On real geometries (`talaia_oracle::check_placed`, random points, half aimed at deep
    instances): every instance a point is in, along its path and among the daughters of
    an overlap, holds it in its placed box. 0 misses on the golden files, on ATLAS's
    and Alice's GDML (48,084 and 20,942 instances checked) and on atlas, d0 and alice2
    exported (52,167, 34,607 and 21,001).
  - Time on ATLAS's GDML, `bbox --select all` (29 M instances, one thread): 3.8 s,
    2.4 s with the old boxes.
  - Tighter on atlas.root: inside MUC1 (738,038 instances) 5.8 % of the boxes are
    smaller, and the boxes of 1 % of all of them by 14 % or more of their volume; inside INNE (5,730,051) half are smaller, and
    a tenth of them by half or more (among those not empty).
  - **Finding:** 1,134,992 instances inside INNE (19.8 %) get an empty box. They are TRT
    barrel straws and their holes and walls (XBH1, XBS1, XBW1, XBG1, XBDE, XBMS…, 91
    volumes). The tilted modules (XMOD, a trd1) reach out of their φ slice (XPHI, a tube
    segment of ±5.625°), and the straws placed in that part are wholly outside it. The
    space there is the neighbouring slice's: at (626.558, −52.842, 356.37) mm, under
    an XPHI_1 straw's old box, talaia and ROOT's `FindNode` both give
    `XPHI_32/XMOD_2/…/XBH1_1`. Those straws can never be reached. They are protrusions,
    for the checker to report and to compare with TGeoChecker.
- **The check: lines** (task #37; section 7, "Built: the lines"), `talaia check`.
  - Tests: planted faults with their exact depth and volume within 5 sigma (cubes
    overlapping by 5 mm, protrusions of 5 and 2 mm, a MANY one apart, a slab 1e-4 mm
    thick below the threshold at its true depth, a tube across a cube, a plate 1 mm thick
    reaching 15 mm out, a holder placed three times checked once, an assembly opened into
    its mother); touching daughters give nothing; on 30 random scenes fast candidates
    and brute force give the same problems, one thread and many the same, and every
    point reported is inside what it names. Breaking the MANY rule, the depth's nearer
    surface or the order of `union_pieces` fails them. Three changes survive, all
    harmless: the spacing formula (the estimator is unbiased at any spacing), `ceil` for
    `floor + 1` in the lattice ranges, and counting a surface run as inside (random
    directions never run along a surface).
  - **ROOT's `Contains` confirms every point** (`tools/oracle/check_points.py`: the
    point in each daughter's frame through ROOT's node matrices): 20,537 of 20,537 on
    atlas.root at h = 100 mm.
  - **Against TGeoChecker** (`tools/oracle/overlaps.py`, `CheckOverlaps(1e-4 cm)`, the
    same threshold; matched by kind, mother and the daughters' node names), atlas.root:

    | | h = 100 mm | h = 30 mm | h = 10 mm |
    |---|---|---|---|
    | lines over daughters | 13.6 M | 151 M | 1.36 G |
    | time, 12 threads | 23 s | 41–44 s | 246 s |
    | found by both | 2,357 | 4,617 | 5,733 |
    | ROOT only | 5,179 | 2,919 | 1,803 |
    | talaia only, not MANY | 76 overlaps | 92 overlaps | 94 overlaps |
    | protrusions of MANY daughters | 18,104 | 22,386 | 22,410 |

    TGeoChecker: 7,536 (5,603 extrusions, 1,933 overlaps) in 3.0 s on 12 threads, from
    points of the daughters' meshes. The h = 100 time included 14 s of world paths,
    since removed; h = 10 was timed before.
    - **ROOT only** are thin or small: at h = 10 mm, nine in ten are under 0.11 mm.
      Lines miss what is smaller than about a spacing across. The deep ones ROOT alone
      finds at h = 30 are thin flaps, such as `EZ14_6` out of `ES11` (512 instances):
      2.9 mm thick and 640 mm³, reaching 72 mm out, found from h = 5 mm. A finer
      spacing where they can be (llevant's refining) or points at the solids' corners
      and edges, as TGeoChecker tests, would find them: not decided.
    - **talaia only**: overlaps TGeoChecker does not report, the largest the +z forward
      shielding (section 12, milestone 3: `SHHo_26` with `SH15_43` in `OUTE`, 5·10¹⁰
      mm³) and its neighbours `SHHk…SHHw` with `SH11…SH1c`, then `FSS*` in `FEET` and
      `FEE1`. ROOT's `Contains` confirms their points. Why ROOT misses the 92 at
      h = 30, from its own overlap test replayed on each pair (2026-11-21): 14 are found
      only by mesh points ROOT 6.40.02 skips (`TGeoChecker::ComputeOverlap` skips every
      point with local x < 1e-10 and y < 1e-10, compared signed: reported to ROOT); 37
      are two copies of one solid at one place (17 cones in `OUTE`, 16 tubes in
      `XFO*`) or one solid inside another sharing its faces (`FSS5` in `FSS4`), where
      every surface point lies on the other's surface; 41 are crossings where no edge
      of either solid is inside the other, and ROOT's points are only on the edges.
    - **Reach against ROOT's distance**, matched problems at h = 30: median ratio 0.94,
      within 10 % for 2,189 of 4,599, below 0.9 for 1,962, above 1.1 for 448. Both are
      maxima over sampled points: ROOT's mesh corners are often the farthest points,
      talaia's line ends lie on faces; the lowest ratios are problems of 19–278 mm³ met by
      a few lines.
  - d0 and alice2 (exported), h = 30 mm, 12 threads; nodes compared as full paths
    through assemblies (Alice's TGeoVolumeAssembly):

    | | d0 | alice2 |
    |---|---|---|
    | talaia / TGeoChecker time | 28 s / 0.7 s | 80 s / 2.3 s |
    | found by both | 730 | 19 |
    | ROOT only | 55, most at ROOT's 1e-3 mm threshold, all ≤ 2 mm | 4, all ≤ 0.02 mm |
    | talaia only | 113 (110 overlaps) | 59 |
    | points confirmed by ROOT's `Contains` | 4,806 of 4,806 | 79 of 79 |

    d0.root repeats volume and node names, so `check_points.py` tries every volume and
    node of a name and confirms a point when one of them holds it: weaker evidence
    there than on ATLAS, where the names are unique. Taking the first of a name
    "refuted" 433 points, all in repeated names (`AR0*`, `AR_*`, `51GR`…).
  - 64 ray directions instead of 128: 22 % faster on ATLAS, depth within ±0.3 % for 98 %
    of problems, but reach off by up to 0.70–1.40 × (rays missing the nearest point
    overshoot). 128 kept.
  - Memory: tasks are folded in waves of 4,096, 726 MB at h = 30 mm (1.43 GB folding all
    at the end), the same results.

**Milestone 5, plan** (2026-11-22). Read first: llevant `docs/internals/rendering.md`
(whole), `engine.md` "Queries" (first hits) and "Views", decisions 0001 and 0007. The CPU
part comes first, the GPU port after it on top of the same answers.

- **Camera and cutaways** (`talaia::view`, from llevant `view.rs`; built 2026-11-22):
  - `Camera`: pinhole (eye, target, up, vertical field of view) or orthographic (the
    view's height); `fit` to a box; the origin, direction and point of each pixel's ray.
  - `Cutaway`: a union of convex regions, each an intersection of half-spaces: a plane, a
    wedge about an axis (one region up to a half-turn, two beyond), a box kept or
    removed. `kept` gives the parts of a ray outside it, each with the normal of the cut
    face it starts on.
- **Visibility** (`talaia::hit::Visibility`; built 2026-11-22, changed from the plan):
  - **per volume**, whether its own material is drawn (`drawn`). A volume not drawn is
    see-through, its daughters still drawn. Air and vacuum are not drawn by default
    (`--show-air` draws them): materials of known density under 0.01 g/cm³, and,
    without a density (a NIST reference), `G4_AIR`, `G4_Galactic` and the other NIST
    gases. The world's own material is never drawn.
  - **per instance**, from rules (section 8.1): `--hide` (repeatable) and `--isolate`.
    Rules select instances along paths (`path`, `in`), which flags per volume or
    placement cannot hold, so on the CPU each rule is asked of the path of every
    segment a ray meets (`Matcher::selects_path`), and no table is stored. Hiding an
    instance leaves its daughters drawn unless the rule selects them too (`in lv X`
    hides X and all it holds). Isolating draws only `in` the rule: the mothers above
    are see-through, so rays reach what is isolated. *For the GPU port:* rules that
    depend only on the placement and volume become flags; rules with `path` or `in`
    need a decision then.
  - **problems**: shown whatever is hidden, as llevant draws them; with `--isolate`,
    only those of what is isolated (`problems_of`).
  - a level limit (`--level n`, as slices: the label cut after n + 1 placements, a
    volume at that level drawn solid whatever its material).
  - Ghosts and see-through veils come with the viewer (milestone 6).
- **First hits** (`talaia::hit`, from llevant `hit.rs`): windows of doubling length from the
  ray's start (160 mm first, llevant's 16 cm), each traced with `trace_to` at the
  visibility's level, until a visible segment is met. Built in two steps, measured in
  between, so no speed-up is assumed before it is timed:
  1. trace each window whole and take its first visible segment: exact by construction,
     the reference for the tests;
  2. then, if ATLAS renders need it, llevant's pruning: daughters of hidden volumes not
     entered, and the search stopped at the first hit. It must give the same hits.
  - The normal: the gradient of the hit surface's shape, carried to the world frame by
    the inverse transpose of its placement path's transform, normalised, turned to face
    the ray. A hit at the start of a cutaway part inside a visible volume takes the cut
    face's normal.
- **Images** (`talaia-render`, from llevant `colours` and `shading`): colours by volume,
  material, instance or depth, as slices; flat shading, each colour darkened by the
  angle between ray and normal (llevant `shade`); overlaps and unsupported solids as the
  problem stripes.
- **Realistic looks** (built 2026-11-23, `--colour realistic`): llevant's `materials`
  and `shading` ported as `talaia_render::looks` and `talaia_render::shading`, formulas and
  constants unchanged (llevant `rendering.md` "Realistic images", decision 0007).
  - Each material's flattened composition (section 4) is split into parts (water,
    oxides as concrete or ceramic, polymer, carbon, metals) weighed by volume, and their
    appearances (linear albedo, roughness, metalness, clarity) blended. Differences
    from llevant: materials are keyed by name, not number, and have one density, which
    picks whether water is free or bound. Under 0.02 g/cm³, or a NIST gas without a
    density, is gas; an unknown composition is grey (`unknown`). talaia has no void.
    Noble elements in a material at least as heavy are `liquid` (clear, colourless),
    where llevant makes them gas whatever the density: detectors hold liquid argon
    (ATLAS: 2,092 volumes at 1.4 g/cm³, and 1% of argon in the forward calorimeter's
    tungsten read as 63% gas). Silicon has its own look (`silicon`: sensors, chips),
    still an alloying element under a tenth of the metals.
  - Tuned 2026-11-23 from llevant's constants: a dark background (grey to charcoal)
    and a dimmer sky, so metals stand out; light metals brushed (albedo 0.75,
    roughness 0.5, from 0.91 and 0.4).
  - Shading: GGX and Lambert under a key and a fill light fixed to the view, a
    sky-to-ground environment, ACES, sRGB; misses get a grey-to-charcoal background.
    Slices show each look's albedo. Problems keep their stripes, shaded flat.
  - `--look NAME=SPEC` (repeatable) and `--looks FILE` (`NAME SPEC` per line) override
    a look; NAME is matched as written or without ROOT's `0x…` suffix, and naming a
    material the geometry lacks is an error. `talaia materials` lists each material used:
    density, volumes, look, colour, roughness, metalness, the parts it is read as and
    its main elements (JSON with `--format json`).
  - On ATLAS the ROOT and GDML forms give every material the same look (144 of 144).
    Flat colourings are unchanged, byte for byte.
- **`talaia render`** (section 7.3), llevant's arguments: `--eye` and `--target`, or
  `--from` (from the framed box's centre towards the eye; llevant's default
  −0.6, −0.7, 0.4), `--region`, `--size WxH`, `--fov`, `--ortho`, `--up`, `--clip`,
  `--wedge`, `--box`, `--remove-box`, `--hide`, `--isolate`, `--show-air`, `--level`,
  `--colour`, `-o`. Framed on the world's daughters' placed boxes (a world solid is
  often far larger than what it holds), or on the instances isolated (`talaia bbox`). It
  prints the time, rays per second, and how many pixels show problems.
- **Tests**, as llevant's `tests/views.rs`: against brute force, no point of the kept
  parts before a hit is visible and the hit is the first visible segment of
  `reference::trace` (`traces_agree`); cutaways, isolating, the level, air hidden; a
  planted overlap shows its stripes; random scenes.
- **Timings on ATLAS** (atlas.root and the GDML): a 1920 × 1080 render, 1 and 12
  threads, whole and isolated, against llevant's CPU figure (6·10⁵ rays/s on 96
  threads).
  - First figures (2026-11-22, step 1: windows traced whole, 12 threads, release, the
    default view from −0.6, −0.7, 0.4): atlas.root whole 13.4 s (1.6·10⁵ rays/s), cut
    in half by `--clip 0,0,0,0,-1,0` 1.5 s (1.4·10⁶ rays/s); the GDML whole 3.3 s, its
    rays stopping early at the overlaps the lost MANY flags make (182,477 problem
    pixels). Where the 13.4 s go is not measured yet: profile before building step 2.
- **Then the GPU** (`talaia-gpu`, section 9 "GPU"): the export, the shader port with
  per-level state kept small, sliced dispatches, checked against the CPU ray by ray.
  Built 2026-11-23/24.
  - **Agreement on ATLAS** (atlas.root, 960 × 540, `gpu_check`): pixels outside MANY
    and overlaps that differ from the CPU: whole view 0, quarter cut 40 (near the wedge's
    axis, f32 likely), geomAtlas.gdml 12 (grazing slivers under 0.05 mm), isolated INNE
    0. MANY-choice pixels against rule 4: 5,135 whole, 12,500 cut (section 6).
  - **Timings** (2026-11-24, AMD RX 580 on RADV, against 12 CPU threads, same session,
    two rounds; GPU frames back to back without readback, median of 10; CPU best of 3):

    | View | CPU | GPU | |
    |---|---|---|---|
    | atlas.root whole, 1920 × 1080 | 1.84–1.88 s | 0.066 s | ×28 |
    | atlas.root quarter cut (wedge 180°–270°) | 1.40–1.45 s | 0.070 s | ×20 |
    | atlas.root `--isolate "lv INNE"`, 960 × 540 | 49.1–50.6 s | 0.0133 s | ×3,700 |
    | geomAtlas.gdml whole, 1920 × 1080 | 0.94–0.96 s | 0.055 s | ×17 |

    One-time cost: the shader compiles in 3.5 s, then the driver's cache makes upload
    and shader 0.05 s. Steps per ray: mean 0.4–0.8, at most 25.
  - **The shader's switches**, each turned off alone (same table's views): caching
    exits +41 to +55 %, the entry bound +14 to +18 %, the exit bound −4 to +9 %, the
    octree −1 to +1 %, `MAX_LEAVES` 16 instead of 64 0 to +2 %, rule 3 instead of
    the deepest subtree −9 to +3 %. All stay on; the octree costs nothing on ATLAS.
  - **Found on the way:** the isolated view took 0.81 s while locate descended into
    hidden subtrees (rays walked ~200 pieces of the endcap calorimeter); it stops now at
    an entry with nothing drawn (section 9).
- **Milestone 6 (viewer, first version; 2026-12-07):** `talaia-viewer --orbit 4` in release
  (1500×860 window, 3D pane ~half width, RX 580 vs 12 CPU threads):

  | Geometry | Backend | Frame p50 / p95 | UI p95 | Previews/s | Still-to-full |
  |---|---|---|---|---|---|
  | `rootgeom.talaia.json` | GPU (0.5×) | 16.7 / 17.0 ms | 0.39 ms | 57.8 / s | 308.6 ms |
  | `rootgeom.talaia.json` | CPU (12 thr, 0.25×) | 16.7 / 17.0 ms | 0.36 ms | 55.5 / s | 298.7 ms |
  | `geomAtlas.root` export | GPU (0.5×) | 17.2 / 33.7 ms | 1.01 ms | 36.3 / s | 367.9 ms |
  | `geomAtlas.root` export | CPU (12 thr, 0.25×) | 16.7 / 20.8 ms | 1.51 ms | 50.6 / s | 234.2 ms |

  Both backends stay interactive without a preview scheduler or reprojection.

1. **Core maths:** workspace skeleton; port `vec3`, `transform` (extended), `surface`,
   `expr`, `bvh` with their tests.
2. **Readers and reference:**
   - the GDML reader for the first-version solids (defines, units, materials, solids,
     structure, setup), keeping source positions for write-back (section 8.6);
   - **the PyROOT exporter and `talaia-root`** for the version 1 ROOT shapes, assemblies, MANY
     flags and expanded divisions;
   - the lowering of solids to programs;
   - brute-force `locate` with the MCNP-free hierarchy rules (mother by default, assemblies,
     MANY);
   - the ROOT and Geant4 oracles on points. The GDML transform convention is pinned here.
3. **CPU tracing:** fast `locate` and `trace`, `traces_agree`, slices to PNG, the CLI.
   Time a build of ATLAS; then saved geometries and the cache (section 8.7).
4. **Checks:** first, tight boxes of placed instances (llevant's `placed_boxes`; done
   2026-11-20, section 7 "Placed boxes"); then
   overlaps and protrusions along lines (done 2026-11-21, over whole boxes; a proof by
   boxes run first was tried and dropped, section 7); then edges and finer lines around
   what they find, for problems smaller than a spacing (done 2026-11-22, section 7); the two thresholds; comparison with TGeoChecker and Geant4 on planted faults. This comes before
   3D because it is the tool's strongest claim.
5. **3D:** CPU first hits and shading, then the GPU port (compact state, stackless BVH,
   inlining).
6. **Viewer:** the views, picking, rules, inspector, ruler, problems panel, view file.
7. **Editing:**
   - **placements first:** move and rotate with drafts and GPU patches, the instance count
     shown, make unique along a path;
   - then solid parameters, faces and boolean operands;
   - the local live check;
   - GDML write-back, and the ROOT edit list with its PyROOT apply script;
   - undo and redo;
   - suggestions for breaking overlaps;
   - rebuilds with byte identity.
8. **Later:**
   - the Python module;
   - multiUnion;
   - residual programs for GEOUNED booleans (octrees are in section 7);
   - volumes, fingerprints;
   - **scores and tallies projected on the geometry** (section 1): per-volume values and
     meshes read from transport results, drawn over slices and 3D views, following
     llevant's fields (`llevant-scene` `Field`, `llevant-render` `FieldLook`, the Results
     workspace).

## 13. Open questions

- **Default navigation tolerance in mm:** measure it on CAD→CSG conversions (GEOUNED) and on
  ROOT geometries. ~~Also choose the default overlap report threshold.~~ *Decided
  2026-11-20: 1e-3 mm.*
- **`arb8`:** how often do real inputs have twisted or non-convex cross-sections?
- ~~**Proof by boxes:** what is a sensible resolution limit, and how much of ATLAS's line
  tracing does it remove?~~ *Measured 2026-11-21: it made the check slower; dropped
  (section 7).*
- **MANY rule 4 on the GPU:** is the approximation acceptable in practice, or are MANY-heavy
  geometries (old GEANT3-era descriptions) common among the target users? *Measured
  2026-11-24 on ATLAS: the deepest-subtree stand-in leaves 5,135 of 518,400 pixels
  (1 %) on another MANY volume than rule 4 on the whole view, 12,500 on a quarter cut
  (section 6).*
- ~~**Edits on shared volumes:**~~ *Decided 2026-11-19:* "make unique along this path"
  (section 8.2). Per-instance overrides without cloning are rejected: every query would
  have to look up overrides along its path, and neither GDML nor ROOT can store them.
- **Structural edits** (add, delete, duplicate a placement; change a solid's type; change
  a material): which ones are needed early?
- **Repository:** its CI (Linux and Windows, GPU tests on lavapipe as llevant does, PyROOT
  and geant4_pybind in a CI image for the oracles). *Decided 2026-11-19:* the git repo is
  here, and the licence is LGPL-2.1-or-later, as ROOT's; llevant's developers agreed in
  writing to their ported code being distributed under it.

## References

- ROOT sources (master, 2026-11-19): `geom/gdml/src/TGDMLWrite.cxx` (lines 637, 2205, 2292
  checked), `geom/geom/src/TGeoVolume.cxx` (MANY rules, class documentation),
  `geom/geom/src/TGeoArb8.cxx` (`Contains`).
- pyg4ometry, `src/pyg4ometry/io/ROOTTGeo.py` (PyROOT TGeo walker; checklist only).
- Celeritas / ORANGE: geometry translation docs,
  https://celeritas-project.github.io/celeritas/user/implementation/geometry/orange/translation.html
- VecGeom surface model, CHEP 2023:
  https://indico.jlab.org/event/459/contributions/11455/attachments/9539/13930/CHEP2023_VecGeom_surface_model.pdf
- llevant: `docs/decisions/0001`, `0002`, `0005`–`0008`, `0013`–`0015`;
  `crates/llevant/src/{surface,expr,trace,classify,transform}.rs`.
