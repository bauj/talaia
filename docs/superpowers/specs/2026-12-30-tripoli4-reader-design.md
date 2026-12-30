# Tripoli-4 Geometry Reader (`talaia-tripoli`) — Design

**Date:** 2026-12-30  
**Scope:** Read-only Tripoli-4 v12 geometry & composition import (Phase 1; live editing / write-back out of scope for now).  
**Reference:** *TRIPOLI-4® Version 12 User Guide* (CEA-R-6599, April 2025), Chapters 4, 6, 7, 10, 11.

---

## 1. Intent & Why

Add native Tripoli-4 input deck support to Talaia so users can open `.t4` / `.tripoli` / `.t4g` files directly in `talaia` CLI (`info`, `locate`, `trace`, `slice`, `bbox`, `check`, `render`, `materials`) and `talaia-viewer`, with full CPU and GPU ray tracing, overlap checking, and realistic material shading.

---

## 2. Goals, Non-Goals & Anti-Goals

### Goals
- Pure-Rust crate `crates/talaia-tripoli` building `talaia::Geometry` directly via `talaia::Builder` (same architecture as `talaia-gdml` and `talaia-root`, cached through `talaia-scene::Store` with `READER_HASH`).
- Full coverage of the Tripoli-4 v12 geometry and material specification:
  - Units: cm → mm (`× 10.0`), degrees → radians.
  - Both English and French keywords (`GEOMETRY`/`GEOMETRIE`, `ENDGEOM`/`ENDG`/`END_GEOMETRY`/`FIN_GEOM`, `ENDV`/`FINV`/`FIN_VOLU`, `SMASH`/`ECRASE`, `MINUS`/`MOINS`, `VMINUS`/`VMOINS`, `FICTIVE`/`FICTIF`, `DENSITY`/`DENSITE`, `POINT_WISE`/`PONCTUELLE`, `NB_ATOM`/`NB_ATOMES`, `TITLE`/`TITRE`).
  - Comments (`COMMENT ... COMMENT`, nested `/* ... */`, `// ...`) and command-level `FILE <path>` includes.
  - All 8 combinatorial `TYPE` shapes (`SPHERE`, `BOX`, `CYLX`/`CYLY`/`CYLZ`, `CYL`, `CONE`, `PARALLELEPIPEDE`, `HEXAX`/`HEXAY`/`HEXAZ`, `TORUS`) with `V_ORIGIN` and `M_ORIGIN`.
  - All 15 surface `SURF` types (`PLANEX`/`Y`/`Z`, `PLANE`, `SPHERE`, `CYLX`/`Y`/`Z`, `CYL`, `CONEX`/`Y`/`Z`, `CONE`, `TORUSX`/`Y`/`Z` including elliptic tori `a ≠ b`, `QUAD`) + `TRANSFORM id MATRIX` + `EQUA` (`PLUS` / `MINUS`).
  - Derived volumes: `ROTATION` and `COPY ... PLUS ... ENDC`.
  - Volume operators: `INTE`, `UNION`, `VMINUS` (strictly left-to-right), `SMASH` (evaluated last, transitive), and `FICTIVE`.
  - Lattices: `RESC` (parallelepiped) and `RESH` (hexagonal), including `BASIS`, `EXCEPT`, `KEEP`, `MATCH`, nested lattices of lattices, `CELL`, `LOWER_CELL`, and `VOL_EXCEPT`.
  - Materials: `COMPOSITION` (`DENSITY` mass-fraction & `NB_ATOM`, `POINT_WISE`, `FILE`, `MULTIGROUP*`, optional `<ELECTRONIC_PROPERTIES>`) + `GEOMCOMP` (including `ALL_VOLUMES`), flattened to element mass fractions and density (g/cm³) for realistic looks.
  - Graceful skipping of non-geometry blocks (`BOUNDARY_CONDITION`, `SOURCES`, `RESPONSES`, `SCORE`, `SIMULATION`, `GRAPH`, `COLOR`, `POSITION`, `CHECK_GEOM`, `USE_CONNECTIVITY_MAP`, etc.).
- Native `Solid::SurfaceRegion` in `crates/talaia` so `EQUA` volumes work identically on CPU and GPU with tight `Bounder` bounding boxes.

### Non-Goals (Phase 1)
- Editing or writing back Tripoli-4 decks (`talaia-viewer` Save reports a clear read-only message for Tripoli-4 inputs).
- Non-geometry simulation blocks (sources, tallies/scores, biasing, boundary-condition transport physics, depletion).
- Tripoli-4/ROOT, Tripoli-4/Geant4, or Tripoli-4/MORET external couplings.

### Anti-Goals
- Translating Tripoli-4 through an intermediate MCNP text representation (loses structure, forces MCNP workarounds, and Talaia has no MCNP parser).
- Expanding lattices by duplicating solid geometry or flattening every cell into distinct volumes when placement sharing works.

---

## 3. Approaches Considered

1. **Approach A — Full v12 native reader + `Solid::SurfaceRegion` (Chosen):** Add `Solid::SurfaceRegion { surfaces: Vec<(Shape, bool)> }` to `crates/talaia` (wrapping existing `surface::Shape`, which already supports planes, general quadrics, cones, and elliptic tori on CPU & GPU), and build `crates/talaia-tripoli` covering the full v12 geometry spec with lattices mapped to shared logical volumes + placements.
2. **Approach B — Phased v12 reader:** Same design as A, but deferring lattices (`RESC`/`RESH`), `ROTATION`, `COPY`, `FILE`, and general quadrics to a later phase. Rejected in favor of A to handle real reactor/shielding decks cleanly from the start.
3. **Approach C — Raw `Expr` builder bypass:** Avoid modifying `Solid` by adding an unbacked `Builder::add_raw_expr` hook. Rejected because it breaks Talaia's invariant that every volume is backed by a `Solid`.

---

## 4. Engine Extension (`crates/talaia`)

### 4.1 `Solid::SurfaceRegion`
Add one variant to `talaia::solid::Solid`:

```rust
/// Intersection of signed implicit surfaces: `(shape, true)` selects the positive
/// side `f(p) > 0` (`PLUS`), `(shape, false)` selects the negative side `f(p) < 0`
/// (`MINUS`). Used for surface-based volumes (e.g. Tripoli-4 `EQUA`).
SurfaceRegion {
    surfaces: Vec<(Shape, bool)>,
},
```

- **Lowering (`solid::lower`):** Empty `surfaces` is an error; otherwise emits `Expr::And` of `Expr::pos(s.add(sh))` / `Expr::neg(s.add(sh))`. Every `Shape` (`Plane`, `Quadric`, `Cone`, `Torus` including elliptic `b ≠ c`) is already supported on both CPU (`surface.rs`) and GPU (`talaia-gpu/src/shader/surfaces.wgsl`).
- **Bounding (`solid::bbox`):** Lowers the region's shapes into a small temporary program and runs `Bounder::new(&shapes).bound(&code, Aabb::INFINITE)` so bounded `EQUA` volumes (boxes from 6 planes, capped cylinders/cones, spheres, tori) automatically receive tight finite `Aabb`s.
- **Boolean intersection bounding (`geometry::Builder::lower`):** When `BoolOp::Intersection` yields a non-finite `ba.intersect(&bb)` (e.g. an open `EQUA` half-space `INTE`d with another open region), also refine the resulting `Aabb` with `Bounder` on the combined lowered `Expr`.
- **Exhaustive `Solid` matches:**
  - `solid.rs::kind_name` → `"SurfaceRegion"`
  - `edges.rs`, `hull.rs`, `solid/face_drag.rs`, `check/local.rs`, `talaia-viewer/src/inspector.rs`: treat like `HalfSpace` (no parametric face drag / edge template / parameter-shrink suggestions; read-only display in Inspector).
- **Saved format:** Bump `talaia::saved::FORMAT_VERSION` from `5` to `6`.

---

## 5. Crate Architecture (`crates/talaia-tripoli`)

Mirrors `crates/talaia-gdml` and `crates/talaia-root`:

```
crates/talaia-tripoli/
  Cargo.toml        (deps: talaia; build.rs computes READER_HASH via tools/build/source_hash.rs)
  build.rs
  src/
    lib.rs          (public API: read_file, read_str, build, build_against, is_tripoli_bytes, READER_HASH)
    lexer.rs        (comment stripping: COMMENT..COMMENT, nested /* */, //; FILE include expansion; tokenization)
    model.rs        (plain-data Document AST: transforms, surfaces, types, volumes, lattices, copies, compositions, geomcomp, notices)
    parser.rs       (recursive-descent parser for GEOMETRY, COMPOSITION, GEOMCOMP; skips unrelated simulation blocks)
    build.rs        (Document -> talaia::Geometry: shape/surface lowering, SMASH/operator resolution, lattice placement expansion, material flattening)
    materials.rs    (nuclide/element Z & standard atomic mass table, DENSITY/POINT_WISE -> element mass fractions)
  tests/
    tripoli.rs      (analytic point-in-volume & trace tests covering all v12 features + manual Ch. 5/7 examples + llevantopen decks)
```

---

## 6. Tripoli-4 Semantics & Exact Mapping Rules

### 6.1 Lexing & Includes (`lexer.rs`)
- Strip comments in order:
  1. Nested `/* ... */` (depth-counted, per §6.1.2).
  2. Line `// ...` to end of line (§6.1.3).
  3. `COMMENT ... COMMENT` pairs (case-insensitive standalone token `COMMENT`, non-nested, per §6.1.1).
- `FILE <path>`: when encountered at command level (or inside `COMPOSITION` for a material file), resolve relative to the including file's parent directory (when reading from disk via `read_file`), guard against cyclic includes (max depth 16), and splice tokens. `read_str` records an error if a `FILE` directive requires disk access without a base directory.

### 6.2 `TYPE` Shapes → `talaia::Solid` (cm → mm, deg → rad)
All lengths multiplied by `10.0`. Arbitrary-axis shapes are built in canonical Z-aligned form and wrapped in `Solid::Transformed` using an orthonormal basis mapping local Z to the normalized axis `u`.

| Tripoli-4 `TYPE` | Parameters | Talaia `Solid` |
|---|---|---|
| `SPHERE r` | radius `r` | `Solid::Sphere { rmin: 0, rmax: 10*r, full φ/θ }` |
| `BOX hx hy hz` | full side lengths `hx, hy, hz` | `Solid::Box { dx: 5*hx, dy: 5*hy, dz: 5*hz }` |
| `CYLX`/`CYLY`/`CYLZ r h_half` | radius `r`, **half-height** `h/2` (§7.4.3) | `Solid::Tube { rmin: 0, rmax: 10*r, dz: 10*h_half, FULL }` (+ 90° rotation for X/Y) |
| `CYL r h_half ux uy uz` | radius `r`, **half-height** `h/2`, axis `u` (§7.4.4) | `Solid::Tube` + `Affine` aligning local +Z to `normalize(u)` |
| `CONE θ ux uy uz` + `VOLU` `height` | apex half-angle `θ` (deg), axis `u` from apex to base; `VOLU` gives apex `(sx,sy,sz)` and `height` (§7.4.5, §7.6.1.2) | `Solid::Cone { rmin1: 0, rmax1: 0, rmin2: 0, rmax2: 10*H*tan(θ), dz: 5*H, FULL }` shifted by `+5*H` along `u` from apex |
| `PARALLELEPIPEDE Lu Lv Lw u v w` | lengths `Lu, Lv, Lw` along (possibly non-orthogonal) vectors `u, v, w` (§7.4.6) | Normalize `u, v, w`; compute the 8 corner vertices `±½Lu·û ±½Lv·v̂ ±½Lw·ŵ` and lower as `SurfaceRegion` of 6 face planes (handles arbitrary skew & orientation cleanly without `Para` angle restrictions) |
| `HEXAX`/`HEXAY`/`HEXAZ D h θ` | inscribed diameter `D` (flat-to-flat), full height `h`, orientation `θ ∈ {0, 90}` (§7.4.7) | `Solid::Polyhedra { sides: 6, rmin: 0, rmax: 5*D, z: ±5*h, phi_start }` (+ axis permutation for X/Y; `θ=0` vs `90` rotates by 30° so flats match §7.4.7) |
| `TORUS ux uy uz R r` | axis `u`, major `R`, minor `r` (§7.4.8) | `Solid::Torus { rmin: 0, rmax: 10*r, rtor: 10*R, FULL }` + `Affine` aligning local +Z to `normalize(u)` |

### 6.3 `SURF` + `TRANSFORM` → `talaia::surface::Shape`
All surface coefficients are converted to mm (`× 10.0` for lengths; for `PLANE a b c d`, `d` is scaled by `10.0`; for `QUAD a..j`, linear terms `g,h,i` × `10.0`, constant `j` × `100.0`).
- Sign convention matches Talaia's `Shape` (`f(p) > 0` is `Side::Pos` = `PLUS`, `f(p) < 0` is `Side::Neg` = `MINUS`):
  - `PLANEX/Y/Z c` → `Shape::plane(e_axis, 10*c)` (`x - c > 0`).
  - `PLANE a b c d` (`ax+by+cz+d = 0`) → `Shape::plane([a, b, c], -10*d)`.
  - `SPHERE x0 y0 z0 R` → `Shape::Quadric(Quadric::sphere(10*p0, 10*R))`.
  - `CYLX/Y/Z`, `CYL` → `Shape::Quadric(Quadric::cylinder(10*p0, u, 10*R))`.
  - `CONEX/Y/Z`, `CONE` → `Shape::Quadric(Quadric::double_cone(10*apex, u, tan(θ)))` (Tripoli-4 `SURF` cones are double-nappe, matching `Quadric::double_cone`).
  - `TORUSX/Y/Z x0 y0 z0 R a b` → `Shape::Torus(Torus { a: 10*R, b: 10*a, c: 10*b, axis, frame: translation(-10*p0) })` (supports circular `a=b`, elliptic `a≠b`, and apple `b>R` natively!).
  - `QUAD a b c d e f g h i j` → `Shape::Quadric` with `origin = 0`, `a = [a, b, c, 0.5*d, 0.5*e, 0.5*f]`, `b = [10*g, 10*h, 10*i]`, `c = 100*j`.
- `TRANSFORM id MATRIX x0 y0 z0 m11..m33` (§7.5.16, cross-verified against CEA's `t4_geom_convert` `SurfaceT4.py`): row-major orthogonal matrix $M$ with pivot/change-of-origin $\mathbf{t} = (x_0, y_0, z_0)$ (scaled to mm). Evaluates the surface at $\mathbf{p}_{\text{local}} = M^T (\mathbf{p}_{\text{world}} - \mathbf{t}) + \mathbf{t}$ (equivalently $\mathbf{p}_{\text{world}} = M (\mathbf{p}_{\text{local}} - \mathbf{t}) + \mathbf{t}$). In Talaia's `parent → local` `Affine` convention this is directly `Affine::new(M^T, t - M^T * t)`, which `Shape::to_parent` applies cleanly to every `Shape` including `Torus`.

### 6.4 Volume Positioning, `ROTATION`, `COPY`, and Operators
- **`V_ORIGIN v` / `M_ORIGIN ni nj nk LATTICE lat`:** Resolves the volume's placement center relative to the referenced volume's center (or cone apex) or the center of lattice cell `(ni, nj, nk)` (1-indexed, adjusted by `BASIS`).
- **`ROTATION VOLU v ux uy uz θ Ωx Ωy Ωz`:** Wraps volume `v`'s `raw_solid` (before `SMASH` from other volumes) in `Solid::Transformed` rotating by `θ` around unit axis `u` through `Ω` (right-hand rule).
- **`COPY v X Y Z PLUS inc ... ENDC`:** Translates volume `v` and every volume that directly or transitively `SMASH`es `v` by `(new_center - old_center)`, assigning IDs `old_id + inc` and preserving internal `SMASH` relations.
- **Two-pass operator resolution (§7.8–7.9, acyclic by declaration order):**
  - **Pass 1 (`raw_solid`):** In declaration order (Tripoli-4 requires referenced volumes to be defined earlier; reject any forward/cyclic reference as a parse/build error), start from each volume's base solid (`COMBI`, `EQUA`, or `ROTATION`) and apply `INTE`, `UNION`, and `VMINUS` strictly **left-to-right** using each operand's `raw_solid` (per §7.8.2.2, `VMINUS B` also cuts out volumes that `SMASH`ed `B`, and per §7.8.3–7.8.4 `INTE`/`UNION` operands are `FICTIVE` and never `SMASH`ed by real volumes).
  - **Pass 2 (`SMASH` / `ECRASE`, applied last):** Resolve `effective_solid(v)` in reverse override order (topological order over `SMASH` edges, rejecting any `SMASH` cycle per §7.8.2.1):
    - When a real volume `A` has `SMASH B`, `B` subtracts `raw_solid(A)` (unless `A` itself was carved by a `FICTIVE` volume `F`, in which case `B` subtracts `effective_solid(A)` so the `FICTIVE` gap returns to `B`, matching §7.8.1.2 Fig. 7.11/7.15).
    - When a `FICTIVE` volume `F` has `SMASH B`, `B` subtracts `raw_solid(F)`.
    - Volumes marked `FICTIVE` are never placed into the world as physical volumes.

### 6.5 Lattices (`RESC`, `RESH`, `CELL`, `LOWER_CELL`, `VOL_EXCEPT`)
- A lattice `L` (`RESC` or `RESH`) repeats a `COMBI` reference cell `V_base` (and every volume overriding `V_base` directly or transitively — plus any nested lattices inside `V_base`) over 1-indexed cells `(i, j, k) ∈ [1..ni] × [1..nj] × [1..nk]`, with the reference cell positioned at `BASIS` (default `(1, 1, 1)`).
- **Cell center offsets:**
  - `RESC` (`BOX` or `PARALLELEPIPEDE`): `(i - bi)*Lu·û + (j - bj)*Lv·v̂ + (k - bk)*Lw·ŵ`.
  - `RESH` (`HEXAX`/`HEXAY`/`HEXAZ` with `θ = 0` or `90`): hexagonal pitch vectors of length `D` at 60° in the transverse plane per §7.10.5 Figs. 7.17–7.18 (circularly permuted for X/Y/Z), plus `h` along the prism axis.
- **Placement sharing & clipping in `talaia::Builder`:**
  - Build a single reusable logical assembly for the reference cell's contents in cell-local coordinates, and place it at every active `(i, j, k)` (respecting `KEEP` / `EXCEPT`).
  - **`RESH` without `MATCH`:** Interior hex cells remain 100% shared (single logical assembly). Only boundary cells whose boxes intersect the surrounding hexagonal bounding prism (§7.10.5) are cloned and intersected (`Solid::Boolean { op: Intersection }`) with that prism in cell-local coordinates, avoiding any `talaia::check` protrusion errors.
  - **`VOL_EXCEPT`:** Build a second variant of the cell assembly omitting the `VOL_EXCEPT`-marked volumes for the `EXCEPT`ed cell coordinates.
  - **`CELL` / `LOWER_CELL`:** Omit the replaced volume (and its transitively smashing daughters) at the target cell coordinate and place the replacement volume there.
  - **Lattice `L SMASH M` (surrounding volume `M`):** If `L`'s bounding box is strictly contained in `M` (the standard reactor-core case, e.g. §7.10.6), place `L` as a **daughter placement of `M`** in Talaia's volume hierarchy — O(1) boolean cost and `M` fills any `EXCEPT`/`KEEP` holes automatically. If `L` protrudes outside `M`, subtract `L`'s outer bounding solid from `M` (with a build notice).
  - **External volume `X SMASH L`:** Subtract `X` only from the lattice cell placements whose bounding boxes intersect `X`, keeping all untouched cells shared.
  - **Nested lattices (`L2` repeating `L1`):** `L1` is an assembly logical volume placed repeatedly inside `L2` — naturally hierarchical, zero geometry bloat.

### 6.6 Materials (`COMPOSITION` + `GEOMCOMP`)
- Parse `COMPOSITION` blocks:
  - `DENSITY <T> <name> <rho> [NB_ATOM] <n> (<iso> <val>)*` → density `rho` g/cm³; mass fractions normalized directly, or `NB_ATOM` converted to mass fractions using standard atomic masses (or mass number `A` from isotope name like `U235` → 235, `FE-NAT` → 55.845).
  - `POINT_WISE <T> <name> <n> (<iso> <n_atom_per_barn_cm>)*` → compute physical density `ρ = Σ (n_i * M_i) / N_A` (in g/cm³) and element mass fractions.
  - `MULTIGROUP*`: record material name (and density/fractions if `MULTIGROUP DENSITY`), emit notice if homogenized cross-sections have no composition.
  - `VOID` / `VIDE`: density `0.0` (or air/vacuum).
- Parse `GEOMCOMP`: associate composition name with each volume ID (or `ALL_VOLUMES`). Unassigned non-fictive volumes get default material `"VOID"` with a build notice.

### 6.7 World Envelope & Integration (`talaia-scene`, `talaia-cli`, `talaia-viewer`)
- Synthesize a `World` assembly (or bounding `Box` with `VOID` material, padded by 1 mm) containing all top-level non-fictive volumes and lattices. Using a `World` assembly (already supported in Talaia since session 7) avoids inventing a fake solid around non-convex or open geometries while keeping `world_box` exact.
- `crates/talaia-scene/src/open.rs` & `store.rs`:
  - Add `Reader::Tripoli` matching `.t4`, `.tripoli`, `.t4g`.
  - Add `Store::load_bytes_against(path, bytes, key, ...)` (small wrapper sharing the existing cache/incremental-rebuild logic) and pass `talaia_tripoli::read_expanded_bytes(path)` (which expands `FILE` includes before hashing) so multi-file decks are cached and automatically invalidate whenever any included file changes.
  - Cache key: `format!("tripoli {}", talaia_tripoli::READER_HASH)`.
- `crates/talaia-viewer`:
  - Add Tripoli-4 extensions (`t4`, `tripoli`, `t4g`) to the Open file dialog filter.
  - `Document::save_geometry`: return a clear error `"Tripoli-4 write-back is not supported yet (read-only)"` for `Reader::Tripoli`.

---

## 7. Verification Strategy

1. **Engine unit tests (`crates/talaia`):**
   - `Solid::SurfaceRegion` lowering, `Bounder` tight boxes, `locate`, `trace` (fast vs brute force), `saved` round-trip (`FORMAT_VERSION = 6`), and elliptic `Torus` point-in-solid checks.
   - GPU parity test (`talaia-gpu` RX 580): render a `SurfaceRegion` (planes + cylinder + cone + elliptic torus + quadric) and verify GPU matches CPU.
2. **Reader & builder tests (`crates/talaia-tripoli`):**
   - Unit tests for every `TYPE` shape, every `SURF` type, `TRANSFORM MATRIX` (including §7.5.16's exact worked example), `ROTATION`, `COPY`, `V_ORIGIN`/`M_ORIGIN`, `INTE`/`UNION`/`VMINUS` left-to-right precedence, `SMASH` transitivity & `FICTIVE` gap recovery (§7.8.1.2), `RESC` & `RESH` lattices (`BASIS`, `EXCEPT`, `KEEP`, `MATCH`, nested lattices, `CELL`, `LOWER_CELL`, `VOL_EXCEPT`), `FILE` includes, all 3 comment styles, French & English keywords, and `COMPOSITION`/`GEOMCOMP` material flattening.
   - Worked full-deck tests: manual Ch. 5/7 criticality benchmark (asserting the surface-based `EQUA` deck and combinatorial `COMBI` deck produce **identical** `locate` results on a 3D grid!), plus the two `llevantopen` decks (`pwr_pin_cell.t4`, `fusion_shield_box.t4`) and an intentional-overlap deck verified with `talaia::check`.
3. **End-to-end CLI & viewer verification:**
   - `talaia info`, `talaia check`, `talaia slice`, `talaia render --colour realistic` on test `.t4` decks, plus headless `talaia-viewer` load test.

---

## 8. Scope Note

This design introduces a new workspace crate (`crates/talaia-tripoli`, ~1,500–2,000 lines across 7 source/test files) plus small touchpoints in `crates/talaia`, `crates/talaia-scene`, `crates/talaia-cli`, and `crates/talaia-viewer` (~12–16 files total).
