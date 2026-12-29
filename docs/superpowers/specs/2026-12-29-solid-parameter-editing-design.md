# Design: Solid Parameter Editing (Milestone 7, Chunk 3a)

Date: 2026-12-29
Status: draft for approval
Reference: `docs/design.md` (§5, §8.2, §8.3, §8.5, §8.6), `docs/superpowers/specs/2026-12-26-placement-editing-design.md`, `docs/superpowers/specs/2026-12-26-placement-writeback-design.md`.

## 1. Intent and Why

Placement editing (Chunks 1–2) lets a user move or rotate a detector component to clear an overlap. Many overlaps and protrusions, however, require **resizing a solid** (shrinking a tube's `rmax`, shortening a box's `dz`, adjusting a trapezoid's `dx1`/`dx2`, or tweaking a polycone's z-plane) while watching the 3D view, exact 2D slice, and local overlap check update live, then writing the change back to GDML or ROOT.

Milestone 7 Chunk 3 is split into two steps:
- **Chunk 3a (this document):** Store `Solid` parameters in `Geometry` (including first-class `Trd`, `Para`, and `Trap`), live `SolidDraft` + GPU pool-slack patching, `Make unique` with solid cloning, Inspector solid-parameter editing with live local check and undo/redo, and GDML/ROOT write-back.
- **Chunk 3b (next):** Alt-drag face editing (parameter change + compensating placement translation), boolean tree inspection & operand transform editing, and parameter-shrinking overlap suggestions.

## 2. Goals, Non-Goals, Anti-Goals

### Goals
- Keep every solid's structured parameters in `Geometry::solids`, including `Trd`, `Para`, and `Trap` alongside the existing primitives.
- Edit primitive solid parameters live in the Inspector with smooth CSG raytraced updates in 3D (GPU and CPU) and 2D slice views, with **zero GPU re-upload and zero shader recompile** even across structural boundaries (e.g. `rmin: 0 ↔ >0`, `deltaphi` crossing 180° or 360°).
- Automatically re-lower any parent `Boolean` or `Transformed` solid that depends on an edited solid.
- Show how many volumes and physical instances a solid edit affects, and let **Make unique** clone the volume chain **and** the solid so an edit applies to a single picked instance.
- Run the live local overlap/protrusion check while dragging a solid parameter (checking both siblings/mother and daughters protruding outside a shrinking mother).
- Write solid edits back losslessly to GDML (`<box>`, `<tube>`, `<cone>`, `<cutTube>`, `<sphere>`, `<orb>`, `<torus>`, `<eltube>`, `<ellipsoid>`, `<trd>`, `<para>`, `<trap>`, `<arb8>`, `<hype>`, `<paraboloid>`, `<elcone>`, `<polycone>`, `<polyhedra>`, `<xtru>`) and to ROOT `.edits.json` + `tools/root-export/apply.py`.
- Support unified `Ctrl+Z` / `Ctrl+Y` undo/redo and Save/Discard.

### Non-Goals (deferred to Chunk 3b or Chunk 4)
- Alt-drag face editing in 3D/slice (Chunk 3b).
- Editing boolean operand transforms or adding/removing boolean operands (Chunk 3b).
- Parameter-shrinking overlap suggestions (Chunk 3b).
- Editing `<define>` constants directly instead of replacing a `<define>` reference with a number (follow-up).
- Incremental rebuilds against the disk cache with byte identity (Chunk 4).

### Anti-Goals
- No full GPU re-upload on every solid drag step.
- No per-instance solid overrides in the engine (`decision-make-unique.md`).
- No blocking geometry work on the egui UI thread (`llevant` decision 0008).

## 3. Approaches Considered

- **Approach A (selected) — Stored `Solid` + `SolidDraft` + GPU pool slack + `Trd`/`Para`/`Trap`:**
  Store `Solid` on `SolidInfo` (bumping `FORMAT_VERSION` 4 → 5), add `Solid::Trd`, `Solid::Para`, `Solid::Trap` variants (lowered via the existing `trap_vertices` / `arb8` math so geometry is unchanged), and reserve a small ~330 KB slack region in `talaia-gpu`'s pool buffers for `shape_meta`, `shape_data`, and `code`. Every solid parameter change — including structural changes — patches the GPU in place with zero re-upload and zero shader recompile.
- **Approach B (rejected) — In-place patch when structure matches, full GPU re-upload otherwise:**
  Saves ~80 lines in `talaia-gpu/src/pack.rs`, but causes a visible stall on ATLAS whenever a drag crosses `rmin = 0` or `deltaphi = 180°/360°`, and makes Chunk 3b boolean edits awkward.

## 4. Core Engine (`talaia`)

### 4.1 `Solid` Variants and Storage in `SolidInfo`

1. Add three explicit variants to `talaia::solid::Solid` (all lengths half-lengths in mm, angles in radians):
   - `Trd { dx1: f64, dx2: f64, dy1: f64, dy2: f64, dz: f64 }`
   - `Para { dx: f64, dy: f64, dz: f64, alpha: f64, theta: f64, phi: f64 }`
   - `Trap { dz: f64, theta: f64, phi: f64, dy1: f64, dx1: f64, dx2: f64, alpha1: f64, dy2: f64, dx3: f64, dx4: f64, alpha2: f64 }`
   Their `lower()`, `bbox()`, `hull()`, and `edges()` delegate directly to the existing `Solid::trap_vertices` / `Arb8` implementation, so all geometric results are identical.
2. Derive `serde::Serialize, serde::Deserialize` on `Solid`, `Phi`, `ZPlane`, `XSection`, `BoolOp`.
3. Add `pub solid: Solid` to `SolidInfo` in `crates/talaia/src/geometry.rs`, populated by `Builder::add_solid`.
4. Bump `talaia::saved::FORMAT_VERSION` from `4` to `5` so cached geometries rebuild cleanly with `SolidInfo::solid`.
5. Add `Geometry::solid_usage(&self, solid: u32) -> (usize, u64)` returning `(volume_count, instance_count)` — how many logical volumes directly reference `solid` and how many total physical instances those volumes have.

### 4.2 `talaia::draft::SolidDraft` and `SolidPatch`

Mirrors `PlacementDraft`:

```rust
pub struct SolidRecordPatch {
    pub solid: u32,
    pub bbox: Aabb,
    /// Range into `SolidPatch::code` (relative to the start of the patch's code slice).
    pub code_rel: Range<u32>,
    pub unsupported: bool,
}

pub struct SolidPatch {
    /// New shapes emitted for the re-lowered solid(s), in engine coordinates.
    /// `SolidPatch::code` references these starting at `base_shape_index` (remapped by GPU).
    pub shapes: Vec<Shape>,
    /// New program words; shape indices inside `code` are relative to `0..shapes.len()`
    /// (the GPU packer offsets them by its allocated `shape_meta` slot).
    pub code: Vec<u32>,
    /// Updated solid records (the edited solid plus any dependent Boolean/Transformed solids).
    pub solids: Vec<SolidRecordPatch>,
    /// Updated level entries and refitted BVH nodes for every level containing an affected solid.
    pub levels: Vec<LevelPatch>,
    pub restore_grid: bool,
    pub world_box: Option<Aabb>,
}
```

- **`SolidDraft::begin(g: &Geometry, solid: u32) -> SolidDraft`:**
  - Finds the transitive closure of solids depending on `solid` (any `Boolean`/`Transformed` solid referencing an affected solid; single forward pass since operands always have lower indices).
  - Scans `g.search.levels` once to collect every `(level, entry, solid, bvh_item)` where `entry.solid` is in the affected set, and disables `level.grid = None` on touched levels.
  - Records `original: Solid`.
- **`SolidDraft::set(&mut self, value: Solid) -> SolidPatch`:**
  - Validates `value` (finite numbers; positive lengths where required) and replaces `self.geom.solids[solid].solid = value`.
  - Re-lowers each affected solid in ascending index order using a lightweight `relower_solid` helper (producing shapes, `Expr`, `Aabb`, `Hull`, `edges`), appending the new shapes/faces/code to `self.geom` (during a drag, truncating back to the draft's base length before each step so repeated drag steps never grow `geom.shapes` or `geom.code` unboundedly).
  - Updates `level.boxes[entry]` and `level.bvh.boxes[bvh_item]` for every affected entry, refits `level.bvh`, and updates `world_box` if the world's solid was affected.
  - Returns a cumulative `SolidPatch` with code shape-indices normalized to `0..patch.shapes.len()` so `talaia-gpu` can relocate them into any slack slot.
- **`SolidDraft::revert(&mut self) -> SolidPatch`:**
  - Calls `self.set(self.original.clone())` and sets `patch.restore_grid = true`.
- **`SolidDraft::commit` / `into_geometry`:**
  - Keeps the refitted BVHs (and `grid = None`) so CPU and GPU stay in lockstep without re-upload.

### 4.3 `Geometry::make_unique_along` with Solid Cloning

Extend `make_unique_along` (or add `make_unique_solid_along(path)`):
- Given `path` to a placed volume `v` using solid `s`:
  - First clones the minimal shared mother chain along `path` (if `instance_count(v) > 1`, note: unlike placement editing which stops at `v`'s mother, solid editing on `v` requires `v` itself to be placed once, so the chain includes `v` when `instance_count(v) > 1`).
  - Then, if `solid_usage(s).0 > 1` (i.e. another logical volume still references `s`), clones `SolidInfo` `s` into a new solid `<name>_u1` (and appends it to `geom.solids`), and points the unique volume `v'` at the new solid `s'`.
  - Returns `MakeUnique { geometry, new_path, cloned, cloned_solid: Option<(String, String)> }`.

### 4.4 Local Live Check for Solid Edits

Extend `talaia::check::local::check_placement` (or add `check_volume_at_placement`) so that when a solid is edited:
- If the edited volume is placed inside a mother, it checks sibling overlaps and mother protrusions (as today).
- In addition, if the edited volume itself has daughters, it checks whether any daughter now protrudes outside the edited volume's solid.

## 5. GPU Patching (`talaia-gpu`)

### 5.1 Pool Slack

In `crates/talaia-gpu/src/pack.rs`:
- Reserve slack at the end of three sections in `pack()`:
  - `SLACK_SHAPE_META = 4096` words (~16 KB) after `offsets[0]` (`shape_meta`)
  - `SLACK_SHAPE_DATA = 65536` words (~256 KB) after `offsets[7]` (`shape_data`)
  - `SLACK_CODE = 16384` words (~64 KB) after `offsets[8]` (`code`)
  Total overhead: ~336 KB (~0.1% of ATLAS GPU memory).
- Store `SlackState` behind a `Mutex` on `GpuGeometry`:
  ```rust
  struct SlackState {
      meta_committed: u32,
      meta_cap: u32,
      data_committed: u32,
      data_cap: u32,
      code_committed: u32,
      code_cap: u32,
  }
  ```
- During a live drag (`commit = false`), `patch_solid` writes the new shapes and code starting at `*_committed` (overwriting the previous step of the same drag — zero slack growth during dragging).
- When a drag commits (`commit = true`), `patch_solid` advances `*_committed` past the written slice so subsequent edits on other solids don't overwrite it.
- If a commit or step ever exceeds `*_cap`, `patch_solid` returns `Err(Error::SlackFull)` and the viewer falls back to a normal background GPU re-upload.
- Newly written shapes are recentred using the same `recentre_shape` logic as `pack()`, and `code` leaf words have their shape index offset by `meta_base` before writing.
- Each `SolidRecordPatch` writes 9 words at `offsets[1] + SOLID_WORDS * solid`, and each `LevelPatch` reuses the existing `patch()` level-writing logic.

## 6. Write-Back (`talaia-gdml`, `talaia-root`, `apply.py`)

### 6.1 GDML (`crates/talaia-gdml/src/write.rs`)

- Extend `GdmlEdit::MakeUnique` with `cloned_solid: Option<(String, String)>`:
  - Duplicates the original `<solids>` child element with `name="<new_solid>"`, inserting it right after the original solid in `<solids>`, and updates `<solidref ref="..."/>` in the cloned `<volume>` to `<new_solid>`.
- Add `GdmlEdit::SetSolid { solid: String, value: Solid }`:
  - Finds the solid element in `<solids>` by `name`.
  - Reads its existing `lunit` (default `"mm"`) and `aunit` (default `"rad"`), converting engine mm/rad values into those units (and half-lengths to full-lengths where GDML specifies full lengths: `<box x y z>`, `<tube z>`, `<cone z>`, `<cutTube z>`, `<trd z>`, `<para x y z>`, `<trap z>`, `<hype z>`, `<arb8 dz>` is half-length, `<eltube dx dy dz>` are half-lengths, `<ellipsoid ax by cz>` are semi-axes, `<paraboloid dz>` is half-length, `<elcone>` as in `reader.rs`).
  - Patches only the changed attribute values in place (inserting optional attributes like `rmin`/`startphi`/`deltaphi`/`zcut1`/`zcut2` when a user changes them from their default).
  - For `<polycone>` / `<polyhedra>` / `<xtru>`, patches the `<zplane>` / `<section>` / `<twoDimVertex>` child elements in place.
  - Coalesces repeated `SetSolid` edits targeting the same `solid` between `MakeUnique` barriers, keeping the last value.
  - Preserves all comments, indentation, `<define>` entries, and untouched elements byte for byte.

### 6.2 ROOT (`tools/root-export/export.py`, `crates/talaia-root/src/edits.rs`, `tools/root-export/apply.py`)

- **`export.py`:** Export `TGeoTrap` as `"kind": "trap"` (`dz, theta, phi, h1, bl1, tl1, alpha1, h2, bl2, tl2, alpha2`) instead of `"arb8"`. Keep `TGeoArb8` and `TGeoGtra` as `"arb8"`. `talaia-root/src/model.rs` accepts both `"trap"` and `"arb8"` so older `.talaia.json` files continue to load.
- **`talaia-root/src/edits.rs`:**
  - Extend `RootEdit::MakeUnique` with `#[serde(default, skip_serializing_if = "Option::is_none")] cloned_solid: Option<ClonedSolid>`.
  - Add `RootEdit::SetSolid { solid: String, old_solid: RootSolid, new_solid: RootSolid }` (a tagged enum in ROOT cm/degrees matching `export.py`'s JSON fields). Coalesces consecutive `SetSolid` edits on the same solid while keeping the initial `old_solid`.
- **`tools/root-export/apply.py`:**
  - On `make_unique` with `cloned_solid`: clones the `TGeoShape` (constructing a fresh instance with the new name) and assigns it via `new_vol.SetShape(new_shape)` (with `ROOT.SetOwnership(new_shape, False)`).
  - On `set_solid`: finds all volumes whose `GetShape().GetName() == solid`, verifies `old_solid` matches (unless `--force`), constructs the updated `TGeoShape` with the same name (handling `TGeoBBox`, `TGeoTube`/`TGeoTubeSeg`, `TGeoCone`/`TGeoConeSeg`, `TGeoCtub`, `TGeoSphere`, `TGeoTorus`, `TGeoEltu`, `TGeoTrd1`/`TGeoTrd2`, `TGeoPara`, `TGeoTrap`, `TGeoArb8`, `TGeoPcon`, `TGeoPgon`, `TGeoXtru`, `TGeoHype`, `TGeoParaboloid`), and calls `vol.SetShape(new_shape)`.

## 7. Viewer (`talaia-viewer`)

- **Inspector Solid section:**
  - Displays solid name, kind, and usage warning (`"Affects N instances across M volumes"` + **Make unique** button whenever `N > 1` or `M > 1`).
  - Editable `DragValue` fields (lengths in mm, angles in degrees) for all 18 primitive kinds (`Box`, `Tube`, `Cone`, `CutTube`, `Sphere`, `Torus`, `Eltube`, `Ellipsoid`, `Trd`, `Para`, `Trap`, `Arb8`, `Polycone`, `Polyhedra`, `Xtru`, `Hype`, `Paraboloid`, `Elcone`).
  - Clamping/validation on every drag step so invalid geometry (`dx <= 0`, `rmin >= rmax`, `dz <= 0`, `deltaphi <= 0`, etc.) cannot be produced.
  - `Boolean` and `Transformed` solids show their type and operand names (read-only in 3a; editable in 3b).
- **Live draft & undo/redo:**
  - Extend `DraftSession` to hold either a `PlacementDraft` or a `SolidDraft`.
  - Dragging any solid parameter streams `SolidPatch` to `View3d` (`GpuGeometry::patch_solid`), snapshots to `SliceView`, and triggers the background local check.
  - Releasing commits a single `EditSolid { solid, before, after }` undo entry and triggers background mother re-check. `Esc` cancels and reverts.
  - Dirty-state banner (`Save`, `Save as…`, `Discard`) tracks `EditSolid` and `MakeUnique` (with solid cloning) seamlessly.

## 8. Verification Plan

1. **Engine unit tests (`talaia`):**
   - `Trd`, `Para`, `Trap` lowering matches `Solid::trd`/`para`/`trap` byte-for-byte on points and boxes.
   - `SolidDraft` live updates (including `rmin: 0 ↔ >0`, `deltaphi: 90° ↔ 270° ↔ 360°`, and a parent `Boolean` referencing an edited primitive) agree with brute-force `locate` and fresh `Geometry` build, and `revert()` restores the exact original geometry.
   - `make_unique_solid_along` clones both the mother chain and a shared solid cleanly.
   - Local check detects daughter protrusions when a mother solid shrinks.
2. **GPU vs CPU test (`talaia-gpu`):**
   - `solid_patch_matches_fresh_upload` on RX 580: edits a Box, a Tube crossing `rmin: 0 → >0` and `deltaphi: 360° → 120°`, and a Boolean operand primitive, verifying 0 pixels differ from a fresh GPU upload.
3. **Write-back tests:**
   - `talaia-gdml`: lossless round-trip tests for Box, Tube (with unit preservation & inserting `rmin`/`deltaphi`), Trd, Para, Trap, Polycone, and `MakeUnique` with `cloned_solid` — re-reading the patched GDML matches the edited `Geometry` and leaves untouched bytes identical.
   - `talaia-root` + PyROOT: `apply.py` → `export.py` round-trip via SALOME `thisroot.sh` on `Box`, `Tube`/`TubeSeg`, `Trd2`, `Para`, `Trap`, and `MakeUnique` with `cloned_solid`.
4. **Viewer headless test (`talaia-viewer`):**
   - `egui_kittest` app test: pick a volume, edit a solid parameter, verify undo/redo, Make unique, and Save/Discard round-trip.
5. **Quality gates:**
   - `cargo clippy --workspace --all-targets -- -D warnings` and `cargo clippy -p talaia-cli --features viewer --all-targets -- -D warnings` clean; release `talaia-viewer` rebuilt.
