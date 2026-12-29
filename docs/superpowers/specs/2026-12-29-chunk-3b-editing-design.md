# Design: Face Drag, Boolean Operand Editing, and Parameter Suggestions (Chunk 3b)

Date: 2026-12-29
Status: draft for approval
Reference: `docs/design.md` (§5, §8.2, §8.3, §8.5, §8.6), `docs/superpowers/specs/2026-12-26-placement-editing-design.md`, `docs/superpowers/specs/2026-12-29-solid-parameter-editing-design.md`.

## 1. Intent and Why

Chunk 3a landed live solid parameter editing for all 18 primitives in the Inspector. Three workflows remain to make interactive overlap-fixing fast and complete:

1. **Alt-drag face editing (3D & 2D slice):** Instead of guessing which numeric field corresponds to which side of a solid, Alt-dragging a face directly resizes it in place. Planar/end faces change the solid parameter *and* translate the placement by half so the opposite face stays fixed; radial/curved faces edit the solid directly.
2. **Boolean tree & operand transform editing:** Detector envelopes and cutouts are often `Union`/`Subtraction`/`Intersection` solids (e.g. a cryostat with a beam-pipe cutout). Users need to inspect the boolean tree, move/rotate an operand (via Inspector fields or 3D gizmo), and edit operand primitive parameters directly, with GDML and ROOT write-back.
3. **Parameter-shrinking overlap suggestions:** Many overlaps cannot be cleared by moving a component (e.g. a tight concentric tube or sandwiched plate), or a daughter protrudes when a mother shrinks. Suggesting verified minimal parameter trims (and one-sided face trims where the volume is unique) alongside translation fixes lets users clear them with one click.

## 2. Goals, Non-Goals, Anti-Goals

### Goals
- **All 18 primitives** supported for Alt-drag face editing (`talaia::solid::face_drag`) and parameter-shrinking overlap suggestions (`talaia::check::local::suggest_solid_fixes`) wherever a face/parameter mapping is geometrically well-defined.
- **Combined `FaceDraft`** updating both solid parameters and placement transform in a single step, emitting one `SolidPatch` to the GPU (zero flicker, zero re-upload, zero shader recompile) and committing one atomic undo entry.
- **Shared-volume safety on face drag:** When Alt-dragging a face that requires a compensating placement shift on a shared volume/solid (`instances > 1` or `solid_usage > 1`), prompt the user with a one-click **Make unique** action before shifting (per `design.md §8.2`); radial/symmetric drags that need no placement shift still warn in the Inspector as in Chunk 3a.
- **Boolean tree & operand editing:**
  - Recursive tree view in the Inspector for `Solid::Boolean` and `Solid::Transformed`, showing operation, operand names, and transforms.
  - Edit operand `ta`/`tb` (`pos (mm)` / `rot (°)`) in the Inspector and with the 3D gizmo when an operand is selected; click any operand primitive to edit its parameters inline (automatically re-lowering the parent boolean via `SolidDraft`).
  - Lossless GDML write-back for `<union>`, `<subtraction>`, `<intersection>` (`<position>`, `<rotation>`, `<firstposition>`, `<firstrotation>`, replacing `<positionref>`/`<rotationref>` inline while leaving `<define>` untouched).
  - ROOT `.edits.json` + `tools/root-export/apply.py` write-back for `TGeoCompositeShape` (`fLeftMat`/`fRightMat`) and `TGeoScaledShape`.
- **Parameter-shrinking overlap suggestions:**
  - Suggest pre-verified minimal solid-parameter changes for sibling overlaps, mother protrusions, and `DaughterProtrusion` (both symmetric solid trims and one-sided face trims when unique, plus mother-grow for `DaughterProtrusion`), checked by `check_placement_and_daughters`.
  - One-click apply in the Inspector with unified `Ctrl+Z`/`Ctrl+Y` undo/redo and Save/Discard.

### Non-Goals
- Changing a boolean's operation (`Union` ↔ `Subtraction` ↔ `Intersection`) or adding/removing boolean operands (user decision).
- Editing `<define>` constants directly instead of replacing references inline.
- Incremental rebuilds against the disk cache with byte identity (Chunk 4).

### Anti-Goals
- No 1-frame centre-resize jump when dragging a face.
- No full GPU re-upload or shader recompile during face drags or boolean operand drags.
- No blocking geometry queries on the egui UI thread.

## 3. Approaches Considered

### 3.1 Live Draft for One-Sided Face Drags
- **Approach A (selected) — Combined `FaceDraft` in `talaia::draft`:**
  Holds one mutable `Geometry`, updates both `solid` and (optionally) `placement` in `FaceDraft::set(Solid, Option<Affine>)`, re-lowers affected solids and recomposes affected level entries/BVHs in one pass, and emits a single `SolidPatch` (which already carries `LevelPatch`es). Commits one atomic undo entry (`EditFace`).
- **Approach B (rejected) — Sequential `SolidDraft` + `PlacementDraft`:**
  Causes a 1-frame centre-resize jump before the placement catches up and complicates atomic undo/redo.

### 3.2 Face-to-Parameter Mapping
- **Approach 1 (selected) — Exact `Face { solid, face }` mapping in `talaia::solid::face_drag`:**
  Uses the exact `(solid, face)` index recorded in `Geometry::faces` in `solid::lower()` order, paired with `(local_point, local_normal, delta_mm)` to compute `(new_solid, local_shift, param_label)` across all 18 primitives. Works identically in 3D and 2D slice, including faces belonging to boolean operands.
- **Approach 2 (rejected) — Normal-only heuristic:**
  Ambiguous on polycones, cones, cut-tubes, φ-wedges, and booleans where distinct faces share similar normals.

### 3.3 Implementation Breakdown (3 Commits)
1. **Commit 1:** Alt-drag face editing (`face_drag`, `FaceDraft`, `Picked` face info, 3D & 2D Alt-drag, shared-volume Make-unique prompt, atomic undo/write-back).
2. **Commit 2:** Boolean tree & operand transform editing (Inspector tree + operand gizmo + `SolidDraft` on `Boolean`/`Transformed` + GDML & ROOT write-back).
3. **Commit 3:** Parameter-shrinking overlap suggestions (`suggest_solid_fixes` across all primitives + Inspector UI + one-click apply/undo).

## 4. Part 1: Alt-Drag Face Editing

### 4.1 Exact Face Identification (`talaia::hit` & `talaia-viewer/src/pick.rs`)
- Extend `talaia::hit::Hit` (or add a lightweight `Geometry::hit_face(ray, t)` / return `Option<Face>` from `pick_pixel`) so a 3D pick carries `face: Option<Face>` (from the entering surface of the hit segment via `Geometry::faces[surface as usize]`).
- For 2D slice Alt-drag, trace a short line through the pointer along the slice plane (or find the nearest boundary segment in the slice row/column via `Geometry::trace_to` within grab radius) to get `(Face, world_point, world_normal)`.
- Record `pub face: Option<Face>` on `Picked` (alongside `point` and `normal`).

### 4.2 Pure Face-Drag Mapping (`crates/talaia/src/solid/face_drag.rs`)

```rust
pub struct FaceEdit {
    /// Updated solid parameters (validated/clamped).
    pub solid: Solid,
    /// Compensating translation in the solid's local frame (mm) so the opposite face
    /// stays fixed (`[0.0; 3]` for radial/symmetric faces).
    pub local_shift: Vec3,
    /// Short HUD label, e.g. `"dx = 120.5 mm (+5.0)"`, `"rmax = 85.0 mm"`, `"z[2] = 40.0 mm"`.
    pub label: String,
    /// Whether this edit requires a placement shift (and thus a unique placement).
    pub shifts_placement: bool,
}

pub fn apply_face_drag(
    solid: &Solid,
    face_idx: u32,
    local_point: Vec3,
    local_normal: Vec3,
    delta_mm: f64,
) -> Option<FaceEdit>
```

Face index mapping follows `solid::lower()` exactly for all 18 primitives:
- **`Box`:** faces `0..6` (`±x`, `±y`, `±z`) → `d{x,y,z} += delta/2`, `local_shift` along `±{x,y,z}` by `delta/2` (keeps opposite face fixed).
- **`Tube`:** outer cylinder → `rmax += delta` (radial, no shift); inner cylinder (when `rmin > 0`) → `rmin -= delta` (outward normal points inward, so pulling outward shrinks `rmin`); `±z` end planes → `dz += delta/2` + `z` shift `±delta/2`; φ-wedge planes → rotate `phi.start` / `phi.delta` by `atan2` / `delta / r`.
- **`Cone`:** outer cone → adjust `rmax1`/`rmax2` (bias toward the closer end or both equally if mid-z, using `local_point[2] / dz`); inner cone → `rmin1`/`rmin2`; `±z` end planes → `dz += delta/2` + `z` shift; φ-wedge planes → `phi.start`/`phi.delta`.
- **`CutTube`:** outer/inner cylinders, φ-wedge planes as `Tube`; lower/upper cut planes → `dz += delta / (2 * |n_z|)` + `z` shift along `±z`.
- **`Sphere`:** outer sphere → `rmax += delta`; inner sphere → `rmin -= delta`; φ-wedge planes → `phi`; θ cones → `theta_start` / `theta_delta`.
- **`Torus`:** outer torus → `rmax += delta`; inner torus → `rmin -= delta`; φ-wedge planes → `phi`.
- **`Eltube`:** elliptical cylinder → adjust `dx` or `dy` (weighted by `(x/dx)²` vs `(y/dy)²` at `local_point`, or uniform scale if near 45°); `±z` end planes → `dz += delta/2` + `z` shift.
- **`Ellipsoid`:** ellipsoid surface → adjust `ax`/`by`/`cz` along dominant component at `local_point`; `zlo`/`zhi` cut planes → `zlo -= delta` / `zhi += delta` (no placement shift needed, direct cut plane move!).
- **`Trd`:** `±z` caps → `dz += delta/2` + `z` shift; `±x` sloped faces → `dx1`/`dx2` (matching closer z-end or both); `±y` sloped faces → `dy1`/`dy2`.
- **`Para`:** `±z` caps → `dz += delta/2` + `z` shift; `±x`/`±y` faces → `dx += delta/2` / `dy += delta/2` + compensating shift along the face normal projection.
- **`Trap`:** `±z` caps → `dz += delta/2` + `z` shift; `±y` faces → `dy1`/`dy2`; `±x` faces → `dx1`/`dx2`/`dx3`/`dx4`.
- **`Arb8`:** `±z` caps → `dz += delta/2` + `z` shift; lateral face `k` → shift the edge's two vertices at `±dz` outward along the face's 2D normal (clamped to keep cross-sections convex).
- **`Polycone` / `Polyhedra`:** identify section `i` from `face_idx` (walking the same section loop as `lower()`): outer face → `planes[i].rmax` / `planes[i+1].rmax`; inner face → `rmin`; `z` cap/step plane → `planes[i].z += delta` (clamped between neighbor `z`s); φ-wedge planes → `phi`.
- **`Xtru`:** `z` end planes → `sections[0].z` / `sections.last().z`; lateral polygon edge `k` → shift that edge's two polygon vertices outward along the 2D edge normal (rejecting self-crossing).
- **`Hype`:** outer/inner hyperboloid → `rmax += delta` / `rmin -= delta`; `±z` caps → `dz += delta/2` + `z` shift.
- **`Paraboloid`:** `±z` caps → `dz += delta/2` + `z` shift; parabolic wall → `rlo`/`rhi` (weighted by `z/dz`).
- **`Elcone`:** `±z` cut caps → `zcut += delta/2` (clamped `≤ zmax`); elliptical cone wall → `dx`/`dy`.
- **`GenericPolycone`:** identify slab/edge from `face_idx` → move the edge's `r` or `z` coordinates; φ-wedge planes → `phi`.

All edits clamp parameters to valid positive/ordered ranges so invalid solids can never be generated.

### 4.3 Combined `FaceDraft` (`crates/talaia/src/draft.rs`)
- `FaceDraft::begin(g: &Geometry, solid: u32, placement: Option<u32>) -> FaceDraft`
  - Collects the union of levels/entries affected by `solid` (and its transitive `Boolean`/`Transformed` dependents) and by `placement` (if `Some`).
  - Disables octrees on all touched levels.
- `FaceDraft::set(&mut self, value: Solid, placement_tf: Option<Affine>) -> SolidPatch`
  - Updates `geom.placements[p].transform` (if `Some`) AND re-lowers `solid` + transitive dependents in one pass, recomposing affected level entries and refitting touched BVHs once.
  - Returns one cumulative `SolidPatch` (handled directly by `GpuGeometry::patch_solid` with zero extra GPU code!).
- `FaceDraft::revert(&mut self) -> SolidPatch` restores both original solid and original placement transform with `restore_grid = true`.

### 4.4 Viewer Alt-Drag Interaction (`crates/talaia-viewer`)
- Holding **Alt** and dragging on a face in 3D (or near a boundary in 2D slice):
  - Hovering with **Alt** held highlights the hovered face normal arrow + shows a tooltip (`Alt-drag: Box +X face (dx)`).
  - Pressing **Alt + Left-click**:
    - Picks the exact `(Picked, Face)`.
    - If `Face.solid` differs from the volume's own solid (i.e. a primitive inside a `Boolean`), edits `Face.solid` directly (with `shifts_placement = false`, or shifting the boolean operand's transform if appropriate — see §5).
    - If `shifts_placement` is true and the volume/solid is shared (`placement_instance_count > 1` or `solid_usage.0 > 1`), does **not** silently mutate copies; instead shows a compact inline banner/popup near the cursor (and in the Inspector): *"Shared across N instances — [Make unique & drag]"* so one click clones the path + solid and lets the user drag immediately.
    - Otherwise starts a `FaceDraft` on `DraftSession`, projecting pointer motion onto the world face normal (`along()`), streaming `SolidPatch` to GPU/CPU/slice and running live `check_placement_and_daughters`, with a live HUD (`dx = 120.5 mm (+5.0)`).
  - Releasing commits a single atomic `UndoEntry::EditFace { solid, before_solid, after_solid, placement, before_tf, after_tf }` (and records both `GdmlEdit`/`RootEdit` on save). `Esc` cancels and reverts both.

## 5. Part 2: Boolean Tree & Operand Transform Editing

### 5.1 Engine (`talaia`)
- `SolidDraft` already handles `Solid::Boolean` and `Solid::Transformed` because `relower_solid` re-lowers `Boolean` (using `op, a, b, ta, tb`) and `Transformed` (using `solid, transform`) and propagates to any outer booleans!
- Add helper `Geometry::boolean_tree(&self, solid: u32)` (or walk `Solid::Boolean`/`Solid::Transformed` directly) and `Solid::Boolean` transform getters/setters in GDML/engine conventions:
  - Remember `design.md §5`: in GDML, boolean operand `position`/`rotation` is `p = R·q + pos` (`local → parent`), so engine `ta`/`tb` (`parent → local`) is its inverse (`Affine::from_local_to_parent(R, pos)`). Add `boolean_operand_pos_rot(tf: &Affine) -> ([f64; 3], [f64; 3])` and `boolean_operand_from_pos_rot(pos, rot_deg) -> Affine` in `talaia::draft` (tested against `talaia-gdml`'s convention tests!).

### 5.2 Inspector UI & 3D Operand Gizmo (`talaia-viewer`)
- In `inspector.rs`, when the selected volume's solid is `Solid::Boolean { op, a, b, ta, tb }` or `Solid::Transformed { solid, transform }`:
  - Render an indented **Boolean tree** showing the operation (`Union` / `Subtraction` / `Intersection`), operand A, and operand B (recursively for nested booleans).
  - Clicking an operand node selects it as the active **boolean operand target** (stored as `doc.edit_operand: Option<OperandTarget>` carrying the root solid, parent boolean solid, side `A | B`, and accumulated `world_to_boolean_parent` transform):
    - Shows editable `pos (mm)` and `rot (°)` DragValues for `tb` (and `ta` if non-identity or via an `"Edit A transform"` toggle, since GDML supports `<firstposition>`/`<firstrotation>` and ROOT supports `fLeftMat`).
    - When `Tool::Move` (`T`) is active and an operand is selected, the **3D placement gizmo** attaches to that operand (with a subtle wireframe box of the operand!) so the user can drag/rotate the cutout or union piece directly in 3D while watching the boolean update live via `SolidDraft`!
    - Below the operand transform, renders the existing **Solid** parameter editor for the operand primitive (when primitive), so clicking an operand lets you both move it and resize it right in place.

### 5.3 Write-Back (`talaia-gdml`, `talaia-root`, `apply.py`)
- **GDML (`crates/talaia-gdml/src/write.rs`):**
  - Extend `GdmlEdit::SetSolid` to handle `Solid::Boolean { ta, tb, .. }` and `Solid::Transformed { transform, .. }`:
    - For `<union>`/`<subtraction>`/`<intersection>`: patch or insert `<position>`/`<rotation>` (for `tb`) and `<firstposition>`/`<firstrotation>` (for `ta`, only written if non-identity or already present), replacing `<positionref>`/`<rotationref>` inline while leaving `<define>` untouched, using GDML boolean rotation convention (`R = Rz·Ry·Rx`, no transpose!).
    - For `<scaledSolid>`: patch `<scale x y z>`.
  - `MakeUnique` with `cloned_solid` on a `Boolean`: clones the boolean element (and if an operand primitive is edited uniquely, clones that operand too when shared).
- **ROOT (`crates/talaia-root/src/edits.rs` & `tools/root-export/apply.py`):**
  - Add `RootSolid::Composite { left_matrix: [f64; 12], right_matrix: [f64; 12] }` (in cm, local → composite, matching `export.py`'s `TGeoMatrix::LocalToMaster`).
  - In `apply.py`, on `set_solid` for `"composite"`: look up the `TGeoCompositeShape`, get `b = shape.GetBoolNode()`, verify `old_solid` matrices (unless `--force`), update `b.GetLeftMatrix()` / `b.GetRightMatrix()` (creating a `TGeoCombiTrans`/`TGeoHMatrix` if it was identity), and call `shape.ComputeBBox()` so ROOT's bounding box stays exact.

## 6. Part 3: Parameter-Shrinking Overlap Suggestions

### 6.1 Engine (`crates/talaia/src/check/local.rs`)
Add `SolidFixSuggestion` alongside `FixSuggestion`:

```rust
#[derive(Clone, Debug)]
pub struct SolidFixSuggestion {
    /// Human-readable description, e.g. `"Shrink rmax −2.45 mm"`, `"Trim +X face −1.20 mm"`,
    /// `"Grow mother dz +0.80 mm"`.
    pub label: String,
    /// Solid to edit.
    pub solid: u32,
    /// Resulting solid parameters.
    pub new_solid: Solid,
    /// Optional compensating placement transform (for one-sided face trims on unique placements).
    pub placement: Option<(u32, Affine)>,
    /// Magnitude of the dimension change (mm).
    pub delta_mm: f64,
    /// Remaining local problems after applying this fix (0 = clean).
    pub remaining_problems: usize,
}
```

`Geometry::suggest_solid_fixes(&self, placement: u32, path: Option<&[u32]>, check: &LocalCheck, min_depth: f64, allow_shift: bool) -> Vec<SolidFixSuggestion>`:
- Takes the deepest problem `p0` from `check.problems`.
- **For `Overlap` or `Protrusion`:**
  - Transforms `p0.point` and `p0.normal` into the placement's local solid frame.
  - Generates candidate parameter-shrink directions for **any** of the 18 primitive kinds:
    - Axis-aligned / planar parameters (`Box`: `dx/dy/dz`; `Trd`: `dx1/dx2/dy1/dy2/dz`; `Para`/`Trap`: `dx/dy/dz`; `Arb8`: `dz` and lateral edges; `Eltube`/`Ellipsoid`: `dx/dy/dz` or `ax/by/cz`/`zlo`/`zhi`; `Xtru`: `z`/uniform polygon inset; `Elcone`: `dx/dy/zcut`).
    - Radial / angular parameters (`Tube`/`Cone`/`CutTube`/`Hype`: `rmax` shrink, `rmin` grow if problem is near inner bore, `dz` shrink, `phi.delta` shrink if near φ edge; `Sphere`: `rmax` shrink / `rmin` grow; `Torus`: `rmax` shrink / `rmin` grow; `Paraboloid`: `rlo`/`rhi`/`dz`; `Polycone`/`Polyhedra`/`GenericPolycone`: `rmax` shrink / `rmin` grow / `z` trim on the z-plane(s) bracketing `local_point[2]`).
  - For each candidate direction, uses the same **bracket + 6-step bisection** loop as `suggest_placement_fixes` (testing via `FaceDraft` + `check_placement_and_daughters`), trying:
    1. **One-sided trim** (parameter shrink + half placement shift) when `allow_shift` is true and applicable (planar/end faces).
    2. **Symmetric trim** (parameter shrink only, works even on shared volumes).
- **For `DaughterProtrusion { daughter_placement, .. }`:**
  - Suggests **growing** the edited mother solid's relevant parameter along the protrusion direction (bracket + bisection verified with `check_placement_and_daughters`), AND suggests **shrinking** the protruding daughter's solid parameter if it is a primitive.
- Ranks by `(remaining_problems, delta_mm)`, deduplicates, and returns up to 4 verified suggestions.

### 6.2 Viewer (`talaia-viewer`)
- Compute `local_solid_fixes: Vec<SolidFixSuggestion>` in the same background `Latest` worker that computes `local_fixes` (only when `local_check` has problems, so zero cost when clean).
- Display them in the Inspector right below the translation suggestions (`"Resize:"` buttons alongside `"Move:"` buttons), showing `(0 left)` or `(N left)` badges.
- Clicking a `SolidFixSuggestion` applies it through the same atomic `EditFace` / `EditSolid` undo path (and prompts **Make unique** first if the suggestion needs a placement shift on a shared volume, or applies the symmetric variant directly).

## 7. Verification Plan

1. **Commit 1 (Alt-drag face editing):**
   - `talaia`: unit tests for `apply_face_drag` covering all 18 primitive kinds (verifying the dragged face moves by `delta_mm` while the opposite face stays fixed for shifted faces, and clamping prevents invalid solids).
   - `talaia`: `FaceDraft` test verifying live solid+placement updates agree with brute-force `locate` and fresh `Geometry`, and `revert()` restores exact original state.
   - `talaia-gpu` (RX 580): `face_draft_patch_matches_fresh_upload` verifying 0 px difference vs fresh GPU upload.
   - `talaia-viewer`: headless `egui_kittest` test for Alt-drag face edit + atomic undo/redo + Save/Discard.
2. **Commit 2 (Boolean tree & operand editing):**
   - `talaia`: `SolidDraft` test moving/rotating `Boolean` `ta`/`tb` and `Transformed` + GDML boolean rotation convention test (`boolean_operand_pos_rot` round-trip).
   - `talaia-gdml`: lossless GDML write-back tests for `<union>`/`<subtraction>`/`<intersection>` `<position>`/`<rotation>`/`<firstposition>`/`<firstrotation>` (including replacing `<positionref>`/`<rotationref>` inline and re-reading to match `Geometry`).
   - `talaia-root` + PyROOT: `apply.py` → `export.py` round-trip via SALOME `thisroot.sh` on a `TGeoCompositeShape` operand transform edit.
   - `talaia-viewer`: headless `egui_kittest` test for inspecting a boolean tree, editing operand B's transform, editing an operand primitive, and undo/redo.
3. **Commit 3 (Parameter-shrinking overlap suggestions):**
   - `talaia`: unit tests for `suggest_solid_fixes` on overlapping boxes (one-sided + symmetric), concentric tubes (`rmax` shrink / `rmin` grow), cones, trd, polycone, and `DaughterProtrusion` (mother grow).
   - `talaia-viewer`: headless `egui_kittest` test applying a solid-shrink suggestion with one click, verifying local check turns `✓ Clear`, and undo restores the overlap.
4. **Quality gates (every commit):**
   - `cargo test --workspace` (plus targeted GPU RX 580 tests), `cargo clippy --workspace --all-targets -- -D warnings`, `cargo clippy -p talaia-cli --features viewer --all-targets -- -D warnings`, and release `talaia-viewer` build.
