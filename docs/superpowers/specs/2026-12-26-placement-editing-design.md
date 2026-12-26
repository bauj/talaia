# Design: Live Placement Editing (Milestone 7, Chunk 1a)

Date: 2026-12-26
Status: draft for approval
Reference: `docs/design.md` (§8.2, §8.3, §11, §12 item 7), `llevant` decisions 0008, 0011, 0013.

## 1. Intent and Why

Talaia's core editing goal is to let a user find an overlap or misplaced detector component, move or rotate it interactively while watching both the 3D view and the exact 2D slice update live in milliseconds, and (when a volume is shared) clone its path so the edit affects only the chosen instance.

Milestone 7 is split into chunks:
- **Chunk 1a (this document):** Live placement editing in memory — move and rotate via 3D gizmo, 2D slice drag, and inspector fields; live `PlacementDraft` + in-place `GpuGeometry::patch`; instance-count warning and **Make unique along this path**; unified undo/redo.
- **Chunk 1b (next):** Lossless GDML write-back (with `<define>` handling and cloned volume/solid insertion), ROOT `.edits.json` + `tools/root-export/apply.py`, and the viewer's Save/Discard unsaved-edits banner.
- **Chunk 2:** Local live check while dragging & overlap-breaking suggestions.
- **Chunk 3:** Solid parameters, face dragging (Alt-drag), and boolean operand transforms.
- **Chunk 4:** Incremental rebuilds with byte identity (`llevant` decision 0010).

## 2. Goals, Non-Goals, Anti-Goals

### Goals
- Move and rotate any placement (excluding the world itself) interactively with live CSG raytraced updates in both 3D (GPU and CPU) and 2D slice views.
- Keep dragging responsive on ATLAS (`geomAtlas.root`, 9,459 volumes, 97,238 placements): no full GPU re-upload, no shader recompile, no UI-thread geometry work.
- Support placements inside assemblies (updating every flattened `Level::entries` item whose chain contains the moved placement) and division cells (which share a `Level`).
- Preserve reflections and scales on non-rigid placements when translating or rotating.
- Show how many physical instances a placement edit affects, and offer **Make unique** to clone the minimal volume chain so only the picked instance moves.
- Support unified `Ctrl+Z` / `Ctrl+Y` undo/redo for placement moves and Make unique alongside existing scene edits.

### Non-Goals (deferred to later chunks)
- Writing edits back to `.gdml` or `.edits.json` / `.root` on disk (Chunk 1b).
- Live overlap re-checking during drag (Chunk 2).
- Editing solid dimensions, faces, or boolean operands (Chunk 3).
- Incremental rebuilds against the disk cache (Chunk 4).

### Anti-Goals
- No per-instance transform overrides in the engine (rejected in `decision-make-unique.md`).
- No wireframe-only drag preview without live CSG updates.
- No blocking geometry work on the egui UI thread (`llevant` decision 0008).

## 3. Approaches Considered

- **Approach A (all-in-one):** Build live drafts, GPU patching, Make unique, viewer gizmos/inspector, AND GDML/ROOT file write-back in one pass. Large surface area before getting interactive feedback.
- **Approach B (wireframe + full re-upload):** Skip `PlacementDraft` and `GpuGeometry::patch`; show only a wireframe box while dragging and re-upload the full GPU geometry on release. Fails the live-CSG goal and forces building drafts/patching later anyway.
- **Approach C (selected):** Same architecture as A, delivered in two focused steps — **1a** (live editing, drafts, GPU patch, Make unique, undo/redo) followed by **1b** (GDML/ROOT write-back and Save/Discard UI). Lets us verify the interactive editing experience on ATLAS before adding file serialisation.

## 4. Core Engine (`talaia`)

### 4.1 `talaia::draft::PlacementDraft` and `DraftPatch`

Following `llevant` decision 0011, a draft holds a mutable clone of `Geometry` and moves a single `placement: u32`:

```rust
pub struct PlacementDraft {
    geom: Geometry,
    placement: u32,
    original: Affine,
    /// Every flattened entry whose chain contains `placement`.
    affected: Vec<AffectedEntry>,
    /// Distinct level indices touched (sorted, unique).
    levels: Vec<u32>,
    /// Whether the world itself is an assembly and level 0 was touched.
    assembly_world: bool,
}
```

- **`PlacementDraft::begin(g: &Geometry, placement: u32) -> PlacementDraft`**:
  - Scans `g.search.levels` once to find every `(level_idx, local_entry_idx)` whose `Entry` chain contains `placement` (on ATLAS: ~97k entries, < 1 ms).
  - For each affected entry, records its `level`, `entry` (local index in `Level::entries`), `solid`, and its index in `Level::bvh.items` (if finite; `None` if in `always` or empty).
  - Turns off the CPU octree (`level.grid = None`) on every touched level so queries remain exact through the BVH.
- **`PlacementDraft::set(&mut self, transform: Affine) -> DraftPatch`**:
  - Sets `self.geom.placements[self.placement as usize].transform = transform`.
  - For each affected entry:
    - Recomputes the composed `level → solid` `Affine` by multiplying the placement transforms along its `chain`.
    - Recomputes its conservative box in the level's frame using the same `entry_box` helper that `Level::build` uses (`solid.bbox` mapped through `to_local.inverse()` and padded for rounding).
    - Updates `level.boxes[entry]` and (if finite) `level.bvh.boxes[bvh_item]`.
  - Calls `level.bvh.refit()` on each touched level (already implemented in `crates/talaia/src/bvh.rs`). Because rigid/reflection/general affine maps preserve finiteness and non-emptiness of solid boxes, the BVH topology and item count never change.
  - Returns a cumulative `DraftPatch`:
    ```rust
    pub struct DraftPatch {
        pub levels: Vec<LevelPatch>,
        /// If true, restore each touched level's original GPU octree instead of disabling it.
        pub restore_grid: bool,
        /// Updated world box when the world is an assembly.
        pub world_box: Option<Aabb>,
    }

    pub struct LevelPatch {
        pub level: u32,
        /// (local_entry_idx, new_bbox, new_composed_transform)
        pub entries: Vec<(u32, Aabb, Affine)>,
        /// (bvh_item_idx, new_bbox)
        pub bvh_items: Vec<(u32, Aabb)>,
        /// (bvh_node_idx, new_bbox) — only nodes whose box changed (or all nodes of the level).
        pub bvh_nodes: Vec<(u32, Aabb)>,
    }
    ```
- **`PlacementDraft::revert(&mut self) -> DraftPatch`**:
  - Calls `self.set(self.original)` and sets `patch.restore_grid = true`.
- **`PlacementDraft::geometry(&self) -> &Geometry`** and **`PlacementDraft::into_geometry(self) -> Geometry`**:
  - For taking snapshots for the CPU/slice views and for committing the final `Geometry` on release.
  - Note: on commit, the touched levels **keep their refitted BVHs** (and `grid = None`) so the CPU BVH item/node layout stays in exact lockstep with the patched `GpuGeometry` for any subsequent drag or undo, without needing a GPU re-upload.

### 4.2 `Geometry::make_unique_along`

When a placement `p_k` lives inside a mother volume `v_{k-1}` that is placed more than once (`instances(v_{k-1}) > 1`), moving `p_k` moves all copies of `v_{k-1}`.

```rust
pub struct MakeUnique {
    pub geometry: Geometry,
    /// The updated placement path pointing to the same physical instance, now unique.
    pub new_path: Vec<u32>,
    /// (original_volume_name, new_volume_name) for every cloned volume.
    pub cloned: Vec<(String, String)>,
}

impl Geometry {
    /// How many physical instances of logical volume `v` exist in the placement tree.
    pub fn instance_count(&self, v: u32) -> u64;

    /// Clone the minimal chain of mother volumes along `path` so that the final
    /// placement `path.last()` belongs to a mother placed exactly once.
    /// Returns `Ok(None)` if the placement's mother is already placed once.
    pub fn make_unique_along(&self, path: &[u32]) -> Result<Option<MakeUnique>, String>;
}
```

Algorithm for `path = [p_0, p_1, ..., p_k]` (mother chain `v_0 = world`, `v_1 = pl[p_0].volume`, ..., `v_k = pl[p_{k-1}].volume`, target placement `p_k` inside `v_k`):
1. If `path.is_empty()`, return `Err("cannot make the world unique")`.
2. Walk upward from `i = k` down to `1`: find the lowest index `top` such that `instance_count(v_{top - 1}) == 1` and `instance_count(v_top) > 1`. If `instance_count(v_k) == 1`, return `Ok(None)` (already unique).
3. Clone `Geometry` (clearing `ids: OnceLock::new()`).
4. For each `i` from `top` to `k`:
   - Clone volume `v_i` with a fresh non-colliding name `<base>_u1`, `<base>_u2`, ... (stripping any existing `_uN`? No — simple `<name>_u1`, `<name>_u2`, ... guaranteed unique across `volumes`).
   - Copy `v_i`'s placements into fresh entries appended to `Geometry::placements` (so division cells that shared a `placements` range get an independent range).
   - Repoint the placement at level `i - 1` (either the existing `p_{top - 1}` in `v_{top - 1}`, or the newly cloned copy of `p_{i - 1}` in the newly cloned `v'_{i - 1}`) to the new volume `v'_i`.
   - Record the new placement id `p'_i` in `new_path`.
5. Rebuild `Search` levels only for the newly added volumes and the single modified ancestor `v_{top - 1}` (plus any non-assembly ancestor if `v_{top - 1}` is an assembly), using `GridMode::Auto`.
6. Return `MakeUnique { geometry, new_path, cloned }`.

### 4.3 Placement Transform & Euler Helpers (`talaia::transform`)

- Inside `talaia`, `Placement::transform` is `mother → daughter`.
- For the inspector and gizmo, we expose helpers on `Affine`:
  - `local_to_parent_origin(&self) -> Vec3`: daughter's origin in mother coordinates (`self.inverse().disp()`).
  - `to_xyz_euler_deg(&self) -> Vec3`: extracts `(rx, ry, rz)` in degrees from the orthonormal rotation part of `R_l2p` (using GDML's `R = Rz(rz)·Ry(ry)·Rx(rx)` convention on `R_l2pᵀ`, so the angles match GDML's `<rotation>` convention directly for Chunk 1b; builder's call: document clearly and test round-trip).
  - `with_mother_translation(&self, pos: Vec3) -> Affine`: sets the daughter's origin in the mother frame to `pos` while preserving linear part (including mirrors/scales).
  - `with_xyz_euler_deg(&self, euler_deg: Vec3) -> Affine`: replaces the rotation part while preserving origin and any mirror/scale factor (for rigid transforms, exact reconstruction; for reflections/scales, applies relative rotation delta).
  - `rotate_around_axis(&self, axis_mother: Vec3, angle_rad: f64) -> Affine`: rotates the daughter in place around its own origin along `axis_mother` (in mother coordinates), keeping its origin fixed and preserving reflections/scales.

## 5. GPU Patching (`talaia-gpu`)

### 5.1 Pool Bookkeeping on `GpuGeometry`

During `pack()` in `crates/talaia-gpu/src/pack.rs`, record four small per-level arrays on `GpuGeometry` (~36 KB on ATLAS) plus `pool_shift: u32`:
- `level_entries_start: Vec<u32>` (`e.levels[l].entries.start`)
- `level_bvh_nodes_start: Vec<u32>` (`e.levels[l].bvh_root`)
- `level_bvh_items_start: Vec<u32>` (the starting index in `e.bvh_items` for level `l`)
- `level_grid_root: Vec<u32>` (original `e.levels[l].grid_root` so revert can restore it)

### 5.2 `GpuGeometry::patch(&mut self, gpu: &Gpu, patch: &DraftPatch)`

Translates each `LevelPatch` into pool word writes using `gpu.queue.write_buffer`:
1. **Level `grid_root`** (`offsets[3] + l * 12 + 9`): write `NONE` when `!patch.restore_grid`, or `self.level_grid_root[l]` when `patch.restore_grid`.
2. **Entries** (`offsets[4] + (entries_start + local_idx) * 24`):
   - Words `+0..6`: `bbox` (rounded outward to f32 via `round_out`).
   - Words `+10..22`: `transform.lin` (9 f32s) + `transform.disp` (3 f32s).
3. **BVH items** (`offsets[6] + (items_start + item_idx) * 8`):
   - Words `+1..7`: `bbox` (6 f32s, rounded outward).
4. **BVH nodes** (`offsets[5] + (nodes_start + node_idx) * 8`):
   - Words `+0..6`: `bbox` (6 f32s, rounded outward).
5. If `patch.world_box` is `Some(b)`, update `self.world_box = b`.

Contiguous word writes are coalesced into minimal `queue.write_buffer` calls (respecting chunk boundaries `1 << pool_shift`). No staging buffer allocation is needed beyond wgpu's internal `write_buffer` staging ring, and `GpuGeometry` requires no shader recompile or pipeline rebuild.

### 5.3 Threading in `GpuBackend`

`GpuBackend` (in `crates/talaia-viewer/src/view3d/backend.rs`) gains a `pending_patch: Arc<Mutex<Option<DraftPatch>>>` slot (or merges into the trace worker's `Slot`). Before starting any trace batch, the GPU worker takes `pending_patch` and calls `geom.patch(&gpu, &patch)`. Because patches are cumulative, a newer patch overwrites any unapplied older patch, and no trace job ever mixes two geometry states (`llevant` decision 0011).

## 6. Viewer (`talaia-viewer`)

### 6.1 Tool Row & Shortcuts
Extend `Tool` (currently `Select | Ruler`) to:
- **`Select`** (`Esc` returns from Ruler, or cancels active drag)
- **`Move`** (`T` shortcut): shows the 3D placement gizmo on the picked instance and enables dragging it in the 2D slice.
- **`Ruler`** (`M` shortcut)

### 6.2 3D Placement Gizmo (`crates/talaia-viewer/src/edit.rs`)
Built with the same projection and constant-screen-size helpers as `handles.rs` (`Proj`, `handle_size`, `GRAB`, `AXIS_COLOURS`, `STEP_DEG = 15°`):
- Shown whenever `Tool::Move` is active and a non-world placement is picked.
- Anchored at the picked instance's **origin in world space** (or its placed box centre if the origin is far outside the box — builder's call: anchor at the placed box centre for easy grabbing, while rotating around the placement's origin or box centre; let's anchor at the **placed box centre** so off-origin solids like ATLAS sectors always have a reachable gizmo, and show a subtle dot at the placement origin if different).
- Handles:
  - **3 translation arrows** (X red, Y green, Z blue) along either the **Mother** axes (default) or **Local** (daughter) axes (toggled in the tool row or inspector).
  - **Centre dot**: free translation in the camera's view plane.
  - **3 rotation rings** (X red, Y green, Z blue): drag around the ring to rotate, snapping in 15° steps (hold `Shift` or `Alt` for free rotation).
- Clicking elsewhere in `Move` mode still picks another volume (just like `CutHandles` yields to picking when no handle is grabbed).
- Dragging shows a live delta HUD near the cursor (e.g. `Δx +12.5 mm` or `Δrz +30.0°`).

### 6.3 2D Slice Drag
- When `Tool::Move` is active and a non-world placement is picked, hovering inside the picked instance's highlight in the 2D slice shows a move cursor.
- Primary-button drag translates the placement in the slice plane (projected into the mother's frame), driving the same live `PlacementDraft` worker.

### 6.4 Inspector Placement Section
In `crates/talaia-viewer/src/inspector.rs`, under **Placement in its mother**:
- **Instance count banner:** shows `"Affects 1 instance"` (subtle) or `"Affects N instances"` (amber warning) + a **`Make unique`** button when `N > 1`.
- **Position (mm):** three `egui::DragValue` fields (`x`, `y`, `z`) in the mother frame. Dragging scrubs live via `PlacementDraft`; typing a value and pressing Enter commits one undo step.
- **Rotation (°):** three `egui::DragValue` fields (`rx`, `ry`, `rz`) in degrees (GDML XYZ convention). Dragging scrubs live; typing commits one undo step.
- **Frame toggle** (`Mother` / `Local`) for the 3D gizmo axes.
- **Reset** button (only when the placement differs from its initial transform, or rely on Undo — builder's call: omit Reset if Undo suffices, keep UI clean).

### 6.5 Live Draft Worker & Commit Lifecycle
- `Document` owns a `draft_worker` (background thread) when a drag starts:
  1. **Begin drag:** spawns/sends `Begin(Arc<Geometry>, placement_id)` to the draft worker, saves `before_transform` and `original_geom`.
  2. **Drag step:** sends latest target `Affine` (coalesced — worker only runs the latest step). Worker runs `PlacementDraft::set(affine)`, pushes `DraftPatch` to `GpuBackend` (triggering a 3D preview trace) and sends an updated `Arc<Geometry>` snapshot to `SliceView` (and `CpuBackend` when on CPU) when no newer step is queued.
  3. **Cancel (`Esc`):** worker runs `PlacementDraft::revert()`, sends revert `DraftPatch` to `GpuBackend`, restores `doc.g = original_geom`, refreshes slice and 3D.
  4. **Release (commit):**
     - If transform didn't change, treat as cancel.
     - Otherwise, finalises `new_geom` (keeping the refitted BVH in lockstep with the GPU), updates `doc.g = Arc::new(new_geom)`, refreshes `picked.world_box`, records `GeomEdit::MovePlacement` in history, and triggers a full-res 3D + slice refresh.
- **Make unique click:**
  - Runs `Geometry::make_unique_along(&picked.label.path)` off the UI thread (or fast task), updates `doc.g`, recompiles `Hiding` / `Selection` for the new volume table, updates `doc.picked` to `new_path`, kicks off a background `GpuGeometry` upload (staying on CPU until ready, same as initial load), and records `GeomEdit::MakeUnique` in history.

### 6.6 Unified Undo / Redo
Extend `History` in `crates/talaia-viewer/src/scene.rs` (or wrap it in `Document`) so `Ctrl+Z` / `Ctrl+Y` undoes and redoes both scene edits (`Edit`) and geometry edits (`MovePlacement`, `MakeUnique`) in a single chronological stack:
- Undoing/redoing `MovePlacement` applies the before/after `Affine` via `PlacementDraft` (sending a `DraftPatch` to the GPU — instantaneous!).
- Undoing/redoing `MakeUnique` swaps the stored `Arc<Geometry>` + picked path and triggers background GPU upload.

## 7. Verification Plan

1. **Engine (`crates/talaia/src/draft.rs` & `tests/draft.rs`):**
   - Property/random-scene tests (including assemblies, division cells, MANY placements, rotations, reflections): after `PlacementDraft::set(new_tf)`, fast `locate` and `trace` match brute force on a freshly built `Geometry` with `new_tf`; after `revert()`, results match the original `Geometry` identically.
   - `make_unique_along` tests: (a) before moving, `locate` on 5,000 points matches the original geometry identically (same material/solid/world position, cloned volume name only on the unique path); (b) after moving the cloned placement, only that 1 instance moves while all sibling copies stay at their original positions; (c) division cells with shared `placements` ranges clone cleanly into independent ranges.
   - Euler angle round-trip tests (including gimbal-lock edge cases `ry = ±90°` and reflections/scales).
2. **GPU (`crates/talaia-gpu/tests/vs_cpu.rs`):**
   - `draft_patch_matches_fresh_upload`: upload a random scene (with octrees enabled via `GridMode::Always`), apply a `DraftPatch` moving a placement (including one inside an assembly), render, and assert 0 pixels differ from a fresh `GpuGeometry::new` of the moved geometry; then apply `revert()` and assert 0 pixels differ from the original render.
3. **Viewer (`crates/talaia-viewer/tests/app.rs`):**
   - Headless `egui_kittest` test: open `rootgeom.talaia.json`, pick a shared instance, verify the instance count > 1 and `Make unique` button appears, click `Make unique`, verify instance count drops to 1, edit its X position in the inspector, verify `doc.g.placements[p].transform` updated, and test `Ctrl+Z` / `Ctrl+Y`.
4. **Interactive verification on ATLAS (`geomAtlas.root`):**
   - Verify live 3D gizmo drag (translate + rotate), 2D slice drag, inspector scrubbing, GPU patch latency, `Esc` cancel, and `Make unique` on a repeated ATLAS volume.
