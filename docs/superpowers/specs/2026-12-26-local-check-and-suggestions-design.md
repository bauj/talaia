# Design: Local Live Check and Overlap-Breaking Suggestions (Chunk 2)

Date: 2026-12-26
Status: approved
Reference: `docs/design.md` (§8.5), `docs/superpowers/specs/2026-12-26-placement-editing-design.md` (Chunk 1a), `docs/superpowers/specs/2026-12-26-placement-writeback-design.md` (Chunk 1b).

## 1. Intent and Why

Chunk 1a added live placement dragging and Chunk 1b added Save/Discard write-back. Today, when a user moves a placement to fix an overlap, they have to re-run a full check to know whether the overlap is actually gone — or whether their move created a new overlap with another sibling.

Chunk 2 closes that loop:
- **Local live check:** re-checks only the edited placement against its intersecting siblings and its mother in milliseconds, updating live as you drag.
- **Overlap-breaking suggestions:** computes the smallest translations (along the overlap normal or mother ±X/±Y/±Z axes) that clear the problem, pre-checked for new overlaps, and applies any suggestion in one click.
- **Problems panel sync:** committing, undoing, or discarding a placement edit refreshes the affected mother volume's entries in `doc.check_run` so fixed problems disappear automatically.

## 2. Goals, Non-Goals, Anti-Goals

### Goals
- Sub-10 ms local check per placement (even on ATLAS) by restricting line lattices and edge traces strictly to the intersecting sibling pair boxes and the moved placement's box.
- Accurate overlap/protrusion depth, representative point, separation normal, and bounding box, using the same exact `talaia` solid evaluation and edge tracing as `Geometry::check`.
- Pre-verified translation suggestions: every candidate shift is verified with `check_placement`, clearly distinguishing shifts that clear all local problems from shifts that introduce/leave another overlap.
- Live 3D wireframe box feedback for the edited placement's active local problems while dragging.
- Automatic background refresh of the affected mother volume in the Problems panel when a check run is present.

### Non-Goals
- Solid parameter-shrinking suggestions (e.g. reducing `rmax`) — waits for Chunk 3 (solid parameter editing).
- Rotation-based automatic suggestions (translations cover the overwhelming majority of detector overlap fixes; rotations remain manual via the 3D gizmo / Inspector).
- Checking daughters inside the moved placement (rigidly moving a placement does not change internal daughter-to-daughter or daughter-to-mother relations inside it).

### Anti-Goals
- Never run a full-volume or full-detector check on every drag step.
- Never block the UI thread; local checks and suggestion searches run on a coalescing `Latest` worker.

## 3. Engine API (`crates/talaia/src/check/local.rs`)

### 3.1 Local Placement Check

```rust
#[derive(Clone, Debug)]
pub enum LocalProblemKind {
    /// Overlap with sibling placement(s) in the same mother level.
    Overlap { other_volume: u32, other_placement: u32 },
    /// Protrusion outside the mother volume's own solid.
    Protrusion,
}

#[derive(Clone, Debug)]
pub struct LocalProblem {
    pub kind: LocalProblemKind,
    pub mother: u32,
    pub depth: f64,
    pub point: Vec3,         // mother frame
    pub world_point: Vec3,   // world frame (if path provided)
    pub normal: Option<Vec3>,// suggested separation unit vector in mother frame
    pub bbox: Aabb,          // mother frame
    pub world_bbox: Option<Aabb>,
}

#[derive(Clone, Debug)]
pub struct LocalCheck {
    pub placement: u32,
    pub mother: u32,
    pub problems: Vec<LocalProblem>,
    pub seconds: f64,
}
```

Algorithm (`Geometry::check_placement(placement, path_opt, min_depth)`):
1. Locate the non-assembly mother level `lvl` containing `placement` (entries whose chain contains `placement`).
2. For each affected entry `e` in `lvl`:
   - **Sibling overlaps:** iterate entries `other` in `lvl` whose `lvl.boxes[other]` intersects `lvl.boxes[e]` (skipping entries belonging to `placement` and skipping MANY placements).
     - Intersect `box_e ∩ box_other`; trace a focused 2-probe lattice (`~12` lines across the intersection box) plus solid edges of `e` clipped to `box_other` and `other` clipped to `box_e`.
     - Measure depth (thickness) via `measure_depth` (reusing `check.rs`'s ray-distance helper) and estimate the separation normal pointing from `other` out toward `e` (from surface normals at segment endpoints, falling back to `center(box_e) - center(box_other)`).
   - **Mother protrusion:** if `mother` is a `VolumeKind::Solid` and `e` is not MANY, trace a focused 2-probe lattice (`~12` lines across `box_e`) plus `e`'s solid edges against the mother's solid.
     - Estimate the inward normal pointing back into the mother solid.
3. Filter by `depth >= min_depth` (default `REPORT_DEPTH = 1e-3` mm), sort deepest first.

### 3.2 Overlap-Breaking Suggestions

```rust
#[derive(Clone, Debug)]
pub struct FixSuggestion {
    /// Human-readable label, e.g. "+X" or "normal".
    pub label: String,
    /// Translation vector in the mother frame (mm).
    pub delta_mother: Vec3,
    /// Resulting placement transform (mother → daughter).
    pub transform: Affine,
    /// Translation distance `|delta_mother|` (mm).
    pub distance_mm: f64,
    /// Number of local problems remaining after applying this translation.
    pub remaining_problems: usize,
}
```

Algorithm (`Geometry::suggest_placement_fixes(placement, local_check, min_depth)`):
1. Take the deepest problem `prob` in `local_check.problems`.
2. Build candidate unit directions in the mother frame:
   - `prob.normal` (if present) and `-prob.normal`,
   - `+X`, `-X`, `+Y`, `-Y`, `+Z`, `-Z`.
   - Deduplicate directions within ~10° (`dot > 0.985`).
3. For each direction `dir`:
   - Start at `lo = 0.0`, `hi = prob.depth + 2.0 * min_depth`.
   - Test `hi` using a fast local check on a `PlacementDraft` (only updating `placement`'s transform).
   - If `prob` is still present at `hi`, double `hi` up to `max(32.0 * prob.depth, 100.0)` mm (at most 6 doublings). If still present, skip this direction.
   - Binary-search `[lo, hi]` for 6 iterations to find the tightest clearing distance `d_clear`, then add a small safety margin (`max(min_depth, 1e-3)` mm).
   - Run full `check_placement` at `d_clear` to count `remaining_problems` (checking whether clearing `prob` created a new overlap or protrusion).
4. Sort suggestions by `(remaining_problems, distance_mm)` and return up to 4.

## 4. Viewer Integration (`crates/talaia-viewer`)

- **`Document` workers:**
  - `local_check_worker: Latest<(LocalCheck, Vec<FixSuggestion>)>` runs whenever the picked placement changes, during live placement drag (coalesced), or after commit/undo/redo/discard.
  - `mother_recheck_worker`: when `doc.check_run` is present and a placement edit commits/undoes/redoes/discards, re-checks only that mother volume in the background and splices its updated problems into `doc.check_run`.
- **Inspector (`inspector.rs`):**
  - Inside the **Placement** section, display a compact **Local check** block:
    - Green `✓ Clear` when `problems.is_empty()`.
    - Pink/amber warning listing each active overlap/protrusion with its depth.
    - When suggestions exist, show compact one-click buttons: `Move <dist> mm (<label>)` with a badge `(clears all)` or `(<N> left)`. Clicking applies `doc.set_placement_transform(p, s.transform)` as one undoable edit.
- **3D Overlay (`problems.rs` / `app.rs`):**
  - Draw the edited placement's active `LocalProblem` boxes directly in 3D (pink for overlap, amber for protrusion) whenever a placement with local problems is picked or being dragged, so the user sees overlaps vanish live.

## 5. Verification Plan

1. **Engine unit tests (`crates/talaia/src/check/local.rs`):**
   - Overlapping sibling boxes: `check_placement` finds exact depth; `suggest_placement_fixes` returns a translation that clears the overlap with `remaining_problems == 0`.
   - Protruding daughter box: `check_placement` finds the protrusion; `suggest_placement_fixes` moves it back inside the mother with `remaining_problems == 0`.
   - Sandwiched box (moving `+X` hits a third sibling, moving `+Y` is free): verifies `+Y` is ranked first (`remaining_problems == 0`) while `+X` reports `remaining_problems > 0`.
2. **Viewer headless `egui_kittest` test (`crates/talaia-viewer/tests/app.rs`):**
   - Open an overlapping scene, pick one overlapping box, wait for local check & suggestion, click the suggestion button, verify the overlap clears (`local_check.problems.is_empty()`) and the document becomes dirty.
3. **Clippy & workspace tests.**
