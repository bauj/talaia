# Viewer: Problems Panel

## Intent

Let users run overlap and protrusion checks inside `talaia-viewer`, inspect overlaps encountered while browsing the 2D slice, review reader notices and unsupported solids, and jump straight to any problem in both views (framing it in 3D, slicing through it, and selecting the involved volumes) — with an optional 3D overlay drawing found problems on top of hidden/occluding geometry.

## Approaches Considered

1. **Third tab in the existing left sidebar (`Find | Materials | Problems`)** *(chosen)*
   - Fits the current single-window layout without adding top-bar workspace switching (`Explore | Check`) before there are multiple Check/Results panels.
   - Keeps scene state, selection, camera, and slice shared seamlessly.
2. **Full `llevant`-style multi-workspace top bar (`Explore | Check`)**
   - Unnecessary chrome right now while Check would only hold one panel. Can still be introduced later if Statistics/Fields panels are added.

## Design

### 1. Cancellable progress in `talaia::check`
- Add `Geometry::check_with_progress(&self, volumes: Option<&[u32]>, opts: &CheckOptions, cancelled: &AtomicBool, progress: &mut dyn FnMut(&str)) -> Result<Check, String>` (or returning `Option<Check>` / error on cancel; `Geometry::check` delegates to it with a never-cancelled flag and no-op callback).
- Check `cancelled` between pass-1 task waves, pass-2 edge chunks, and pass-3 seed waves; report step text (e.g. `"pass 1/3: lines (42%)"`, `"pass 2/3: edges"`, `"pass 3/3: refining seeds"`, `"measuring problems"`).

### 2. Background check & slice-seen overlaps in `Document` / `SliceView`
- **Background check:** `Document` runs `check_with_progress` on a `Task<Result<Check, String>>` so the UI stays responsive (with live progress text and Cancel). Stores the last completed `CheckRun { check, scope_label, h, edges, min_depth, seconds }` plus precomputed world boxes for each problem's representative instance (`Problem.world`).
- **Slice-seen overlaps:** Whenever a full-res slice trace lands in `SliceView`, scan its labels for `Status::Overlap` (and `Status::Unsupported`), deduplicating by `(involved volumes / path)` and keeping a representative world point (up to a bounded cap, e.g. 200). Cleared only on opening a new model.
- **Display toggle:** `doc.problems_on_top: bool` (off by default, non-undoable display flag, toggled from the Problems panel and the 3D `Display` menu).

### 3. Problems tab UI (`crates/talaia-viewer/src/problems.rs`)
Shown as the 3rd tab (`Problems`, with count badge when problems are found) in the left sidebar:
- **Problem display:** Checkbox *"Show problems in 3D"* (draws found problem boxes and slice-seen markers through whatever hides them).
- **Check for overlaps & protrusions:**
  - Scope radio/combo: *All volumes* or *Current selection* (disabled when nothing is selected).
  - Options: spacing `h` (default `100.0 mm`), `Edges` checkbox (default on), `Min depth` (default `1e-3 mm`).
  - **Check** button (or **Cancel** + live status while running).
  - Summary line: scope, counts (`N problems`, `M MANY protrusions`, `K below threshold`), spacing, elapsed time.
  - List of problems (deepest first, up to 500 shown): each row shows a **Go** button, kind badge (`overlap` pink, `protrusion` amber), depth & reach (or volume ± sigma in tooltip), instance count (`×N` when `> 1`), and involved volume names (mother + daughters).
  - Collapsible **MANY protrusions** section (kept separate, as in the CLI).
  - Clicking **Go** frames the problem's world box in 3D, moves the 2D slice through its world point, and selects the involved volumes (mother's daughters for overlap, daughter for protrusion). Also offers a small **Isolate** button per problem to quickly isolate the involved volumes.
- **Seen in slice:** Lists overlaps encountered while browsing the 2D slice, each with a **Go** button (frames a box around the point, slices through it, selects involved volumes).
- **Input & unsupported solids:** Reader notices (`doc.notices`) and any unsupported solids in `doc.g.solids` (with their reasons).

### 4. 3D overlay (`problems_on_top`)
- When enabled, draws over the 3D view (after the 3D image, clipped to the 3D viewport):
  - Wireframe boxes (12 edges subdivided into segments, dark halo + coloured stroke, up to 200 deepest problems) for the representative world instance of each found problem (pink for overlaps, amber for protrusions).
  - Crosshair markers at each slice-seen overlap's world point.
- No extra GPU shader needed: drawn in egui's 3D painter every frame at full UI frame rate, matching `llevant`'s `overlay::problems`.

## Verification
- Unit tests in `talaia` verifying `check_with_progress` matches `check` and stops promptly when cancelled.
- Integration / headless `egui_kittest` tests in `talaia-viewer` verifying:
  - running a check from the Problems tab finds planted overlaps/protrusions,
  - clicking Go frames and slices to the problem and selects its volumes,
  - slice-seen overlaps are recorded when slicing through an overlapping geometry,
  - toggling `problems_on_top` renders without error.
- `cargo clippy --workspace --all-targets -- -D warnings` clean.
