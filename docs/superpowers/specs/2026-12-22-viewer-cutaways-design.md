# Viewer cutaways and radial slices (Milestone 6, chunk 2)

Status: approved 2026-12-22.

## Intent

Let the user cut the 3D view open interactively — with planes at any angle, wedges, a section box, or the 2D slice plane — and drag them directly in 3D, following `llevant`. At the same time, add radial slices (planes through an axis at angle φ) to the 2D slice view so the 3D slice-plane handles can rotate as well as slide.

## What already exists

- `talaia::Cutaway` (`Plane`, `Wedge`, `keep_box`, `remove_box`, `union`) and `Camera::cut` are built and tested on both CPU and GPU (`talaia-gpu/src/job.rs` + `camera.wgsl`).
- The GPU supports up to `MAX_CUT_REGIONS` (8) regions and `MAX_CUT_PLANES` (16) planes in total.
- `talaia::Slice::radial` already exists in the engine; `talaia-viewer`'s `SliceView` currently exposes only axis-aligned `x`/`y`/`z` planes.
- `talaia-viewer`'s `Document::camera_for` currently passes `Cutaway::none()`.

## Approaches considered

1. **Full `llevant` port (chosen):** `CutState` in `Scene` (undoable), radial slices in `SliceView`, Section popup + right-click "Cut here" / "Slice here" / "Radial slice through here", and interactive 3D handles (plane square + centre slide dot + 3 rotation rings, wedge angle handles, box 6 face dots, slice plane outline + slide dot + 3 rotation rings).
2. **Menu-only cutaways without 3D handles (rejected):** Faster to build, but misses the core interactivity of dragging cuts directly on the geometry.
3. **Axis-only slice handles without radial slices (rejected):** User explicitly asked to include radial slices so 3D slice rotation works as in `llevant`.

## Design

### 1. Data model and undo (`scene.rs`, `cuts.rs`)

- `CutState` (`Plane { point, normal }`, `Wedge { point, axis, zero, from, to }`, `Box { lo, hi, keep }`), with `cutaway() -> talaia::Cutaway` and `describe() -> String`.
- `Scene` gains:
  - `cuts: Vec<CutState>`
  - `cuts_off: Vec<usize>` (ascending indices of disabled cuts: kept in the list, cutting nothing and not drawn).
  - `Scene::cutaway(&self) -> Cutaway` unions all enabled cuts.
- `Edit` gains:
  - `AddCut(CutState)`
  - `SetCut(usize, CutState)`
  - `RemoveCut(usize)`
  - `CutOn(usize, bool)`
- Dragging a 3D handle previews live on `doc.scene.cuts[k]` without pushing an undo step per frame, and commits one undo step on release (restoring the drag start into the undo stack).
- `cuts.rs` provides constructors and helpers adapted from `llevant`: `plane_facing`, `wedge_facing`, `section_box`, `default_axis_point`, `RADIAL`, `radial_normal`, `radial_angle`, `along_axis`.

### 2. Radial slices (`slice/mod.rs`)

- `Radial { point: Vec3, axis: Vec3, zero: Vec3, phi: f64 }` (default `about_z(p, 0.0)`).
- `Frame { origin, u, v, n }` unifies `Axis::{X, Y, Z}` and `Radial` planes (`coords`, `point`, `corners`).
- `SliceState` adds `radial: Option<Radial>` (`at` is the offset along the normal for both axis and radial planes).
- `SliceView` builds `Slice::plane(...)` from `Frame`, frames the region across `u` and `v`, and supports `PageUp`/`PageDown` stepping (position for axis slices, 1° or 10° with Shift for radial slices).
- Slice header: `x`, `y`, `z`, `radial` toggles; for radial slices, `φ` drag-value and an axis popup (`x`/`y`/`z` axis + axis point).
- Right-click menu in both views: **Slice here** (moves axis slice to point, or radial slice offset/centre to point) and **Radial slice through here** (switches to a radial slice about z through the clicked point).

### 3. Document wiring & GPU fallback (`document.rs`)

- `Document` holds transient UI state for cuts:
  - `show_cuts: bool` (default `true`)
  - `slice_in_3d: bool` (default `false`)
  - `slice_moving: bool` (temporarily shows slice plane in 3D while dragging/typing in the slice header)
  - `cut_at_slice: bool` (default `false`)
  - `cut_selected: Option<usize>`
  - `slice_selected: bool`
- `Document::cutaway(&self) -> Cutaway`: unions `self.scene.cutaway()` with the slice plane (cutting away the side facing the eye) when `cut_at_slice` is enabled.
- `Document::camera_for(w, h)` passes `self.cutaway()` to `self.orbit.camera(w, h, cut)`, so 3D tracing (CPU & GPU) and 3D picking all respect the active cuts.
- **GPU cut limit fallback:** check `(regions <= MAX_CUT_REGIONS && planes <= MAX_CUT_PLANES)` alongside hiding rules in `sync_gpu_state`. When active cuts exceed the GPU limit, fall back to CPU with a status notice and switch back to GPU automatically once within the limit.

### 4. Section menu & right-click (`app.rs`)

- 3D header adds a **Section** popup button (`Section`, `Section · N`, `Section · M of N`):
  - `+ plane`, `+ wedge`, `+ section box` buttons.
  - List of cuts: on/off checkbox, selectable title (clicking expands/selects that cut), Remove button, and numeric drag-values/sliders (matching `llevant`'s `view_settings::cuts_ui`).
  - Checkboxes: `show cuts in 3D`, `slice plane in 3D`, `cut 3D at the slice`.
- Right-click menu adds **Cut here** submenu (`Plane here`, `Wedge here`).

### 5. Interactive 3D handles (`handles.rs`)

- Ported from `llevant`'s `tools/handles.rs` and `tools/section.rs`, adapted to Talaia's `View3d` projection (`project::project`) and mm units:
  - Constant screen-space handle radius (~90 pt at orbit target).
  - Plane: faint square outline + centre dot (drag along normal); when selected, filled faintly + 3 coloured rings (`x` red, `y` green, `z` blue) turning the normal in 15° steps (free with Shift/Alt).
  - Wedge: faint fan sides + 2 angle dots (drag `from` and `to` about the axis).
  - Section box: wireframe + 6 face dots (drag each face along its axis).
  - Slice plane in 3D: faint teal rectangle + centre dot (slide along normal); when selected, 3 coloured rings snapping to `x`/`y`/`z` or turning into a radial slice.
- Input priority: handles hear left-button press/drag/click before 3D volume picking; clicking empty space deselects the cut/slice handle and passes through to picking; `Esc` deselects a selected cut/slice handle first before clearing volume selection.

### 6. Verification

- Unit tests: `CutState` -> `Cutaway`, `Scene` cut edits & undo/redo, `Frame` (axis & radial) round-trip and `radial_normal`/`radial_angle`, GPU cut-limit counting.
- Integration tests (`tests/viewer.rs`): 3D render with plane/wedge/box cutaways on CPU & GPU agree, picking respects cutaways (picks behind a cut plane), radial slice traces cleanly.
- Headless app test (`tests/app.rs`): adding/toggling/undoing cuts, switching to radial slice, cut-at-slice.
- `cargo clippy --workspace --all-targets -- -D warnings` clean.
