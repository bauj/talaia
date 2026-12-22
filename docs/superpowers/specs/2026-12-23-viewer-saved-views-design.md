# Viewer saved views, pins, and view file: design

2026-12-23. Follows `llevant` (`state.rs`, `panels/views.rs`, `panels/pins.rs`, `overlay.rs`,
`docs/reference/viewer.md` "The view file") and `docs/design.md` §7.3, §8.1, §8.7.

## Intent

When inspecting a large detector like ATLAS, you spend time hiding envelopes, setting up
cutaways, positioning the 3D camera and slice plane, and marking points of interest. Right
now all of that is lost when you close the viewer or switch to another part of the detector.

This change adds:

1. **A portable JSON view file** (`ViewState`, `--state FILE` and auto-loaded
   `<input>.view.json`) so a view reopens exactly as left, or can be scripted by external
   tools (`talaia-viewer model.gdml --state view.json`).
2. **Named saved views** inside the view file so you can jump between multiple setups
   (camera, slice, colours, hiding, cuts) with one click.
3. **Pins** — named 3D point markers with a note and volume/material banner in both views,
   saved with the view and undoable.

## Approaches considered

- **A. Portable `.view.json` + `Places` sidebar tab (picked, matching `llevant`):**
  `ViewState` JSON next to the geometry (`<input>.view.json`) or at `--state FILE`, with
  every field optional and defaulted. `Scene` holds pins (undoable) alongside colouring,
  hiding, and cuts; `Document` holds the list of `SavedView`s; a new `Places` tab in the
  left sidebar holds Saved views and Pins. Fits `design.md` §7.3 (`--state`) and §8.7, and
  lets colleagues or scripts share a view file directly.
- **B. Store views in `~/.config/talaia/viewer.json` keyed by geometry path:**
  Rejected because view files cannot be shared, versioned, or passed via `--state`.

## Design

### 1. View file format (`crates/talaia-viewer/src/state.rs`)

JSON with `#[serde(default)]` on every struct so minimal hand-written or scripted files
work (every omitted field takes its default, and `camera: None` / `slice.width: None`
fits the geometry):

```json
{
  "camera": { "target": [0, 0, 0], "distance": 25000, "yaw_deg": 229.4, "pitch_deg": 23.5, "fov_deg": 35, "ortho": false },
  "colour_by": "volume",
  "hide_air": true,
  "hidden_materials": [],
  "hide": ["in lv INNE"],
  "isolate": "lv \"ECAL*\"",
  "level": 1,
  "cuts": [
    { "kind": "plane", "point": [0, 0, 0], "normal": [0, -1, 0] },
    { "kind": "wedge", "point": [0, 0, 0], "axis": [0, 0, 1], "zero": [1, 0, 0], "from": -45, "to": 45 },
    { "kind": "box", "lo": [-1000, -1000, -1000], "hi": [1000, 1000, 1000], "keep": true }
  ],
  "cuts_off": [],
  "pins": [{ "point": [1200.0, -35.0, 400.0], "note": "flange" }],
  "slice": {
    "axis": "z",
    "at": 100.0,
    "radial": null,
    "centre": [0.0, 0.0],
    "width": 24000.0,
    "outlines": "volume"
  },
  "display": {
    "outlines": true,
    "reproject": true,
    "show_cuts": true,
    "slice_in_3d": false,
    "cut_at_slice": false,
    "problems_on_top": false
  },
  "backend": "auto",
  "views": [
    {
      "name": "inboard",
      "camera": { "target": [0, 0, 0], "distance": 5000, "yaw_deg": 0, "pitch_deg": 10, "fov_deg": 35 },
      "slice": { "axis": "x", "at": 5.0, "centre": [0, 0], "width": 8000 },
      "scene": { "colour_by": "material" }
    }
  ]
}
```

Details:
- **Units:** mm and degrees everywhere, matching Talaia's engine and UI.
- **Scene flattening:** `colour_by`, `hide_air`, `hidden_materials`, `hide`, `isolate`,
  `level`, `cuts`, `cuts_off`, `pins` live in a serializable `SceneData` flattened at the
  top level of `ViewState` and nested as `"scene"` inside each `SavedView`.
- **Rule parsing on load:** `hide` and `isolate` strings are parsed with `Rule::from_str`
  and compiled against the loaded `Geometry`. Invalid rules or unknown names do not abort
  opening the geometry: they are skipped with a clear status message (and logged), so a
  stale view file after a geometry edit still opens cleanly.
- **`slice.outlines`:** `"volume"` (default), `"material"`, or `"off"`.
- **`backend`:** optional `"auto"` | `"gpu"` | `"cpu"`. An explicit CLI `--backend` flag
  takes precedence over the view file's `backend`.
- **Default path:** `default_state_path(input)` appends `.view.json` to the input path
  (e.g. `geomAtlas.root` → `geomAtlas.root.view.json`, `model.gdml` → `model.gdml.view.json`),
  matching `llevant`.

### 2. CLI, auto-load, and File menu

- **CLI flags:** add `--state <FILE>` to both `talaia-viewer` (`main.rs`) and
  `talaia view` (`talaia-cli/src/view.rs`). Error at startup if `--state` is given without
  an input file or if the explicit `--state` file cannot be read/parsed.
- **Auto-load on open:** when opening a geometry (from CLI without `--state`, from File →
  Open, Open recent, or drag-and-drop), if `<input>.view.json` exists, load it and apply
  it once the geometry finishes loading. If it fails to parse, open with defaults and show
  a status warning.
- **File menu & shortcuts:**
  - `File → Save view  Ctrl+S`: writes the current `ViewState` to the active state path
    (`--state` if given, otherwise `<input>.view.json`) and shows `"Saved view to …"` in
    the status bar.
  - `File → Save view as…`: opens an `rfd` save dialog (`*.view.json`), writes there, and
    updates the active state path for subsequent `Ctrl+S`.
  - `File → Open view…`: opens an `rfd` open dialog (`*.view.json`), loads and applies the
    view state to the open geometry (as an undoable scene step + camera/slice update), and
    updates the active state path.

### 3. Saved views (`places.rs` + `Document`)

- `Document` stores `views: Vec<SavedView>` (not undoable on its own, persisted in the
  view file) and `state_path: PathBuf`.
- **Save this view:** captures current `CameraState`, `SliceState` (+ slice outlines), and
  `Scene` (excluding pins, matching `llevant` so pins stay as they are when switching
  views). Default name `"view N"` when the text box is blank; pressing Enter or clicking
  *Save this view* appends it.
- **Go:** restores the saved view's camera, slice, and scene; the scene change is recorded
  as a single undoable `Edit::ApplyScene(name, scene)` step (`"go to view <name>"`) while
  preserving `doc.scene.pins`.
- **Rename & Delete:** inline `TextEdit` renames on focus loss; `×` removes the saved view.

### 4. Pins (`scene.rs`, `document.rs`, `places.rs`, overlays)

- **`Pin` in `Scene`:** `{ point: Vec3, note: String }`. Undoable via `Edit::AddPin(Pin)`,
  `Edit::PinNote(usize, String)`, `Edit::RemovePin(usize)`, `Edit::ClearPins`.
- **Pin info off the UI thread:** `Document` caches a lightweight `PinInfo` per pin
  (the `Label` and short summary string — volume + material — located via `Geometry::locate`
  on a `Latest` worker whenever `scene.pins` changes, never blocking the UI thread).
- **Creating pins:**
  - Right-click context menu in either view: **`Pin here`** (beside *Slice here* and *Cut here*).
  - Inspector: **`Pin`** button in the action row to pin the picked point.
- **Overlays in both views:**
  - Teal marker (`#2dd4bf`) with a dark halo so it reads on any colour.
  - Banner beside the marker with title `"Pin N"` (or `"N · <note>"` when noted) and a
    second line naming the volume and material at that point.
  - In the 2D slice, pins further than 3 screen points off the slice plane are drawn as a
    faded teal dot without a banner, matching `llevant`.
- **`Places` tab (4th sidebar tab: `Find | Materials | Problems | Places`):**
  - **Saved views** section at the top (name input + *Save this view*, list with *Go*,
    inline rename, target coordinates, `×`).
  - **Pins** section below (count header, numbered rows with editable note, *Go* which
    picks the pin's location and slices through it, `×`, coordinates + volume/material
    summary, and *Remove all*).

## Testing

1. **Unit tests (`state.rs`):** JSON round-trip of full `ViewState` (camera, ortho,
   colouring, hiding/rules, plane/wedge/box cuts + `cuts_off`, radial & axis slice,
   display toggles, pins, saved views); minimal/empty JSON defaults; invalid rule graceful
   skipping; `default_state_path`.
2. **Unit tests (`scene.rs`):** pin edits (`AddPin`, `PinNote`, `RemovePin`, `ClearPins`)
   and `Edit::ApplyScene` undo/redo preserving pins.
3. **Headless app test (`tests/app.rs`):** save a named view, add a pin, write view file
   to a temp path, reopen with `--state` (or `open_view`), verify camera, slice, hiding,
   cuts, saved views, and pins round-trip, and verify *Go* restores a saved view while
   keeping pins intact.

## Calls made (not discussed with the user)

- Named the 4th sidebar tab **Places** (matching `llevant`), holding Saved views above Pins.
- Added `File → Save view as…` and `File → Open view…` alongside `File → Save view (Ctrl+S)`.
- Stale/invalid rule strings in a view file warn and skip rather than refusing to open the geometry.
- Explicit CLI `--backend` overrides the view file's `backend`.
- Pin location lookup runs on a `Latest` background worker to preserve the UI-thread rule.
