# Viewer visibility & selection rules (Milestone 6, chunk 1): design

2026-12-07. Approved by the user. Ghost shading is deferred to a small follow-up step so this chunk builds directly on the existing CPU and GPU visibility machinery.

## Intent

Let the user interactively explore inside a detector in `talaia-viewer` using selection rules (`lv`, `pv`, `solid`, `mat`, `path`, `in`, boolean combinations), hide and isolate volumes or materials, toggle air/gas, and inspect individual hierarchy levels (`LEVEL n`) — all undoable, with both CPU and GPU 3D backends staying in sync.

## Approach

Put the hiding state and compilation in `talaia-scene::hiding` (mirroring llevant's `llevant-scene::hiding`), so the viewer, CLI, and Python share one source of truth rather than duplicating visibility logic in `talaia-viewer` (design.md §10).

## Design

### 1. `talaia-scene::hiding`
- `Hiding`:
  - `hide_air: bool` (default `true` — hides gas/vacuum via `talaia::hit::is_gas`)
  - `hidden_materials: Vec<String>` (material names whose volumes' own material is hidden, leaving daughters drawn)
  - `hide: Vec<Rule>` (rules hiding matching instances; `in lv X` hides `X` and its contents)
  - `isolate: Option<Rule>` (shows only what the rule selects and everything inside it, plus only their problems on CPU)
  - `level: Option<u32>` (`None` = all levels; `Some(n)` = `Depth::Level(n)` in both 3D and slice)
- `CompiledHiding`:
  - `drawn: Vec<bool>` (per volume)
  - `hide: Vec<Matcher>`, `isolate: Option<Matcher>` (compiled from `in R`), `level: Option<u32>`
  - `visibility(&self, g: &Geometry) -> talaia::Visibility<'_>` for CPU rendering and picking
  - `gpu_rules(&self)` for `talaia_gpu::GpuVisibility::with_rules`

### 2. Backends, slice, and picking
- When `Scene.hiding` changes, `Document` compiles it and updates the 3D backend and slice depth.
- **GPU / CPU switching:** `Document` keeps the compiled `GpuReady` (when available). On a visibility change, it builds `GpuVisibility::with_rules` and uploads it via `GpuGeometry::set_visibility` (no shader recompile). If the rules need >1 state bit per level (`Unsupported`), the 3D view switches to `CpuBackend` with a notice and switches back to `GpuBackend` automatically when the rules fit on the GPU again.
- **3D picking:** `pick_pixel` uses the same `CompiledHiding`, so clicking through hidden volumes picks what is visible behind them.
- **2D slice:** traces with `Depth::Level(n)` when `level` is set; hiding/isolating remain 3D-only (as in llevant).

### 3. Selection & highlight
- Alongside `picked: Option<Picked>` (one clicked instance), `Document` holds an optional rule `Selection` (`rule`, `matcher`, matching volume indices & count).
- **3D highlight:** tints and outlines all matching volumes (and keeps the wireframe placed box when a single instance is picked).
- **Slice highlight:** outlines matching instances (exact via `Matcher::selects_path` on the slice's unique labels).

### 4. Viewer UI
- **Collapsible left sidebar** (toggleable in View menu and `Ctrl+[`, width saved in `viewer.json`):
  - **Find tab:** rule text input with live parse/compile error feedback (`Enter` selects), matching volume count, scrollable list of matching volumes (click to select, eye button to hide/show), action buttons (`Hide`, `Isolate`, `Frame`, `Show all`), and an active-isolate banner with `Stop`.
  - **Materials tab:** filterable list of materials with colour swatch, name, volume count, and eye button to hide/show each material.
- **Tool row:** `Air/Gas` toggle, `Level` selector (`All` or `0..depth`), and `Show all` button when anything beyond air is hidden.
- **Inspector:** `Hide`, `Isolate`, `Frame` buttons for the picked instance/volume.
- **Right-click menu** (3D and slice): Hide volume (with contents), Isolate volume, Hide material, Frame, Show all.
- **Shortcuts:** `H` hide selection/pick, `Shift+H` isolate selection/pick, `Alt+H` show all, `F` frame selection/pick (or region), `Esc` clear selection & pick. Every visibility change is a `Scene` edit undoable with `Ctrl+Z`.

### 5. Testing
- Unit tests in `talaia-scene` for `Hiding` (air, materials, hide rules, isolate, level).
- Integration tests in `talaia-viewer/tests/viewer.rs` for CPU/GPU 3D images with hide/isolate/level and clicking through hidden volumes.
- Headless `egui_kittest` test in `talaia-viewer/tests/app.rs` for Find, Hide, Isolate, Show all, Materials toggle, Level, and Undo/Redo.
