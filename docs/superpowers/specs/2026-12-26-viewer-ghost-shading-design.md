# Viewer ghost shading: design

2026-12-26. Approved by the user. Ported from llevant's ghost shells (`llevant::hit::Ghost`, `llevant-scene::hiding`, `llevant-render::ghost`, `llevant-gpu`, `llevant-viewer` `ghost.wgsl` + `resolve.wgsl` + `reproject.wgsl`).

## Intent

Let users turn selected volumes (such as an outer cryostat or envelope) into faint frosted-glass shells in 3D views so they can see inner components in spatial context without hiding the shell completely. Rays pass through ghost volumes, so inner solids remain visible and clickable.

## Approaches

- **Option A — Per-volume ghosts (chosen):** Ghost rules (`Hiding::ghost: Vec<Rule>`) resolve to logical volumes (`Matcher::matching_volumes`), producing a per-volume `Vec<bool>` matching llevant's per-cell `Visibility::ghosts`. Always stays on the GPU with zero conflict against the 1-bit-per-level `IN_X` state budget used by `hide`/`isolate`.
- **Option B — Per-instance ghosts (not chosen):** Evaluating ghost rules per placement path would share the GPU's single state bit per level with `hide`/`isolate`, forcing CPU fallback whenever an `in` ghost rule is combined with `hide` or `isolate`, and adding path-matching overhead at every ray step.

## Design

### 1. Core engine (`talaia::hit`)
- Add `pub const NO_VOLUME: u32 = u32::MAX` and `pub struct Ghost { pub count: u32, pub volume: u32, pub t: f64, pub normal: Vec3 }` with `Ghost::then(self, later)` (sum counts, keep first boundary).
- Add `pub ghosts: Vec<bool>` to `Visibility` (empty when no ghosts; helpers `is_ghost`, `has_ghosts`).
  - A ghost volume's own material is never solid (`shows` returns `false`), so rays pass through it while its non-ghost daughters still show.
- Add `pub ghosts: Vec<Ghost>` to `Hits` (empty when `!vis.has_ghosts()`).
- In `Geometry::first_hit`: when `vis.has_ghosts()`, track the innermost ghost volume along each segment's placement path; whenever the innermost ghost changes across a crossing (deduplicated within tolerance, before the solid hit), increment `count` and record the first boundary's `volume`, `t`, and `normal`. Across cutaway parts in `pixel_hits`, combine with `Ghost::then`.

### 2. Scene & CPU render (`talaia-scene::hiding`, `talaia-render::ghost`)
- Add `pub ghost: Vec<Rule>` to `Hiding` and `pub ghosts: Vec<bool>` to `CompiledHiding`.
- `Hiding::compile`: resolve each ghost rule with `Matcher::matching_volumes(g)` into `ghosts: Vec<bool>`. A ghost volume stays a ghost regardless of air/material/hide rules; `Hiding::show_all()` keeps ghosts (matching llevant `shown_all()`), and `Hiding::clear_ghosts()` clears them.
- New `talaia_render::ghost` module (exact llevant constants: `ALPHA = 0.16`, `RIM = 0.55`, `MAX_ALPHA = 0.8`): `opacity(count, cos)`, `over(paint, ghost, dir, under)`, `overlay(paint, ghosts, camera, img)`.

### 3. GPU renderer (`talaia-gpu`)
- `visibility.rs` & `shader/visibility.wgsl`: add 8th bit array `GHOST` (per entry: `vis.is_ghost(entry.volume)`) and 3rd flag word `has_ghosts`. In `worth()`, a ghost entry is always worth entering so `locate` does not skip it; in `own_status()`, a ghost entry returns `ST_HIDDEN`.
- `shader/prelude.wgsl`, `tracking.wgsl`, `slices.wgsl`, `camera.wgsl`:
  - Add `ghost_out: u32` to `Params` (`NONE` when no ghosts).
  - Track private ghost state (`g_ghosts`, `g_ghost_vol`, `g_ghost_t`, `g_ghost_n`, `g_ghost_in`), persisted across sliced dispatches in `states`.
  - On each step when `P.ghost_out != NONE`, compare `innermost_ghost(loc.depth)` with `g_ghost_in`; on change (with `r_step > 0`), record first boundary (`volume`, `t + t0`, `normal`) and increment `g_ghosts`. Across cutaway parts, reset `g_ghost_in` per part while keeping `g_ghosts` / first boundary.
  - Write 4-word ghost record (`count`, `volume`, `t`, octahedral `snorm16` normal) at `P.ghost_out + 4 * i`. Zero extra writes or memory when no ghosts are active.
- `hits.rs` & `job.rs`: `GHOST_WORDS = 4`, octahedral normal pack/unpack, `ghost_from_words` / `ghost_to_words`, `HitBuffer::with_ghosts`, `GpuGeometry::has_ghosts()`, `CameraJob::read_hits_and_ghosts` / `read_blocks_and_ghosts`, `GpuGeometry::render_with_ghosts`.

### 4. Viewer (`talaia-viewer`) & CLI (`talaia-cli`)
- **GPU display pipeline (`view3d/`):**
  - When ghosts are active, `pack_cpu_hits` / `pack_gpu_hits` append `4 * n` ghost words after the `8 * n` hit words; `resolve.wgsl` and `reproject.wgsl` carry those 4 words per pixel (using `R.blocks.y != 0` / `R.size.z != 0`; in `reproject.wgsl`, a miss ray with a ghost projects its first ghost boundary's `t`).
  - Add `shaders/ghost.wgsl` compute pass in `GpuDisplay::render`, run after `outline` and before `highlight` when ghosts are active.
  - Also composite ghosts in `view3d::compose` (CPU display fallback).
- **Scene, undo, and view file:** `Edit::Ghost(Rule)`, `Edit::RemoveGhost(usize)`, `Edit::ClearGhosts`; `SceneData::ghost: Vec<String>` in `state.rs` (saved in `.view.json` and `SavedView`).
- **UI:** `G` shortcut to ghost selection/pick; right-click menu *Ghost volume* / *Unghost volume* / *No ghosts*; Find tab *Ghost* button + active *Ghosts (N)* list with `×` and *No ghosts*; Inspector *Ghost* / *Unghost* button; tool row *No ghosts* button when active.
- **CLI (`talaia-cli`):** repeatable `--ghost RULE` on `talaia render`, composited with `talaia_render::ghost::overlay` for both CPU and GPU backends.

### 5. Testing
- Unit tests in `talaia::hit` (CPU ghost counts, nested ghost envelope over solid daughter, cutaway accumulation), `talaia-scene::hiding`, `talaia-render::ghost`.
- GPU-vs-CPU ghost agreement test in `talaia-gpu/tests/vs_cpu.rs`.
- Viewer tests in `talaia-viewer/tests/viewer.rs` (CPU & GPU ghost images) and `tests/app.rs` (headless `egui_kittest`: Ghost, Unghost, No ghosts, Undo/Redo, `.view.json` round-trip).
