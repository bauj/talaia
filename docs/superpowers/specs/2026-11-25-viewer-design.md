# Viewer, first version (milestone 6, task #525): design

2026-11-25. Approved approach: C (llevant's skeleton, the thin version of each piece
first).

## Intent

Talaia can draw any geometry it reads (GDML, ROOT through the `.talaia.json` export) as
PNGs from the command line: exact slices on the CPU, 3D views on the CPU or the GPU. What
it cannot do yet is let someone **look around a geometry, slice through it and pick
volumes interactively**. That is this step, asked for by the user as "first fast
version": quick to get running, a base the rest of milestone 6 (rules, ruler, problems
panel, view file) and milestone 7 (editing: move a volume while watching an overlap
shrink) build on without rework.

It follows llevant's viewer (`crates/llevant-viewer`, `docs/reference/viewer.md`,
`docs/internals/rendering.md` "The viewer", decisions 0006, 0008, 0012, 0013, 0015),
adapted from MCNP cells to volumes and placements, as design.md §8.1 and §9 say.

Any input talaia reads must work. ATLAS (geomAtlas.root export, 29 M instances, 12
levels) is the reference for timings because it is the largest and deepest, not a
special case.

## Goals

1. **Open a geometry**: `talaia-viewer FILE` (`.gdml` or `.talaia.json`), or a start
   screen with "Open…" and a file dropped on the window. Loading through
   `talaia_scene::Store` (the cache) in the background, with its progress and Cancel.
   A `.root` file is **exported by the viewer itself** (decided 2026-11-25, user), see
   "Opening `.root` files" below.
2. **Look around it in 3D**: CAD-style navigation (llevant's: middle-drag orbits about
   the point under the cursor, Shift+middle or right-drag pans, scroll moves towards
   the cursor, W/A/S/D/Q/E fly, the axes gizmo snaps the view, Fit). Smooth while
   moving: a reduced-scale preview while the camera moves, full resolution when it
   stops, blocks from the centre out shown as they land.
3. **Slice through it**: an exact 2D slice beside the 3D view, axis x, y or z at a
   position (typed, dragged, PageUp/PageDown), pan and zoom, outlines between volumes.
   Progressive (llevant's row order), every k-th row while the view moves.
4. **Pick volumes**: a click in either view selects what is there, exactly (CPU). The
   inspector shows it; both views highlight it. Hovering names what is under the
   pointer in the status bar.
5. **Colouring**: by volume, by material, by depth (the CLI's `ColourBy` flat modes),
   the same colours in both views and as `talaia render` / `talaia slice`.
6. **Backends**: `--backend auto|gpu|cpu`, default `auto` (design §7.2). The 3D view
   traces on the CPU while the GPU shader compiles (3.5 s on ATLAS) and switches when
   it is ready; `auto` stays on the CPU on a software adapter and for geometries deeper
   than the shader's 32 levels, with a notice.

## Non-goals (this step)

Left for later in milestone 6 or 7, each as llevant's own module when it comes:

- selection rules typed by the user, Find, hide / isolate / ghost from the UI, the level
  shown, cuts and their handles (the CLI's `--hide`, `--isolate`, `--wedge` stay the way
  to get those images for now);
- ruler, problems panel and check results on top, pins, saved views and the view file,
  command palette, workspaces;
- realistic colours in the viewer, ambient occlusion, ghosts;
- the preview scheduler (`view3d/budget.rs`) and reprojection (`view3d/reproject.rs`):
  see "Approaches" for why they wait;
- editing of any kind (milestone 7);
- radial slices (the engine has `Slice::radial`; the UI comes later).

## Anti-goals

- **No tessellation.** Every pixel stays a ray (design §8.1, llevant's reason).
- **No model-sized work on the UI thread** (llevant decision 0008): loading, tracing,
  picks, slice rows and composing the slice image run elsewhere. A frame that waits on
  the geometry is a bug.
- **No per-instance tables** (design §9): ATLAS has 29 M instances, so nothing per
  instance is stored, uploaded or listed.
- **Nothing ATLAS-specific**: no tuning or special cases for one geometry.
- **Code that the full milestone would throw away**: each piece is llevant's structure,
  thinner, not a shortcut around it.

## Constraints

- egui / eframe 0.36 with the wgpu renderer, wgpu 30 (shared with `talaia-gpu`), as
  llevant-viewer. Linux X11 and Wayland; the RX 580 (RADV) here.
- Two devices, as llevant: the window's (eframe's) for the image passes, and a trace
  device of its own from the same adapter for `talaia-gpu`, so trace jobs do not queue
  in front of the window's frames. Jobs are sliced (`Job::encode_slices`, decision
  0005) short enough to sit beside the window (llevant `beside_window`).
- GPU hits carry the entry (its volume and last placement) and the path's length, not
  the full path (`talaia-gpu` `Hit`). The GPU can therefore tint every copy of a volume,
  never one instance alone. Exact paths come from the CPU.
- Units: mm everywhere (talaia's), shown as mm in the UI.
- Licence LGPL-2.1-or-later; code ported from llevant is covered by its developers'
  agreement (design.md §1). Fonts (IBM Plex, SIL OFL) and icons (Lucide, ISC) bundled
  with their licence files, as llevant.
- Commits: title line only.

## Approaches

Three were laid out (2026-11-25):

- **A. Port llevant-viewer's whole 3D and slice stack now** (batch backend, preview
  scheduler, reprojection, every pass, document / scene / undo, tasks), minus MCNP.
  Nothing reworked later, but ~8–10 k lines before a window opens, much of it for a
  latency problem talaia does not have yet.
- **B. A small new viewer**: fixed-scale GPU frames, a CPU slice, CPU picks, ~1.5–2 k
  lines. Fastest to first light; ignores llevant's structure, so most of it is thrown
  away when the real machinery comes.
- **C. llevant's skeleton with the thin version of each piece first** (~4–5 k lines):
  the document and scene, tasks and the UI-thread rule, the trace backend (one batch in
  flight, stale batches given up, blocks shown as they land), camera and navigation,
  the slice view and its tracer, exact picking. Left for later, slotting in where
  llevant puts them: the preview scheduler (a fixed preview scale first),
  reprojection, ambient occlusion and ghosts.

**Picked: C** (user). Why the scheduler and reprojection wait: llevant needs them
because its slowest rays cost hundreds of ms (decision 0013). On the RX 580 a whole
ATLAS frame at 1920×1080 is 66 ms, about 15–20 ms at half scale (MCP note
"render-results"), so a fixed half-scale preview already gives 30–50 previews a second.
If measurements on other geometries say otherwise, `budget.rs` and `reproject.rs` are
the next ports.

## The design

### Crate and binary

- New crate `crates/talaia-viewer` (library + binary `talaia-viewer`), as design §10
  names it. The views are egui widgets (`View3d`, `SliceView`) other programs could
  embed, as llevant's.
- `talaia view FILE` in `talaia-cli` runs the same thing behind a cargo feature
  `viewer` (design §7.3), **off by default** so the CLI does not build egui unless
  asked (*builder's call: llevant's CLI does the same through its own feature*).
- `--backend auto|gpu|cpu`. `--screenshot PNG` (the window once traced, then quit) and
  `--orbit SECONDS` (frame times while orbiting, then while refining) as llevant's dev
  hooks, for tests and timings.

### Modules (ported from llevant-viewer, adapted)

| talaia-viewer | from llevant | this step |
|---|---|---|
| `app/` (`ViewerApp`, loading, start screen, frame layout, menu) | `app/` | one fixed layout, no workspaces; File (Open, Open recent, Screenshot, Quit), View (colouring, backend); loading via `Store::load` as a `Task` |
| `document.rs` | `document.rs` | geometry (`Arc<Geometry>`), its export and GPU copy, the scene, the pick, hover, the two views; `execute(Command)` updates only what a change touches |
| `scene.rs`, `command.rs` | same | `Scene` holds colouring and outline settings for now; `Edit` + `History` (undo / redo) kept, even with few edits, so later edits are just new variants |
| `tasks.rs`, `derive.rs` | same | `Task` (progress, cancel), `Latest` (hover picks), the UI pool and background pool; the deriver makes palettes and GPU visibility off the UI thread |
| `view3d/` (`mod.rs`, `backend.rs`, `passes.rs`, shaders `resolve`, `colour`, `outline`, `highlight`, `prelude`) | `view3d/` | the G-buffer and pass chain; colour = the CLI's flat shading (`talaia_render::render::shade`), outlines, highlight. No `budget.rs`, `reproject.rs`, `ssao`, `ghost`, `field`, `marks` |
| `slice/` (`mod.rs`, `tracer.rs`) | `slice/` | axis slices through `Geometry::slice_to`, rows on the UI pool, the image composed with `talaia_render::colours::slice_rgb`; no labels, grid, radial yet |
| `camera.rs`, `navigation.rs`, `gizmo.rs`, `viewport.rs` | same | `Orbit` making `talaia::view::Camera`; `CameraHistory` (Alt+←/→) ported too, it is small |
| `pick.rs` | `pick.rs` | CPU picks (below) |
| `panels/` (`inspector`, `status`, `toolbar`, `headers`, `keys`) | `panels/` | the inspector page of a pick; the status bar with the backend chip; the tool row (colouring); each view's header (slice axis and position, Fit, maximise) |
| `theme.rs`, `icons.rs` | same | dark and light theme, fonts, icons; llevant's logo is Fusion for Energy's and is **not** taken (*builder's call: a plain text title until talaia has a logo*) |
| `settings.rs` | same | recent files, theme, side widths, in `~/.config/talaia/viewer.json` (`TALAIA_VIEWER_SETTINGS`) |

### Opening `.root` files

Decided 2026-11-25 (user): the viewer runs the PyROOT exporter itself.

- **Where it lives**: a module `talaia_scene::root_export`, so the CLI can use it later
  (shared frontend code goes down a layer, design §10). The viewer calls it from its
  loading task; the CLI keeps refusing `.root` for now.
- **Finding ROOT**, first that works:
  1. `TALAIA_ROOT`: the path to ROOT's `thisroot.sh` (or the ROOT install directory
     holding `bin/thisroot.sh`);
  2. a `python3` on `PATH` that can `import ROOT` already.

  Without either, the load fails with a message saying what was tried and how to set
  `TALAIA_ROOT`, and the command to export by hand.
- **The script**: `tools/root-export/export.py` is embedded in the binary
  (`include_str!`), written to the cache directory when run, so an installed viewer does
  not need the repository.
- **Running it**: `bash -c 'source "$1" >/dev/null 2>&1 || exit 97; shift; PYTHONSAFEPATH=1 exec python3 -s "$@"'`
  (or `PYTHONSAFEPATH=1 python3 -s SCRIPT IN -o OUT` in case 2) as a child process with `cwd` set to the
  exports directory and `PYTHON*` environment variables cleared (`PYTHONPATH` kept in case 2,
  set only by `thisroot.sh` in case 1; `-I` cannot be used because it ignores `PYTHONPATH`,
  which `thisroot.sh` sets for PyROOT). Its stderr is kept for the error message. The loading
  screen shows "Exporting with ROOT…" (no fraction: the script reports none); Cancel kills the
  child.
- **Where the export goes**: the cache directory (`TALAIA_CACHE_DIR`, default
  `~/.cache/talaia`), under `exports/`, named by a BLAKE3 hash of the `.root` file's
  bytes and of the embedded script. A second open of the same file reuses it without
  running ROOT; the cache's size budget (`TALAIA_CACHE_GB`) counts these files too.
  With the cache off (`TALAIA_CACHE=0`), the export goes to a temporary file deleted
  after the load.
- Then the `.talaia.json` is loaded as usual (`Store::load`, which caches the built
  geometry).
- **Tests**: finding ROOT and the error without it, unit-tested with fake
  `thisroot.sh` / `python3` scripts; one test on a real small `.root` file runs only
  when `TALAIA_ROOT` is set (skipped otherwise, as `TALAIA_REFERENCE` tests are), and
  checks the result builds the same geometry as an export run by hand.

### 3D view

- **Trace backend** (`TraceBackend`, llevant's trait): `start(batch)`, `poll() ->
  Finished pieces`, `cancel_full_before(generation)`.
  - **GPU** (`GpuBackend`): one batch in flight; a batch is one `Job` over its 8×8
    blocks, ordered from the centre out; ~20 ms of slices per submission, the blocks
    one submission finishes read back with the next and landed as pieces; a batch of an
    older camera given up between submissions. Each batch's job and readback made on the
    backend's own thread. Previews cap each ray's work (llevant `preview_work`, 2048
    program words to start, measured on ATLAS and adjusted) and a ray that gives up
    takes its nearest finished neighbour's hit (`resolve.wgsl`); full-resolution rays
    keep `max_work`. A lost device or any error switches to the CPU backend with a
    notice.
  - **CPU** (`CpuBackend`): `Geometry::pixel_hits` tiles of 64×64 on the background
    pool, permissive previews as design §7.2 says.
- **While moving**: the whole view at a **fixed preview scale** (0.5 on the GPU, 0.25
  on the CPU to start; a setting in the backend chip). Each upscaled pixel takes the
  distance along its own ray to the tangent plane of its low hit (llevant 2026-11-10),
  so outlines do not terrace.
- **When still** (the camera unchanged for one frame): the full-resolution batch.
- **G-buffer and passes** (llevant `passes.rs`): hits land in a buffer per pixel
  (t, volume, entry, normal, status); compute passes make the image: `colour` (flat
  shading by volume, material or depth, the CLI's colours from a palette of volume
  colours uploaded once per colouring), `outline` (between volumes, as the CLI's
  outlines), `highlight` (last: the picked volume and the hovered one).
- **Visibility**: the CLI's default (`Visibility::solid`: gas and vacuum see-through),
  on both backends; the GPU copy uses `GpuVisibility::new`.
- **Framing at open**: `Camera::fit` on the geometry's bounds from the CLI's default
  direction (*builder's call; llevant's visible-extent rays and task #520 can come
  later*).
- **Problems** (overlaps, unsupported solids) are drawn as the CLI draws them: CPU
  stripes where the CPU traces, the GPU's MANY rule where the GPU traces (design §6).

### Slice view

- `talaia::view::Slice::axis` over the region shown, rows traced on the UI pool
  through `Geometry::slice_to` (full depth), quarter of the rows first then the rest
  (llevant `row_order`), every k-th row while panning or zooming (k = 1, 2 or 4 to fit
  30 ms at the last trace's time per row, chosen when the move starts).
- Panning and zooming move the last image at once; the new trace replaces it.
- Each pixel keeps its label id, so hover and pick in the slice need no new trace, and
  the picked **instance** is outlined exactly (the labels hold full paths).
- Header: axis x / y / z, position (typed or dragged; PageUp / PageDown one hundredth
  of the view, Shift ×10), Fit, maximise.

### Picking and highlight

- **What a pick is**: one **instance** (a node of the placement tree: the full path from
  the world), as `talaia locate` reports it (decided 2026-11-25, user).
- **3D**: a click traces one CPU ray through the pixel with the view's visibility
  (`Geometry::first_hits`, the camera's cutaway), exact; the hit's `Label` is the pick.
  **Slice**: the label at that pixel (exact, already traced).
- **Hover**: the same pick on a latest-wins worker (`tasks::Latest`), named in the
  status bar (`talaia::view::describe`: `inside /World/A[0]/B[3]`, material).
- **Highlight**:
  - slice: the picked instance tinted and outlined exactly (by label);
  - 3D: every copy of the picked **volume** tinted (a volume bit, all the GPU knows),
    and the picked instance's placed box (`talaia::placed`) drawn as a wireframe
    overlay so the one picked stands out among its copies;
  - hover: the hovered volume outlined in white (3D), the hovered instance (slice).
- Overlays (the box, the orbit pivot) are drawn by egui every frame over the traced
  image, so they keep the window's frame rate.
- Clicking the background clears the pick; Esc too.

### Inspector

For the pick:
- the path, level by level (placement name and copy number, volume), each level
  clickable to pick that ancestor ("Parent", Ctrl+↑);
- the volume: name, solid (kind and parameters as the reader gave them, mm and degrees),
  material (name, density, element mass fractions), how many placements the volume has
  and how many instances in the whole tree (computed on a task, not stored per instance);
- the placement: its transform in the mother (translation, rotation as angles);
- the point clicked (x, y, z; r, φ).

### Threads (decision 0008)

- UI thread: reads the document, swaps `Arc`s and buffers, lays out.
- Loading: a `Task` (`Store::load`, then the export, then the GPU copy one device at a
  time; the window shows the geometry on the CPU backend before the GPU copy lands).
- 3D: the backend's thread (GPU) or the background pool (CPU).
- Slice: the UI pool, composing included.
- Picks on click and hover: a `Latest` worker (a click's pick may land a frame later).
- `RUST_LOG=talaia_viewer::frames=debug` logs frames over 8 ms, as llevant's.

## When this step is done

- A geometry opens from the command line, the start screen and a dropped file, any of
  the in-repo GDML files, the Alice / D0 / ATLAS exports among them, and a `.root` file
  directly (geomAtlas.root, with `TALAIA_ROOT` set), the second time from the cache.
- 3D: orbit, pan, zoom, fly, gizmo and Fit work on both backends; the GPU backend takes
  over from the CPU once the shader is compiled.
- The slice moves along x, y, z, pans and zooms, and is exact (equal to `talaia slice`
  at the same plane and size).
- A pick in either view gives the same instance as `talaia locate` at that point, shown
  in the inspector and highlighted in both views.
- **Measured** on ATLAS and one small geometry, RX 580 and the CPU backend, recorded in
  the MCP note "render-results" and design §12: window frame times while orbiting (95th
  percentile), previews per second, time for a still view to reach full resolution,
  UI-thread work per frame. No speed target (as for the GPU port): the numbers decide
  whether the scheduler and reprojection come next.

## Testing (design §11, as llevant)

- **Images**: the CPU backend's still image equals `talaia render` (flat, same camera)
  pixel for pixel; the GPU backend's equals the GPU CLI render; the slice equals
  `talaia slice`. In-repo inputs (`crates/talaia-gdml/tests/data`), skipped nothing.
- **App, headless** (egui_kittest on lavapipe, as llevant `tests/app/`): open a file,
  orbit, pick in 3D and in the slice and compare with `Geometry::locate` at the point,
  inspector shows the path, undo / redo of a colouring change, backend switch.
- **Backend**: a stale batch is given up (a second camera before the first lands); the
  blocks a submission finishes land in order from the centre; a preview ray past its
  work cap takes a neighbour's hit.
- Unit tests ported with each module (camera, navigation maths, slice frame, tasks).

## Calls made (not discussed with the user)

- The 3D view tints every copy of the picked volume and draws the picked instance's box
  as a wireframe, because GPU hits have no path.
- `.root` exports: ROOT found through `TALAIA_ROOT` or a `python3` that imports ROOT;
  the script embedded; exports kept in the cache's `exports/`.
- `talaia view` behind an off-by-default feature; the binary is `talaia-viewer`.
- Fixed preview scales 0.5 (GPU) and 0.25 (CPU) to start.
- No llevant logo (Fusion for Energy's emblem); a text title.
- Framing at open by `Camera::fit` on the bounds.
- Colouring in the viewer: the flat modes only (realistic later).
- Settings in `~/.config/talaia/viewer.json`.

## Left to the builder

- Module boundaries inside `view3d/` and `app/` beyond the table above, names of private
  types, how much of each llevant file carries over.
- The G-buffer layout (words per pixel) as long as the passes have what they read.
- Exact keyboard bindings beyond those named (follow llevant's).
- How the CPU backend tiles and orders its work.
