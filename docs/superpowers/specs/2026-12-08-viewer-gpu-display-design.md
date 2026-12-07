# Viewer 3D GPU display stack & reprojection (Approach B): design

2026-12-08. Approved by the user ("lets go with B"). Ported from llevant's `crates/llevant-viewer/src/view3d/` (`reproject.rs`, `passes.rs`, `shaders/{prelude,resolve,reproject,colour,outline,highlight}.wgsl`).

## Intent

Make interactive 3D orbiting, panning, and zooming in `talaia-viewer` as fluid as llevant by moving 3D image assembly, shading, outlines, selection highlighting, and camera reprojection onto the window's `wgpu` device (`eframe`'s `RenderState`), eliminating per-frame CPU shading and texture re-uploads.

## Architecture

### 1. Unified 8-word G-buffer (`G_WORDS = 8`)
Both `GpuBackend` and `CpuBackend` produce raw packed hit words (8 `u32` words per pixel, matching `talaia_gpu::HIT_WORDS`):
- `w[0]`: `t` (`f32::to_bits`)
- `w[1]`: `volume` (`u32` index into `Geometry::volumes`, or `NONE`)
- `w[2]`: `surface` (`u32`, or `NONE`)
- `w[3]`: `status` (`0 = Inside`, `2 = Problem`, `3 = Miss`, `4 = Steps`, `5 = TooDeep`)
- `w[4..7]`: `normal` (`[f32; 3]` bits)
- `w[7]`: `path_len` (`u32`, for `ColourBy::Depth`)

### 2. Resolve (`shaders/resolve.wgsl`)
Combines the latest `low` preview hit buffer and `full` 8×8 block buffer (via a per-block `mask`) into the full-resolution `gbuf`:
- Refined 8×8 blocks copy from `full`.
- Unrefined pixels copy from `low`, fill `ST_STEPS` preview give-ups from the nearest finished neighbour (8 directions, up to 16 px), and project `t` onto the low hit's tangent plane (`on_plane`) so outlines do not terrace.

### 3. Reprojection (`reproject.rs`, `shaders/reproject.wgsl`)
Whenever the desired camera differs in pose from the traced shot's camera (`!same_pose`), `Reprojector::encode` runs `clear` → `scatter_depth` → `scatter_owner` → `gather` (with 1-pixel hole fill) on the window's `wgpu` device every UI frame, warping `gbuf` to the current camera before shading.

### 4. PassChain (`passes.rs`, `shaders/{prelude,colour,outline,highlight}.wgsl`)
Compute passes on the window's `wgpu` device, writing ping-pong `rgba8unorm` textures registered directly with `egui_wgpu::Renderer`:
- **`colour`**: flat shading (`Volume`, `Material`, `Depth` viridis ramp) and physically based shading (`Realistic`, matching `talaia-render/src/shading.rs` constants), plus magenta problem stripes. Palette is 2 `u32` words per volume (sRGB colour + roughness/metalness/clarity), uploaded only when `ColourBy` changes.
- **`outline`**: lines at volume boundaries, depth jumps, and normal folds (toggleable).
- **`highlight`**: tints and outlines selected volumes (bitmask `marks`, 1 bit per volume) and outlines the hovered volume (`F.size.z`), without re-tracing.

### 5. Fallback & Testing
- Keep `view3d::compose` on CPU for unit/integration tests that don't spin up an `eframe` `RenderState`.
- Verify `View3d` GPU display + reprojection in headless `egui_kittest` (`tests/app.rs`), plus workspace clippy and all existing viewer tests.
