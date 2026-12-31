# Talaia

A fast, exact CSG geometry engine, overlap checker, renderer, and interactive viewer for **GDML**, **ROOT**, and **TRIPOLI-4** geometries, written in Rust.

> *Talaia* (Catalan for coastal watchtower) is a work in progress. See [docs/design.md](docs/design.md) for the full design note and benchmarks.

## What works today

- **Inputs:**
  - **GDML** read directly (`talaia-gdml`), including expressions, units, materials, divisions, replicas, composite solids, and `<multiUnion>`.
  - **ROOT** (`TGeoManager`) via a small PyROOT exporter (`tools/root-export/export.py`) to Talaia's versioned `.talaia.json` format (`talaia-root`), preserving `MANY` flags, raw shapes (including self-crossing `Xtru` polygons via 2D even-odd decomposition), and `TGeoMaterial` or `TGeoMedium` naming (`--root-materials`). The viewer can also open `.root` files directly when PyROOT is available.
  - **TRIPOLI-4 v12** read directly (`talaia-tripoli`) from `.t4`, `.tripoli`, and `.t4g` decks, including `TYPE` shapes, all 15 `SURF` types (`SurfaceRegion`), `V_ORIGIN`/`M_ORIGIN`, `ROTATION`, `COPY`, `INTE`/`UNION`/`VMINUS`, `SMASH`/`FICTIVE`, `RESC`/`RESH` lattices, `FILE` includes, and `COMPOSITION`/`GEOMCOMP` materials.
- **Exact geometry queries:** point location (`locate`), ray tracing (`trace`), exact 2D cross-sections (`slice`), tight instance bounding boxes (`bbox`), selection rules, and a disk cache with byte-identical incremental BVH/octree rebuilds.
- **Overlap & protrusion checking (`check`):** deterministic line-lattice and edge-based checks, tested against ROOT's `TGeoChecker` on full detector geometries (ATLAS, ALICE, D0).
- **3D rendering (`render`):** exact CPU ray caster and fast `wgpu`/WGSL GPU ray tracer (Vulkan / Metal / D3D12) with disk-cached WGSL compute pipelines, flat or physically shaded material looks (`--colour realistic`) inferred from elemental composition, and semi-transparent ghost shells (`--ghost`).
- **Interactive viewer (`talaia-viewer`):** `egui` desktop app with side-by-side 3D and exact 2D axis/radial slice views, live `CPU | GPU` backend switching, `--renderer auto|wgpu|glow` with automatic Glow/GLX fallback, zero-copy shared-device GPU G-buffer display stack with camera reprojection, picking/inspector, Find/Materials/Problems/Places sidebar, hide/isolate/ghost/level/air rules, cutaways (planes, wedges with 3D axis move & rotation handles, section box, cut-at-slice), `Fit sel.` framing, moveable 3D XYZ triad widget in both views, background overlap checks & 3D problem overlay, two-point and through-layers ruler with CSV export, named saved views, pins, portable `.view.json` view files (`--state`), and unified undo/redo.
- **Interactive geometry editing & write-back:**
  - **Live placement editing:** 3D move/rotate gizmo (`T`, Mother/Local frame), 2D slice drag, Inspector numeric fields, and **Make unique** (cloning the minimal shared mother chain along a placement path).
  - **Live solid editing:** Inspector parameter editing for all 18 primitive kinds, **Alt-drag face editing** in 3D and 2D slice (updating solid parameters + compensating placement shift atomically), and **boolean / `<multiUnion>` tree inspection & operand editing** (operand transforms in Inspector & 3D gizmo + inline operand primitive editing) — all patched directly into GPU pool slack with zero re-upload and zero shader recompile.
  - **Overlap-breaking workflow:** live local overlap/protrusion checks during drags (including daughter protrusions when shrinking a mother), pre-verified one-click **Move** and **Resize/Trim/Grow** fix suggestions, auto-ghosted partner isolation, and automatic background mother re-check.
  - **Write-back:** lossless byte-span patching for **GDML** (preserving comments, formatting, units, and `<define>`) and **TRIPOLI-4** `COMBI` decks (auto-cloning shared `TYPE` definitions, compensating `V_ORIGIN` child offsets, and resyncing `SMASH` holes on Save / Save As), plus portable **ROOT** `.edits.json` + PyROOT applier (`tools/root-export/apply.py`), with Save/Discard tracking and incremental search refresh.

**Planned next:** GDML `<tessellated>` triangle meshes, viewer UI remake, Python bindings (`talaia-py`), and tally/score overlays.

## Quick start

Requires **Rust 1.95+** (edition 2024). Reading `.root` files additionally requires a Python environment with PyROOT (set `TALAIA_ROOT` to your `thisroot.sh` or `python3` binary, or source `thisroot.sh` first).

```bash
# Build CLI and viewer in release mode
cargo build --release

# Open a geometry in the interactive viewer (.gdml, .talaia.json, .root, .t4/.tripoli/.t4g, or a .view.json)
cargo run --release -p talaia-viewer -- path/to/geometry.gdml

# Open at a specific saved view file
cargo run --release -p talaia-viewer -- path/to/geometry.gdml --state view.json

# Or build the `talaia` CLI with the `view` subcommand included
cargo run --release -p talaia-cli --features viewer -- view path/to/geometry.gdml
```

### CLI examples

```bash
# Geometry summary (volumes, depth, extent, notices)
talaia info detector.gdml

# Exact 2D slice to PNG
talaia slice detector.gdml --z 0 -o slice_z.png

# 3D render (CPU exact by default, or --backend gpu|auto)
talaia render detector.gdml --colour realistic --backend auto -o view.png

# Overlap and protrusion check
talaia check detector.talaia.json

# Export a ROOT geometry for the CLI
python3 tools/root-export/export.py detector.root -o detector.talaia.json
```

Other subcommands: `locate`, `trace`, `bbox`, `materials`. Run `talaia --help` or `talaia <cmd> --help` for full options.

## Workspace layout

| Path | Role |
|---|---|
| `crates/talaia` | Core exact CSG engine: solids, lowering, BVH/octree acceleration, locate, trace, slices, overlap checks, saved binary cache |
| `crates/talaia-gdml` | GDML reader, expression evaluator, and lossless writer |
| `crates/talaia-root` | Reader for `.talaia.json` exports from PyROOT and `.edits.json` writer |
| `crates/talaia-tripoli` | TRIPOLI-4 v12 geometry reader and lossless `COMBI` writer |
| `crates/talaia-scene` | Selection rules, hiding/isolation, instance bounds, incremental disk cache, file dispatch & `.root` export |
| `crates/talaia-render` | Colours, physically based material looks, 2D/3D CPU image rendering, PNG output |
| `crates/talaia-gpu` | `wgpu` / WGSL GPU ray tracer with disk-cached compute pipelines |
| `crates/talaia-cli` | `talaia` command-line tool |
| `crates/talaia-viewer` | `talaia-viewer` interactive desktop app (`egui` + `wgpu`/`glow`) |
| `crates/talaia-oracle` | Shared test harness comparing against ROOT |
| `tools/root-export` | PyROOT exporter (`export.py`) and edit applier (`apply.py`) |
| `docs/design.md` | Architecture, conventions, benchmarks, and roadmap |

## Tests

```bash
cargo test --workspace
```

## License

Licensed under **LGPL-2.1-or-later** (see [LICENSE](LICENSE)).

Talaia is inspired by and adapts several core components from [**llevant**](https://github.com/Fusion4Energy/llevant), relicensed under LGPL-2.1-or-later with the agreement of its developers.
