# Talaia

A fast, exact CSG geometry engine, overlap checker, renderer, and interactive viewer for **GDML** and **ROOT** geometries, written in Rust.

> *Talaia* (Catalan for coastal watchtower) is a work in progress. See [docs/design.md](docs/design.md) for the full design note and benchmarks.

## What works today

- **Inputs:**
  - **GDML** read directly (`talaia-gdml`), including expressions, units, materials, divisions, replicas, and composite solids.
  - **ROOT** (`TGeoManager`) via a small PyROOT exporter (`tools/root-export/export.py`) to Talaia's versioned `.talaia.json` format (`talaia-root`), preserving `MANY` flags, raw shapes, and `TGeoMaterial` or `TGeoMedium` naming (`--root-materials`). The viewer can also open `.root` files directly when PyROOT is available.
- **Exact geometry queries:** point location (`locate`), ray tracing (`trace`), exact 2D cross-sections (`slice`), tight instance bounding boxes (`bbox`), and selection rules.
- **Overlap & protrusion checking (`check`):** deterministic line-lattice and edge-based checks, tested against ROOT's `TGeoChecker` on full detector geometries (ATLAS, ALICE, D0).
- **3D rendering (`render`):** exact CPU ray caster and fast `wgpu`/WGSL GPU ray tracer (Vulkan / Metal / D3D12), with flat or physically shaded material looks (`--colour realistic`) inferred from elemental composition.
- **Interactive viewer (`talaia-viewer`):** `egui` desktop app with side-by-side 3D and exact 2D axis/radial slice views, GPU G-buffer display stack with camera reprojection, picking/inspector, Find/Materials/Problems/Places sidebar, hide/isolate/level/air rules, cutaways (planes, wedges, section box, cut-at-slice) with 3D handles, background overlap checks & 3D problem overlay, two-point and through-layers ruler with CSV export, named saved views, pins, portable `.view.json` view files (`--state`), and undo/redo.

**Planned next:** ghost shading, live geometry editing with GDML/ROOT write-back, and tally/score overlays.

## Quick start

Requires **Rust 1.95+** (edition 2024). Reading `.root` files additionally requires a Python environment with PyROOT (set `TALAIA_ROOT` to your `thisroot.sh` or `python3` binary, or source `thisroot.sh` first).

```bash
# Build CLI and viewer in release mode
cargo build --release

# Open a geometry in the interactive viewer (.gdml, .talaia.json, .root, or a .view.json)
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
| `crates/talaia-gdml` | GDML reader and expression evaluator |
| `crates/talaia-root` | Reader for `.talaia.json` exports from PyROOT |
| `crates/talaia-scene` | Selection rules, hiding/isolation, instance bounds, disk cache, file dispatch & `.root` export |
| `crates/talaia-render` | Colours, physically based material looks, 2D/3D CPU image rendering, PNG output |
| `crates/talaia-gpu` | `wgpu` / WGSL GPU ray tracer |
| `crates/talaia-cli` | `talaia` command-line tool |
| `crates/talaia-viewer` | `talaia-viewer` interactive desktop app (`egui` + `wgpu`) |
| `crates/talaia-oracle` | Shared test harness comparing against ROOT |
| `tools/root-export` | PyROOT exporter (`export.py`) |
| `docs/design.md` | Architecture, conventions, benchmarks, and roadmap |

## Tests

```bash
cargo test --workspace
```

## License

Licensed under **LGPL-2.1-or-later** (see [LICENSE](LICENSE)).

Talaia is inspired by and adapts several core components from **llevant**, relicensed under LGPL-2.1-or-later with the agreement of its developers.
