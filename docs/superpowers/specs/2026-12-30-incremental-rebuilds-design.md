# Incremental Rebuilds with Byte Identity

**Date:** 2026-12-30
**Scope:** Milestone 7, Chunk 4 ([design.md §8.4, §8.7](../../design.md))

## Intent

When an input geometry changes on disk (after an edit in the viewer or an external modification), reopening it currently misses the disk cache and rebuilds every volume's search structures (BVH and octrees) from scratch. Likewise, while editing in the viewer, drafts disable octrees and only refit BVHs in place; saving does not restore them.

Incremental rebuilds reuse unchanged volumes' BVHs and octrees from the previous build while guaranteeing **byte identity**: saving a rebuilt geometry produces the exact same bytes as a fresh build of the edited input (`rebuilt.save() == fresh.save()`).

## Goals and Non-Goals

- **Goals:**
  - Incremental `Search` rebuilds in `talaia` that reuse unchanged `Level` BVHs and octrees from a previous `Geometry`, with strict bit-for-bit byte identity (`rebuilt.save() == fresh.save()`).
  - Automatic incremental rebuilds on disk cache misses in `talaia-scene::Store` using the existing `last/` pointer, wired through `talaia_scene::open` for both GDML and ROOT inputs.
  - Viewer Save refresh: after saving geometry edits in `talaia-viewer`, incrementally rebuild `Search` on `self.g` against `self.saved_g` so touched levels regain fresh SAH BVHs and octrees without invalidating undo history.
  - Tests proving byte identity across placement moves, solid parameter edits, boolean edits, and Make unique, plus assertions that unchanged levels are genuinely reused.
- **Non-Goals:**
  - Changing the saved geometry format (`FORMAT_VERSION` remains `5`).
  - Reusing solid lowering (`Builder::add_solid`) across builds: lowering all 9,459 ATLAS solids takes ~40–50 ms and depends on global `shapes`/`code`/`moved` indices, whereas `Search` (BVHs + octrees) is the bulk of build time (~150–250 ms) and maps cleanly per level.
  - Writing an in-memory drafted `Geometry` directly into the disk cache on viewer Save (after `MakeUnique`, volume ordering in memory can differ from the written GDML; reopening the saved GDML goes through `Store::last()` and caches a byte-identical build).

## Approaches Considered

1. **Engine + Cache + Viewer Save refresh (Selected):**
   - Add `Search::rebuild` and `Builder::build_against` in `talaia`, wire `Store::load_against` via `Store::last()` in `talaia-scene`, and refresh `Search` incrementally against `saved_g` on Save in `talaia-viewer`.
   - Trade-off: small extra step in `save_geometry` (and notifying views of the refreshed `Arc<Geometry>`), in exchange for restoring octrees and optimal SAH BVHs immediately after Save.
2. **Engine + Cache only:**
   - Skip the viewer Save refresh; only rebuild incrementally on cache misses when reopening files.
   - Trade-off: slightly less viewer code, but edited levels stay without octrees for the rest of the viewer session.

## Design

### 1. Engine (`crates/talaia`)

- **`Search::rebuild(g: &Geometry, prev: &Geometry, mode: GridMode) -> (Search, RebuildStats)`** in `crates/talaia/src/locate.rs`:
  - Computes `of_volume` and `todo` in the exact same order as `Search::build`.
  - Indexes `prev`'s levels by `(volume_name, level_index)` and checks `prev_v == v` first.
  - For each level `v` in `todo` (in parallel via rayon, largest first):
    1. Runs `flatten(g, v, ...)` to produce the exact new `entries`, `chains`, `boxes`, `to_local`, `always`, and `nest` (microseconds per level; automatically handles shifted placement or solid indices).
    2. Looks up a candidate `old_level` in `prev`:
       - **BVH reuse:** if `old_level.boxes` is bit-for-bit identical to `boxes` (`lo`/`hi` `.to_bits()`), clones `old_level.bvh` instead of calling `Bvh::build(&finite)`.
       - **Octree reuse:** `Level::build_grid` seeds its RNG from `v` and depends on `g.tolerance`, `boxes`, `to_local`, `bvh`, and each entry solid's `bbox`, `unsupported`, `code`, and referenced `shapes`. When `old_v == v`, `g.tolerance.to_bits() == prev.tolerance.to_bits()`, `boxes` match bit-for-bit, `to_local` transforms match bit-for-bit, and every entry solid's geometric program (`bbox`, `unsupported`, `code` structure, and referenced `Shape` bit values) matches `prev`, reuses `old_level.grid.clone()` (including `None` when `Auto` previously declined an octree). Otherwise runs `l.build_grid(...)`.
    3. Records counts in `RebuildStats { levels_total, bvh_reused, grid_reused, levels_rebuilt }`.
- **Public API on `Builder` and `Geometry`:**
  - `Builder::build_against(self, world: u32, prev: &Geometry) -> Result<(Geometry, RebuildStats), String>`
  - `Geometry::rebuild_search(&mut self, prev: &Geometry, mode: GridMode) -> RebuildStats` (rebuilds `self.search` against `prev` in place).

### 2. Readers (`crates/talaia-gdml`, `crates/talaia-root`)

- `talaia_gdml::build_against(doc: &Document, prev: Option<&Geometry>) -> Result<(Geometry, Vec<BuildNotice>), String>` (`build` delegates with `None`).
- `talaia_root::build_with_against(doc: &Document, source: MaterialSource, prev: Option<&Geometry>) -> Result<(Geometry, Vec<BuildNotice>), String>` (`build_with` delegates with `None`).

### 3. Cache (`crates/talaia-scene`)

- `Store::load_against(path, reader, build: impl FnOnce(&[u8], Option<&Geometry>) -> Result<Built, String>) -> Result<Loaded, String>` (`Store::load` delegates, ignoring `prev`).
- On a cache miss, if `self.last(path)` returns an entry and `read_entry(&last_entry)` succeeds, passes `Some(&prev_geom)` to `build`; otherwise passes `None`.
- `talaia_scene::open::open_with` switches to `store.load_against` and forwards `prev` to `talaia_gdml::build_against` and `talaia_root::build_with_against`.

### 4. Viewer (`crates/talaia-viewer`)

- In `Document::save_geometry`, after writing the edited GDML or ROOT `.edits.json`:
  - Clones `*self.g`, calls `g.rebuild_search(&self.saved_g, GridMode::Auto)`, updates `self.g = Arc::new(g)`, and sets `self.saved_g = self.g.clone()`.
  - Because `self.saved_g` is always a cleanly built geometry (with all octrees intact), untouched levels reuse their BVH + octree and touched levels get fresh SAH BVHs + octrees, without changing any volume/solid/placement indices or breaking undo history.
  - Notifies the 3D and slice views if any level was rebuilt (same `set_geometry` path used on undo/discard).

## Verification

- **Engine (`crates/talaia`):**
  - Byte-identity tests comparing `rebuilt.save()` against `fresh.save()` across:
    - no-op rebuild (all BVHs + octrees reused),
    - placement move (only touched mother rebuilt),
    - solid parameter edit & boolean edit (only mothers holding affected solids rebuilt),
    - `make_unique_along` (new volume added, existing levels reused),
    - random scenes with `GridMode::Always` and `GridMode::Auto` (verifying octree reuse and exact byte identity).
- **Readers & Cache (`crates/talaia-gdml`, `crates/talaia-scene`):**
  - GDML edit via `talaia_gdml::write::apply_edits` → `build_against` byte-identical to fresh `build`.
  - `Store::load_against` test: load v1, edit file on disk to v2, load v2 → verifies `prev` is passed from `last/` and the resulting cached bytes equal a fresh build with `Store::none()`.
- **Viewer (`crates/talaia-viewer`):**
  - Extend headless save test to verify that after editing and saving, `doc.g` matches a clean `Search::build` and undo/redo still works.
- **Full workspace:** `cargo test --workspace`, `cargo clippy --workspace --all-targets -- -D warnings`, `cargo clippy -p talaia-cli --features viewer --all-targets -- -D warnings`, and release `talaia-viewer` rebuild.
