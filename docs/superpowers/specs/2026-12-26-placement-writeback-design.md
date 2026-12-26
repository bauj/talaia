# Design: Placement Write-Back and Save/Discard UI (Milestone 7, Chunk 1b)

Date: 2026-12-26
Status: approved
Reference: `docs/design.md` (§8.2, §8.6), `docs/superpowers/specs/2026-12-26-placement-editing-design.md` (Chunk 1a).

## 1. Intent and Why

Chunk 1a added live placement editing in memory (`MovePlacement` and `MakeUnique`, with live 3D/slice updates and unified undo/redo). Chunk 1b persists those edits back to disk so a user can fix an overlap or misplaced component and save the result:
- **GDML:** lossless byte-span patching of the source `.gdml` file (keeping comments, formatting, `<define>`s, and untouched elements byte-for-byte identical).
- **ROOT:** writing a portable `.edits.json` log next to the input, plus `tools/root-export/apply.py` to apply it with PyROOT and write a new `.root` file.
- **Viewer:** dirty-state tracking, an unsaved-edits banner (`Save`, `Save as…`, `Discard`), and `File → Save geometry` / `Save geometry as…`.

## 2. Goals, Non-Goals, Anti-Goals

### Goals
- Round-trip accuracy: re-reading a saved `.gdml` file (or a `.root` file produced by `apply.py`) produces the exact same placement transforms and cloned volumes as the in-memory `Geometry`.
- Lossless GDML edits: untouched bytes of the original `.gdml` stay unchanged; new elements inherit surrounding indentation; inline `<position>`/`<rotation>` keep their existing `unit` attribute.
- Safe `<define>` handling (user choice **A**): if a moved `<physvol>` uses `<positionref>`/`<rotationref>` or an expression attribute, replace it with an inline `<position>`/`<rotation>` on that `<physvol>`, leaving `<define>` untouched so no other placement is affected.
- Atomic file writes (temp file + rename) so a failed save never corrupts the input file.
- Clean viewer dirty-state tracking: undoing back to the saved state clears the dirty banner; discarding reverts cleanly to the last saved geometry.

### Non-Goals
- Editing `<define>` entries in place or showing a per-ref save modal (deferred; option A chosen).
- Editing `<divisionvol>` placements in GDML (divisions have no per-copy `<physvol>` in XML; attempting to save a move on a division copy returns a clear error).
- Editing solid parameters, faces, or boolean operands (Chunk 3).
- Incremental disk-cache rebuilds (Chunk 4).

### Anti-Goals
- Never rewrite the whole GDML tree from scratch (destroys comments, formatting, and `<define>`s).
- Never mutate a `.root` file in place without verifying old matrices match.

## 3. Approaches Considered

For GDML `<positionref>` / `<rotationref>` handling:
- **Approach A (selected):** Replace the ref element on the moved `<physvol>` with an inline `<position>` / `<rotation>` (leaving `<define>` untouched). Simple, safe, zero risk of moving unrelated placements, no save-time modal.
- **Approach B (deferred):** Show a save-time dialog per touched `<define>` ref/expression asking whether to edit `<define>` or inline a number. Deferred until there is a concrete need.

## 4. GDML Lossless Write-Back (`crates/talaia-gdml/src/write.rs`)

### 4.1 Edit Input Representation

```rust
#[derive(Clone, Debug)]
pub enum GdmlEdit {
    /// Clone a chain of volumes along a placement path so the final placement's
    /// mother is placed once. Matches `Geometry::make_unique_along`'s `cloned`
    /// list plus the exact path of `(mother_volume_name, physvol_index)` steps.
    MakeUnique {
        /// `(mother_volume_name, physvol_index_in_mother)` from the first
        /// non-cloned ancestor down to the cloned mother's parent.
        steps: Vec<(String, usize)>,
        /// `(original_volume_name, new_volume_name)` in top-to-bottom order.
        cloned: Vec<(String, String)>,
    },
    /// Set the transform of a `<physvol>` (identified by its mother volume name
    /// and 0-based index among that mother's `<physvol>` children).
    SetPlacement {
        mother: String,
        physvol_index: usize,
        /// New engine transform (mother → daughter), in mm.
        transform: Affine,
    },
}

pub fn apply_edits(src: &str, edits: &[GdmlEdit]) -> Result<String, String>;
```

Using `(mother_volume_name, physvol_index)` works uniformly for both original volumes and volumes created by earlier `MakeUnique` edits in the same save batch, and avoids depending on optional `<physvol name="...">` attributes.

### 4.2 Applying Edits to XML Text

To handle arbitrary sequences of `MakeUnique` + `SetPlacement` (including moving a placement inside a newly cloned volume, or moving the same placement multiple times), `apply_edits` applies edits sequentially on the source string (re-parsing XML spans only when an earlier `MakeUnique` inserted new `<volume>` text; coalescing multiple `SetPlacement`s on the same `(mother, physvol_index)` to the final transform):

1. **Coalesce:** Collapse consecutive/duplicate `SetPlacement` edits targeting the same `(mother, physvol_index)` to the last transform (respecting `MakeUnique` ordering).
2. **`MakeUnique`:**
   - Parse `src` with `xml::parse` to locate each original `<volume>` / `<assembly>` element's byte span and indentation.
   - For each `(orig_name, new_name)` in `cloned` (top-to-bottom):
     - Copy the original `<volume>` / `<assembly>` XML text verbatim.
     - Patch its `name="..."` attribute to `new_name`.
     - If this volume is not the bottom of the chain, patch the `<volumeref ref="..."/>` inside its `physvol_index`-th `<physvol>` to point to the next `new_name`.
     - Insert the cloned element immediately **before** the parent volume that references it (valid GDML requires volumes to be defined before they are referenced), preserving indentation.
   - Patch the `<volumeref ref="..."/>` inside the top ancestor's `physvol_index`-th `<physvol>` to point to `cloned[0].1`.
3. **`SetPlacement`:**
   - Locate the `<physvol>` element (`physvol_index`-th `<physvol>` child of `<volume name="mother">` or `<assembly name="mother">`).
   - Extract `pos` (mm) and GDML XYZ Euler angles `rot_deg` (deg) from `transform` via `Affine::local_to_parent_origin()` and `Affine::to_xyz_euler_deg()`.
   - **Position:**
     - If an inline `<position .../>` child exists: read its `unit` (default `"mm"`), convert `pos` to that unit, and replace its `x`, `y`, `z` attribute spans (or insert missing `x`/`y`/`z` attributes if omitted).
     - Else if `<positionref .../>` exists: replace the `<positionref .../>` span with `<position name="<unique>" x="..." y="..." z="..." unit="mm"/>` (or anonymous `<position x="..." y="..." z="..." unit="mm"/>` — note: GDML schema allows `<position>` inside `<physvol>` without `name`, and `talaia-gdml`, ROOT, and Geant4 all accept it).
     - Else (no position child) and `pos` is non-zero (`> 1e-12`): insert `<position x="..." y="..." z="..." unit="mm"/>` inside `<physvol>` before `</physvol>` with matching indentation.
   - **Rotation:** same three cases for `<rotation>` / `<rotationref>` using `unit="deg"` (keeping existing `unit`, e.g. `"rad"`, when updating an inline `<rotation>`).
   - **Formatting:** shortest representation that round-trips cleanly (`format_num`: clean `0` for `|v| < 1e-12`, otherwise trim trailing zeros from `:.12` or full f64 precision).

### 4.3 Division-Cell Guard

Before saving, if any edited placement belongs to a volume whose XML has `<divisionvol>` / `<replicavol>` instead of `<physvol>`, return a clear error explaining that division copies cannot be written back to GDML individually.

## 5. ROOT Edit List & `apply.py`

### 5.1 `.edits.json` Format (`crates/talaia-root/src/edits.rs`)

Saved next to the input (`<stem>.edits.json`, e.g. `geomAtlas.edits.json`):

```json
{
  "format": "talaia-edits",
  "version": 1,
  "source": "geomAtlas.root",
  "edits": [
    {
      "kind": "make_unique",
      "steps": [
        {"mother": "world", "node": "Module_1", "copy": 1}
      ],
      "cloned": [
        {"from": "Module", "to": "Module_u1"}
      ]
    },
    {
      "kind": "move_placement",
      "mother": "Module_u1",
      "node": "Crystal_3",
      "copy": 3,
      "old_matrix": {"r": [1,0,0, 0,1,0, 0,0,1], "t": [0.0, 0.0, 10.0]},
      "new_matrix": {"r": [1,0,0, 0,1,0, 0,0,1], "t": [1.5, 0.0, 10.0]}
    }
  ]
}
```

- Matrices use the same ROOT local-to-mother convention and units (**cm**) as `tools/root-export/export.py` (`r`: 9 row-major entries, `t`: 3 cm entries).
- `old_matrix` is the matrix before the edit (or before the coalesced move), so `apply.py` can verify it matches the `.root` file before modifying.

### 5.2 `tools/root-export/apply.py`

```sh
python3 tools/root-export/apply.py input.root input.edits.json -o output.root [--force]
```

- Loads `input.root` with PyROOT (`TGeoManager::Import`), unlocks geometry if needed.
- Replays `edits` in order:
  - `make_unique`: clones each `TGeoVolume` (`vol.CloneVolume()`), sets its new name, updates the parent node's volume (`node.SetVolume(cloned_vol)`).
  - `move_placement`: finds the daughter node in `mother` matching `(node, copy)`, verifies `old_matrix` matches within tolerance (`1e-4` cm / `1e-5` rot) unless `--force`, and replaces its matrix with a new `TGeoHMatrix` carrying `r` and `t`.
- Calls `geo.Export(output_path)`.

## 6. Viewer Save / Discard UI (`crates/talaia-viewer`)

### 6.1 Edit Log & Dirty State in `Document`

- Store `input_kind: InputKind` (`Gdml` vs `Root`) and `saved_source_path: PathBuf` (the original `.gdml`, `.root`, or `.talaia.json` path) on `Document`.
- Store a structured `geom_edits: Vec<RecordedGeomEdit>` (or derive directly from the active `GeomEdit` entries in `undo_order`) along with `saved_at: Option<usize>` (index in `undo_order` corresponding to the last saved state; becomes `None` if the user undoes past `saved_at` and makes a new edit).
- Also snapshot `saved_g: Arc<Geometry>` at open and after every successful save, so **Discard** can cleanly restore the last saved geometry without ambiguity.
- `Document::unsaved_edit_count(&self) -> usize`: number of `GeomEdit` steps between `saved_at` and current `undo_order.len()` (or total active `GeomEdit`s if `saved_at` was invalidated).

### 6.2 UI Controls

- **Unsaved-edits banner** (top of central panel, shown only when `doc.is_dirty()`):
  - Amber strip: `● N unsaved placement edit(s)`
  - **`Save`** (for GDML: overwrites `doc.path` atomically; for ROOT: writes `<stem>.edits.json` and logs the `apply.py` command in the status bar)
  - **`Save as…`** (file dialog: `.gdml` for GDML, `.edits.json` for ROOT)
  - **`Discard`** (reverts geometry to `saved_g`, clears unsaved edits, refreshes 3D/GPU and slice)
- **`File` menu:**
  - `Save geometry` (`Ctrl+Shift+S`, enabled when dirty)
  - `Save geometry as…` (enabled when a document is open)
  - `Save view` (`Ctrl+S`) / `Save view as…` unchanged.

## 7. Verification Plan

1. **GDML write-back (`crates/talaia-gdml/src/write.rs` tests):**
   - Inline `<position>` / `<rotation>` update preserves comments, `<define>`, indentation, and `cm` / `rad` units; re-reading + building gives the exact target `Affine` (within `1e-10`).
   - `<positionref>` / `<rotationref>` is replaced inline while `<define>` stays byte-for-byte unchanged.
   - Missing `<position>` / `<rotation>` inserts new inline elements cleanly.
   - `MakeUnique` clones `<volume>`s in valid GDML order, updates `<volumeref>`s, and moving the cloned placement moves only that 1 instance after re-reading.
   - Division-cell move returns a clear error.
2. **ROOT write-back (`crates/talaia-root/src/edits.rs` + PyROOT round-trip):**
   - Unit tests for `.edits.json` serialization, coalescing, and matrix cm conversion.
   - End-to-end PyROOT test (using SALOME's `thisroot.sh` on a small `.root` file like `rootgeom.root`): apply `make_unique` + `move_placement` with `tools/root-export/apply.py`, re-export with `export.py`, and verify the new `.root` file has the moved transform and cloned volume.
3. **Viewer (`crates/talaia-viewer/tests/app.rs`):**
   - Headless `egui_kittest` test: open a temporary copy of `ellipsoids.gdml`, move a placement, verify dirty banner appears, save, verify dirty clears and the saved `.gdml` file re-reads with the new transform; make another edit, click Discard, verify transform reverts.
4. **Clippy & full workspace tests.**
