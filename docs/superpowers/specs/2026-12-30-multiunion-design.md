# Design: GDML `multiUnion` solid (engine, reader, editing, write-back)

## Intent & scope
Add full support for GDML's `<multiUnion>` solid (Geant4 `G4MultiUnion`: a union of *N* positioned/rotated constituent solids) across the whole stack:
- **Core engine (`talaia`):** first-class `Solid::MultiUnion`, lowered to a flat `Expr::Or` (1 level of bytecode stack depth; works on CPU and GPU with zero shader changes), plus hull, bbox, check edges, live drafts (`relower_solid`), and saved format compatibility.
- **GDML reader & builder (`talaia-gdml`):** parse `<multiUnion>` and `<multiUnionNode>` following Geant4's exact schema and transform convention.
- **GDML write-back (`talaia-gdml`):** lossless byte-span patching of each `<multiUnionNode>`'s `<position>`/`<rotation>` (and `*ref` replacement) using the existing `patch_pos_rot_pair` helper.
- **Viewer (`talaia-viewer`):** Inspector node tree, inline transform/primitive editing, 3D operand gizmo + cyan operand box, and atomic undo/redo — reusing the Chunk 3b boolean editing infrastructure.

**Non-goals:**
- Per-solid BVH inside `MultiUnion` (flat `Expr::Or` is sufficient for typical sizes; a per-solid BVH can be added behind `Solid::MultiUnion` later if huge unions appear).
- Structural edits (adding, removing, or reordering `<multiUnionNode>` children).
- ROOT import/export (ROOT's `TGDMLParse` / `TGeo` has no native `multiUnion` solid; `talaia-root` leaves `Solid::MultiUnion` unsupported in `edits.rs`).

## Approaches considered
1. **Approach A (chosen): First-class `Solid::MultiUnion(Vec<(u32, Affine)>)` lowered to flat `Expr::Or`.**
   - Preserves the 1-to-1 structure of `<multiUnionNode>` for Inspector display and lossless GDML write-back, keeps bytecode depth at 1, and requires zero GPU shader changes.
   - Trade-off: touches ~12 files where `Solid` is matched.
2. **Approach B (rejected): Desugar `<multiUnion>` into a balanced binary tree of `Solid::Boolean { op: Union }` in `talaia-gdml`.**
   - Zero changes to `talaia` core or `talaia-viewer`, but breaks lossless GDML write-back and shows a synthetic nested binary tree in the Inspector.

## Design details

### 1. GDML schema & transform convention (`talaia-gdml`)
Verified against Geant4 `source/persistency/gdml/src/G4GDMLReadSolids.cc` (`MultiUnionRead` lines 832–894, `MultiUnionNodeRead` lines 747–829):
- `<multiUnion name="...">` contains one or more `<multiUnionNode>` children (0 nodes or unknown child tags are errors).
- Each `<multiUnionNode>` has an optional `name` attribute, a required `<solid ref="..."/>`, and optional `<position>`, `<positionref>`, `<rotation>`, `<rotationref>`.
- **Transform convention:** `MultiUnionNodeRead` constructs `G4Transform3D(GetRotationMatrix(rotation), position)` — identical to `BooleanRead` (`p = R·q + pos`, not inverted). In `talaia-gdml`, each node uses `convention::operand_transform(pos, rot)`.
- Model: `Shape::MultiUnion(Vec<MultiUnionNode>)` where `MultiUnionNode { name: String, solid: usize, placement: Placement }`.
- `division.rs`: `shape_kind` returns `"multiUnion"`.
- `reader.rs`: `solid_deps` returns all node solid indices.

### 2. Core engine (`talaia`)
- `Solid::MultiUnion(Vec<(u32, Affine)>)` added to `talaia::solid::Solid` (`kind_name()` → `"MultiUnion"`).
- `saved::FORMAT_VERSION` bumped `5 → 6` (since `Solid` is serialized in `SolidInfo`).
- `Builder::lower`: maps each `(child, t)` via `earlier(child)` + `moved(e, t)`, combines into `Expr::Or(kids)`, and unions transformed bboxes `bb.transformed(&t.inverse())`.
- `Builder::hull`: combines all node hulls via `Hull::with` (returns `None` if any node lacks a hull).
- `Builder::edges`: concatenates `edges::moved(&solids[child].edges, t)` for all nodes.
- `Builder::bbox` (unsupported fallback): unions transformed bboxes of defined children (or `Aabb::INFINITE` if empty/missing).
- `Geometry::solid_users` and `draft::relower_solid` / `draft::solid_affected`: propagate through all `(child, t)` entries just like `Solid::Boolean`.
- `face_drag.rs` and `check/local.rs`: `Solid::MultiUnion` is composite (not a single primitive), so direct face drag and primitive parameter-shrinking return `None` / no-op (individual primitive child operands remain editable via Inspector/gizmo).

### 3. GDML write-back (`talaia-gdml/src/write.rs`)
- In `patch_solid`, match `Solid::MultiUnion(nodes)`:
  - Collect `<multiUnionNode>` children of the `<multiUnion>` element and check count matches `nodes.len()`.
  - For each `(node_el, (_, t))`, call `patch_pos_rot_pair` with `("position", "positionref", "rotation", "rotationref")`, `t.local_to_parent_origin()`, and `t.to_boolean_euler_deg()`, inserting any new `<position>`/`<rotation>` tags before `</multiUnionNode>`.

### 4. Viewer editing (`talaia-viewer`)
- `OperandSide` gains `Node(usize)` alongside `Left` and `Right`.
- `inspector.rs`:
  - Show a flat tree of `MultiUnion` nodes (`Node 0: <solid>`, `Node 1: <solid>`, …), recursing into nested booleans/multiUnions.
  - Clicking a node selects `OperandTarget { root_solid, bool_solid, side: OperandSide::Node(i), operand_solid }`, showing its inline translation/rotation editor (using `to_boolean_euler_deg` / `with_boolean_euler_deg`) and, if the node is a primitive, its parameter editor.
- `edit.rs`:
  - `operand_world_transform`, `operand_gizmo_update`, and `apply_operand_transform` handle `Solid::MultiUnion(nodes)` + `OperandSide::Node(i)` identically to `Solid::Boolean`.
- `pick.rs`:
  - `solid_contains_face` traverses all children of `Solid::MultiUnion`.

## Verification
- **Engine (`talaia`):** unit tests for `Solid::MultiUnion` (locate, trace, bbox, edges/overlap check, live `SolidDraft` + revert, and incremental rebuild byte identity).
- **GDML (`talaia-gdml`):** reader + convention test (verifying `MultiUnion` with rotated/translated nodes matches an equivalent chained `<union>` point-for-point), plus lossless GDML write-back round-trip test.
- **GPU (`talaia-gpu`):** verify `MultiUnion` renders identically on GPU vs CPU (if GPU tests run) — and existing `SolidPatch` handles it transparently.
- **Viewer (`talaia-viewer`):** headless `egui_kittest` test selecting a `MultiUnion` node, editing its transform, saving, and undoing.
