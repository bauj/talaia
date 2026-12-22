# Viewer Ruler Design

## Intent

Add a **Ruler** tool to `talaia-viewer` to measure exact distances and material/volume layers along a line, matching `llevant`'s ruler adapted to Talaia's volumes, `mm` units, and GDML/ROOT air/vacuum mothers.

## Approaches Considered

1. **Floating Ruler window + exact CPU `Geometry::trace` on a `Latest` worker (chosen):**
   Matches `llevant` (`ruler.rs`, `panels/ruler.rs`). Keeps the Find / Materials / Problems sidebar visible while measuring, keeps UI thread free of geometry work, and reuses `pixel_hits` normals in 3D plus local plane probing in the slice.
2. **4th sidebar tab ("Ruler"):**
   Rejected because switching tabs hides Find / Materials / Problems while measuring across volumes.
3. **3D-only "Through the layers" (no slice boundary normal):**
   Rejected because probing short rays in the slice plane around the clicked point is small (~30 lines) and gives parity with `llevant` ("click a face, or near a boundary in the slice").

## Design

### Tool & Controls
- **Tool enum (`Tool::{Select, Ruler}`)** in `Document`, toggled at the left of the top tool row (`Select` | `Ruler`), shortcut **`M`** for Ruler, **`Esc`** returns to Select (or cancels a pending first point).
- Left-click / left-drag in 3D and Slice belongs to the active tool. Middle/right navigation and 3D cut/slice handles keep working in both tools.
- Navigation state: not undoable and not saved in the scene.

### Measurement Modes (`RulerMode`)
- **`TwoPoints`:** Click start point `A`, then click end point `B` — or press, drag, and release — in either the 3D view (hit point via `pixel_hits`, or ray-plane fallback if background) or the 2D slice (point on the slice plane). A live preview line is drawn from `A` to the hovered point while placing `B`.
- **`Layers` ("Through the layers"):**
  - **In 3D:** Click a visible face; uses the exact hit point and outward unit normal from `pixel_hits` (`normal`), shoots along `-normal` across the geometry's bounding diagonal.
  - **In Slice:** Click near a boundary; traces short rays in 8 directions within the slice plane (radius ~12 screen points in mm) to find the nearest boundary crossing and its exact 3D surface normal, directed away from the clicked side (or into the solid if clicked from outside/gas).
  - **Stopping rule:** Skip any initial sliver/air/outside stretch, then stop at the first stretch that is `Outside` or an air/vacuum/gas material (same `is_gas` classification used by the `Air/Gas` toggle) after crossing at least one solid stretch.

### Exact Engine Query (`ruler.rs`)
- Runs `Geometry::trace(&[line], depth)` at the active `Level` (`compiled_hiding.depth()`) on a `Latest` background worker.
- Merges adjacent segments with the same `(volume, status)` (splits on internal surfaces become one stretch).
- Produces `Ruler { a, b, mode, stretches }` where each `Stretch` stores `from`, `to` (mm), `volume: Option<u32>`, `material: Option<u32>`, `status: Status`.
- `Ruler::csv(&Geometry)` outputs `volume,material,from_mm,to_mm,length_mm`.

### Overlays
- **3D view:** Line from `a` to `b` (dark halo + bright cyan/teal stroke), endpoint circles, and short perpendicular ticks at each interior boundary `r.at(s.to)`. Also draws the pending point `a` and live preview line while measuring.
- **2D slice:** Projects `a`, `b`, and boundary ticks onto the slice plane; draws at full alpha when on-plane and faded when off-plane, plus the pending point and live preview line.

### Floating Ruler Window
- Open whenever `tool == Tool::Ruler` or `doc.ruler.is_some()`.
- Mode selector: `Two points` | `Through the layers`.
- Summary: total length (`{:.3} mm`) and start coordinates `from (x, y, z)`.
- Actions: `Copy (CSV)` and `Clear`.
- Scrollable 4-column table: `volume`, `material`, `from`, `length` (mm). Clicking a volume selects it (`Rule::Volumes`). Problem/non-inside stretches show their status (`overlap`, `outside`, `on surface`, `unsupported`, `too deep`).
