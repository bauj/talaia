# GPU port (milestone 5, task #515): design

2026-11-23. Approved approach: B (compact per-level state), BVH and octree levels.

## Intent

Talaia's 3D view is traced on the CPU: ATLAS (geomAtlas.root) at 1920 × 1080 takes
2.3–2.7 s on 12 threads. An interactive view (milestone 6, the egui viewer) needs about
1.2·10⁸ rays a second, two orders of magnitude more. As in llevant (decision 0001), a
second evaluator of the same compiled geometry runs on the GPU in f32: fast,
approximate, and it only draws. The CPU stays the exact reference and tests it ray by
ray.

This step delivers the GPU renderer itself and `talaia render --backend gpu`. The viewer,
its previews and reprojection come in milestone 6 and reuse this crate.

## Goals

- A crate `talaia-gpu` (wgpu 30, one WGSL shader) that traces first hits of a camera or
  of explicit rays, with the same `Visibility` (per volume, per placement, the level
  shown) and cutaways as the CPU, and returns hits that `talaia-render` shades into the
  same PNG pipeline (flat and realistic colours).
- `talaia render --backend cpu|gpu|auto`, **default `cpu`** (decided 2026-11-23, user).
  `auto` picks the GPU on a hardware adapter, else the CPU. The viewer will default to
  `auto` (milestone 6).
- Agreement with the CPU, ray by ray, on random scenes and on ATLAS, measured and held by
  tests.
- ATLAS timings on the RX 580, taken back to back after a warm-up (llevant decision
  0015).

## When this step is done

Decided 2026-11-24 (user): **measure first.** The step is done when the GPU agrees with
the CPU (the random-scene tests and the ATLAS check below) and ATLAS timings on the RX 580
are measured and recorded. There is no speed target for this step.

design.md milestone 5 also names a **stackless BVH** and **inlining** (childless volumes
folded into their mother, to cut levels). They become follow-up tasks, built only if the
measurements show the BVH stack or the depth costing time; design.md §12 is updated to say
so. This step uses a BVH stack per ray, sized exactly per geometry as in llevant.

## Non-goals (this step)

- The viewer, previews sized by latency, reprojection, drafts patched in place, the
  problems overlay (milestones 6–7). The crate's job API (sliced, cancellable) is built
  so they can be added without reshaping it.
- MANY rule 4 (deepest wins) on the GPU: rules 1–2, then the MANY daughter whose
  subtree reaches deepest (design.md §6, changed 2026-11-24).
- Detecting overlaps, or seeing unsupported solids beyond their boxes: the GPU takes the
  first candidate (§6 "Overlaps in views").
- Octree residual programs (the CPU has none either), neighbour lists, ghosts.

## Anti-goals

- A GPU image ever used as a reference, or a plain `talaia render` becoming approximate.
- Per-instance tables (ATLAS has 29·10⁶ instances): visibility and colours are per
  volume, per placement or per material only.
- A GPU render that silently draws a different visibility than asked. A rule or a depth
  the GPU cannot express makes `auto` trace on the CPU with a notice, and `gpu` fail with
  a message saying why.

## Constraints

- f32 on the GPU; f64 everywhere on the CPU, including the export's composition of
  transforms.
- Ported code follows llevant's (LGPL-2.1-or-later, relicensing agreed). Read each llevant
  decision named below again before porting the code it governs: 0001, 0005, 0013, 0014,
  0015.
- The GPU reads only an export of `Geometry` (`talaia::export`), never GDML or ROOT.
- Tests must pass with no adapter (GPU tests skip) and on llvmpipe (Mesa's software
  Vulkan, present on this machine and on CI runners).
- Every private word in the shader is held for every ray of a dispatch: keep private
  state small and measure it.

## Approaches considered

All three share the export, the packing, sliced dispatches and the checks. They differ in
what a ray keeps for each level of its path.

- **A. llevant's layout as is.** Per level: the ray moved into that level's frame
  (origin and direction), the placement entry, the cached exit and its surface: ~13
  words a level, ~210 words a ray at 16 levels. A near line-by-line port, but llevant
  already found 240 words at 8 levels too much (0015).
- **B. Compact state (chosen).** Per level: the entry taken, the cached exit and its
  surface (3–4 words; ~60 words at 16 levels). A ray's origin and direction in a level's
  frame are recomputed from the world ray along the path when needed (one affine map per
  level, ~30 flops). Rounding is no worse: each frame comes straight from the world ray.
- **C. No per-level cache.** Only the path; every step locates from the world down and
  recomputes every exit. Smallest state, most work.

Chosen: **B** (user, 2026-11-23), because it is what design.md §9 asks and avoids A's
known cost. **C is kept as an override constant** of B (`CACHE_EXITS = false`) so that the
A/B bench measures the state/work trade on real hardware.

## The export (`talaia::export`, in the engine crate)

Flat arrays, f64 as compiled, versioned (`EXPORT_VERSION`), built from `Geometry` and its
`Search`:

- **Shapes** (Plane, Quadric, Cone, Torus, as in llevant: `surfaces.wgsl` ports as is)
  and **programs** (`Geometry::code`, the same u32 words).
- **Solids:** program range, box, unsupported flag.
- **Volumes:** kind (solid or assembly), solid, material, level index
  (`Search::of_volume`), name hash for colours.
- **Levels** (one per `Search` level, shared by volumes with the same daughters):
  - entries (each a daughter solid reached through a chain of placements, assemblies
    opened): the solid, the MANY flag, the **composed** level → solid transform of the
    chain (in f64, then f32), the volume at the chain's end, and the chain's last
    placement (for the hit's identity), in definition order;
  - BVH nodes and items over entry boxes, the `always` list;
  - the octree (root box, nodes, items) where the level has one.
- **Transforms** are affine (`Rigid`, `Reflection`, `General`). The ray parameter `t` is
  unchanged by an affine map of the ray, so directions are mapped, not normalised.
  Normals use the inverse transpose.
- **Depth:** the geometry's levels (ATLAS 12), which size the shader's per-level arrays
  (see "Depth" under "Visibility on the GPU").

Recentring for f32 (llevant `pack::recentre`) applies per shape about the box of the
solids that use it. Shapes already live in their solid's frame, so the large ATLAS
offsets are in the transforms, composed in f64.

## How a ray is traced

Words used below: a **level** is one step down the path from the world; the ray at a
level is in a volume's own material unless it is in one of that volume's daughters,
whose **entries** the level lists.

1. **Locate** at `t` from level `k` down: at each level, recompute the ray in the level's
   frame from the world ray along the path (B), then search candidates (octree leaf, or
   BVH, plus `always`) for the entry whose program holds the point. An ONLY entry wins
   at once; otherwise the MANY one ranked first (deepest subtree, then definition order;
   design.md §6) wins. Rule 1 holds because a level is only searched inside its mother.
2. **Next event** at the deepest level `L` (the ray in volume V's own material): the
   earliest of
   - V's **exit bound**: where V's program can first turn false (llevant `exit_bound`,
     0014), cached per level for the levels above;
   - for each candidate entry whose box the ray passes before the best so far, its
     **entry bound**: where its program can first turn true. This is `exit_bound` on the
     negated program (De Morgan: a false leaf stays false to its next crossing; an OR of
     false children until the first of theirs; an AND until the last of its false
     children). Never past the true entry, so no daughter is skipped.
   - When the path's entry at some level is MANY, that level's exit also takes the entry
     bounds of the siblings that would win over it (ONLY ones, and MANY ones ranked before
     it), so the rules hold along the ray, not only at located points.
3. **Step** just past the earliest event (llevant's step: `eps / |cos θ|`, capped, with
   `eps = 1e-3 mm + 1e-6 t`, at least 4× the root's own f32 error; camera rays count t
   from 1 mm before they enter the world's box, not from the eye, so that thin walls seen
   from far are not stepped through, 2026-11-24), and locate again from
   the highest level whose event it was. Levels above keep their entry and cached exit.
4. **Stop** at the first visible stretch: the hit is the event's `t`, with the surface
   crossed and its normal in the world frame, facing the ray. Also stop on an
   unsupported solid (problem status), `TooDeep`, leaving the world (miss), or after
   `max_steps` or `max_work` program words (llevant's give-up, drawn grey).

The world: a volume's exit is its solid's exit bound; a world assembly has no solid, so
its exit is the end of `Geometry::world_span`.

**Octree levels:** candidates come from the leaf holding the point. The entry-bound
search walks the leaves along the ray (llevant's leaf walk without residuals, up to
`MAX_LEAVES`, then the whole level's BVH for the rest). Every level also has its BVH, so
`USE_OCTREE = false` is an override for A/B runs.

**Hidden space** (after llevant `Model::skip`): with each visibility the CPU works out,
per entry, whether it is worth entering (its volume is drawn, or something worth
entering lies below it), from volumes and placements only, not instances. Entries not
worth entering are left out of the entry-bound search, so a ray passes through hidden
daughters without stepping into them. An octree node bit (set where a leaf below holds an
entry worth entering) lets the leaf walk skip empty stretches. Measured against off
(`USE_SKIP`).

**Cutaways:** llevant's `camera.wgsl` cut (`Cutaway::kept`, the same type in Talaia), up to
8 regions of 16 planes, the eye's distances from planes worked out in f64.

**The level shown** (`Visibility::level`): locate stops at that level, and a volume there
is drawn solid whatever its material, as on the CPU.

## Visibility on the GPU

Uploaded per job, as in llevant (a job binds the visibility current when it is made):
a bit per volume (own material drawn), a bit per placement (hidden by a `pv` rule), the
per-entry "worth entering" bits, the octree node bits, the level, and whether problems
show. Material and volume rules fold into the volume bits on the CPU.

**Isolation and `in` rules run on the GPU** (decided 2026-11-24, user). `--isolate X` is
the rule `in X` (X's instances and all below them), and `--hide "in lv X"` likewise. When
X itself depends only on volumes and placements:

- a bit per placement says "entering this placement enters X";
- each ray keeps one bit per level, "the path is inside X here", set from that bit as it
  descends (B's per-level state grows by one bit, packed into an existing word);
- what is drawn then depends on that bit as well as the volume bit, and "worth entering"
  is computed for both states (inside X, not yet inside X), so hidden-space skipping still
  works in isolated views.

Built 2026-11-24 (`GpuVisibility::with_rules`, taking the `--hide` and `--isolate`
rules themselves): the rules' states are walked from the world down, once per level,
depth and state, not per instance. They are accepted when they take at most two values,
the world's and one that holds below once reached; each entry then gets "entering it
enters X" and "its instance is drawn" outside and inside X. Anything else (a `path`
rule, two different `in` rules) is refused, and `auto` falls back to the CPU. The level
shown draws a volume only when the rules show its instance (two more bit arrays, as on
the CPU). A subtree holding an unsupported solid is worth entering when problems show.
Checked: random scenes isolated, with `in` hidden, and isolated at level 1, every ray
the same; ATLAS isolated (`lv INNE`, `lv MUC1`) and `--hide "in lv MUC1"`, 0 ordinary
pixels differ. Isolated ATLAS frames take 0.14–0.23 s against 0.6–0.7 s on the CPU (12
threads), against 0.033 s for the whole view: a few rays take hundreds of steps through
the hidden inner detector (to look at with the timings).

`problems_of` is ignored on the GPU, as in llevant: the GPU detects no overlaps, and an
unsupported solid shows as a problem wherever it is met. Only a rule that needs more than
volumes and placements (none exists today) would fall back as the anti-goals say.

**Depth** (builder check, my call): the per-level arrays are sized to the geometry's own
depth (`MAXL = levels + 1`, llevant decision 0015), up to a hard limit `MAX_LEVELS = 32`.
The test geometries reach 12 (ATLAS, ALICE); the next deepest are 8 (geomAlice_itsv) and
7 (geomBrahms). A deeper geometry makes `auto` trace on the CPU with a notice and `gpu`
fail with a message, never draw `TooDeep` stripes where the CPU draws volumes.

## The crate (`talaia-gpu`), after `llevant-gpu`

- `device`: adapter and device choice (design.md §7.2: hardware before software,
  discrete before integrated, Vulkan or Metal before D3D12; WARP refused unless named),
  reading buffers back, out-of-memory as an error so callers fall back to the CPU.
- `pack`: the export into one pool of words split into bindings of the device's limit,
  uploaded in pieces (llevant's streaming).
- `visibility`: the per-job visibility buffer.
- `job`: parameters, sliced jobs (decision 0005: blocks of 8 × 8 rays, at most
  `slice_work` words a slice, paused state in a lane slot, indirect dispatches, next
  block taken by finished workgroups), camera jobs and explicit rays, `render_seconds`
  for back-to-back timing (0015), cancellation of stale jobs (0013) kept in the API.
- `hits`: per ray `t`, status, the hit's entry (its last placement), its volume, its
  depth, the surface and normal. Optionally (tests, picks) the full path, written to a
  second buffer only when asked.
- Shaders: `prelude`, `camera`, `surfaces` (as is), `programs` (program evaluation,
  `exit_bound`, the entry bound), `levels` (BVH and octree search, leaf walk),
  `tracking` (rewritten for the descent above), `visibility`.

Override constants for A/B runs: `CACHE_EXITS` (B against C), `ENTRY_BOUND` (against the
first crossing of any candidate surface), `USE_OCTREE`, `USE_SKIP`, `EXIT_BOUND`.

## Decoding and drawing

`talaia-gpu` decodes a frame into a `talaia::hit::Hits` the renderer already shades. Its
labels are interned per distinct (status, volume, depth, last placement), which is all
colouring needs (volume and material names, depth). Full paths come only with the path
buffer. `talaia-render`'s `render_rgb` then draws GPU and CPU frames the same way, so a
GPU PNG differs from a CPU one only where the hits differ. If the label type needs a
narrower form for GPU hits, that is the builder's call; the shading code must not need
paths.

## The command

- `talaia render … --backend cpu|gpu|auto` (default `cpu`). The report line says which
  backend traced, the adapter's name and the time.
- `auto`: the GPU on a hardware adapter, else the CPU; also the CPU, with a notice, when
  the geometry is deeper than `MAX_LEVELS`, a rule cannot be expressed, or the upload
  runs out of GPU memory.
- `gpu`: the GPU even on a software adapter (llvmpipe); an error, not a fallback, when
  the visibility cannot be expressed.
- design.md §7.2 and §7.3 are made to agree (they disagree today on the default), and
  §9 "GPU" and milestone 5 updated with what was built and measured.

## Testing

- **GPU against CPU** (`talaia-gpu/tests/vs_cpu.rs`, after llevant's): random scenes from
  `talaia::testkit` (nesting, mirrors, general transforms, assemblies, MANY, unsupported
  solids, octree levels forced with `GridMode::Always`), every solid kind, cutaways, the
  level shown, hidden volumes and placements, isolation and `in` hiding. Per ray: same status, same last placement and depth, `t`
  within a step, normal within a small angle. Rays whose CPU trace meets an overlap, or
  MANY rule 4 deciding against the first placement, are left out and counted. Thresholds
  as llevant's (99.5 % of rays, normals on 99.5 % of those), set from first measurements.
  Skipped without an adapter; run on llvmpipe here.
- **ATLAS agreement:** an example (`gpu_check`, after llevant's `llevant-bench
  gpu-check`): 150 × 150 rays per view, several views and visibilities (whole, quarter
  cut `--wedge 0,0,0,0,0,1,180,270`, isolated volumes, the GDML), counts of same hits,
  misses, normals off, rays excluded.
- **Override constants** each have a test that the result is the same with them off.
- **Timing** (`gpu_time`, after llevant's): 1920 × 1080, back to back after a 5 s warm-up,
  median of rounds, the variants of the override constants in one process; ATLAS whole,
  cut and the GDML, against the CPU's same-session times (12 threads). Results in MCP
  note "render-results".

## Left to the builder

Word layouts and record sizes, stack sizes (sized per geometry as in llevant, exact, not
rounded), how the shader is split into functions, the hit record's exact fields, the
`Hits` label form for GPU frames, `slice_work`/`max_work` defaults (start from llevant's),
and the order of the work, provided the GPU-against-CPU test on random scenes exists
before the ATLAS timings are taken.
