// First hits of rays in a talaia geometry, in f32 (after llevant-gpu's shader;
// docs/superpowers/specs/2026-11-23-gpu-port-design.md).
//
// A path is a list of levels: level 0 is the world volume, level l > 0 the
// volume entered through entry `lv_entry[l]` of level l - 1's volume (a
// daughter with its chain of placements, assemblies opened). Per ray: locate
// the start through the levels (octree leaf or BVH: an ONLY daughter holding
// the point, else the first MANY one); while the path is hidden, step just
// past the nearest event (where a level's volume can first be left, where a
// daughter of the deepest volume can first be entered) and locate again from
// the highest level the step changed. Levels above keep their entry and their
// cached exit; the ray in a level's frame is recomputed from the world ray
// along the path when needed (approach B: per-level state stays small).
//
// The shader is the files of `shader/` joined in order (`SHADER` in
// `pack.rs`); `{{NAME}}` placeholders are filled in there from the geometry.

const MAXL: u32 = {{MAXL}}u;
const CODE_STACK: u32 = {{CODE_STACK}}u;
const BVH_STACK: u32 = {{BVH_STACK}}u;

// Program words walked by the current ray, against `P.max_work`.
var<private> g_work: u32;

const NONE: u32 = 0xffffffffu;
const NODE: u32 = 0x80000000u;
const OR: u32 = 0x40000000u;
const POS: u32 = 0x40000000u;
const MASK: u32 = 0x3fffffffu;
const BIG: f32 = 1e30;

// Per level, cached exits (false: every step locates from the world and
// finds every exit again; approach C, for A/B runs).
override CACHE_EXITS: bool = true;
// A daughter's entry where its program can first turn true (`exit_bound`
// on the negated program); false: the first crossing of any of its surfaces.
override ENTRY_BOUND: bool = true;
// A volume's exit where its program can first turn false; false: the first
// crossing of any of its surfaces.
override EXIT_BOUND: bool = true;
// Octree leaves where a level has an octree; false: its BVH everywhere.
override USE_OCTREE: bool = true;
// Between MANY daughters holding a point, the one whose subtree reaches
// deepest (a stand-in for rule 4); false: the first defined (rule 3).
override MANY_DEEPEST: bool = true;
// Leaves the search for the next daughter walks before it takes the rest
// with the level's BVH.
override MAX_LEAVES: u32 = 64u;

// Hit statuses (low byte of word 3 of a hit).
const ST_INSIDE: u32 = 0u;
const ST_PROBLEM: u32 = 2u;
const ST_MISS: u32 = 3u;
const ST_STEPS: u32 = 4u;
const ST_TOO_DEEP: u32 = 5u;
// Internal: the path ends in a hidden stretch.
const ST_HIDDEN: u32 = 6u;

// Record sizes in pool words (see `pack.rs`).
const SOLID_WORDS: u32 = 9u;
const VOLUME_WORDS: u32 = 4u;
const LEVEL_WORDS: u32 = 12u;
const ENTRY_WORDS: u32 = 24u;
const BVH_NODE_WORDS: u32 = 8u;
const BVH_ITEM_WORDS: u32 = 8u;
// Words per hit (`talaia_gpu::HIT_WORDS`).
const HIT_WORDS: u32 = 8u;

struct Params {
    // Where each part of the pool starts.
    shape_info: u32,
    solids: u32,
    volumes: u32,
    levels: u32,
    entries: u32,
    bvh_nodes: u32,
    bvh_items: u32,
    shapes: u32,
    code: u32,
    grid: u32,
    world: u32,
    n_rays: u32,
    max_steps: u32,
    // Camera mode: regions of `cut` (region r's planes end at cut_end(r)).
    cut_regions: u32,
    eps_abs: f32,
    eps_rel: f32,
    width: u32,
    height: u32,
    // Rays in flight at most (a multiple of 64): the size of `states`.
    capacity: u32,
    // Program words a ray walks in one slice before it pauses; u32 max: no
    // pause.
    slice_work: u32,
    // Camera mode: blocks of 8 × 8 pixels in the job (see `ctl`).
    n_blocks: u32,
    tail_work: u32,
    // Program words a ray may walk before it gives up like after
    // `max_steps`.
    max_work: u32,
    // Where the flags start in `vis` (see visibility.wgsl).
    vis_flags: u32,
    // Where each ray's ghost record (`write_ghost`) goes in `hits`, after the
    // hits; NONE: no ghosts, nothing written.
    ghost_out: u32,
    _pad0: u32,
    _pad1: u32,
    _pad2: u32,
    // The world's box (an assembly world has no solid).
    world_lo: vec4<f32>,
    world_hi: vec4<f32>,
    // Camera mode: eye (w: reach), forward (w: tan of half the vertical field
    // of view), right (w: half the height of an orthographic view, 0 through
    // a pinhole) and up unit vectors.
    eye: vec4<f32>,
    fwd: vec4<f32>,
    right: vec4<f32>,
    up: vec4<f32>,
    // The cut (`talaia::Cutaway`): planes region after region, each a unit
    // normal (into the space removed) and, w, the eye's signed distance
    // from the plane; where each region's planes end.
    cut: array<vec4<f32>, 16>,
    cut_ends: array<vec4<u32>, 2>,
}

@group(0) @binding(0) var<uniform> P: Params;
@group(0) @binding(1) var<storage, read> vis: array<u32>;
// 8 floats per ray: origin, t_min, direction, t_max.
@group(0) @binding(2) var<storage, read> rays: array<f32>;
// HIT_WORDS per ray (`write_hit`).
@group(0) @binding(3) var<storage, read_write> hits: array<u32>;
// The job's control words (`C_*`; the first three are the next slice's
// indirect dispatch), then per block of 8 × 8 pixels the rays of the camera
// job left in it, then the blocks in the order traced (x | y << 16).
@group(0) @binding(4) var<storage, read_write> ctl: array<atomic<u32>>;
// Paused rays: `capacity` states of STATE_WORDS words.
@group(0) @binding(5) var<storage, read_write> states: array<u32>;
// The geometry: one pool of words split into bindings of 2^POOL_SHIFT words,
// so that no binding exceeds the device's limit.
{{POOL_BINDINGS}}
fn word(i: u32) -> u32 {
{{POOL_BODY}}
}

// Per level of the current path (approach B): the entry taken into it (NONE
// for the world), where its volume can first be left (or a daughter that
// would win over it entered, for a MANY entry), the surface crossed there
// with the frame it is in, and that crossing's estimated f32 error.
var<private> lv_entry: array<u32, MAXL>;
var<private> lv_exit: array<f32, MAXL>;
var<private> lv_exit_surf: array<u32, MAXL>;
// The frame of `lv_exit_surf[l]`: level l's (NONE) or that of an entry of
// level l - 1 (a daughter that wins over a MANY entry).
var<private> lv_exit_frame: array<u32, MAXL>;
var<private> lv_exit_err: array<f32, MAXL>;
var<private> g_tmax: f32;
// The world ray.
var<private> g_o: vec3<f32>;
var<private> g_d: vec3<f32>;
// Estimated f32 error of the last crossing a `*_next` function accepted.
var<private> g_root_err: f32;
// The ghost boundaries crossed so far (`talaia::Ghost`): count, first
// ghost volume, t (in o0-shifted ray coordinates) and normal, and the
// innermost ghost volume of the previous step.
var<private> g_ghosts: u32;
var<private> g_ghost_vol: u32;
var<private> g_ghost_t: f32;
var<private> g_ghost_n: vec3<f32>;
var<private> g_ghost_in: u32;
// Box of the octree leaf the last `grid_leaf` found.
var<private> g_llo: vec3<f32>;
var<private> g_lhi: vec3<f32>;

// Per open program node: where it ends, with `STACK_OR` set for an OR.
var<private> cstack_end: array<u32, CODE_STACK>;
const STACK_OR: u32 = 0x80000000u;
// `exit_bound`'s per open node: until where it is surely true from the
// ray's start (`NOT_SURE`: not surely true); the surface crossed there goes
// in `sstack`.
var<private> cstack_bound: array<f32, CODE_STACK>;
var<private> sstack: array<u32, CODE_STACK>;
// And its estimated f32 error (`g_root_err` when found).
var<private> estack: array<f32, CODE_STACK>;
const NOT_SURE: f32 = -1e30;
// BVH nodes to visit.
var<private> bstack: array<u32, BVH_STACK>;

fn cw(i: u32) -> u32 {
    return word(P.code + i);
}

fn gw(i: u32) -> u32 {
    return word(P.grid + i);
}

fn sf(i: u32) -> f32 {
    return bitcast<f32>(word(P.shapes + i));
}

fn mf(i: u32) -> f32 {
    return bitcast<f32>(word(i));
}

fn mv3(i: u32) -> vec3<f32> {
    return vec3<f32>(mf(i), mf(i + 1u), mf(i + 2u));
}

fn sv3(i: u32) -> vec3<f32> {
    return vec3<f32>(sf(i), sf(i + 1u), sf(i + 2u));
}

fn in_box(lo: vec3<f32>, hi: vec3<f32>, p: vec3<f32>) -> bool {
    return all(p >= lo) && all(p <= hi);
}

// 1/d with zero components replaced by a huge value of either sign, so slab
// tests never produce NaN.
fn safe_inv(d: vec3<f32>) -> vec3<f32> {
    return select(1.0 / d, vec3<f32>(BIG), d == vec3<f32>(0.0));
}

// Range of t in [a, b] where `o + t·d` is inside the box (empty: x > y).
fn ray_box(lo: vec3<f32>, hi: vec3<f32>, o: vec3<f32>, inv: vec3<f32>, a: f32, b: f32) -> vec2<f32> {
    let t1 = (lo - o) * inv;
    let t2 = (hi - o) * inv;
    let tn = min(t1, t2);
    let tf = max(t1, t2);
    return vec2<f32>(max(a, max(tn.x, max(tn.y, tn.z))), min(b, min(tf.x, min(tf.y, tf.z))));
}

fn eps_at(t: f32) -> f32 {
    return P.eps_abs + P.eps_rel * abs(t);
}

// ---- records ---------------------------------------------------------------

fn solid_base(s: u32) -> u32 {
    return P.solids + SOLID_WORDS * s;
}

fn solid_unsupported(s: u32) -> bool {
    return (word(solid_base(s) + 8u) & 1u) != 0u;
}

fn volume_base(v: u32) -> u32 {
    return P.volumes + VOLUME_WORDS * v;
}

fn volume_solid(v: u32) -> u32 {
    return word(volume_base(v));
}

fn volume_level(v: u32) -> u32 {
    return word(volume_base(v) + 2u);
}

fn level_base(l: u32) -> u32 {
    return P.levels + LEVEL_WORDS * l;
}

fn entry_base(e: u32) -> u32 {
    return P.entries + ENTRY_WORDS * e;
}

fn entry_solid(e: u32) -> u32 {
    return word(entry_base(e) + 6u);
}

fn entry_volume(e: u32) -> u32 {
    return word(entry_base(e) + 7u);
}

fn entry_many(e: u32) -> bool {
    return (word(entry_base(e) + 8u) & 1u) != 0u;
}

fn entry_chain_len(e: u32) -> u32 {
    return word(entry_base(e) + 8u) >> 1u;
}

// MANY entry `e` wins over MANY entry `f` of the same level where both hold a
// point: the one whose subtree reaches deepest (rank packed by `many_ranks`),
// the first defined on a tie; without MANY_DEEPEST, the first defined (rule 3).
fn many_wins(e: u32, f: u32) -> bool {
    if MANY_DEEPEST {
        return word(entry_base(e) + 22u) < word(entry_base(f) + 22u);
    }
    return e < f;
}

// The entry's map from its level's frame to its solid's, as a matrix whose
// rows are those of the map's linear part, and its displacement.
fn entry_lin(e: u32) -> mat3x3<f32> {
    let b = entry_base(e) + 10u;
    return transpose(mat3x3<f32>(mv3(b), mv3(b + 3u), mv3(b + 6u)));
}

fn entry_disp(e: u32) -> vec3<f32> {
    return mv3(entry_base(e) + 19u);
}

// The volume of level `l` of the path.
fn level_volume(l: u32) -> u32 {
    if l == 0u {
        return P.world;
    }
    return entry_volume(lv_entry[l]);
}

// Placements from the world down to level `l`'s volume.
fn path_len(l: u32) -> u32 {
    var n = 0u;
    for (var k = 1u; k <= l; k++) {
        n += entry_chain_len(lv_entry[k]);
    }
    return n;
}

// The ray in level `l`'s frame (`o + t·d`, the same `t` as the world ray's:
// maps are affine), recomputed from the world ray along the path.
struct Ray {
    o: vec3<f32>,
    d: vec3<f32>,
}

fn into_entry(r: Ray, e: u32) -> Ray {
    let m = entry_lin(e);
    return Ray(m * r.o + entry_disp(e), m * r.d);
}

fn frame_ray(l: u32) -> Ray {
    var r = Ray(g_o, g_d);
    for (var k = 1u; k <= l; k++) {
        r = into_entry(r, lv_entry[k]);
    }
    return r;
}
