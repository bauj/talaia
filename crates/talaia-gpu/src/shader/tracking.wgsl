// ---- tracking ----------------------------------------------------------------

struct Located {
    status: u32,
    // Levels on the path: the point is in level `depth - 1`'s volume's own
    // material (0: outside the world).
    depth: u32,
}

// Whether the path is inside X at level `l`.
fn inside_x(l: u32) -> bool {
    return l > 0u && (lv_entry[l] & IN_X) != 0u;
}

fn entry_at(l: u32) -> u32 {
    return lv_entry[l] & ~IN_X;
}

// The status of the point in level `l`'s volume's own material.
fn own_status(l: u32, plen: u32) -> u32 {
    if l == 0u {
        // The world's own material is never drawn.
        return ST_HIDDEN;
    }
    let e = entry_at(l);
    if entry_ghost(e) {
        // A ghost volume is never solid; rays pass through it.
        return ST_HIDDEN;
    }
    let shown = level_shown();
    if shown != NONE && plen == shown + 1u {
        // At the level shown a volume is drawn whatever its material, when the
        // rules show its instance.
        if entry_shown(e, inside_x(l)) {
            return ST_INSIDE;
        }
        return ST_HIDDEN;
    }
    if entry_drawn(e, inside_x(l)) {
        return ST_INSIDE;
    }
    return ST_HIDDEN;
}

// Innermost ghost volume on levels 1 .. depth, or NONE.
fn innermost_ghost(depth: u32) -> u32 {
    for (var l = depth; l > 1u; l--) {
        let e = entry_at(l - 1u);
        if entry_ghost(e) {
            return entry_volume(e);
        }
    }
    return NONE;
}

fn reset_ghosts() {
    g_ghosts = 0u;
    g_ghost_vol = NONE;
    g_ghost_t = BIG;
    g_ghost_n = vec3<f32>(0.0);
    g_ghost_in = NONE;
}

// Write the ray's ghost record: count, volume, t (+ t_offset), normal
// (octahedral, two snorm16).
fn write_ghost(i: u32, t_offset: f32) {
    if P.ghost_out == NONE {
        return;
    }
    let n = g_ghost_n / max(abs(g_ghost_n.x) + abs(g_ghost_n.y) + abs(g_ghost_n.z), 1e-20);
    var e = n.xy;
    if n.z < 0.0 {
        let s = select(vec2<f32>(-1.0), vec2<f32>(1.0), e >= vec2<f32>(0.0));
        e = (1.0 - abs(e.yx)) * s;
    }
    let b = P.ghost_out + 4u * i;
    hits[b] = g_ghosts;
    hits[b + 1u] = g_ghost_vol;
    hits[b + 2u] = bitcast<u32>(select(BIG, g_ghost_t + t_offset, g_ghosts > 0u));
    hits[b + 3u] = pack2x16snorm(e);
}

// The entry of the problem a located point stopped at (PROBLEM status).
var<private> g_problem: u32;

// Locate the point at `t`, levels `0 .. start` kept (the point is still in
// level `start - 1`'s volume); from `start = 0`, whether it is in the world.
fn locate(start: u32, t: f32) -> Located {
    var l = start;
    var r: Ray;
    if l == 0u {
        r = Ray(g_o, g_d);
        let ws = volume_solid(P.world);
        if ws != NONE {
            let h = solid_holds(ws, r.o + t * r.d);
            if h == 0u {
                return Located(ST_HIDDEN, 0u);
            }
            if h == 2u {
                g_problem = NONE;
                return Located(select(ST_HIDDEN, ST_PROBLEM, problems_shown()), 0u);
            }
        }
        lv_entry[0] = NONE;
        l = 1u;
    } else {
        r = frame_ray(l - 1u);
    }
    var plen = path_len(l - 1u);
    let shown = level_shown();
    loop {
        // The point is in level `l - 1`'s volume.
        if shown != NONE && plen >= shown + 1u {
            return Located(own_status(l - 1u, plen), l);
        }
        let lv = volume_level(level_volume(l - 1u));
        var e = NONE;
        if lv != NONE {
            g_search_inside = inside_x(l - 1u);
            e = find_entry(lv, Ray(r.o + t * r.d, r.d));
        }
        if e == NONE {
            return Located(own_status(l - 1u, plen), l);
        }
        if (e & PROBLEM) != 0u {
            g_problem = e & ~PROBLEM;
            return Located(ST_PROBLEM, l);
        }
        if l >= MAXL {
            return Located(ST_TOO_DEEP, l);
        }
        let x = inside_x(l - 1u) || enters_x(e);
        lv_entry[l] = e | select(0u, IN_X, x);
        r = into_entry(r, e);
        plen += entry_chain_len(e);
        l += 1u;
        // Nothing drawn in it: not its daughters either, so the ray crosses it in
        // one step, to its exit (as the next daughter search skips it).
        if !vis_bit(select(3u, 4u, x), e) {
            return Located(ST_HIDDEN, l);
        }
    }
    return Located(ST_TOO_DEEP, l);
}

// Where the ray leaves level `l`'s volume (in its frame `r`) after `t`: its
// solid's exit, or for an assembly world its box's; for a MANY entry also
// where a daughter of level `l - 1` that wins over it can first be entered
// (`rp`: the ray in that level's frame). Fills `lv_exit*[l]`.
fn level_exit(l: u32, r: Ray, rp: Ray, t: f32) {
    var c = Crossing(g_tmax, NONE, 0.0);
    var frame = NONE;
    let v = level_volume(l);
    let s = volume_solid(v);
    if s != NONE {
        c = solid_exit(s, r, t, g_tmax);
    } else {
        // An assembly world: what lies beyond its box holds nothing, so a ray past
        // it is done (its end is the exit, a miss unless a daughter comes first).
        let rb = ray_box(P.world_lo.xyz, P.world_hi.xyz, r.o, safe_inv(r.d), t, g_tmax);
        c = Crossing(select(g_tmax, rb.y, rb.x <= rb.y), NONE, 0.0);
    }
    if l > 0u && entry_many(entry_at(l)) {
        g_search_inside = inside_x(l - 1u);
        let lp = volume_level(level_volume(l - 1u));
        let w = next_entry(lp, rp, t, c.t, entry_at(l));
        if n_entry != NONE && w.t < c.t {
            c = w;
            frame = n_entry;
        }
    }
    lv_exit[l] = c.t;
    lv_exit_surf[l] = c.shape;
    lv_exit_frame[l] = frame;
    lv_exit_err[l] = c.err;
}

// Unit normal of shape `s` at `t`, in the frame of level `l` (then of entry
// `e` of it, unless NONE), in the world frame and facing the ray (zero
// without a shape): the gradient carried back up the path by the transposes
// of the maps' linear parts.
fn surface_normal(s: u32, l: u32, e: u32, t: f32) -> vec3<f32> {
    if s == NONE {
        return vec3<f32>(0.0);
    }
    var r = frame_ray(l);
    if e != NONE {
        r = into_entry(r, e);
    }
    var g = gradient(s, r.o + t * r.d);
    if e != NONE {
        g = transpose(entry_lin(e)) * g;
    }
    for (var k = l; k >= 1u; k--) {
        g = transpose(entry_lin(entry_at(k))) * g;
    }
    let len = length(g);
    if len > 0.0 {
        g = g / len;
    }
    if dot(g, g_d) > 0.0 {
        g = -g;
    }
    return g;
}

// A hit: t, its entry (NONE: none, the world or a problem's mother), the
// surface crossed, status | levels << 8 | steps << 16, the normal, and the
// placements of its path.
fn write_hit(i: u32, t: f32, status: u32, depth: u32, steps: u32, s: u32, sl: u32, se: u32) {
    var entry = NONE;
    var plen = 0u;
    if status == ST_INSIDE && depth > 1u {
        entry = entry_at(depth - 1u);
    }
    if status == ST_PROBLEM {
        entry = g_problem;
    }
    if status != ST_MISS && status != ST_STEPS && depth > 0u {
        plen = path_len(depth - 1u);
    }
    var n = vec3<f32>(0.0);
    if status != ST_MISS && status != ST_STEPS {
        n = surface_normal(s, sl, se, t);
    }
    let b = HIT_WORDS * i;
    hits[b] = bitcast<u32>(t);
    hits[b + 1u] = entry;
    hits[b + 2u] = s;
    hits[b + 3u] = status | (min(depth, 255u) << 8u) | (min(steps, 65535u) << 16u);
    hits[b + 4u] = bitcast<u32>(n.x);
    hits[b + 5u] = bitcast<u32>(n.y);
    hits[b + 6u] = bitcast<u32>(n.z);
    hits[b + 7u] = plen;
}

// The trace loop's state (see `trace_run`): where the ray is located, the
// crossing before it, the level to locate from, the surface last crossed
// with its frame (level, entry), and the locate steps taken.
var<private> r_t: f32;
var<private> r_tc: f32;
var<private> r_start: u32;
var<private> r_hs: u32;
var<private> r_hl: u32;
var<private> r_he: u32;
var<private> r_step: u32;
// The ray was just resumed: its next locate starts from level 0.
var<private> r_resumed: bool;

// Start tracing `o + t·d` from `tmin` to `tmax`.
fn trace_begin(o: vec3<f32>, d: vec3<f32>, tmin: f32, tmax: f32) {
    g_tmax = tmax;
    g_work = 0u;
    g_o = o;
    g_d = d;
    r_t = tmin;
    r_tc = tmin;
    r_start = 0u;
    r_hs = NONE;
    r_hl = 0u;
    r_he = NONE;
    r_step = 0u;
    r_resumed = false;
    g_ghost_in = NONE;
}

// Trace on until the ray ends (its hit written for ray `i`: true) or has
// walked to `work_end` words (false: paused, to resume with `trace_load`).
fn trace_run(i: u32, work_end: u32) -> bool {
    for (; r_step < P.max_steps; r_step++) {
        if g_work >= P.max_work {
            break;
        }
        if g_work >= work_end {
            return false;
        }
        // A step costs a word even when it walks none.
        g_work += 1u;
        // Locating a resumed ray again from level 0 costs it nothing, so
        // that slicing does not change where `max_work` stops a ray.
        let work_before = g_work;
        let start = r_start;
        let loc = locate(start, r_t);
        if r_resumed {
            g_work = work_before;
            r_resumed = false;
        }
        // A change of the innermost ghost volume is a ghost boundary.
        if P.ghost_out != NONE {
            let g = innermost_ghost(loc.depth);
            if r_step > 0u && g != g_ghost_in {
                if g_ghosts == 0u {
                    g_ghost_vol = select(g_ghost_in, g, g != NONE);
                    g_ghost_t = r_tc;
                    g_ghost_n = surface_normal(r_hs, r_hl, r_he, r_tc);
                }
                g_ghosts += 1u;
            }
            g_ghost_in = g;
        }
        if loc.status != ST_HIDDEN {
            write_hit(i, r_tc, loc.status, loc.depth, r_step, r_hs, r_hl, r_he);
            return true;
        }
        let t = r_t;
        // Exits of the levels that changed (a resumed ray's, all of them).
        // `r` ends as the ray in the deepest level's frame.
        var r = Ray(g_o, g_d);
        // One call of `level_exit`: the compiler inlines each.
        if start > 0u {
            r = frame_ray(start - 1u);
        }
        for (var lc = start; lc < loc.depth; lc++) {
            var child = r;
            if lc > 0u {
                child = into_entry(r, entry_at(lc));
            }
            level_exit(lc, child, r, t);
            r = child;
        }
        var best = g_tmax;
        for (var l = 0u; l < loc.depth; l++) {
            best = min(best, lv_exit[l]);
        }
        // The next daughter of the deepest volume (outside the world: the
        // world itself).
        var next = Crossing(best, NONE, 0.0);
        var next_frame = NONE;
        var next_level = 0u;
        if loc.depth == 0u {
            let ws = volume_solid(P.world);
            if ws != NONE {
                next = solid_entry(ws, Ray(g_o, g_d), t, best);
            }
        } else {
            let dl = loc.depth - 1u;
            let lv = volume_level(level_volume(dl));
            let shown = level_shown();
            let below = shown == NONE || path_len(dl) < shown + 1u;
            if lv != NONE && below {
                g_search_inside = inside_x(dl);
                let c = next_entry(lv, r, t, best, NONE);
                if n_entry != NONE {
                    next = c;
                    next_frame = n_entry;
                    next_level = dl;
                }
            }
        }
        let first = min(best, next.t);
        if first >= g_tmax {
            write_hit(i, g_tmax, ST_MISS, 0u, r_step, NONE, 0u, NONE);
            return true;
        }
        // The surface crossed: of coincident ones, the highest level's.
        let eps = eps_at(first);
        var root_err = 0.0;
        var found = false;
        for (var l = 0u; l < loc.depth; l++) {
            if lv_exit[l] <= first + eps {
                r_hs = lv_exit_surf[l];
                if lv_exit_frame[l] == NONE {
                    r_hl = l;
                    r_he = NONE;
                } else {
                    r_hl = l - 1u;
                    r_he = lv_exit_frame[l];
                }
                root_err = lv_exit_err[l];
                found = true;
                break;
            }
        }
        if !found {
            r_hs = next.shape;
            r_hl = next_level;
            r_he = next_frame;
            root_err = next.err;
        }
        // Step `eps` past the surface along its normal: a grazing ray needs
        // a longer step to get clear of the surface's f32 rounding.
        var along = eps;
        if r_hs != NONE {
            let n = surface_normal(r_hs, r_hl, r_he, first);
            along = eps / max(abs(dot(n, g_d)) / max(length(g_d), 1e-30), 0.05);
        }
        // Also clear of the crossing's own f32 error (along the ray).
        along = max(along, 4.0 * root_err);
        r_tc = first;
        r_t = first + along;
        // Locate again from the highest level whose volume the step leaves;
        // else, below the deepest (a daughter entered).
        r_start = loc.depth;
        for (var l = 0u; l < loc.depth; l++) {
            if lv_exit[l] <= r_t {
                r_start = l;
                break;
            }
        }
        if !CACHE_EXITS {
            r_start = 0u;
        }
    }
    write_hit(i, r_t, ST_STEPS, 0u, r_step, NONE, 0u, NONE);
    return true;
}
