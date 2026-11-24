// ---- levels ------------------------------------------------------------------
//
// A level (one per volume with daughters, shared by volumes with the same
// placements) lists its entries in definition order, with a BVH over their
// boxes, maybe an octree, and the entries whose box is not finite.

// The octree leaf of level record `lb` holding `p` (inside its box), split at
// box centres as in the build: its first candidate (an offset in the octree
// section) and their number; its box in `g_llo` / `g_lhi`.
fn grid_leaf(lb: u32, p: vec3<f32>) -> vec2<u32> {
    var lo = mv3(lb);
    var hi = mv3(lb + 3u);
    var n = word(lb + 9u);
    loop {
        if gw(2u * n + 1u) != NONE {
            break;
        }
        let c = 0.5 * (lo + hi);
        var k = 0u;
        for (var a = 0u; a < 3u; a++) {
            if p[a] >= c[a] {
                k |= 1u << a;
                lo[a] = c[a];
            } else {
                hi[a] = c[a];
            }
        }
        n = gw(2u * n) + k;
    }
    g_llo = lo;
    g_lhi = hi;
    return vec2<u32>(gw(2u * n), gw(2u * n + 1u));
}

fn has_grid(lb: u32) -> bool {
    return USE_OCTREE && word(lb + 9u) != NONE;
}

// `find_entry`'s result: an entry, or PROBLEM | entry when only an
// unsupported one may hold the point, or NONE.
const PROBLEM: u32 = 0x80000000u;

// Candidates seen so far by `find_entry`: the lowest ONLY entry holding the
// point, the MANY one that wins (`many_wins`), an unsupported one.
var<private> f_only: u32;
var<private> f_many: u32;
var<private> f_unsup: u32;

fn consider(e: u32, r: Ray) {
    if e >= f_only {
        return;
    }
    let many = entry_many(e);
    if many && f_many != NONE && !many_wins(e, f_many) {
        return;
    }
    let s = entry_solid(e);
    let q = into_entry(r, e);
    switch solid_holds(s, q.o) {
        case 1u: {
            if many {
                f_many = e;
            } else {
                f_only = e;
            }
        }
        case 2u: {
            if problems_shown() {
                f_unsup = e;
            }
        }
        default: {}
    }
}

// The daughter entry of level `lv` holding the point `r.o` (the ray in the
// level's frame, at the point): MANY rules 1–2 (design.md, section 6). An
// ONLY daughter wins; otherwise the MANY one `many_wins` picks.
// Rule 1 holds as the level is only searched inside its volume. Overlapping
// ONLY daughters are not detected: the lowest index wins.
fn find_entry(lv: u32, r: Ray) -> u32 {
    f_only = NONE;
    f_many = NONE;
    f_unsup = NONE;
    let lb = level_base(lv);
    let p = r.o;
    if has_grid(lb) && in_box(mv3(lb), mv3(lb + 3u), p) {
        let leaf = grid_leaf(lb, p);
        for (var i = 0u; i < leaf.y; i++) {
            let e = gw(leaf.x + i);
            // In entry order: the first ONLY one wins.
            if e > f_only {
                break;
            }
            let eb = entry_base(e);
            if in_box(mv3(eb), mv3(eb + 3u), p) {
                consider(e, r);
            }
        }
    } else if word(lb + 8u) != NONE {
        bstack[0] = word(lb + 8u);
        var sp = 1u;
        while sp > 0u {
            sp -= 1u;
            let nb = P.bvh_nodes + BVH_NODE_WORDS * bstack[sp];
            if !in_box(mv3(nb), mv3(nb + 3u), p) {
                continue;
            }
            let start = word(nb + 6u);
            let count = word(nb + 7u);
            if count == 0u {
                bstack[sp] = start;
                bstack[sp + 1u] = start + 1u;
                sp += 2u;
                continue;
            }
            for (var i = 0u; i < count; i++) {
                let ib = P.bvh_items + BVH_ITEM_WORDS * (start + i);
                if in_box(mv3(ib + 1u), mv3(ib + 4u), p) {
                    consider(word(ib), r);
                }
            }
        }
    }
    let s = word(lb + 10u);
    let n = word(lb + 11u);
    for (var i = 0u; i < n; i++) {
        consider(word(s + i), r);
    }
    if f_only != NONE {
        return f_only;
    }
    if f_many != NONE {
        return f_many;
    }
    if f_unsup != NONE {
        return PROBLEM | f_unsup;
    }
    return NONE;
}

// ---- the next daughter along the ray -------------------------------------

// The search's best so far: the crossing and the entry it enters.
var<private> n_best: Crossing;
var<private> n_entry: u32;
// Entries the search takes: all (NONE), or those that win over MANY entry
// `n_over` (ONLY ones, and MANY ones `many_wins` puts before it).
var<private> n_over: u32;

fn takes(e: u32) -> bool {
    if n_over == NONE {
        return true;
    }
    if e == n_over {
        return false;
    }
    return !entry_many(e) || many_wins(e, n_over);
}

// Entry `e` (its box, `eb`, already met in [t, best)) as a candidate.
fn try_entry(e: u32, r: Ray, t: f32) {
    if !takes(e) {
        return;
    }
    let s = entry_solid(e);
    // An unsupported solid shows as a problem whatever is hidden (as on the CPU).
    let unsupported = solid_unsupported(s);
    if unsupported && !problems_shown() {
        return;
    }
    if !unsupported && !worth_entering(e) {
        return;
    }
    let c = solid_entry(s, into_entry(r, e), t, n_best.t);
    if c.t < n_best.t {
        n_best = c;
        n_entry = e;
    }
}

fn try_box(e: u32, lo: vec3<f32>, hi: vec3<f32>, r: Ray, inv: vec3<f32>, t: f32) {
    let rb = ray_box(lo, hi, r.o, inv, t, n_best.t);
    if rb.x <= rb.y {
        try_entry(e, r, t);
    }
}

// BVH items whose boxes the ray passes in [t, best).
fn next_by_bvh(lb: u32, r: Ray, inv: vec3<f32>, t: f32) {
    let root = word(lb + 8u);
    if root == NONE {
        return;
    }
    bstack[0] = root;
    var sp = 1u;
    while sp > 0u {
        sp -= 1u;
        let nb = P.bvh_nodes + BVH_NODE_WORDS * bstack[sp];
        let rb = ray_box(mv3(nb), mv3(nb + 3u), r.o, inv, t, n_best.t);
        if rb.x > rb.y {
            continue;
        }
        let start = word(nb + 6u);
        let count = word(nb + 7u);
        if count == 0u {
            bstack[sp] = start;
            bstack[sp + 1u] = start + 1u;
            sp += 2u;
            continue;
        }
        for (var i = 0u; i < count; i++) {
            let ib = P.bvh_items + BVH_ITEM_WORDS * (start + i);
            try_box(word(ib), mv3(ib + 1u), mv3(ib + 4u), r, inv, t);
        }
    }
}

// Where the ray (in level `lv`'s frame) can first enter one of the level's
// daughters after `t`, before `limit`: the crossing, and the entry in
// `n_entry` (NONE: none before `limit`). In an octree, leaf after leaf along
// the ray, up to `MAX_LEAVES`; then (or outside it) the BVH.
fn next_entry(lv: u32, r: Ray, t: f32, limit: f32, over: u32) -> Crossing {
    n_best = Crossing(limit, NONE, 0.0);
    n_entry = NONE;
    n_over = over;
    let lb = level_base(lv);
    let inv = safe_inv(r.d);
    var resume = t;
    if has_grid(lb) {
        let glo = mv3(lb);
        let ghi = mv3(lb + 3u);
        var cur = t;
        var probe = t;
        var walked = false;
        for (var k = 0u; k < MAX_LEAVES; k++) {
            let p = r.o + probe * r.d;
            if !in_box(glo, ghi, p) {
                break;
            }
            let leaf = grid_leaf(lb, p);
            // Rounding can put the point on (or just past) the leaf's far
            // face: never step back.
            let le = max(ray_box(g_llo, g_lhi, r.o, inv, cur, n_best.t).y, cur);
            for (var i = 0u; i < leaf.y; i++) {
                let e = gw(leaf.x + i);
                let eb = entry_base(e);
                try_box(e, mv3(eb), mv3(eb + 3u), r, inv, cur);
            }
            g_work += 1u;
            if n_best.t <= le {
                walked = true;
                break;
            }
            cur = le;
            probe = le + eps_at(le);
        }
        if walked {
            resume = n_best.t;
        } else {
            resume = cur;
        }
        // Entries whose boxes are not finite are in no leaf.
        let s = word(lb + 10u);
        let n = word(lb + 11u);
        for (var i = 0u; i < n; i++) {
            try_entry(word(s + i), r, t);
        }
        if walked {
            return n_best;
        }
        // The rest from where the walk stopped.
        next_by_bvh(lb, r, inv, resume);
        return n_best;
    }
    next_by_bvh(lb, r, inv, t);
    let s = word(lb + 10u);
    let n = word(lb + 11u);
    for (var i = 0u; i < n; i++) {
        try_entry(word(s + i), r, t);
    }
    return n_best;
}
