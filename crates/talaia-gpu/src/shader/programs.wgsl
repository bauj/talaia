// ---- programs ----------------------------------------------------------------
//
// Solid programs (talaia::expr, llevant's encoding): words in prefix order,
// a node's header then its box word (always none here) and children. Talaia
// builds no node boxes, so nothing is pruned by them.

// Words of the program (a leaf or a node) starting at `pos`.
fn prog_len(pos: u32) -> u32 {
    let w = cw(pos);
    return select(1u, 1u + (w & MASK), (w & NODE) != 0u);
}

// Value at `p` of the program starting at `start`.
fn eval_prog(start: u32, p: vec3<f32>) -> bool {
    var pos = start;
    var sp = 0u;
    var v = false;
    loop {
        g_work += 1u;
        let w = cw(pos);
        if (w & NODE) == 0u {
            v = side_pos(w & MASK, p) == ((w & POS) != 0u);
            pos += 1u;
        } else {
            cstack_end[sp] = (pos + 1u + (w & MASK)) | select(0u, STACK_OR, (w & OR) != 0u);
            sp += 1u;
            pos += 2u;
            continue;
        }
        // Hand `v` to the enclosing nodes: an OR is decided by a true child,
        // an AND by a false one; a node whose children are all done has the
        // last child's value.
        loop {
            if sp == 0u {
                break;
            }
            let top = sp - 1u;
            let top_end = cstack_end[top] & ~STACK_OR;
            if v == ((cstack_end[top] & STACK_OR) != 0u) {
                pos = top_end;
                sp = top;
                continue;
            }
            if pos >= top_end {
                sp = top;
                continue;
            }
            break;
        }
        if sp == 0u {
            return v;
        }
    }
    return v;
}

// Whether solid `s` holds `p` (in its frame): 0 no, 1 yes, 2 unsupported
// (its box holds `p`, nothing more is known).
fn solid_holds(s: u32, p: vec3<f32>) -> u32 {
    let b = solid_base(s);
    if !in_box(mv3(b), mv3(b + 3u), p) {
        return 0u;
    }
    if solid_unsupported(s) {
        return 2u;
    }
    if word(b + 7u) == 0u {
        return 0u;
    }
    return select(0u, 1u, eval_prog(word(b + 6u), p));
}

// A crossing: where (`t`), the shape crossed (NONE: none, a box face) and
// the crossing's estimated f32 error.
struct Crossing {
    t: f32,
    shape: u32,
    err: f32,
}

// First crossing after `t` and before `limit` of the surfaces of the program
// in `code[start..end]` (the shape NONE when there is none).
fn first_crossing(start: u32, end: u32, o: vec3<f32>, d: vec3<f32>, t: f32, limit: f32) -> Crossing {
    var best = limit;
    var surf = NONE;
    var err = 0.0;
    for (var pos = start; pos < end; pos++) {
        g_work += 1u;
        let w = cw(pos);
        if (w & NODE) != 0u {
            // Its box word follows.
            pos += 1u;
            continue;
        }
        let s = w & MASK;
        let tn = shape_next(s, o, d, t, best);
        if tn < best {
            best = tn;
            surf = s;
            err = g_root_err;
        }
    }
    return Crossing(best, surf, err);
}

// Where the program in `code[start..end]` can first turn false after `t`
// (with `neg`, first turn true: the bound of its negation), before `limit`
// (llevant's `exit_bound`, decision 0014).
//
// A leaf keeps its side from `t` to its next crossing, so one surely true
// there (tested at the midpoint, away from both ends) is true until that
// crossing; an AND of surely true children until the first of theirs, an
// OR with a surely true child until the last of those. Negated (De Morgan):
// a leaf surely false until its crossing, an OR of such until the first, an
// AND with one until the last. That is never past where the program changes,
// so the ray stops for the crossings that can change it, not for every
// surface it passes by. When the program (or its negation) is not surely
// true, the first crossing of any surface.
fn bound_of(start: u32, end: u32, o: vec3<f32>, d: vec3<f32>, t: f32, limit: f32, neg: bool) -> Crossing {
    let tol = eps_at(t);
    var first = limit;
    var first_surf = NONE;
    var first_err = 0.0;
    // The value handed up: surely true from `t` until `vb` (`NOT_SURE`: not
    // surely true), crossing `vs` there. With `NOT_SURE` below every bound, an
    // OR is the max of its children and an AND the min.
    var vb = NOT_SURE;
    var vs = NONE;
    var ve = 0.0;
    var pos = start;
    var sp = 0u;
    loop {
        g_work += 1u;
        let w = cw(pos);
        if (w & NODE) == 0u {
            let s = w & MASK;
            let tn = shape_next(s, o, d, t, limit);
            if tn < first {
                first = tn;
                first_surf = s;
                first_err = g_root_err;
            }
            let r = min(tn, limit);
            let holds = side_pos(s, o + (0.5 * (t + r)) * d) == ((w & POS) != 0u);
            let sure = r - t > tol && holds != neg;
            vb = select(NOT_SURE, r, sure);
            vs = select(NONE, s, tn < limit);
            ve = g_root_err;
            pos += 1u;
        } else {
            let is_or = ((w & OR) != 0u) != neg;
            cstack_end[sp] = (pos + 1u + (w & MASK)) | select(0u, STACK_OR, is_or);
            cstack_bound[sp] = select(limit, NOT_SURE, is_or);
            sstack[sp] = NONE;
            estack[sp] = 0.0;
            sp += 1u;
            pos += 2u;
            continue;
        }
        // Hand the value to the enclosing nodes; a node whose children are
        // all done hands its own on.
        loop {
            if sp == 0u {
                break;
            }
            let k = sp - 1u;
            let is_or = (cstack_end[k] & STACK_OR) != 0u;
            let kb = cstack_bound[k];
            if (is_or && vb > kb) || (!is_or && vb < kb) {
                cstack_bound[k] = vb;
                sstack[k] = vs;
                estack[k] = ve;
            }
            if pos < (cstack_end[k] & ~STACK_OR) {
                break;
            }
            vb = cstack_bound[k];
            vs = sstack[k];
            ve = estack[k];
            sp = k;
        }
        if sp == 0u {
            break;
        }
    }
    if vb == NOT_SURE {
        return Crossing(first, first_surf, first_err);
    }
    if vs == NONE {
        return Crossing(vb, NONE, 0.0);
    }
    return Crossing(vb, vs, ve);
}

// Where solid `s`'s program can first stop holding the ray (in the solid's
// frame) after `t`: its exit bound, never past its box's exit. A surface on
// a box face can round to just past the box's exit: look a little further,
// so the exit keeps its surface (and the hit its normal).
fn solid_exit(s: u32, r: Ray, t: f32, limit: f32) -> Crossing {
    let b = solid_base(s);
    let rb = ray_box(mv3(b), mv3(b + 3u), r.o, safe_inv(r.d), t, limit);
    var box_exit = limit;
    if rb.x <= rb.y {
        box_exit = rb.y;
    } else {
        // Rounding put the point just outside its box: leave at once.
        box_exit = t;
    }
    let start = word(b + 6u);
    let end = start + word(b + 7u);
    if start == end {
        return Crossing(box_exit, NONE, 0.0);
    }
    let lim = box_exit + eps_at(box_exit);
    var c: Crossing;
    if EXIT_BOUND {
        c = bound_of(start, end, r.o, r.d, t, lim, false);
    } else {
        c = first_crossing(start, end, r.o, r.d, t, lim);
    }
    if c.shape == NONE {
        return Crossing(min(c.t, box_exit), NONE, 0.0);
    }
    return c;
}

// Where solid `s` can first be entered (in its frame) after `t` and before
// `limit`; `limit` and no shape where it is not. An unsupported solid is
// entered where its box is (it then stops the ray, a problem).
fn solid_entry(s: u32, r: Ray, t: f32, limit: f32) -> Crossing {
    let b = solid_base(s);
    let rb = ray_box(mv3(b), mv3(b + 3u), r.o, safe_inv(r.d), t, limit);
    if rb.x > rb.y {
        return Crossing(limit, NONE, 0.0);
    }
    if solid_unsupported(s) {
        return Crossing(rb.x, NONE, 0.0);
    }
    let start = word(b + 6u);
    let end = start + word(b + 7u);
    if start == end {
        return Crossing(limit, NONE, 0.0);
    }
    // From `t`, not the box's entry: a solid entered at its box face would
    // otherwise be missed. Not past its box's exit (and a little more, for a
    // surface on the face).
    let lim = min(limit, rb.y + eps_at(rb.y));
    var c: Crossing;
    if ENTRY_BOUND {
        c = bound_of(start, end, r.o, r.d, t, lim, true);
    } else {
        c = first_crossing(start, end, r.o, r.d, t, lim);
    }
    if c.t >= lim {
        return Crossing(limit, NONE, 0.0);
    }
    return c;
}
