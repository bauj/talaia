// ---- visibility --------------------------------------------------------------
//
// `vis` holds, per entry (a bit each, `VIS_ARRAYS` arrays of `P.vis_flags /
// VIS_ARRAYS` words): its volume's own material drawn when the path is not
// inside the set X a rule names (`in X`: isolating, or hiding a subtree), and
// when it is; entering it enters X; and whether it is worth entering at all
// outside X and inside it (something drawn may lie in it); whether the rules
// show its instance outside X and inside it, whatever its material (what the
// level shown draws). Then the flags:
// the level shown (NONE: every level), whether problems show. The world's own
// material is never drawn. See `visibility.rs`.

const VIS_ARRAYS: u32 = 8u;

// Bit 31 of `lv_entry[l]`: the path is inside X at level l.
const IN_X: u32 = 0x80000000u;

fn vis_bit(array: u32, e: u32) -> bool {
    let b = array * (P.vis_flags / VIS_ARRAYS) + (e >> 5u);
    return ((vis[b] >> (e & 31u)) & 1u) != 0u;
}

fn level_shown() -> u32 {
    return vis[P.vis_flags];
}

fn problems_shown() -> bool {
    return vis[P.vis_flags + 1u] != 0u;
}

fn has_ghosts() -> bool {
    return vis[P.vis_flags + 2u] != 0u;
}

fn entry_ghost(e: u32) -> bool {
    return has_ghosts() && vis_bit(7u, e);
}

// Whether the own material of entry `e`'s volume is drawn, inside X or not.
fn entry_drawn(e: u32, inside: bool) -> bool {
    return vis_bit(select(0u, 1u, inside), e);
}

// Whether the rules show entry `e`'s instance, inside X or not.
fn entry_shown(e: u32, inside: bool) -> bool {
    return vis_bit(select(5u, 6u, inside), e);
}

fn enters_x(e: u32) -> bool {
    return vis_bit(2u, e);
}

// Whether the next daughter search takes entry `e`: something drawn may lie
// in it, in the inside-X state it would be entered with.
var<private> g_search_inside: bool;

fn worth_entering(e: u32) -> bool {
    let inside = g_search_inside || enters_x(e);
    return vis_bit(select(3u, 4u, inside), e);
}
