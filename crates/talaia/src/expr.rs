//! Solid programs: boolean expressions over shape sides, as a compact
//! program of `u32` words evaluated with short-circuit and three-valued
//! (Kleene) logic (design.md, section 5).
//!
//! Program encoding, in prefix order:
//! - leaf: bit 31 clear; bit 30 set when the leaf is true on the shape's
//!   positive side; bits 0..30 the shape index.
//! - node: bit 31 set; bit 30 clear for AND, set for OR; bits 0..30 the
//!   number of words that follow it (its box word and its children), so a
//!   decided node skips the rest. The word after the header is a box word:
//!   `NO_BOX`, or `NODE | i` for entry `i` of the node boxes.
//!
//! Complements are pushed down to the leaves at compile time (De Morgan), so
//! there is no NOT in a program.

use crate::bbox::Aabb;
use crate::vec3::Vec3;

pub const NODE: u32 = 1 << 31;
pub const OR: u32 = 1 << 30;
pub const POS: u32 = 1 << 30;
pub const MASK: u32 = (1 << 30) - 1;
/// Box word of a node without boxes.
pub const NO_BOX: u32 = u32::MAX;

/// A boolean expression over shape sides, before lowering.
#[derive(Clone, Debug, PartialEq)]
pub enum Expr {
    /// True on the positive side of shape `shape` if `pos`, else on its
    /// negative side.
    Leaf {
        shape: u32,
        pos: bool,
    },
    Not(Box<Expr>),
    And(Vec<Expr>),
    Or(Vec<Expr>),
}

impl Expr {
    pub fn neg(shape: u32) -> Expr {
        Expr::Leaf { shape, pos: false }
    }

    pub fn pos(shape: u32) -> Expr {
        Expr::Leaf { shape, pos: true }
    }

    #[allow(clippy::should_implement_trait)]
    pub fn not(self) -> Expr {
        Expr::Not(Box::new(self))
    }
}

/// Lower an expression to a program, appending to `out`. NOT is pushed to
/// the leaves (De Morgan), a group of one is replaced by its child, and a
/// child of the same kind as its parent is spliced into it. Every node gets
/// the box word `NO_BOX`.
pub fn lower(e: &Expr, out: &mut Vec<u32>) -> Result<(), String> {
    lower_at(e, false, None, out)
}

/// Shift every leaf shape index in a lowered program `code` by `offset` (signed).
/// Used when relocating a solid's program into a new shape slice (live solid drafts,
/// GPU pool slack).
pub fn offset_shapes(code: &mut [u32], offset: i64) -> Result<(), String> {
    let mut i = 0;
    while i < code.len() {
        let w = code[i];
        if w & NODE != 0 {
            // Skip node header and its box word.
            i += 2;
        } else {
            let shape = (w & MASK) as i64 + offset;
            if shape < 0 || shape > MASK as i64 {
                return Err(format!("relocated shape index {shape} out of range"));
            }
            code[i] = (w & POS) | (shape as u32);
            i += 1;
        }
    }
    Ok(())
}

/// Emit `e` (negated if `neg`). `parent` is the kind of the enclosing node
/// (`Some(false)` AND, `Some(true)` OR).
fn lower_at(e: &Expr, neg: bool, parent: Option<bool>, out: &mut Vec<u32>) -> Result<(), String> {
    match e {
        Expr::Leaf { shape, pos } => {
            if *shape > MASK {
                return Err(format!("shape index {shape} too large"));
            }
            out.push(shape | if *pos != neg { POS } else { 0 });
            Ok(())
        }
        Expr::Not(inner) => lower_at(inner, !neg, parent, out),
        Expr::And(kids) => group(kids, neg, parent, false, out),
        Expr::Or(kids) => group(kids, neg, parent, true, out),
    }
}

fn group(
    kids: &[Expr],
    neg: bool,
    parent: Option<bool>,
    or: bool,
    out: &mut Vec<u32>,
) -> Result<(), String> {
    let is_or = or != neg;
    match kids.len() {
        0 => return Err("empty AND or OR".into()),
        1 => return lower_at(&kids[0], neg, parent, out),
        _ => {}
    }
    if parent == Some(is_or) {
        for k in kids {
            lower_at(k, neg, parent, out)?;
        }
        return Ok(());
    }
    let head = out.len();
    out.push(0);
    out.push(NO_BOX);
    for k in kids {
        lower_at(k, neg, Some(is_or), out)?;
    }
    let len = out.len() - head - 1;
    if len > MASK as usize {
        return Err("solid expression too large".into());
    }
    out[head] = NODE | if is_or { OR } else { 0 } | len as u32;
    Ok(())
}

/// Kleene truth value.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Tri {
    False,
    True,
    Unknown,
}

/// Evaluate a whole program at `p`; `leaf(shape, want_pos)` gives each
/// leaf's value. With `boxes`, a node whose may-be-true box excludes `p` is
/// false and one whose may-be-false box excludes it is true, without looking
/// at its children. That is exact only when `p` lies in the outer box the
/// node boxes were computed in (the cell's region of interest).
#[inline]
pub fn eval(
    code: &[u32],
    p: Vec3,
    boxes: Option<&[[Aabb; 2]]>,
    leaf: &mut impl FnMut(u32, bool) -> Tri,
) -> Tri {
    if code.is_empty() {
        return Tri::False;
    }
    let mut pos = 0;
    eval_at(code, &mut pos, p, boxes, leaf)
}

fn eval_at(
    code: &[u32],
    pos: &mut usize,
    p: Vec3,
    boxes: Option<&[[Aabb; 2]]>,
    leaf: &mut impl FnMut(u32, bool) -> Tri,
) -> Tri {
    let w = code[*pos];
    *pos += 1;
    if w & NODE == 0 {
        return leaf(w & MASK, w & POS != 0);
    }
    let end = *pos + (w & MASK) as usize;
    let bw = code[*pos];
    *pos += 1;
    if let (Some(bx), true) = (boxes, bw != NO_BOX) {
        let [t, f] = &bx[(bw & !NODE) as usize];
        if !t.contains(p) {
            *pos = end;
            return Tri::False;
        }
        if !f.contains(p) {
            *pos = end;
            return Tri::True;
        }
    }
    // AND stops at the first false, OR at the first true.
    let (stop, other) = if w & OR != 0 {
        (Tri::True, Tri::False)
    } else {
        (Tri::False, Tri::True)
    };
    let mut acc = other;
    while *pos < end {
        match eval_at(code, pos, p, boxes, leaf) {
            v if v == stop => {
                *pos = end;
                return stop;
            }
            Tri::Unknown => acc = Tri::Unknown,
            _ => {}
        }
    }
    acc
}

/// Evaluate a program over a whole box: `True` or `False` only if [`eval`]
/// gives that value at every point of `b`, given a `leaf` that decides each
/// leaf over the whole box. Node boxes prune as in [`eval`], so `b` must lie
/// inside the region they were built for.
pub fn eval_box(
    code: &[u32],
    b: &Aabb,
    boxes: &[[Aabb; 2]],
    leaf: &mut impl FnMut(u32, bool) -> Tri,
) -> Tri {
    if code.is_empty() {
        return Tri::False;
    }
    let mut pos = 0;
    eval_box_at(code, &mut pos, b, boxes, leaf)
}

fn eval_box_at(
    code: &[u32],
    pos: &mut usize,
    b: &Aabb,
    boxes: &[[Aabb; 2]],
    leaf: &mut impl FnMut(u32, bool) -> Tri,
) -> Tri {
    let w = code[*pos];
    *pos += 1;
    if w & NODE == 0 {
        return leaf(w & MASK, w & POS != 0);
    }
    let end = *pos + (w & MASK) as usize;
    let bw = code[*pos];
    *pos += 1;
    if bw != NO_BOX {
        // `eval` returns False outside the may-be-true box and True outside
        // the may-be-false box.
        let [t, f] = &boxes[(bw & !NODE) as usize];
        if !t.overlaps(b) {
            *pos = end;
            return Tri::False;
        }
        if !f.overlaps(b) {
            *pos = end;
            return Tri::True;
        }
    }
    let (stop, other) = if w & OR != 0 {
        (Tri::True, Tri::False)
    } else {
        (Tri::False, Tri::True)
    };
    let mut acc = other;
    while *pos < end {
        match eval_box_at(code, pos, b, boxes, leaf) {
            v if v == stop => {
                *pos = end;
                return stop;
            }
            Tri::Unknown => acc = Tri::Unknown,
            _ => {}
        }
    }
    acc
}

/// Specialize a program to a box: append to `out` a program that [`eval`]
/// gives the same value as `code` at every point of `b`, or return the
/// value when it is the same everywhere in `b` (`True` or `False`; nothing
/// is appended then). `leaf` decides each leaf over the whole box, as for
/// [`eval_box`]: a child decided over the box is dropped from its node (an
/// AND's true children, an OR's false ones) or decides it, and a node left
/// with one child is replaced by it. Box words are kept, so the result is
/// evaluated with the same node boxes, which `b` must lie inside the region
/// of.
pub fn specialize(
    code: &[u32],
    b: &Aabb,
    boxes: &[[Aabb; 2]],
    leaf: &mut impl FnMut(u32, bool) -> Tri,
    out: &mut Vec<u32>,
) -> Option<Tri> {
    if code.is_empty() {
        return Some(Tri::False);
    }
    let mut pos = 0;
    specialize_at(code, &mut pos, b, boxes, leaf, out)
}

fn specialize_at(
    code: &[u32],
    pos: &mut usize,
    b: &Aabb,
    boxes: &[[Aabb; 2]],
    leaf: &mut impl FnMut(u32, bool) -> Tri,
    out: &mut Vec<u32>,
) -> Option<Tri> {
    let w = code[*pos];
    *pos += 1;
    if w & NODE == 0 {
        return match leaf(w & MASK, w & POS != 0) {
            Tri::Unknown => {
                out.push(w);
                None
            }
            v => Some(v),
        };
    }
    let end = *pos + (w & MASK) as usize;
    let bw = code[*pos];
    *pos += 1;
    if bw != NO_BOX {
        let [t, f] = &boxes[(bw & !NODE) as usize];
        if !t.overlaps(b) {
            *pos = end;
            return Some(Tri::False);
        }
        if !f.overlaps(b) {
            *pos = end;
            return Some(Tri::True);
        }
    }
    let (stop, other) = if w & OR != 0 {
        (Tri::True, Tri::False)
    } else {
        (Tri::False, Tri::True)
    };
    let head = out.len();
    out.push(0);
    out.push(bw);
    let mut kids = 0;
    while *pos < end {
        match specialize_at(code, pos, b, boxes, leaf, out) {
            Some(v) if v == stop => {
                out.truncate(head);
                *pos = end;
                return Some(stop);
            }
            // Decided the other way: left out.
            Some(_) => {}
            None => kids += 1,
        }
    }
    match kids {
        0 => {
            out.truncate(head);
            Some(other)
        }
        1 => {
            out.drain(head..head + 2);
            None
        }
        _ => {
            let len = out.len() - head - 1;
            out[head] = (w & (NODE | OR)) | len as u32;
            None
        }
    }
}

/// Length in words of the program (a leaf or a node) starting at `pos`.
#[inline]
pub fn program_len(code: &[u32], pos: usize) -> usize {
    let w = code[pos];
    if w & NODE == 0 {
        1
    } else {
        1 + (w & MASK) as usize
    }
}

/// The program starting at `pos` of `code`.
#[inline]
pub fn program_at(code: &[u32], pos: usize) -> &[u32] {
    &code[pos..pos + program_len(code, pos)]
}

/// Visit the shapes of the leaves that can matter where `crosses(box)`:
/// a node is skipped when `crosses` is false for its may-be-true box (it is
/// false wherever `crosses` looks) or for its may-be-false box (true there),
/// as [`eval`] would decide it without its children.
pub fn leaves_where(
    code: &[u32],
    boxes: &[[Aabb; 2]],
    crosses: &mut impl FnMut(&Aabb) -> bool,
    f: &mut impl FnMut(u32),
) {
    let mut pos = 0;
    while pos < code.len() {
        let w = code[pos];
        if w & NODE == 0 {
            f(w & MASK);
            pos += 1;
            continue;
        }
        let end = pos + 1 + (w & MASK) as usize;
        let bw = code[pos + 1];
        if bw != NO_BOX {
            let [t, fb] = &boxes[(bw & !NODE) as usize];
            if !crosses(t) || !crosses(fb) {
                pos = end;
                continue;
            }
        }
        pos += 2;
    }
}

/// The complement of a program (De Morgan: AND and OR swap, every leaf
/// flips its side). Node boxes do not carry over: box words are `NO_BOX`.
pub fn negate(code: &[u32]) -> Vec<u32> {
    let mut out = Vec::with_capacity(code.len());
    let mut pos = 0;
    while pos < code.len() {
        let w = code[pos];
        if w & NODE == 0 {
            out.push(w ^ POS);
            pos += 1;
        } else {
            out.push(w ^ OR);
            out.push(NO_BOX);
            pos += 2;
        }
    }
    out
}

/// Visit every leaf `(shape, want_pos)` of a program. (Header and box
/// words both have bit 31 set.)
pub fn leaves(code: &[u32]) -> impl Iterator<Item = (u32, bool)> + '_ {
    code.iter()
        .filter(|w| *w & NODE == 0)
        .map(|w| (w & MASK, w & POS != 0))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Test syntax, MCNP-like: `-3` is the negative side of shape 3, `3`
    /// its positive side, juxtaposition is AND, `:` is OR (lower
    /// precedence), `#(...)` is NOT.
    fn parse(s: &str) -> Expr {
        let toks: Vec<String> = s
            .replace('(', " ( ")
            .replace(')', " ) ")
            .replace(':', " : ")
            .replace('#', " # ")
            .split_whitespace()
            .map(str::to_string)
            .collect();
        let mut pos = 0;
        let e = or(&toks, &mut pos);
        assert_eq!(pos, toks.len(), "{s}");
        e
    }

    fn or(t: &[String], p: &mut usize) -> Expr {
        let mut kids = vec![and(t, p)];
        while *p < t.len() && t[*p] == ":" {
            *p += 1;
            kids.push(and(t, p));
        }
        if kids.len() == 1 {
            kids.pop().unwrap()
        } else {
            Expr::Or(kids)
        }
    }

    fn and(t: &[String], p: &mut usize) -> Expr {
        let mut kids = Vec::new();
        while *p < t.len() && t[*p] != ":" && t[*p] != ")" {
            kids.push(unary(t, p));
        }
        if kids.len() == 1 {
            kids.pop().unwrap()
        } else {
            Expr::And(kids)
        }
    }

    fn unary(t: &[String], p: &mut usize) -> Expr {
        let tok = t[*p].clone();
        *p += 1;
        match tok.as_str() {
            "#" => unary(t, p).not(),
            "(" => {
                let e = or(t, p);
                assert_eq!(t[*p], ")");
                *p += 1;
                e
            }
            n => {
                let v: i64 = n.parse().unwrap();
                Expr::Leaf {
                    shape: v.unsigned_abs() as u32,
                    pos: v > 0,
                }
            }
        }
    }

    fn compile(s: &str) -> Vec<u32> {
        let mut out = Vec::new();
        lower(&parse(s), &mut out).unwrap();
        out
    }

    /// Evaluate with shapes whose positive side is given by `pos[id]`.
    fn run(code: &[u32], pos: &[u32]) -> Tri {
        eval(code, [0.0; 3], None, &mut |s, want_pos| {
            if pos.contains(&s) == want_pos {
                Tri::True
            } else {
                Tri::False
            }
        })
    }

    #[test]
    fn precedence() {
        let c = compile("-1 2 : 3");
        // (-1 AND 2) OR 3
        assert_eq!(run(&c, &[2]), Tri::True);
        assert_eq!(run(&c, &[3, 1]), Tri::True);
        assert_eq!(run(&c, &[1]), Tri::False);
        assert_eq!(c[0] & (NODE | OR), NODE | OR);
    }

    #[test]
    fn complements() {
        // #(-1 2) = 1 : -2
        let c = compile("#(-1 2)");
        assert_eq!(run(&c, &[1, 2]), Tri::True);
        assert_eq!(run(&c, &[2]), Tri::False);
        let c = compile("#(-1 2) 4");
        assert_eq!(run(&c, &[1, 4]), Tri::True);
        assert_eq!(run(&c, &[2, 4]), Tri::False);
        assert_eq!(compile("#-5"), vec![5 | POS]);
        assert_eq!(compile("##-5"), vec![5]);
        // NOT of an OR spliced into an enclosing AND.
        assert_eq!(compile("-1 #(2 : 3)").len(), 5);
    }

    #[test]
    fn flattening() {
        let c = compile("(-1 (2 3)) -4");
        assert_eq!(c.len(), 6);
        let c = compile("((1 : 2) : 3)");
        assert_eq!(c.len(), 5);
    }

    #[test]
    fn bad_expressions_are_refused() {
        let mut out = Vec::new();
        assert!(lower(&Expr::And(vec![]), &mut out).is_err());
        assert!(lower(&Expr::pos(MASK + 1), &mut out).is_err());
    }

    /// Shape `s` is the plane `x[s % 3] = s / 3` (positive side above).
    fn plane_side(s: u32, x: f64) -> Tri {
        let d = x - (s / 3) as f64;
        if d.abs() < 1e-9 {
            Tri::Unknown
        } else if d > 0.0 {
            Tri::True
        } else {
            Tri::False
        }
    }

    #[test]
    fn specialized_programs_agree_in_their_box() {
        let progs = [
            "-1 2 : 3 -4",
            "(1 : -2) (3 : 4 : -5) -7",
            "#(1 -2 (3 : (-90 -91 -92))) 4",
            "(-90 -91 -92) : 1 2 3",
            "((1 2) : (3 4)) ((-5 6) : -7)",
        ];
        let mut r = 0x2545f4914f6cdd1du64;
        let mut f = move || {
            r ^= r << 13;
            r ^= r >> 7;
            r ^= r << 17;
            (r >> 11) as f64 / (1u64 << 53) as f64
        };
        let (mut constant, mut shorter) = (0, 0);
        for src in progs {
            let code = compile(src);
            for _ in 0..300 {
                let lo = [0, 1, 2].map(|_| -1.0 + 33.0 * f());
                let hi = [0, 1, 2].map(|i| lo[i] + 12.0 * f() * f());
                let b = Aabb { lo, hi };
                let over = |s: u32, want_pos: bool| {
                    let a = (s % 3) as usize;
                    let (x, y) = (plane_side(s, b.lo[a]), plane_side(s, b.hi[a]));
                    let v = if x == y && x != Tri::Unknown {
                        x
                    } else {
                        Tri::Unknown
                    };
                    match (v, want_pos) {
                        (Tri::Unknown, _) => Tri::Unknown,
                        (Tri::True, true) | (Tri::False, false) => Tri::True,
                        _ => Tri::False,
                    }
                };
                let mut res = Vec::new();
                let c = specialize(&code, &b, &[], &mut |s, w| over(s, w), &mut res);
                constant += c.is_some() as usize;
                shorter += (c.is_none() && res.len() < code.len()) as usize;
                if c.is_none() {
                    assert_eq!(program_len(&res, 0), res.len(), "{src}");
                }
                for _ in 0..40 {
                    let p = [0, 1, 2].map(|i| b.lo[i] + f() * (b.hi[i] - b.lo[i]));
                    let at = |s: u32, want_pos: bool| match (
                        plane_side(s, p[(s % 3) as usize]),
                        want_pos,
                    ) {
                        (Tri::Unknown, _) => Tri::Unknown,
                        (Tri::True, true) | (Tri::False, false) => Tri::True,
                        _ => Tri::False,
                    };
                    let full = eval(&code, p, None, &mut |s, w| at(s, w));
                    let part = match c {
                        Some(v) => v,
                        None => eval(&res, p, None, &mut |s, w| at(s, w)),
                    };
                    assert_eq!(full, part, "{src} in {b:?} at {p:?}");
                    // eval_box agrees with eval wherever it decides.
                    let whole = eval_box(&code, &b, &[], &mut |s, w| over(s, w));
                    assert!(whole == Tri::Unknown || whole == full, "{src} {b:?} {p:?}");
                }
            }
        }
        assert!(constant > 100 && shorter > 50, "{constant} {shorter}");
    }

    #[test]
    fn negation_is_the_complement() {
        let c = compile("(-1 2) : (3 -8)");
        let n = negate(&c);
        assert_eq!(n, compile("#((-1 2) : (3 -8))"));
        for mask in 0..16u32 {
            let pos: Vec<u32> = [1, 2, 3, 8]
                .iter()
                .enumerate()
                .filter(|(i, _)| mask >> i & 1 == 1)
                .map(|(_, &s)| s)
                .collect();
            let (a, b) = (run(&c, &pos), run(&n, &pos));
            assert_ne!(a, b, "{pos:?}");
        }
        // Unknown stays unknown.
        let v = eval(&n, [0.0; 3], None, &mut |_, _| Tri::Unknown);
        assert_eq!(v, Tri::Unknown);
    }

    #[test]
    fn kleene() {
        let c = compile("-1 2");
        let v = eval(&c, [0.0; 3], None, &mut |s, _| {
            if s == 1 { Tri::Unknown } else { Tri::False }
        });
        assert_eq!(v, Tri::False);
        let v = eval(&c, [0.0; 3], None, &mut |s, _| {
            if s == 1 { Tri::Unknown } else { Tri::True }
        });
        assert_eq!(v, Tri::Unknown);
    }

    #[test]
    fn leaves_and_sub_programs() {
        let c = compile("-1 (2 : -3) 4");
        let l: Vec<(u32, bool)> = leaves(&c).collect();
        assert_eq!(l, [(1, false), (2, true), (3, false), (4, true)]);
        // The OR child starts after the AND header, its box word and `-1`.
        assert_eq!(program_at(&c, 3), &compile("2 : -3")[..]);
    }

    /// Node boxes prune exactly as documented: outside the may-be-true box a
    /// node is false, outside the may-be-false box true.
    #[test]
    fn node_boxes_prune() {
        let mut c = compile("-1 -2");
        c[1] = NODE;
        let unit = Aabb {
            lo: [0.0; 3],
            hi: [1.0; 3],
        };
        let boxes = [[unit, Aabb::INFINITE]];
        let mut never = |_: u32, _: bool| -> Tri { panic!("pruned node evaluated a leaf") };
        assert_eq!(
            eval(&c, [2.0, 0.0, 0.0], Some(&boxes), &mut never),
            Tri::False
        );
        let boxes = [[Aabb::INFINITE, unit]];
        assert_eq!(
            eval(&c, [2.0, 0.0, 0.0], Some(&boxes), &mut never),
            Tri::True
        );
        let far = Aabb {
            lo: [5.0; 3],
            hi: [6.0; 3],
        };
        assert_eq!(eval_box(&c, &far, &boxes, &mut never), Tri::True);
        let mut seen = Vec::new();
        leaves_where(&c, &boxes, &mut |b| b.overlaps(&far), &mut |s| seen.push(s));
        assert!(seen.is_empty());
    }
}
