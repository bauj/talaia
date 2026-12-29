//! Selection rules (design.md, section 8.1): sets of instances of a geometry, as the
//! viewer selects, hides and ghosts them and as `talaia bbox --select` takes them. After
//! llevant's `query.rs`, by name instead of number.
//!
//! An **instance** is a node of the placement tree: the world, or a path of placements
//! from it (ROOT's physical nodes, assemblies included). A rule says, for each
//! instance, whether it is selected:
//!
//! | Text | Instances |
//! |---|---|
//! | `pv "ECAL*"`, `pv A B` | of placements with those names |
//! | `lv "Absorber*"` | of volumes with those names |
//! | `solid "*Trd"` | of volumes whose solid has those names |
//! | `mat G4_AIR` | of volumes of those materials |
//! | `path /World/cave/ITS*` | at that path: the world volume's name, then a placement name per level, each `NAME` or `NAME[copy]` |
//! | `in <q>` | `<q>` and everything below it |
//! | `all` | every instance |
//! | `a & b`, `a and b` | both |
//! | `a \| b`, `a or b`, `a, b` | either |
//! | `!a`, `not a`, `(...)` | all but; grouping |
//!
//! Names are patterns: `*` stands for any text, `?` for one character. A name matches as
//! written, or without ROOT's `0x…` suffix. A pattern is a bare word, or quoted when it
//! holds spaces, operators or a keyword. `shown`, `overlapping` and `protruding` are
//! read, but need a view or a check to mean something (the viewer, milestone 4).
//!
//! `not` binds tightest, then `and`, then `or`. A rule's `Display` gives the text back
//! in this form, so it round-trips.

use std::fmt;

use talaia::Geometry;
use talaia::geometry::VolumeKind;

/// A rule selecting instances of a geometry.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub enum Rule {
    /// Instances of placements with these names (patterns).
    Placements(Vec<String>),
    /// Instances of volumes with these names.
    Volumes(Vec<String>),
    /// Instances of volumes whose solid has these names.
    Solids(Vec<String>),
    /// Instances of volumes made of these materials.
    Materials(Vec<String>),
    /// The instances at this path: the world volume's name, then a placement per level.
    Path(Vec<String>),
    /// The rule's instances and everything below them.
    Inside(Box<Rule>),
    All,
    /// What a view shows (the viewer).
    Shown,
    /// Volumes with an overlap or a protrusion from the last check (milestone 4).
    Overlapping,
    Protruding,
    And(Box<Rule>, Box<Rule>),
    Or(Box<Rule>, Box<Rule>),
    Not(Box<Rule>),
}

impl Rule {
    pub fn and(self, o: Rule) -> Rule {
        Rule::And(Box::new(self), Box::new(o))
    }

    pub fn or(self, o: Rule) -> Rule {
        Rule::Or(Box::new(self), Box::new(o))
    }

    #[allow(clippy::should_implement_trait)]
    pub fn not(self) -> Rule {
        Rule::Not(Box::new(self))
    }

    /// The rule as a [`Matcher`] for `g`. An error for a name that matches nothing (a
    /// typo, most often) and for terms that need a view or a check.
    pub fn compile(&self, g: &Geometry) -> Result<Matcher, String> {
        let mut m = Matcher {
            ops: Vec::new(),
            slots: Vec::new(),
            root: 0,
        };
        m.root = m.compile(self, g)?;
        Ok(m)
    }
}

impl std::str::FromStr for Rule {
    type Err = String;

    fn from_str(s: &str) -> Result<Rule, String> {
        let toks = lex(s)?;
        let mut p = Parser { t: &toks, k: 0 };
        let r = p.or()?;
        match p.peek() {
            None => Ok(r),
            Some(t) => Err(format!("unexpected `{}`", t.text())),
        }
    }
}

/// `p` quoted, so that it reads back whatever it holds.
fn quoted(p: &str) -> String {
    format!("\"{}\"", p.replace('\\', "\\\\").replace('"', "\\\""))
}

impl fmt::Display for Rule {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let names = |f: &mut fmt::Formatter<'_>, key: &str, v: &[String]| {
            write!(f, "{key}")?;
            for p in v {
                write!(f, " {}", quoted(p))?;
            }
            Ok(())
        };
        // Operands that bind more loosely than their operator are parenthesised.
        let wrap = |f: &mut fmt::Formatter<'_>, r: &Rule, loose: bool| {
            if loose {
                write!(f, "({r})")
            } else {
                write!(f, "{r}")
            }
        };
        match self {
            Rule::Placements(v) => names(f, "pv", v),
            Rule::Volumes(v) => names(f, "lv", v),
            Rule::Solids(v) => names(f, "solid", v),
            Rule::Materials(v) => names(f, "mat", v),
            Rule::Path(c) => write!(f, "path {}", quoted(&format!("/{}", c.join("/")))),
            Rule::Inside(r) => {
                write!(f, "in ")?;
                wrap(f, r, matches!(**r, Rule::And(..) | Rule::Or(..)))
            }
            Rule::All => write!(f, "all"),
            Rule::Shown => write!(f, "shown"),
            Rule::Overlapping => write!(f, "overlapping"),
            Rule::Protruding => write!(f, "protruding"),
            Rule::And(a, b) => {
                wrap(f, a, matches!(**a, Rule::Or(..)))?;
                write!(f, " and ")?;
                wrap(f, b, matches!(**b, Rule::Or(..) | Rule::And(..)))
            }
            Rule::Or(a, b) => {
                write!(f, "{a} or ")?;
                wrap(f, b, matches!(**b, Rule::Or(..)))
            }
            Rule::Not(r) => {
                write!(f, "not ")?;
                wrap(f, r, matches!(**r, Rule::And(..) | Rule::Or(..)))
            }
        }
    }
}

// ----- matching -----

/// Whether `name` matches the pattern `p` (`*` any text, `?` one character).
pub fn glob(p: &str, name: &str) -> bool {
    let (p, s): (Vec<char>, Vec<char>) = (p.chars().collect(), name.chars().collect());
    // The usual backtracking over the last `*`.
    let (mut i, mut j) = (0, 0);
    let (mut star, mut mark) = (None, 0);
    while j < s.len() {
        if i < p.len() && (p[i] == '?' || p[i] == s[j]) {
            i += 1;
            j += 1;
        } else if i < p.len() && p[i] == '*' {
            star = Some(i);
            mark = j;
            i += 1;
        } else if let Some(k) = star {
            i = k + 1;
            mark += 1;
            j = mark;
        } else {
            return false;
        }
    }
    p[i..].iter().all(|&c| c == '*')
}

/// `name` without ROOT's `0x…` suffix.
pub fn short(name: &str) -> &str {
    match name.rfind("0x") {
        Some(i) if i + 2 < name.len() && name[i + 2..].chars().all(|c| c.is_ascii_hexdigit()) => {
            &name[..i]
        }
        _ => name,
    }
}

/// Whether `name` matches the pattern `p`, as written or without its `0x…` suffix.
fn matches(p: &str, name: &str) -> bool {
    glob(p, name) || glob(p, short(name))
}

fn any(v: &[String], name: &str) -> bool {
    v.iter().any(|p| matches(p, name))
}

/// An instance, as a [`Matcher`] sees it.
#[derive(Clone, Copy, Debug)]
pub struct Node {
    /// Placements from the world: 0 for the world itself.
    pub depth: usize,
    /// The last placement; `None` for the world.
    pub placement: Option<u32>,
    pub volume: u32,
}

#[derive(Clone, Debug)]
enum Op {
    /// Per placement whether it matches, and per volume whether one below it does.
    Placement(Vec<bool>, Vec<bool>),
    /// Per volume whether it matches, and whether one below it does.
    Volume(Vec<bool>, Vec<bool>),
    /// Slot of the path's prefix, number of levels.
    Path(usize, usize),
    Inside(usize),
    Const(bool),
    And(usize, usize),
    Or(usize, usize),
    Not(usize),
}

#[derive(Clone, Debug)]
enum Slot {
    /// Holds whether the op holds here or above.
    Inside(usize),
    /// Holds whether the path's components match down to here.
    Path(Vec<String>),
}

/// A rule compiled for one geometry. Instances are matched from the world down: each
/// node's [`Matcher::state`] is built from its parent's.
#[derive(Clone, Debug)]
pub struct Matcher {
    ops: Vec<Op>,
    slots: Vec<Slot>,
    root: usize,
}

impl Matcher {
    fn push(&mut self, op: Op) -> usize {
        self.ops.push(op);
        self.ops.len() - 1
    }

    fn compile(&mut self, r: &Rule, g: &Geometry) -> Result<usize, String> {
        let check = |what: &str, v: &[String], names: &mut dyn Iterator<Item = &str>| {
            let names: Vec<&str> = names.collect();
            match v.iter().find(|p| !names.iter().any(|n| matches(p, n))) {
                Some(p) => Err(format!("no {what} named {}", quoted(p))),
                None => Ok(()),
            }
        };
        Ok(match r {
            Rule::Placements(v) => {
                check(
                    "placement",
                    v,
                    &mut g.placements.iter().map(|p| p.name.as_str()),
                )?;
                let m: Vec<bool> = g.placements.iter().map(|p| any(v, &p.name)).collect();
                let below = below(g, &|p| m[p as usize]);
                self.push(Op::Placement(m, below))
            }
            Rule::Volumes(v) => {
                check("volume", v, &mut g.volumes.iter().map(|x| x.name.as_str()))?;
                let m = g.volumes.iter().map(|x| any(v, &x.name)).collect();
                self.volume_op(g, m)
            }
            Rule::Solids(v) => {
                check("solid", v, &mut g.solids.iter().map(|s| s.name.as_str()))?;
                let m = g
                    .volumes
                    .iter()
                    .map(|x| match x.kind {
                        VolumeKind::Solid { solid, .. } => any(v, &g.solids[solid as usize].name),
                        VolumeKind::Assembly => false,
                    })
                    .collect();
                self.volume_op(g, m)
            }
            Rule::Materials(v) => {
                check(
                    "material",
                    v,
                    &mut g.materials.iter().map(|m| m.name.as_str()),
                )?;
                let m = g
                    .volumes
                    .iter()
                    .map(|x| match x.kind {
                        VolumeKind::Solid { material, .. } => {
                            any(v, &g.materials[material as usize].name)
                        }
                        VolumeKind::Assembly => false,
                    })
                    .collect();
                self.volume_op(g, m)
            }
            Rule::Path(c) => {
                if c.is_empty() {
                    return Err("`path` needs at least the world's name".into());
                }
                self.slots.push(Slot::Path(c.clone()));
                let s = self.slots.len() - 1;
                self.push(Op::Path(s, c.len()))
            }
            Rule::Inside(r) => {
                // Inner slots first: a slot only reads slots before it.
                let inner = self.compile(r, g)?;
                self.slots.push(Slot::Inside(inner));
                let s = self.slots.len() - 1;
                self.push(Op::Inside(s))
            }
            Rule::All => self.push(Op::Const(true)),
            Rule::Shown => return Err("`shown` needs a view (the viewer)".into()),
            Rule::Overlapping | Rule::Protruding => {
                return Err(format!("`{r}` needs the results of a check (milestone 4)"));
            }
            Rule::And(a, b) => {
                let (a, b) = (self.compile(a, g)?, self.compile(b, g)?);
                self.push(Op::And(a, b))
            }
            Rule::Or(a, b) => {
                let (a, b) = (self.compile(a, g)?, self.compile(b, g)?);
                self.push(Op::Or(a, b))
            }
            Rule::Not(a) => {
                let a = self.compile(a, g)?;
                self.push(Op::Not(a))
            }
        })
    }

    fn volume_op(&mut self, g: &Geometry, m: Vec<bool>) -> usize {
        let below = below(g, &|p| m[g.placements[p as usize].volume as usize]);
        self.push(Op::Volume(m, below))
    }

    /// Whether the rule may select an instance below one of volume `v`, whose state is
    /// `cur`: false only when none can be. Walks skip such subtrees.
    pub fn may_select_below(&self, v: u32, cur: &[bool]) -> bool {
        self.may(self.root, v, cur)
    }

    fn may(&self, op: usize, v: u32, cur: &[bool]) -> bool {
        match &self.ops[op] {
            Op::Placement(_, below) | Op::Volume(_, below) => below[v as usize],
            // A path whose prefix still matches; anything inside a selected instance.
            Op::Path(s, _) | Op::Inside(s) if cur[*s] => true,
            Op::Path(..) => false,
            Op::Inside(s) => match self.slots[*s] {
                Slot::Inside(inner) => self.may(inner, v, cur),
                Slot::Path(_) => unreachable!("an `in` slot"),
            },
            Op::Const(b) => *b,
            Op::And(a, b) => self.may(*a, v, cur) && self.may(*b, v, cur),
            Op::Or(a, b) => self.may(*a, v, cur) || self.may(*b, v, cur),
            Op::Not(_) => true,
        }
    }

    /// The state of the world node: what its daughters' states are built from.
    pub fn world_state(&self, g: &Geometry) -> Vec<bool> {
        let node = Node {
            depth: 0,
            placement: None,
            volume: g.world,
        };
        let mut s = vec![false; self.slots.len()];
        self.state(g, &node, None, &mut s);
        s
    }

    /// Fill `cur` with the state of `node`, from its parent's (`None` for the world).
    pub fn state(&self, g: &Geometry, node: &Node, parent: Option<&[bool]>, cur: &mut [bool]) {
        for (i, slot) in self.slots.iter().enumerate() {
            let above = parent.is_some_and(|p| p[i]);
            cur[i] = match slot {
                Slot::Inside(op) => above || self.eval(*op, node, cur),
                Slot::Path(c) => {
                    (node.depth == 0 || above)
                        && node.depth < c.len()
                        && component(g, &c[node.depth], node)
                }
            };
        }
    }

    /// Whether the rule selects `node`, whose state is `cur`.
    pub fn selects(&self, node: &Node, cur: &[bool]) -> bool {
        self.eval(self.root, node, cur)
    }

    /// Whether the rule selects `node` **and every descendant below it** (true when the
    /// root is `in (...)` and its slot is active in `cur`).
    pub fn selects_subtree(&self, cur: &[bool]) -> bool {
        matches!(self.ops[self.root], Op::Inside(s) if cur[s])
    }

    fn eval(&self, op: usize, node: &Node, cur: &[bool]) -> bool {
        match &self.ops[op] {
            Op::Placement(m, _) => node.placement.is_some_and(|p| m[p as usize]),
            Op::Volume(m, _) => m[node.volume as usize],
            Op::Path(s, len) => cur[*s] && node.depth + 1 == *len,
            Op::Inside(s) => cur[*s],
            Op::Const(b) => *b,
            Op::And(a, b) => self.eval(*a, node, cur) && self.eval(*b, node, cur),
            Op::Or(a, b) => self.eval(*a, node, cur) || self.eval(*b, node, cur),
            Op::Not(a) => !self.eval(*a, node, cur),
        }
    }

    /// Whether the rule selects the instance at `path` (placements from the world down;
    /// empty for the world), its states built from the world down. For views, which
    /// ask this of every segment a ray meets.
    pub fn selects_path(&self, g: &Geometry, path: &[u32]) -> bool {
        let n = self.slots.len();
        let mut above = vec![false; n];
        let mut cur = vec![false; n];
        let world = Node {
            depth: 0,
            placement: None,
            volume: g.world,
        };
        self.state(g, &world, None, &mut cur);
        let mut node = world;
        for (k, &p) in path.iter().enumerate() {
            std::mem::swap(&mut above, &mut cur);
            node = Node {
                depth: k + 1,
                placement: Some(p),
                volume: g.placements[p as usize].volume,
            };
            self.state(g, &node, Some(&above), &mut cur);
        }
        self.selects(&node, &cur)
    }

    /// Slots per node state.
    pub fn state_len(&self) -> usize {
        self.slots.len()
    }

    /// Per logical volume, whether at least one reachable instance of it is selected by
    /// this rule. Memoises `(volume, state)` (plus depth when `path` slots exist) so
    /// deep repeated trees like ATLAS (29 M instances, 9.5 k volumes) finish in a few
    /// milliseconds.
    pub fn matching_volumes(&self, g: &Geometry) -> Vec<bool> {
        use std::collections::HashSet;
        let has_path = self.slots.iter().any(|s| matches!(s, Slot::Path(_)));
        let mut matched = vec![false; g.volumes.len()];
        let world_node = Node {
            depth: 0,
            placement: None,
            volume: g.world,
        };
        let world_state = self.world_state(g);
        if self.selects(&world_node, &world_state) {
            matched[g.world as usize] = true;
        }
        // Key: (volume, depth_if_path, state).
        let mut seen: HashSet<(u32, usize, Vec<bool>)> = HashSet::new();
        let mut stack: Vec<(u32, usize, Vec<bool>)> = Vec::new();
        let root_key = (g.world, 0, world_state);
        seen.insert(root_key.clone());
        stack.push(root_key);
        let n_slots = self.slots.len();
        let mut cur = vec![false; n_slots];
        while let Some((vol, depth, parent_state)) = stack.pop() {
            if !self.may_select_below(vol, &parent_state) {
                continue;
            }
            let first = g.first_placement(vol);
            for (k, pl) in g.placements_of(vol).iter().enumerate() {
                let p = first + k as u32;
                let next_depth = depth + 1;
                let node = Node {
                    depth: next_depth,
                    placement: Some(p),
                    volume: pl.volume,
                };
                self.state(g, &node, Some(&parent_state), &mut cur);
                if self.selects(&node, &cur) {
                    matched[pl.volume as usize] = true;
                }
                if !g.placements_of(pl.volume).is_empty() && self.may_select_below(pl.volume, &cur)
                {
                    let key = (pl.volume, if has_path { next_depth } else { 0 }, cur.clone());
                    if seen.insert(key.clone()) {
                        stack.push(key);
                    }
                }
            }
        }
        matched
    }
}

/// Per volume, whether a placement below it (at any depth) is one `hit` holds for.
fn below(g: &Geometry, hit: &dyn Fn(u32) -> bool) -> Vec<bool> {
    fn of(g: &Geometry, v: u32, hit: &dyn Fn(u32) -> bool, memo: &mut [Option<bool>]) -> bool {
        if let Some(b) = memo[v as usize] {
            return b;
        }
        // Readers refuse cycles; a placeholder keeps a bad geometry from recursing forever.
        memo[v as usize] = Some(false);
        let first = g.first_placement(v);
        let b = (0..g.placements_of(v).len() as u32).any(|k| {
            let p = first + k;
            hit(p) || of(g, g.placements[p as usize].volume, hit, memo)
        });
        memo[v as usize] = Some(b);
        b
    }
    let mut memo = vec![None; g.volumes.len()];
    (0..g.volumes.len() as u32)
        .map(|v| of(g, v, hit, &mut memo))
        .collect()
}

/// Whether one component of a path matches `node`: the world volume's name at depth 0,
/// else the placement's name, or `NAME[copy]`.
fn component(g: &Geometry, c: &str, node: &Node) -> bool {
    match node.placement {
        None => matches(c, &g.volumes[node.volume as usize].name),
        Some(p) => {
            let pl = &g.placements[p as usize];
            matches(c, &pl.name)
                || (c.contains('[')
                    && (glob(c, &format!("{}[{}]", pl.name, pl.copy_number))
                        || glob(c, &format!("{}[{}]", short(&pl.name), pl.copy_number))))
        }
    }
}

// ----- text -----

#[derive(Clone, Debug, PartialEq)]
enum Tok {
    /// A bare word: a keyword or a pattern.
    Word(String),
    /// A quoted pattern.
    Text(String),
    And,
    Or,
    Not,
    Open,
    Close,
}

impl Tok {
    fn text(&self) -> String {
        match self {
            Tok::Word(w) => w.clone(),
            Tok::Text(t) => quoted(t),
            Tok::And => "&".into(),
            Tok::Or => "|".into(),
            Tok::Not => "!".into(),
            Tok::Open => "(".into(),
            Tok::Close => ")".into(),
        }
    }
}

const OPERATORS: &str = "&|,!~()\"";

fn lex(s: &str) -> Result<Vec<Tok>, String> {
    let mut out = Vec::new();
    let mut chars = s.chars().peekable();
    while let Some(&ch) = chars.peek() {
        match ch {
            c if c.is_whitespace() => {
                chars.next();
            }
            '"' => {
                chars.next();
                let mut t = String::new();
                loop {
                    match chars.next() {
                        Some('"') => break,
                        Some('\\') => match chars.next() {
                            Some(c) => t.push(c),
                            None => return Err("missing `\"`".into()),
                        },
                        Some(c) => t.push(c),
                        None => return Err("missing `\"`".into()),
                    }
                }
                out.push(Tok::Text(t));
            }
            '&' => {
                chars.next();
                out.push(Tok::And);
            }
            '|' | ',' => {
                chars.next();
                out.push(Tok::Or);
            }
            '!' | '~' => {
                chars.next();
                out.push(Tok::Not);
            }
            '(' => {
                chars.next();
                out.push(Tok::Open);
            }
            ')' => {
                chars.next();
                out.push(Tok::Close);
            }
            _ => {
                let mut w = String::new();
                while let Some(&c) = chars.peek() {
                    if c.is_whitespace() || OPERATORS.contains(c) {
                        break;
                    }
                    w.push(c);
                    chars.next();
                }
                out.push(match w.to_ascii_lowercase().as_str() {
                    "and" => Tok::And,
                    "or" => Tok::Or,
                    "not" => Tok::Not,
                    _ => Tok::Word(w),
                });
            }
        }
    }
    Ok(out)
}

#[derive(Clone, Copy, Debug, PartialEq)]
enum Key {
    Placements,
    Volumes,
    Solids,
    Materials,
    Path,
    Inside,
    All,
    Shown,
    Overlapping,
    Protruding,
}

fn keyword(w: &str) -> Option<Key> {
    Some(match w.to_ascii_lowercase().as_str() {
        "pv" | "placement" | "placements" => Key::Placements,
        "lv" | "volume" | "volumes" => Key::Volumes,
        "solid" | "solids" => Key::Solids,
        "mat" | "material" | "materials" => Key::Materials,
        "path" => Key::Path,
        "in" | "inside" => Key::Inside,
        "all" => Key::All,
        "shown" | "visible" => Key::Shown,
        "overlapping" => Key::Overlapping,
        "protruding" => Key::Protruding,
        _ => return None,
    })
}

struct Parser<'a> {
    t: &'a [Tok],
    k: usize,
}

impl Parser<'_> {
    fn peek(&self) -> Option<&Tok> {
        self.t.get(self.k)
    }

    fn or(&mut self) -> Result<Rule, String> {
        let mut r = self.and()?;
        while self.peek() == Some(&Tok::Or) {
            self.k += 1;
            r = r.or(self.and()?);
        }
        Ok(r)
    }

    fn and(&mut self) -> Result<Rule, String> {
        let mut r = self.unary()?;
        while self.peek() == Some(&Tok::And) {
            self.k += 1;
            r = r.and(self.unary()?);
        }
        Ok(r)
    }

    /// Patterns after a keyword: quoted texts, and bare words that are not keywords.
    fn patterns(&mut self, key: &str) -> Result<Vec<String>, String> {
        let mut v = Vec::new();
        loop {
            match self.peek() {
                Some(Tok::Text(t)) => v.push(t.clone()),
                Some(Tok::Word(w)) if keyword(w).is_none() => v.push(w.clone()),
                _ => break,
            }
            self.k += 1;
        }
        if v.is_empty() {
            return Err(format!("`{key}` needs names (`{key} \"NAME*\"`)"));
        }
        Ok(v)
    }

    fn unary(&mut self) -> Result<Rule, String> {
        match self.peek().cloned() {
            Some(Tok::Not) => {
                self.k += 1;
                Ok(self.unary()?.not())
            }
            Some(Tok::Open) => {
                self.k += 1;
                let r = self.or()?;
                if self.peek() != Some(&Tok::Close) {
                    return Err("missing `)`".into());
                }
                self.k += 1;
                Ok(r)
            }
            Some(Tok::Word(w)) => {
                let Some(key) = keyword(&w) else {
                    return Err(format!(
                        "unknown word `{w}` (pv, lv, solid, mat, path, in, all; a name \
                         goes after one of them)"
                    ));
                };
                self.k += 1;
                Ok(match key {
                    Key::Placements => Rule::Placements(self.patterns(&w)?),
                    Key::Volumes => Rule::Volumes(self.patterns(&w)?),
                    Key::Solids => Rule::Solids(self.patterns(&w)?),
                    Key::Materials => Rule::Materials(self.patterns(&w)?),
                    Key::Path => {
                        let p = self.patterns(&w)?;
                        if p.len() > 1 {
                            return Err(format!("`path` takes one path, got {}", p.len()));
                        }
                        let Some(rest) = p[0].strip_prefix('/') else {
                            return Err(format!("a path starts with `/`: `{}`", p[0]));
                        };
                        let c: Vec<String> = rest.split('/').map(str::to_string).collect();
                        if c.iter().any(String::is_empty) {
                            return Err(format!("empty level in path `{}`", p[0]));
                        }
                        Rule::Path(c)
                    }
                    Key::Inside => Rule::Inside(Box::new(self.unary()?)),
                    Key::All => Rule::All,
                    Key::Shown => Rule::Shown,
                    Key::Overlapping => Rule::Overlapping,
                    Key::Protruding => Rule::Protruding,
                })
            }
            Some(t) => Err(format!("unexpected `{}`", t.text())),
            None => Err("rule ends too soon".into()),
        }
    }
}

#[cfg(test)]
mod tests;
