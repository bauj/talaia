//! What a view shows, as the shader reads it (`shader/visibility.wgsl`): per entry, its
//! volume's own material drawn outside and inside the set X an `in` rule names, whether
//! entering it enters X, whether it is worth entering in either state, and whether the
//! rules show its instance in either state (what the level shown draws); then the level
//! shown and whether problems show.

use std::collections::HashMap;

use talaia::Geometry;
use talaia::export::Export;
use talaia_scene::rule::{Matcher, Node};
use wgpu::util::DeviceExt;

use crate::{Error, Gpu, GpuGeometry, NONE, Result};

/// Bit arrays per entry, as `VIS_ARRAYS` in the shader.
const ARRAYS: usize = 8;
const DRAWN_OUT: usize = 0;
const DRAWN_IN: usize = 1;
const ENTERS_X: usize = 2;
const WORTH_OUT: usize = 3;
const WORTH_IN: usize = 4;
const SHOWN_OUT: usize = 5;
const SHOWN_IN: usize = 6;
const GHOST: usize = 7;

/// Where the parts of the visibility buffer start.
pub(crate) struct VisLayout {
    /// Words per bit array.
    pub words: usize,
}

impl VisLayout {
    pub fn new(n_entries: usize) -> VisLayout {
        VisLayout {
            words: n_entries.div_ceil(32).max(1),
        }
    }

    /// Where the flags start (`P.vis_flags`).
    pub fn flags(&self) -> usize {
        ARRAYS * self.words
    }

    /// Every entry drawn and worth entering, every level, problems shown, no ghosts.
    pub fn everything(&self) -> Vec<u32> {
        let mut v = vec![u32::MAX; self.flags()];
        v[ENTERS_X * self.words..(ENTERS_X + 1) * self.words].fill(0);
        v[GHOST * self.words..(GHOST + 1) * self.words].fill(0);
        v.extend([NONE, 1, 0]);
        v
    }
}

/// A visibility uploaded (one buffer per [`GpuGeometry::set_visibility`]).
pub(crate) struct Vis {
    pub buffer: wgpu::Buffer,
    pub ghosts: bool,
}

/// Why a visibility cannot be drawn on the GPU.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Unsupported(pub String);

/// Rules on instances a view draws by (`talaia render --hide`, `--isolate`): an instance
/// is drawn when no `hide` rule selects it and `only` (when given) does. The same rules
/// as the CPU's [`talaia::Visibility::instances`] filter, which the caller builds from
/// them.
#[derive(Clone, Copy, Debug)]
pub struct InstanceRules<'a> {
    pub hide: &'a [Matcher],
    /// For `--isolate R`: the rule `in R`.
    pub only: Option<&'a Matcher>,
}

impl InstanceRules<'_> {
    fn matchers(&self) -> impl Iterator<Item = &Matcher> {
        self.hide.iter().chain(self.only)
    }

    /// Whether the instance `node`, whose states (one per matcher, in [`matchers`]
    /// order) are `states`, is drawn.
    fn draws(&self, node: &Node, states: &[Vec<bool>]) -> bool {
        let n = self.hide.len();
        !self
            .hide
            .iter()
            .zip(states)
            .any(|(m, s)| m.selects(node, s))
            && self.only.is_none_or(|m| m.selects(node, &states[n]))
    }
}

/// A visibility in the shader's terms, built on the CPU from volumes and placements only.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct GpuVisibility {
    /// Per entry: [`ARRAYS`] bit arrays.
    drawn_out: Vec<bool>,
    drawn_in: Vec<bool>,
    enters_x: Vec<bool>,
    shown_out: Vec<bool>,
    shown_in: Vec<bool>,
    /// Per entry and state: entering this entry enters a hidden subtree (`in H`), so
    /// nothing at or below it is worth entering.
    dead_out: Vec<bool>,
    dead_in: Vec<bool>,
    ghost: Vec<bool>,
    pub has_ghosts: bool,
    pub level: Option<u32>,
    pub problems: bool,
}

impl GpuVisibility {
    /// `vis` for the GPU, or why it cannot be: a filter on paths (`instances`,
    /// `problems_of`) is not expressed by volumes and placements.
    pub fn new(
        g: &Geometry,
        e: &Export,
        vis: &talaia::Visibility<'_>,
    ) -> std::result::Result<GpuVisibility, Unsupported> {
        if vis.instances.is_some() {
            return Err(Unsupported(
                "a rule on paths (in, isolate) is not drawn on the GPU yet".into(),
            ));
        }
        if vis.drawn.len() != g.volumes.len() {
            return Err(Unsupported(format!(
                "visibility has {} volume flags for a geometry of {} volumes",
                vis.drawn.len(),
                g.volumes.len()
            )));
        }
        if !vis.ghosts.is_empty() && vis.ghosts.len() != g.volumes.len() {
            return Err(Unsupported(format!(
                "visibility has {} ghost flags for a geometry of {} volumes",
                vis.ghosts.len(),
                g.volumes.len()
            )));
        }
        let drawn: Vec<bool> = e
            .entries
            .iter()
            .map(|en| vis.drawn[en.volume as usize])
            .collect();
        let ghost: Vec<bool> = e
            .entries
            .iter()
            .map(|en| vis.is_ghost(en.volume))
            .collect();
        let has_ghosts = ghost.iter().any(|&b| b);
        let n = e.entries.len();
        Ok(GpuVisibility {
            drawn_in: drawn.clone(),
            drawn_out: drawn,
            enters_x: vec![false; n],
            shown_out: vec![true; n],
            shown_in: vec![true; n],
            dead_out: vec![false; n],
            dead_in: vec![false; n],
            ghost,
            has_ghosts,
            level: vis.level,
            problems: vis.problems,
        })
    }

    /// `vis` for the GPU with its instances drawn by `rules` (design: "Visibility on the
    /// GPU"), or why it cannot be. `vis.instances` must be the filter `rules` make;
    /// `vis.problems_of` is ignored: the GPU detects no overlaps, and an unsupported
    /// solid shows as a problem wherever it is met.
    ///
    /// The shader keeps one bit per level of a path, "inside X". So the rules' states
    /// (one per instance, built from the world down) must take at most two values: the
    /// world's, and one that, once reached, holds below. Each entry then says whether
    /// entering it reaches the second, and whether its instance is drawn in either.
    /// Rules that need more (`path`, two different `in` rules) are refused.
    pub fn with_rules(
        g: &Geometry,
        e: &Export,
        vis: &talaia::Visibility<'_>,
        rules: &InstanceRules<'_>,
    ) -> std::result::Result<GpuVisibility, Unsupported> {
        let plain = talaia::Visibility {
            drawn: vis.drawn.clone(),
            instances: None,
            problems: vis.problems,
            problems_of: None,
            level: vis.level,
            ghosts: vis.ghosts.clone(),
        };
        let mut out = GpuVisibility::new(g, e, &plain)?;
        let t = transitions(g, e, rules)?;
        for (k, en) in e.entries.iter().enumerate() {
            let own = vis.drawn[en.volume as usize];
            out.enters_x[k] = t.enters[k];
            out.shown_out[k] = t.shown[k][0];
            out.shown_in[k] = t.shown[k][1];
            out.drawn_out[k] = own && t.shown[k][0];
            out.drawn_in[k] = own && t.shown[k][1];
            out.dead_out[k] = t.dead[k][0];
            out.dead_in[k] = t.dead[k][1];
        }
        Ok(out)
    }

    /// Whether something drawn may lie in each entry (its volume's own material, an
    /// unsupported solid when problems show, or that below it), in either state of X,
    /// from the export's levels.
    fn worth(&self, e: &Export) -> (Vec<bool>, Vec<bool>) {
        let n = e.entries.len();
        // Per entry and state: 0 unknown, 1 in progress (a cycle: worth it), 2 no, 3 yes.
        let mut memo = vec![[0u8; 2]; n];
        fn go(
            v: &GpuVisibility,
            e: &Export,
            k: usize,
            inside: bool,
            depth: u32,
            memo: &mut [[u8; 2]],
        ) -> bool {
            let inside = inside || v.enters_x[k];
            let s = inside as usize;
            match memo[k][s] {
                1 | 3 => return true,
                2 => return false,
                _ => {}
            }
            let dead = if inside { v.dead_in[k] } else { v.dead_out[k] };
            if dead {
                memo[k][s] = 2;
                return false;
            }
            // Below the level shown nothing is seen, but the entry itself may be at it.
            let drawn = if inside {
                v.drawn_in[k]
            } else {
                v.drawn_out[k]
            };
            // An unsupported solid shows as a problem wherever it is met, as on the CPU,
            // so a subtree holding one is worth entering when problems show. A ghost
            // entry must also be entered so its boundaries are recorded.
            let unsupported = v.problems && e.solids[e.entries[k].solid as usize].unsupported;
            if drawn || v.ghost[k] || unsupported || v.level.is_some() || depth > 64 {
                memo[k][s] = 3;
                return true;
            }
            memo[k][s] = 1;
            let lvl = e.volumes[e.entries[k].volume as usize].level;
            let mut any = false;
            if lvl != NONE {
                let r = e.levels[lvl as usize].entries.range();
                any = r.into_iter().any(|c| go(v, e, c, inside, depth + 1, memo));
            }
            memo[k][s] = if any { 3 } else { 2 };
            any
        }
        let mut out = vec![false; n];
        let mut inn = vec![false; n];
        for k in 0..n {
            out[k] = go(self, e, k, false, 0, &mut memo);
            inn[k] = go(self, e, k, true, 0, &mut memo);
        }
        (out, inn)
    }

    /// The buffer's words.
    fn words(&self, e: &Export) -> Vec<u32> {
        let layout = VisLayout::new(e.entries.len());
        let (worth_out, worth_in) = self.worth(e);
        let mut w = vec![0u32; layout.flags()];
        for (a, bits) in [
            (DRAWN_OUT, &self.drawn_out),
            (DRAWN_IN, &self.drawn_in),
            (ENTERS_X, &self.enters_x),
            (WORTH_OUT, &worth_out),
            (WORTH_IN, &worth_in),
            (SHOWN_OUT, &self.shown_out),
            (SHOWN_IN, &self.shown_in),
            (GHOST, &self.ghost),
        ] {
            for (k, &b) in bits.iter().enumerate() {
                if b {
                    w[a * layout.words + k / 32] |= 1 << (k % 32);
                }
            }
        }
        w.extend([
            self.level.unwrap_or(NONE),
            self.problems as u32,
            self.has_ghosts as u32,
        ]);
        w
    }
}

/// What [`InstanceRules`] become per entry.
struct Transitions {
    /// Entering the entry from outside X enters X.
    enters: Vec<bool>,
    /// Its instance drawn, outside X and inside it.
    shown: Vec<[bool; 2]>,
    /// Entering the entry enters a hidden subtree (`in H`), outside X and inside it.
    dead: Vec<[bool; 2]>,
}

/// The rules' states walked from the world down, level by level (a level once per depth
/// and state, not once per instance), checking that one bit holds them.
fn transitions(
    g: &Geometry,
    e: &Export,
    rules: &InstanceRules<'_>,
) -> std::result::Result<Transitions, Unsupported> {
    let ms: Vec<&Matcher> = rules.matchers().collect();
    let world_states: Vec<Vec<bool>> = ms.iter().map(|m| m.world_state(g)).collect();
    // The states seen: index 0, the world's (outside X); 1, inside X.
    let mut seen: Vec<Vec<Vec<bool>>> = vec![world_states.clone()];
    let too_much = || {
        Unsupported(
            "these rules need more than one bit per level on the GPU (a `path` rule, or two \
             different `in` rules)"
                .into(),
        )
    };
    let n = e.entries.len();
    // Per entry: the state entering it leads to, from each state (None: not met).
    let mut to: Vec<[Option<u8>; 2]> = vec![[None; 2]; n];
    let mut shown: Vec<[Option<bool>; 2]> = vec![[None; 2]; n];
    let mut dead: Vec<[bool; 2]> = vec![[false; 2]; n];
    let world_level = e.volumes[e.world as usize].level;
    let mut todo: Vec<(u32, usize, u8)> = Vec::new();
    let mut done: HashMap<(u32, usize, u8), ()> = HashMap::new();
    if world_level != NONE {
        todo.push((world_level, 0, 0));
        done.insert((world_level, 0, 0), ());
    }
    while let Some((level, depth, bit)) = todo.pop() {
        let parent_states = seen[bit as usize].clone();
        for k in e.levels[level as usize].entries.range() {
            let en = &e.entries[k];
            let mut states = parent_states.clone();
            let mut node = Node {
                depth,
                placement: None,
                volume: g.world,
            };
            for &p in &e.chains[en.chain.range()] {
                node = Node {
                    depth: node.depth + 1,
                    placement: Some(p),
                    volume: g.placements[p as usize].volume,
                };
                for (m, s) in ms.iter().zip(states.iter_mut()) {
                    let mut cur = vec![false; m.state_len()];
                    m.state(g, &node, Some(s), &mut cur);
                    *s = cur;
                }
            }
            let from = bit as usize;
            // Entering a `hide: in H` subtree is a terminal dead end (nothing at or below
            // it can ever be drawn), so it does not need its own state bit on the GPU.
            let hidden_subtree = rules
                .hide
                .iter()
                .zip(&states)
                .any(|(m, s)| m.selects_subtree(s));
            if hidden_subtree {
                if to[k][from].is_some_and(|t| t != bit) {
                    return Err(too_much());
                }
                to[k][from] = Some(bit);
                if shown[k][from].is_some_and(|d| d) {
                    return Err(too_much());
                }
                shown[k][from] = Some(false);
                dead[k][from] = true;
                continue;
            }
            let next = match seen.iter().position(|s| *s == states) {
                Some(i) => i as u8,
                None if seen.len() < 2 => {
                    seen.push(states.clone());
                    1
                }
                None => return Err(too_much()),
            };
            // Once inside X, a path stays inside.
            if bit == 1 && next == 0 {
                return Err(too_much());
            }
            if to[k][from].is_some_and(|t| t != next) {
                return Err(too_much());
            }
            to[k][from] = Some(next);
            let draws = rules.draws(&node, &states);
            if shown[k][next as usize].is_some_and(|d| d != draws) {
                return Err(too_much());
            }
            shown[k][next as usize] = Some(draws);
            let below = e.volumes[en.volume as usize].level;
            if below != NONE {
                let key = (below, node.depth, next);
                if done.insert(key, ()).is_none() {
                    todo.push(key);
                }
            }
        }
    }
    Ok(Transitions {
        enters: to.iter().map(|t| t[0] == Some(1)).collect(),
        shown: shown
            .iter()
            .map(|s| [s[0].unwrap_or(false), s[1].unwrap_or(false)])
            .collect(),
        dead,
    })
}

impl GpuGeometry {
    /// Draw `vis` from now on (jobs made before keep the visibility they were made
    /// with). `e` is the export this geometry was uploaded from.
    pub fn set_visibility(&self, gpu: &Gpu, e: &Export, vis: &GpuVisibility) -> Result<()> {
        if e.entries.len() != self.n_entries || e.volumes.len() != self.n_volumes {
            return Err(Error::Invalid("visibility of another geometry".into()));
        }
        let buffer = gpu
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("visibility"),
                contents: bytemuck::cast_slice(&vis.words(e)),
                usage: wgpu::BufferUsages::STORAGE,
            });
        *self.vis.lock().expect("visibility lock") = std::sync::Arc::new(Vis {
            buffer,
            ghosts: vis.has_ghosts,
        });
        Ok(())
    }

    /// Whether the current visibility has any ghost volumes.
    pub fn has_ghosts(&self) -> bool {
        self.current_vis().ghosts
    }

    pub(crate) fn current_vis(&self) -> std::sync::Arc<Vis> {
        self.vis.lock().expect("visibility lock").clone()
    }

    /// Where the visibility's flags start (`P.vis_flags`).
    pub(crate) fn vis_flags(&self) -> u32 {
        VisLayout::new(self.n_entries).flags() as u32
    }
}
