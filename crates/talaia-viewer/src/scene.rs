//! What is shown (llevant `scene.rs`, `command.rs`): the [`Scene`], changed only by
//! [`Edit`]s, which a [`History`] undoes as whole scenes. Moving the camera or the
//! slice is not an edit.

use serde::{Deserialize, Serialize};
use talaia::{Cutaway, Vec3};
use talaia_render::colours::ColourBy;
use talaia_scene::{Hiding, Rule};

use crate::cuts::CutState;

/// A 3D point marked by the user, drawn with a banner in both views and saved with the view.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Pin {
    pub point: Vec3,
    /// Optional user note, shown as the banner's title.
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub note: String,
}

#[derive(Clone, Debug, PartialEq)]
pub struct Scene {
    pub colour_by: ColourBy,
    pub hiding: Hiding,
    /// Cuts of the 3D view: planes, wedges, boxes.
    pub cuts: Vec<CutState>,
    /// Indices into `cuts` that are turned off (ascending): kept, cutting nothing.
    pub cuts_off: Vec<usize>,
    /// Pinned 3D points with optional notes.
    pub pins: Vec<Pin>,
}

impl Default for Scene {
    fn default() -> Scene {
        Scene {
            colour_by: ColourBy::Volume,
            hiding: Hiding::default(),
            cuts: Vec::new(),
            cuts_off: Vec::new(),
            pins: Vec::new(),
        }
    }
}

impl Scene {
    /// Whether cut `k` is enabled.
    pub fn cut_on(&self, k: usize) -> bool {
        !self.cuts_off.contains(&k)
    }

    /// All enabled cuts with their indices.
    pub fn cuts_on(&self) -> impl Iterator<Item = (usize, &CutState)> {
        self.cuts
            .iter()
            .enumerate()
            .filter(|(k, _)| self.cut_on(*k))
    }

    /// Combined cutaway of all enabled cuts.
    pub fn cutaway(&self) -> Cutaway {
        let mut c = Cutaway::none();
        for (_, cut) in self.cuts_on() {
            c = c.union(cut.cutaway());
        }
        c
    }
}

/// A change of the scene.
#[derive(Clone, Debug, PartialEq)]
pub enum Edit {
    Colour(ColourBy),
    HideAir(bool),
    ToggleMaterial(String),
    HideRule(Rule),
    RemoveHideRule(usize),
    GhostRule(Rule),
    UnghostRule(Rule),
    RemoveGhostRule(usize),
    ClearGhosts,
    Isolate(Option<Rule>),
    Level(Option<u32>),
    ShowAll,
    AddCut(CutState),
    SetCut(usize, CutState),
    RemoveCut(usize),
    ClearCuts,
    CutOn(usize, bool),
    AddPin(Pin),
    PinNote(usize, String),
    RemovePin(usize),
    ClearPins,
    ApplyScene {
        name: String,
        scene: Box<Scene>,
        keep_pins: bool,
    },
}

impl Edit {
    pub fn name(&self) -> String {
        match self {
            Edit::Colour(by) => format!("colour by {}", by.name()),
            Edit::HideAir(true) => "hide air/gas".into(),
            Edit::HideAir(false) => "show air/gas".into(),
            Edit::ToggleMaterial(m) => format!("toggle material {m}"),
            Edit::HideRule(r) => format!("hide {r}"),
            Edit::RemoveHideRule(_) => "remove hide rule".into(),
            Edit::GhostRule(r) => format!("ghost {r}"),
            Edit::UnghostRule(r) => format!("unghost {r}"),
            Edit::RemoveGhostRule(_) => "remove ghost rule".into(),
            Edit::ClearGhosts => "no ghosts".into(),
            Edit::Isolate(Some(r)) => format!("isolate {r}"),
            Edit::Isolate(None) => "stop isolating".into(),
            Edit::Level(Some(n)) => format!("level {n}"),
            Edit::Level(None) => "all levels".into(),
            Edit::ShowAll => "show all".into(),
            Edit::AddCut(c) => format!("add {}", c.describe()),
            Edit::SetCut(_, c) => format!("move {}", c.describe()),
            Edit::RemoveCut(_) => "remove cut".into(),
            Edit::ClearCuts => "remove all cuts".into(),
            Edit::CutOn(_, true) => "enable cut".into(),
            Edit::CutOn(_, false) => "disable cut".into(),
            Edit::AddPin(_) => "pin point".into(),
            Edit::PinNote(_, _) => "edit pin note".into(),
            Edit::RemovePin(_) => "remove pin".into(),
            Edit::ClearPins => "remove all pins".into(),
            Edit::ApplyScene { name, .. } => name.clone(),
        }
    }

    fn apply(&self, s: &mut Scene) {
        match self {
            Edit::Colour(by) => s.colour_by = *by,
            Edit::HideAir(b) => s.hiding.hide_air = *b,
            Edit::ToggleMaterial(m) => s.hiding.toggle_material(m),
            Edit::HideRule(r) => {
                if !s.hiding.hide.contains(r) {
                    s.hiding.hide.push(r.clone());
                }
            }
            Edit::RemoveHideRule(i) => {
                if *i < s.hiding.hide.len() {
                    s.hiding.hide.remove(*i);
                }
            }
            Edit::GhostRule(r) => {
                if !s.hiding.ghost.contains(r) {
                    s.hiding.ghost.push(r.clone());
                }
            }
            Edit::UnghostRule(r) => {
                s.hiding.ghost.retain(|x| x != r);
            }
            Edit::RemoveGhostRule(i) => {
                if *i < s.hiding.ghost.len() {
                    s.hiding.ghost.remove(*i);
                }
            }
            Edit::ClearGhosts => s.hiding.clear_ghosts(),
            Edit::Isolate(r) => s.hiding.isolate = r.clone(),
            Edit::Level(l) => s.hiding.level = *l,
            Edit::ShowAll => s.hiding.show_all(),
            Edit::AddCut(c) => s.cuts.push(*c),
            Edit::SetCut(i, c) => {
                if let Some(slot) = s.cuts.get_mut(*i) {
                    *slot = *c;
                }
            }
            Edit::RemoveCut(i) => {
                if *i < s.cuts.len() {
                    s.cuts.remove(*i);
                    s.cuts_off.retain(|&k| k != *i);
                    for k in &mut s.cuts_off {
                        if *k > *i {
                            *k -= 1;
                        }
                    }
                }
            }
            Edit::ClearCuts => {
                s.cuts.clear();
                s.cuts_off.clear();
            }
            Edit::CutOn(i, on) => {
                if *i < s.cuts.len() {
                    if *on {
                        s.cuts_off.retain(|&k| k != *i);
                    } else if !s.cuts_off.contains(i) {
                        s.cuts_off.push(*i);
                        s.cuts_off.sort_unstable();
                    }
                }
            }
            Edit::AddPin(p) => s.pins.push(p.clone()),
            Edit::PinNote(i, note) => {
                if let Some(p) = s.pins.get_mut(*i) {
                    p.note = note.clone();
                }
            }
            Edit::RemovePin(i) => {
                if *i < s.pins.len() {
                    s.pins.remove(*i);
                }
            }
            Edit::ClearPins => s.pins.clear(),
            Edit::ApplyScene {
                scene, keep_pins, ..
            } => {
                let pins = if *keep_pins {
                    std::mem::take(&mut s.pins)
                } else {
                    scene.pins.clone()
                };
                *s = (**scene).clone();
                s.pins = pins;
            }
        }
    }
}

/// Undo and redo, as whole scenes with the name of the edit that made each.
#[derive(Default)]
pub struct History {
    undo: Vec<(Scene, String)>,
    redo: Vec<(Scene, String)>,
}

impl History {
    /// Apply `e` to `scene`, remembered for undo. Nothing when it changes nothing.
    pub fn apply(&mut self, scene: &mut Scene, e: Edit) -> bool {
        let mut next = scene.clone();
        e.apply(&mut next);
        if next == *scene {
            return false;
        }
        self.undo.push((std::mem::replace(scene, next), e.name()));
        self.redo.clear();
        true
    }

    /// Record a change already made directly to `scene` (e.g., at the end of a live
    /// handle drag) as a single undo step from `before`.
    pub fn push_from(&mut self, before: Scene, current: &Scene, name: String) -> bool {
        if before == *current {
            return false;
        }
        self.undo.push((before, name));
        self.redo.clear();
        true
    }

    pub fn undo(&mut self, scene: &mut Scene) -> Option<String> {
        let (prev, name) = self.undo.pop()?;
        self.redo.push((std::mem::replace(scene, prev), name.clone()));
        Some(name)
    }

    pub fn redo(&mut self, scene: &mut Scene) -> Option<String> {
        let (next, name) = self.redo.pop()?;
        self.undo.push((std::mem::replace(scene, next), name.clone()));
        Some(name)
    }

    pub fn undo_name(&self) -> Option<&str> {
        self.undo.last().map(|u| u.1.as_str())
    }

    pub fn redo_name(&self) -> Option<&str> {
        self.redo.last().map(|r| r.1.as_str())
    }

    pub fn clear_redo(&mut self) {
        self.redo.clear();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn undo_and_redo_restore_scenes() {
        let mut s = Scene::default();
        let mut h = History::default();
        assert!(h.apply(&mut s, Edit::Colour(ColourBy::Material)));
        assert!(!h.apply(&mut s, Edit::Colour(ColourBy::Material)), "no change");
        assert!(h.apply(&mut s, Edit::Colour(ColourBy::Depth)));
        assert_eq!(h.undo(&mut s).as_deref(), Some("colour by depth"));
        assert_eq!(s.colour_by, ColourBy::Material);
        h.undo(&mut s);
        assert_eq!(s, Scene::default());
        assert!(h.undo(&mut s).is_none());
        h.redo(&mut s);
        assert_eq!(s.colour_by, ColourBy::Material);
        h.apply(&mut s, Edit::Colour(ColourBy::Volume));
        assert!(h.redo(&mut s).is_none(), "a new edit drops what could be redone");
    }

    #[test]
    fn cut_edits_toggle_remove_and_live_drag_undo() {
        let mut s = Scene::default();
        let mut h = History::default();
        let plane = CutState::Plane {
            point: [0.0; 3],
            normal: [0.0, 0.0, 1.0],
            max_radius: None,
        };
        let wedge = CutState::Wedge {
            point: [0.0; 3],
            axis: [0.0, 0.0, 1.0],
            zero: [1.0, 0.0, 0.0],
            from: 0.0,
            to: 90.0,
            max_radius: None,
        };
        assert!(h.apply(&mut s, Edit::AddCut(plane)));
        assert!(h.apply(&mut s, Edit::AddCut(wedge)));
        assert_eq!(s.cuts.len(), 2);
        assert!(s.cut_on(0) && s.cut_on(1));

        // Disable cut 1, then remove cut 0: cuts_off should shift index 1 -> 0.
        assert!(h.apply(&mut s, Edit::CutOn(1, false)));
        assert!(!s.cut_on(1));
        assert!(h.apply(&mut s, Edit::RemoveCut(0)));
        assert_eq!(s.cuts.len(), 1);
        assert!(!s.cut_on(0));
        assert!(s.cutaway().is_empty());

        // Re-enable and simulate a live drag committed as one undo step.
        assert!(h.apply(&mut s, Edit::CutOn(0, true)));
        let before = s.clone();
        s.cuts[0] = CutState::Wedge {
            point: [0.0; 3],
            axis: [0.0, 0.0, 1.0],
            zero: [1.0, 0.0, 0.0],
            from: 15.0,
            to: 105.0,
            max_radius: None,
        };
        assert!(h.push_from(before, &s, "move wedge".into()));
        assert_eq!(h.undo(&mut s).as_deref(), Some("move wedge"));
        assert_eq!(s.cuts[0], wedge);
    }

    #[test]
    fn pin_edits_and_apply_scene_keep_pins() {
        let mut s = Scene::default();
        let mut h = History::default();
        let p0 = Pin {
            point: [1.0, 2.0, 3.0],
            note: String::new(),
        };
        assert!(h.apply(&mut s, Edit::AddPin(p0.clone())));
        assert!(h.apply(&mut s, Edit::PinNote(0, "flange".into())));
        assert_eq!(s.pins[0].note, "flange");

        // Go to a saved view (keep_pins = true): scene updates, pins stay intact.
        let target = Scene {
            colour_by: ColourBy::Material,
            ..Scene::default()
        };
        assert!(h.apply(
            &mut s,
            Edit::ApplyScene {
                name: "go to view inboard".into(),
                scene: Box::new(target),
                keep_pins: true,
            }
        ));
        assert_eq!(s.colour_by, ColourBy::Material);
        assert_eq!(s.pins.len(), 1);
        assert_eq!(s.pins[0].note, "flange");

        assert_eq!(h.undo(&mut s).as_deref(), Some("go to view inboard"));
        assert_eq!(s.colour_by, ColourBy::Volume);
        assert_eq!(s.pins.len(), 1);

        assert!(h.apply(&mut s, Edit::RemovePin(0)));
        assert!(s.pins.is_empty());
        assert!(h.undo(&mut s).is_some());
        assert!(h.apply(&mut s, Edit::ClearPins));
        assert!(s.pins.is_empty());
    }
}
