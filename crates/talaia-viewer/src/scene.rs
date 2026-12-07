//! What is shown (llevant `scene.rs`, `command.rs`): the [`Scene`], changed only by
//! [`Edit`]s, which a [`History`] undoes as whole scenes. Moving the camera or the
//! slice is not an edit.

use talaia_render::colours::ColourBy;
use talaia_scene::{Hiding, Rule};

#[derive(Clone, Debug, PartialEq)]
pub struct Scene {
    pub colour_by: ColourBy,
    pub hiding: Hiding,
}

impl Default for Scene {
    fn default() -> Scene {
        Scene {
            colour_by: ColourBy::Volume,
            hiding: Hiding::default(),
        }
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
    Isolate(Option<Rule>),
    Level(Option<u32>),
    ShowAll,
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
            Edit::Isolate(Some(r)) => format!("isolate {r}"),
            Edit::Isolate(None) => "stop isolating".into(),
            Edit::Level(Some(n)) => format!("level {n}"),
            Edit::Level(None) => "all levels".into(),
            Edit::ShowAll => "show all".into(),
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
            Edit::Isolate(r) => s.hiding.isolate = r.clone(),
            Edit::Level(l) => s.hiding.level = *l,
            Edit::ShowAll => s.hiding.show_all(),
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
}
