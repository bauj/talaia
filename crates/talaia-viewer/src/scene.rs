//! What is shown (llevant `scene.rs`, `command.rs`): the [`Scene`], changed only by
//! [`Edit`]s, which a [`History`] undoes as whole scenes. Moving the camera or the
//! slice is not an edit. First version: the colouring alone; hiding, cuts, looks and the
//! rest join as new fields and edits.

use talaia_render::colours::ColourBy;

#[derive(Clone, Debug, PartialEq)]
pub struct Scene {
    pub colour_by: ColourBy,
}

impl Default for Scene {
    fn default() -> Scene {
        Scene {
            colour_by: ColourBy::Volume,
        }
    }
}

/// A change of the scene.
#[derive(Clone, Debug, PartialEq)]
pub enum Edit {
    Colour(ColourBy),
}

impl Edit {
    pub fn name(&self) -> String {
        match self {
            Edit::Colour(by) => format!("colour by {}", by.name()),
        }
    }

    fn apply(&self, s: &mut Scene) {
        match self {
            Edit::Colour(by) => s.colour_by = *by,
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
