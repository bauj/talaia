//! What the viewer remembers between runs, whatever the geometry: the files opened
//! last, the theme, and the inspector width. A JSON file in the user's configuration
//! folder (`~/.config/talaia/viewer.json`, or `TALAIA_VIEWER_SETTINGS`); unreadable or
//! missing, the defaults. Ported from llevant `settings.rs`.

use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};

/// Files listed at most.
const RECENT: usize = 12;

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct Settings {
    /// Most recent first.
    pub recent: Vec<PathBuf>,
    /// `dark`, `light` or `system`.
    pub theme: Option<String>,
    /// Width of the right-hand inspector panel in logical points.
    pub inspector_width: Option<f32>,
    /// Width of the left-hand sidebar panel in logical points.
    pub sidebar_width: Option<f32>,
    /// Whether the left-hand sidebar is shown (`true` by default).
    pub sidebar_open: Option<bool>,
}

impl Settings {
    /// Where they are kept, if there is a configuration folder.
    pub fn path() -> Option<PathBuf> {
        if let Some(p) = std::env::var_os("TALAIA_VIEWER_SETTINGS") {
            return Some(p.into());
        }
        let base = std::env::var_os("APPDATA")
            .map(PathBuf::from)
            .or_else(|| std::env::var_os("XDG_CONFIG_HOME").map(PathBuf::from))
            .or_else(|| std::env::var_os("HOME").map(|h| PathBuf::from(h).join(".config")))?;
        Some(base.join("talaia").join("viewer.json"))
    }

    pub fn load() -> Settings {
        Settings::path()
            .map(|p| Settings::load_from(&p))
            .unwrap_or_default()
    }

    pub fn load_from(path: &Path) -> Settings {
        std::fs::read_to_string(path)
            .ok()
            .and_then(|t| serde_json::from_str(&t).ok())
            .unwrap_or_default()
    }

    /// Write them; quietly gives up (they are a convenience).
    pub fn save(&self) {
        if let Some(p) = Settings::path() {
            self.save_to(&p);
        }
    }

    pub fn save_to(&self, path: &Path) {
        if let Some(dir) = path.parent() {
            let _ = std::fs::create_dir_all(dir);
        }
        if let Ok(t) = serde_json::to_string_pretty(self) {
            let _ = std::fs::write(path, t);
        }
    }

    /// `path` opened: first in the list.
    pub fn opened(&mut self, path: &Path) {
        let p = std::fs::canonicalize(path).unwrap_or_else(|_| path.to_path_buf());
        self.recent.retain(|q| *q != p);
        self.recent.insert(0, p);
        self.recent.truncate(RECENT);
    }

    pub fn theme(&self) -> egui::ThemePreference {
        match self.theme.as_deref() {
            Some("light") => egui::ThemePreference::Light,
            Some("system") => egui::ThemePreference::System,
            _ => egui::ThemePreference::Dark,
        }
    }

    pub fn set_theme(&mut self, t: egui::ThemePreference) {
        self.theme = Some(
            match t {
                egui::ThemePreference::Dark => "dark",
                egui::ThemePreference::Light => "light",
                egui::ThemePreference::System => "system",
            }
            .into(),
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn recent_files_most_recent_first_without_repeats() {
        let mut s = Settings::default();
        for p in ["a.gdml", "b.gdml", "a.gdml"] {
            s.opened(Path::new(p));
        }
        let names: Vec<String> = s
            .recent
            .iter()
            .map(|p| p.file_name().unwrap().to_string_lossy().into())
            .collect();
        assert_eq!(names, ["a.gdml", "b.gdml"]);
        s.set_theme(egui::ThemePreference::Light);
        s.inspector_width = Some(360.0);
        let dir = std::env::temp_dir().join(format!("talaia-settings-{}", std::process::id()));
        let file = dir.join("viewer.json");
        s.save_to(&file);
        let back = Settings::load_from(&file);
        assert_eq!(back.theme(), egui::ThemePreference::Light);
        assert_eq!(back.recent, s.recent);
        assert_eq!(back.inspector_width, Some(360.0));
        // Corrupt file falls back to defaults.
        std::fs::write(&file, "{not json").unwrap();
        let def = Settings::load_from(&file);
        assert!(def.recent.is_empty());
        assert_eq!(def.theme(), egui::ThemePreference::Dark);
        let _ = std::fs::remove_dir_all(&dir);
    }
}
