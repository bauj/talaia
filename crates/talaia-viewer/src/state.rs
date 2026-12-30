//! What the viewer shows, as plain JSON data (llevant `state.rs`): the file `--state`
//! reads and `File → Save view` writes, and what `<input>.view.json` auto-loads on open.
//! Every field has a default, so a hand-written or scripted file may give only a subset.

use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};
use talaia::{Axis, Geometry};
use talaia_render::colours::{ColourBy, Outlines};
use talaia_scene::{Hiding, Rule};

use crate::camera::CameraState;
use crate::cuts::CutState;
use crate::document::BackendChoice;
use crate::scene::{Pin, Scene};
use crate::slice::{Radial, SliceState};

/// Default view file path for `input`: `<input>.view.json` (matching llevant).
pub fn default_state_path(input: &Path) -> PathBuf {
    let mut os = input.as_os_str().to_os_string();
    os.push(".view.json");
    PathBuf::from(os)
}

/// Whether `path` looks like a saved view file (`*.view.json`).
pub fn is_view_file(path: &Path) -> bool {
    path.file_name()
        .and_then(|n| n.to_str())
        .is_some_and(|n| n.to_ascii_lowercase().ends_with(".view.json"))
}

/// Try to find the geometry file a view file refers to: first via `state.geometry`
/// (absolute or relative to the view file's directory), then by stripping `.view.json`.
pub fn resolve_geometry(view_path: &Path, state: &ViewState) -> Option<PathBuf> {
    if let Some(g) = &state.geometry {
        if g.is_absolute() && g.exists() {
            return Some(g.clone());
        }
        if let Some(dir) = view_path.parent() {
            let rel = dir.join(g);
            if rel.exists() {
                return Some(rel);
            }
        }
        if g.exists() {
            return Some(g.clone());
        }
    }
    let name = view_path.file_name()?.to_str()?;
    let lower = name.to_ascii_lowercase();
    if lower.ends_with(".view.json") && name.len() > ".view.json".len() {
        let stem = &name[..name.len() - ".view.json".len()];
        let candidate = view_path.with_file_name(stem);
        if candidate.exists() {
            return Some(candidate);
        }
    }
    None
}

#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct ViewState {
    /// Geometry file this view was saved from (optional; lets opening a `.view.json`
    /// directly reopen its geometry).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub geometry: Option<PathBuf>,
    /// 3D orbit camera; `None` frames the geometry.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub camera: Option<CameraState>,
    /// Scene fields flattened at the top level (`colour_by`, `hide_air`, `cuts`, `pins`, …).
    #[serde(flatten)]
    pub scene: SceneData,
    /// 2D slice plane and framing.
    pub slice: SliceFileState,
    /// 3D display and overlay toggles.
    pub display: DisplayState,
    /// Preferred 3D backend (`auto`, `gpu`, or `cpu`). CLI `--backend` overrides this.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub backend: Option<BackendChoice>,
    /// Views saved by name, to jump back to.
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub views: Vec<SavedView>,
}

impl ViewState {
    pub fn load(path: &Path) -> Result<ViewState, String> {
        let text =
            std::fs::read_to_string(path).map_err(|e| format!("{}: {e}", path.display()))?;
        serde_json::from_str(&text).map_err(|e| format!("{}: {e}", path.display()))
    }

    pub fn save(&self, path: &Path) -> Result<(), String> {
        let text = serde_json::to_string_pretty(self).map_err(|e| e.to_string())?;
        std::fs::write(path, text).map_err(|e| format!("{}: {e}", path.display()))
    }
}

/// A named view saved inside the view file: camera, slice, and scene (without pins).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct SavedView {
    pub name: String,
    pub camera: CameraState,
    #[serde(default)]
    pub slice: SliceFileState,
    #[serde(default)]
    pub scene: SceneData,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum ColourName {
    #[default]
    Volume,
    Material,
    Depth,
}

impl From<ColourBy> for ColourName {
    fn from(c: ColourBy) -> ColourName {
        match c {
            ColourBy::Volume => ColourName::Volume,
            ColourBy::Material => ColourName::Material,
            ColourBy::Depth => ColourName::Depth,
            _ => ColourName::Volume,
        }
    }
}

impl From<ColourName> for ColourBy {
    fn from(c: ColourName) -> ColourBy {
        match c {
            ColourName::Volume => ColourBy::Volume,
            ColourName::Material => ColourBy::Material,
            ColourName::Depth => ColourBy::Depth,
        }
    }
}

fn default_true() -> bool {
    true
}

fn is_true(b: &bool) -> bool {
    *b
}

/// Serializable form of [`Scene`]: rules stored as strings so stale/edited geometries can
/// still open cleanly with a warning instead of failing deserialization.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct SceneData {
    pub colour_by: ColourName,
    #[serde(default = "default_true")]
    pub hide_air: bool,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub hidden_materials: Vec<String>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub hide: Vec<String>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub ghost: Vec<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub isolate: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub level: Option<u32>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub cuts: Vec<CutState>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub cuts_off: Vec<usize>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub pins: Vec<Pin>,
}

impl Default for SceneData {
    fn default() -> SceneData {
        SceneData {
            colour_by: ColourName::Volume,
            hide_air: true,
            hidden_materials: Vec::new(),
            hide: Vec::new(),
            ghost: Vec::new(),
            isolate: None,
            level: None,
            cuts: Vec::new(),
            cuts_off: Vec::new(),
            pins: Vec::new(),
        }
    }
}

impl SceneData {
    pub fn from_scene(s: &Scene, include_pins: bool) -> SceneData {
        SceneData {
            colour_by: ColourName::from(s.colour_by),
            hide_air: s.hiding.hide_air,
            hidden_materials: s.hiding.hidden_materials.clone(),
            hide: s.hiding.hide.iter().map(|r| r.to_string()).collect(),
            ghost: s.hiding.ghost.iter().map(|r| r.to_string()).collect(),
            isolate: s.hiding.isolate.as_ref().map(|r| r.to_string()),
            level: s.hiding.level,
            cuts: s.cuts.clone(),
            cuts_off: s.cuts_off.clone(),
            pins: if include_pins {
                s.pins.clone()
            } else {
                Vec::new()
            },
        }
    }

    /// Convert to a [`Scene`], validating selection rules against `g`.
    /// Invalid or uncompilable rules are skipped and reported in the returned warnings.
    pub fn to_scene(&self, g: &Geometry) -> (Scene, Vec<String>) {
        let mut warnings = Vec::new();
        let mut hide = Vec::new();
        for text in &self.hide {
            match text.parse::<Rule>() {
                Ok(r) => match r.compile(g) {
                    Ok(_) => hide.push(r),
                    Err(e) => warnings.push(format!("view file: skipped hide rule `{text}` ({e})")),
                },
                Err(e) => warnings.push(format!("view file: skipped hide rule `{text}` ({e})")),
            }
        }
        let mut ghost = Vec::new();
        for text in &self.ghost {
            match text.parse::<Rule>() {
                Ok(r) => match r.compile(g) {
                    Ok(_) => ghost.push(r),
                    Err(e) => warnings.push(format!("view file: skipped ghost rule `{text}` ({e})")),
                },
                Err(e) => warnings.push(format!("view file: skipped ghost rule `{text}` ({e})")),
            }
        }
        let mut isolate = None;
        if let Some(text) = &self.isolate {
            match text.parse::<Rule>() {
                Ok(r) => match r.compile(g) {
                    Ok(_) => isolate = Some(r),
                    Err(e) => {
                        warnings.push(format!("view file: skipped isolate rule `{text}` ({e})"))
                    }
                },
                Err(e) => warnings.push(format!("view file: skipped isolate rule `{text}` ({e})")),
            }
        }
        let max_depth = g.depth() as u32;
        let level = self.level.map(|l| l.min(max_depth));
        let mut cuts_off: Vec<usize> = self
            .cuts_off
            .iter()
            .copied()
            .filter(|&k| k < self.cuts.len())
            .collect();
        cuts_off.sort_unstable();
        cuts_off.dedup();
        let scene = Scene {
            colour_by: ColourBy::from(self.colour_by),
            hiding: Hiding {
                hide_air: self.hide_air,
                hidden_materials: self.hidden_materials.clone(),
                hide,
                isolate,
                level,
                ghost,
            },
            cuts: self.cuts.clone(),
            cuts_off,
            pins: self.pins.clone(),
        };
        (scene, warnings)
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum AxisName {
    X,
    Y,
    #[default]
    Z,
}

impl From<Axis> for AxisName {
    fn from(a: Axis) -> AxisName {
        match a {
            Axis::X => AxisName::X,
            Axis::Y => AxisName::Y,
            Axis::Z => AxisName::Z,
        }
    }
}

impl From<AxisName> for Axis {
    fn from(a: AxisName) -> Axis {
        match a {
            AxisName::X => Axis::X,
            AxisName::Y => Axis::Y,
            AxisName::Z => Axis::Z,
        }
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum SliceOutlinesName {
    #[default]
    Volume,
    Material,
    Off,
}

impl From<Option<Outlines>> for SliceOutlinesName {
    fn from(o: Option<Outlines>) -> SliceOutlinesName {
        match o {
            Some(Outlines::Volume) => SliceOutlinesName::Volume,
            Some(Outlines::Material) => SliceOutlinesName::Material,
            None => SliceOutlinesName::Off,
        }
    }
}

impl From<SliceOutlinesName> for Option<Outlines> {
    fn from(o: SliceOutlinesName) -> Option<Outlines> {
        match o {
            SliceOutlinesName::Volume => Some(Outlines::Volume),
            SliceOutlinesName::Material => Some(Outlines::Material),
            SliceOutlinesName::Off => None,
        }
    }
}

/// Serializable 2D slice state: `None` fields keep the geometry-fitted defaults.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct SliceFileState {
    pub axis: AxisName,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub at: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub radial: Option<Radial>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub centre: Option<[f64; 2]>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub width: Option<f64>,
    pub outlines: SliceOutlinesName,
}

impl Default for SliceFileState {
    fn default() -> SliceFileState {
        SliceFileState {
            axis: AxisName::Z,
            at: None,
            radial: None,
            centre: None,
            width: None,
            outlines: SliceOutlinesName::Volume,
        }
    }
}

impl SliceFileState {
    pub fn from_slice(s: &SliceState, outlines: Option<Outlines>) -> SliceFileState {
        SliceFileState {
            axis: AxisName::from(s.axis),
            at: Some(s.at),
            radial: s.radial,
            centre: Some(s.centre),
            width: Some(s.width),
            outlines: SliceOutlinesName::from(outlines),
        }
    }

    /// Merge onto an existing fitted `SliceState`.
    pub fn apply_to(&self, base: &SliceState) -> SliceState {
        let mut s = *base;
        s.axis = Axis::from(self.axis);
        s.radial = self.radial;
        if let Some(at) = self.at
            && at.is_finite()
        {
            s.at = at;
        }
        if let Some(c) = self.centre
            && c[0].is_finite()
            && c[1].is_finite()
        {
            s.centre = c;
        }
        if let Some(w) = self.width
            && w.is_finite()
            && w > 0.0
        {
            s.width = w;
        }
        s
    }
}

/// 3D display and overlay toggles saved in the view file.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct DisplayState {
    #[serde(default = "default_true", skip_serializing_if = "is_true")]
    pub outlines: bool,
    #[serde(default = "default_true", skip_serializing_if = "is_true")]
    pub reproject: bool,
    #[serde(default = "default_true", skip_serializing_if = "is_true")]
    pub show_cuts: bool,
    #[serde(default = "default_true", skip_serializing_if = "is_true")]
    pub show_axes: bool,
    #[serde(skip_serializing_if = "std::ops::Not::not")]
    pub slice_in_3d: bool,
    #[serde(skip_serializing_if = "std::ops::Not::not")]
    pub cut_at_slice: bool,
    #[serde(skip_serializing_if = "std::ops::Not::not")]
    pub problems_on_top: bool,
}

impl Default for DisplayState {
    fn default() -> DisplayState {
        DisplayState {
            outlines: true,
            reproject: true,
            show_cuts: true,
            show_axes: true,
            slice_in_3d: false,
            cut_at_slice: false,
            problems_on_top: false,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn default_state_path_appends_view_json() {
        assert_eq!(
            default_state_path(Path::new("/tmp/geomAtlas.root")),
            PathBuf::from("/tmp/geomAtlas.root.view.json")
        );
        assert_eq!(
            default_state_path(Path::new("model.gdml")),
            PathBuf::from("model.gdml.view.json")
        );
    }

    #[test]
    fn empty_json_uses_defaults() {
        let v: ViewState = serde_json::from_str("{}").unwrap();
        assert_eq!(v, ViewState::default());
        assert!(v.scene.hide_air);
        assert!(v.display.outlines);
        assert!(v.display.reproject);
        assert!(v.display.show_cuts);
        assert!(!v.display.slice_in_3d);
        assert!(!v.display.cut_at_slice);
        assert!(!v.display.problems_on_top);
        assert_eq!(v.slice.outlines, SliceOutlinesName::Volume);
    }

    #[test]
    fn full_view_state_round_trips() {
        let state = ViewState {
            geometry: Some(PathBuf::from("/tmp/geomAtlas.talaia.json")),
            camera: Some(CameraState {
                target: [10.0, -20.0, 30.0],
                distance: 1500.0,
                yaw_deg: 45.0,
                pitch_deg: 20.0,
                fov_deg: 35.0,
                ortho: true,
            }),
            scene: SceneData {
                colour_by: ColourName::Material,
                hide_air: false,
                hidden_materials: vec!["G4_Al".into()],
                hide: vec!["in lv Box".into()],
                ghost: vec!["lv Shell".into()],
                isolate: Some("lv Core".into()),
                level: Some(2),
                cuts: vec![
                    CutState::Plane {
                        point: [0.0, 0.0, 0.0],
                        normal: [0.0, -1.0, 0.0],
                        max_radius: None,
                    },
                    CutState::Wedge {
                        point: [0.0, 0.0, 0.0],
                        axis: [0.0, 0.0, 1.0],
                        zero: [1.0, 0.0, 0.0],
                        from: -45.0,
                        to: 45.0,
                        max_radius: None,
                    },
                    CutState::Box {
                        lo: [-100.0, -100.0, -50.0],
                        hi: [100.0, 100.0, 50.0],
                        keep: true,
                    },
                ],
                cuts_off: vec![1],
                pins: vec![Pin {
                    point: [120.0, -3.5, 40.0],
                    note: "flange".into(),
                }],
            },
            slice: SliceFileState {
                axis: AxisName::X,
                at: Some(12.5),
                radial: Some(Radial::about_z([0.0, 0.0, 0.0], 30.0)),
                centre: Some([1.0, 2.0]),
                width: Some(500.0),
                outlines: SliceOutlinesName::Material,
            },
            display: DisplayState {
                outlines: false,
                reproject: false,
                show_cuts: false,
                show_axes: false,
                slice_in_3d: true,
                cut_at_slice: true,
                problems_on_top: true,
            },
            backend: Some(BackendChoice::Cpu),
            views: vec![SavedView {
                name: "inboard".into(),
                camera: CameraState {
                    target: [0.0, 0.0, 0.0],
                    distance: 900.0,
                    yaw_deg: 0.0,
                    pitch_deg: 10.0,
                    fov_deg: 30.0,
                    ortho: false,
                },
                slice: SliceFileState {
                    axis: AxisName::Y,
                    at: Some(0.0),
                    radial: None,
                    centre: Some([0.0, 0.0]),
                    width: Some(1000.0),
                    outlines: SliceOutlinesName::Off,
                },
                scene: SceneData {
                    colour_by: ColourName::Depth,
                    ..SceneData::default()
                },
            }],
        };

        let dir = std::env::temp_dir().join(format!("talaia-state-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let file = dir.join("test.view.json");
        state.save(&file).unwrap();
        let back = ViewState::load(&file).unwrap();
        assert_eq!(back, state);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn invalid_rules_warn_and_skip() {
        let g = talaia::testkit::scene(3);
        let data = SceneData {
            hide: vec!["not a valid rule ???".into()],
            isolate: Some("also_bad (".into()),
            ..SceneData::default()
        };
        let (scene, warnings) = data.to_scene(&g);
        assert!(scene.hiding.hide.is_empty());
        assert!(scene.hiding.isolate.is_none());
        assert_eq!(warnings.len(), 2);
    }

    #[test]
    fn view_file_detection_and_geometry_resolution() {
        assert!(is_view_file(Path::new("/tmp/atlas.view.json")));
        assert!(is_view_file(Path::new("model.gdml.VIEW.JSON")));
        assert!(!is_view_file(Path::new("geomAtlas.talaia.json")));

        let dir = std::env::temp_dir().join(format!("talaia-resolve-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let geom = dir.join("model.gdml");
        std::fs::write(&geom, "").unwrap();
        let sidecar = dir.join("model.gdml.view.json");
        let renamed = dir.join("custom.view.json");

        // 1. Resolve by stripping `.view.json` when `geometry` is unset.
        assert_eq!(
            resolve_geometry(&sidecar, &ViewState::default()),
            Some(geom.clone())
        );
        assert_eq!(resolve_geometry(&renamed, &ViewState::default()), None);

        // 2. Resolve via `geometry` field even when the view file was renamed.
        let with_geom = ViewState {
            geometry: Some(geom.clone()),
            ..ViewState::default()
        };
        assert_eq!(resolve_geometry(&renamed, &with_geom), Some(geom.clone()));

        let _ = std::fs::remove_dir_all(&dir);
    }
}
