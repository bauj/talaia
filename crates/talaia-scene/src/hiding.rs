//! What a 3D view hides (llevant `hiding.rs`), shared by the viewer, CLI and Python:
//! air/gas, materials by name, instance rules (`hide`), an `isolate` rule, and the
//! hierarchy level shown (`LEVEL n`).
//!
//! Hiding a material (or air/gas) hides only the volume's own material: daughters inside
//! it stay drawn. Hiding a rule hides every matching instance (`in lv X` hides `X` and
//! everything below it). Isolating a rule shows only what it selects and everything
//! below it, and restricts CPU problem display to those instances.

use talaia::geometry::VolumeKind;
use talaia::hit::is_gas;
use talaia::{Depth, Geometry, Visibility};

use crate::rule::{Matcher, Rule};

/// Which instances a 3D view hides. The default hides air and vacuum only.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Hiding {
    /// Hide gas and vacuum (density < 0.01 g/cm³ or NIST gases).
    pub hide_air: bool,
    /// Material names whose volumes' own material is hidden (daughters stay drawn).
    pub hidden_materials: Vec<String>,
    /// Rules hiding matching instances (`in lv X` hides `X` and its contents).
    pub hide: Vec<Rule>,
    /// Show only what this rule selects and everything inside it.
    pub isolate: Option<Rule>,
    /// Hierarchy level shown (`None` = all levels, `Some(n)` = `Depth::Level(n)`).
    pub level: Option<u32>,
    /// Rules whose matching logical volumes are drawn as semi-transparent ghost shells.
    pub ghost: Vec<Rule>,
}

impl Default for Hiding {
    fn default() -> Hiding {
        Hiding {
            hide_air: true,
            hidden_materials: Vec::new(),
            hide: Vec::new(),
            isolate: None,
            level: None,
            ghost: Vec::new(),
        }
    }
}

impl Hiding {
    /// Nothing hidden, air and vacuum included.
    pub fn none() -> Hiding {
        Hiding {
            hide_air: false,
            ..Hiding::default()
        }
    }

    /// Whether anything beyond air/gas is hidden or isolated.
    pub fn hides_more_than_air(&self) -> bool {
        !self.hidden_materials.is_empty() || !self.hide.is_empty() || self.isolate.is_some()
    }

    pub fn is_material_hidden(&self, name: &str) -> bool {
        self.hidden_materials.iter().any(|m| m == name)
    }

    /// Toggle whether `name` is in [`Hiding::hidden_materials`].
    pub fn toggle_material(&mut self, name: &str) {
        if let Some(i) = self.hidden_materials.iter().position(|m| m == name) {
            self.hidden_materials.remove(i);
        } else {
            self.hidden_materials.push(name.to_string());
        }
    }

    /// Clear hidden materials, hide rules and isolate (keeping `hide_air`, `level`, and
    /// `ghost`).
    pub fn show_all(&mut self) {
        self.hidden_materials.clear();
        self.hide.clear();
        self.isolate = None;
    }

    /// Whether any ghost rules are active.
    pub fn has_ghosts(&self) -> bool {
        !self.ghost.is_empty()
    }

    /// Remove all ghost rules.
    pub fn clear_ghosts(&mut self) {
        self.ghost.clear();
    }

    /// Compile for `g`. Returns an error if any rule fails to compile against `g`.
    pub fn compile(&self, g: &Geometry) -> Result<CompiledHiding, String> {
        let isolated_mats: Option<&[String]> = match &self.isolate {
            Some(Rule::Materials(v)) => Some(v.as_slice()),
            _ => None,
        };
        let mut drawn: Vec<bool> = g
            .volumes
            .iter()
            .map(|v| match v.kind {
                VolumeKind::Solid { material, .. } => {
                    let m = &g.materials[material as usize];
                    let forced = isolated_mats.is_some_and(|pats| {
                        pats.iter()
                            .any(|p| crate::rule::glob(p, &m.name) || crate::rule::glob(p, crate::rule::short(&m.name)))
                    });
                    forced || ((!self.hide_air || !is_gas(m)) && !self.is_material_hidden(&m.name))
                }
                VolumeKind::Assembly => false,
            })
            .collect();
        if let Some(w) = drawn.get_mut(g.world as usize) {
            *w = false;
        }
        // Merge `in A`, `in B`, … into one `in (A | B | …)` rule so hiding multiple
        // subtrees uses a single state bit per level and stays on the GPU.
        let mut inside_inners: Vec<Rule> = Vec::new();
        let mut plain_hides: Vec<Rule> = Vec::new();
        for r in &self.hide {
            match r {
                Rule::Inside(inner) => inside_inners.push((**inner).clone()),
                other => plain_hides.push(other.clone()),
            }
        }
        let mut hide = Vec::new();
        if let Some(combined) = plain_hides.into_iter().reduce(Rule::or) {
            hide.push(combined.compile(g)?);
        }
        if let Some(combined) = inside_inners.into_iter().reduce(Rule::or) {
            hide.push(Rule::Inside(Box::new(combined)).compile(g)?);
        }
        // Isolating a material shows strictly volumes of that material (not daughters of
        // other materials inside them); isolating a container/volume shows it and its
        // contents (`in ...`).
        let isolate = match &self.isolate {
            Some(r) => {
                let eff = match r {
                    Rule::Materials(_) | Rule::Inside(_) => r.clone(),
                    other => Rule::Inside(Box::new(other.clone())),
                };
                Some(eff.compile(g)?)
            }
            None => None,
        };
        let mut ghosts = Vec::new();
        for r in &self.ghost {
            let m = r.compile(g)?;
            let matched = m.matching_volumes(g);
            if ghosts.is_empty() {
                ghosts = vec![false; g.volumes.len()];
            }
            for (dst, src) in ghosts.iter_mut().zip(matched) {
                *dst |= src;
            }
        }
        if let Some(w) = ghosts.get_mut(g.world as usize) {
            *w = false;
        }
        if !ghosts.iter().any(|&b| b) {
            ghosts.clear();
        }
        Ok(CompiledHiding {
            drawn,
            hide,
            isolate,
            level: self.level,
            ghosts,
        })
    }
}

/// [`Hiding`] compiled for one [`Geometry`], ready for CPU rendering, picking and GPU
/// visibility upload.
#[derive(Clone, Debug)]
pub struct CompiledHiding {
    /// Per volume: whether its own material is drawn (world is always false).
    pub drawn: Vec<bool>,
    /// Compiled `hide` rules.
    pub hide: Vec<Matcher>,
    /// Compiled `in <isolate>` rule, when isolating.
    pub isolate: Option<Matcher>,
    /// Hierarchy level shown.
    pub level: Option<u32>,
    /// Per volume: whether it is drawn as a ghost shell (empty when no ghosts).
    pub ghosts: Vec<bool>,
}

impl CompiledHiding {
    /// Default visibility (`hide_air = true`, nothing else hidden) for `g`.
    pub fn solid(g: &Geometry) -> CompiledHiding {
        Hiding::default()
            .compile(g)
            .expect("default hiding has no rules")
    }

    /// The slice/trace depth matching [`Self::level`].
    pub fn depth(&self) -> Depth {
        match self.level {
            None => Depth::All,
            Some(n) => Depth::Level(n),
        }
    }

    /// Whether any instance-level rule (`hide` or `isolate`) is active.
    pub fn has_instance_rules(&self) -> bool {
        !self.hide.is_empty() || self.isolate.is_some()
    }

    /// Whether any volume is a ghost.
    pub fn has_ghosts(&self) -> bool {
        self.ghosts.iter().any(|&b| b)
    }

    /// Whether volume `v` is a ghost.
    pub fn is_ghost(&self, v: u32) -> bool {
        self.ghosts.get(v as usize).copied().unwrap_or(false)
    }

    /// Whether the instance at `path` is currently drawn as solid (not hidden, not ghosted).
    pub fn is_path_visible(&self, g: &Geometry, path: &[u32]) -> bool {
        let v = path
            .last()
            .map_or(g.world, |&p| g.placements[p as usize].volume);
        if self.is_ghost(v) || !self.drawn.get(v as usize).copied().unwrap_or(false) {
            return false;
        }
        !self.hide.iter().any(|m| m.selects_path(g, path))
            && self
                .isolate
                .as_ref()
                .is_none_or(|iso| iso.selects_path(g, path))
    }

    /// Base [`Visibility`] without instance closures (for `GpuVisibility::with_rules`,
    /// which takes `hide` and `isolate` separately).
    pub fn base_visibility(&self) -> Visibility<'static> {
        Visibility {
            drawn: self.drawn.clone(),
            instances: None,
            problems: true,
            problems_of: None,
            level: self.level,
            ghosts: self.ghosts.clone(),
        }
    }

    /// Run `f` with a CPU [`Visibility`] that enforces `drawn`, `hide`, `isolate`,
    /// `problems_of` and `level`.
    pub fn with_visibility<T>(&self, g: &Geometry, f: impl FnOnce(&Visibility<'_>) -> T) -> T {
        let filter = |path: &[u32]| {
            !self.hide.iter().any(|m| m.selects_path(g, path))
                && self
                    .isolate
                    .as_ref()
                    .is_none_or(|iso| iso.selects_path(g, path))
        };
        let mut vis = self.base_visibility();
        if self.has_instance_rules() {
            vis.instances = Some(&filter);
            vis.problems_of = Some(&filter);
        }
        f(&vis)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use talaia::geometry::{Builder, Placement, Volume};
    use talaia::solid::Solid;
    use talaia::Affine;

    fn sample_geometry() -> Geometry {
        let mut b = Builder::new();
        let air = b.add_material("G4_AIR");
        b.set_density(air, Some(0.0012));
        let fe = b.add_material("G4_Fe");
        b.set_density(fe, Some(7.87));
        let al = b.add_material("G4_Al");
        b.set_density(al, Some(2.70));
        let s_world = b.add_solid("s_world", &Solid::Box { dx: 100.0, dy: 100.0, dz: 100.0 });
        let s_box = b.add_solid("s_box", &Solid::Box { dx: 10.0, dy: 10.0, dz: 10.0 });
        let s_inner = b.add_solid("s_inner", &Solid::Box { dx: 4.0, dy: 4.0, dz: 4.0 });

        let v_inner = b.add_volume(Volume {
            name: "Inner".into(),
            kind: VolumeKind::Solid { solid: s_inner, material: al },
            placements: 0..0,
        });
        let p_inner = b.add_placements([Placement {
            name: "Inner_0".into(),
            copy_number: 0,
            volume: v_inner,
            transform: Affine::IDENTITY,
            many: false,
        }]);
        let v_outer = b.add_volume(Volume {
            name: "Outer".into(),
            kind: VolumeKind::Solid { solid: s_box, material: fe },
            placements: p_inner,
        });
        let v_gas = b.add_volume(Volume {
            name: "GasBox".into(),
            kind: VolumeKind::Solid { solid: s_inner, material: air },
            placements: 0..0,
        });
        let p_world = b.add_placements([
            Placement {
                name: "Outer_0".into(),
                copy_number: 0,
                volume: v_outer,
                transform: Affine::IDENTITY,
                many: false,
            },
            Placement {
                name: "GasBox_0".into(),
                copy_number: 0,
                volume: v_gas,
                transform: Affine::from_local_to_parent(
                    [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
                    [30.0, 0.0, 0.0],
                )
                .unwrap(),
                many: false,
            },
        ]);
        let v_world = b.add_volume(Volume {
            name: "World".into(),
            kind: VolumeKind::Solid { solid: s_world, material: air },
            placements: p_world,
        });
        b.build(v_world).unwrap()
    }

    #[test]
    fn default_hides_air_and_world_only() {
        let g = sample_geometry();
        let c = Hiding::default().compile(&g).unwrap();
        assert!(!c.drawn[g.world as usize]);
        let outer = g.volumes.iter().position(|v| v.name == "Outer").unwrap();
        let inner = g.volumes.iter().position(|v| v.name == "Inner").unwrap();
        let gas = g.volumes.iter().position(|v| v.name == "GasBox").unwrap();
        assert!(c.drawn[outer]);
        assert!(c.drawn[inner]);
        assert!(!c.drawn[gas]);

        let c_all = Hiding::none().compile(&g).unwrap();
        assert!(!c_all.drawn[g.world as usize]);
        assert!(c_all.drawn[gas]);
    }

    #[test]
    fn hidden_material_hides_only_its_volumes() {
        let g = sample_geometry();
        let mut h = Hiding::default();
        h.toggle_material("G4_Fe");
        assert!(h.hides_more_than_air());
        let c = h.compile(&g).unwrap();
        let outer = g.volumes.iter().position(|v| v.name == "Outer").unwrap();
        let inner = g.volumes.iter().position(|v| v.name == "Inner").unwrap();
        assert!(!c.drawn[outer]);
        assert!(c.drawn[inner]);

        h.toggle_material("G4_Fe");
        assert!(!h.hides_more_than_air());
    }

    #[test]
    fn hide_and_isolate_rules_filter_paths() {
        let g = sample_geometry();
        let mut h = Hiding::default();
        h.hide.push("in lv Outer".parse().unwrap());
        h.hide.push("in lv GasBox".parse().unwrap());
        let c = h.compile(&g).unwrap();
        assert_eq!(c.hide.len(), 1, "multiple `in` hide rules merge into one");
        let p_outer = g.first_placement(g.world);
        let outer_vol = g.placements[p_outer as usize].volume;
        let p_inner = g.first_placement(outer_vol);
        let p_gas = p_outer + 1;
        c.with_visibility(&g, |vis| {
            let f = vis.instances.expect("filter");
            assert!(!f(&[p_outer]));
            assert!(!f(&[p_outer, p_inner]));
            assert!(!f(&[p_gas]));
        });

        let h2 = Hiding {
            isolate: Some("lv Outer".parse().unwrap()),
            ..Hiding::default()
        };
        let c2 = h2.compile(&g).unwrap();
        c2.with_visibility(&g, |vis| {
            let f = vis.instances.expect("filter");
            assert!(f(&[p_outer]));
            assert!(f(&[p_outer, p_inner]));
            assert!(!f(&[p_gas]));
        });

        // Isolating a material shows strictly that material, not daughters of other materials.
        let h_mat = Hiding {
            isolate: Some(Rule::Materials(vec!["G4_Fe".into()])),
            ..Hiding::default()
        };
        let c_mat = h_mat.compile(&g).unwrap();
        c_mat.with_visibility(&g, |vis| {
            let f = vis.instances.expect("filter");
            assert!(f(&[p_outer]));
            assert!(!f(&[p_outer, p_inner]), "Al daughter must not show when isolating Fe");
            assert!(!f(&[p_gas]));
        });
    }

    #[test]
    fn matching_volumes_finds_nested_volumes() {
        let g = sample_geometry();
        let m = "in lv Outer".parse::<Rule>().unwrap().compile(&g).unwrap();
        let mv = m.matching_volumes(&g);
        let outer = g.volumes.iter().position(|v| v.name == "Outer").unwrap();
        let inner = g.volumes.iter().position(|v| v.name == "Inner").unwrap();
        let gas = g.volumes.iter().position(|v| v.name == "GasBox").unwrap();
        assert!(mv[outer]);
        assert!(mv[inner]);
        assert!(!mv[gas]);
        assert!(!mv[g.world as usize]);
    }

    #[test]
    fn ghost_rules_compile_per_volume_and_survive_show_all() {
        let g = sample_geometry();
        let outer = g.volumes.iter().position(|v| v.name == "Outer").unwrap();
        let inner = g.volumes.iter().position(|v| v.name == "Inner").unwrap();
        let mut h = Hiding::default();
        h.ghost.push("lv Outer".parse().unwrap());
        assert!(h.has_ghosts());
        let c = h.compile(&g).unwrap();
        assert!(c.has_ghosts());
        assert!(c.is_ghost(outer as u32));
        assert!(!c.is_ghost(inner as u32));
        assert!(!c.is_ghost(g.world));
        h.show_all();
        assert!(h.has_ghosts(), "show_all keeps ghost rules");
        h.clear_ghosts();
        assert!(!h.has_ghosts());
    }
}
