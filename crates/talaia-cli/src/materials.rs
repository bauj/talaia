//! `materials`: what each material looks like in realistic images, and why (design.md,
//! section 7.3): its density and composition, the parts it is read as, the look.

use std::path::PathBuf;

use talaia::geometry::VolumeKind;
use serde_json::json;

use crate::args::{Format, LookArgs};
use crate::common::load;

#[derive(clap::Args)]
pub(crate) struct MaterialsArgs {
    /// The geometry: a .gdml file or a .talaia.json export.
    input: PathBuf,
    #[command(flatten)]
    look: LookArgs,
    /// Text, or JSON (`csv` is taken as text).
    #[arg(long, value_enum, default_value = "text")]
    pub(crate) format: Format,
}

/// Element symbols, Z = 1 to 118.
const SYMBOLS: [&str; 118] = [
    "H", "He", "Li", "Be", "B", "C", "N", "O", "F", "Ne", "Na", "Mg", "Al", "Si", "P", "S", "Cl",
    "Ar", "K", "Ca", "Sc", "Ti", "V", "Cr", "Mn", "Fe", "Co", "Ni", "Cu", "Zn", "Ga", "Ge", "As",
    "Se", "Br", "Kr", "Rb", "Sr", "Y", "Zr", "Nb", "Mo", "Tc", "Ru", "Rh", "Pd", "Ag", "Cd", "In",
    "Sn", "Sb", "Te", "I", "Xe", "Cs", "Ba", "La", "Ce", "Pr", "Nd", "Pm", "Sm", "Eu", "Gd", "Tb",
    "Dy", "Ho", "Er", "Tm", "Yb", "Lu", "Hf", "Ta", "W", "Re", "Os", "Ir", "Pt", "Au", "Hg", "Tl",
    "Pb", "Bi", "Po", "At", "Rn", "Fr", "Ra", "Ac", "Th", "Pa", "U", "Np", "Pu", "Am", "Cm", "Bk",
    "Cf", "Es", "Fm", "Md", "No", "Lr", "Rf", "Db", "Sg", "Bh", "Hs", "Mt", "Ds", "Rg", "Cn", "Nh",
    "Fl", "Mc", "Lv", "Ts", "Og",
];

/// The main elements by mass, as `Fe 70% Cr 18% Ni 10%` (those of 1% or more).
fn composition(elements: &[(u32, f64)]) -> String {
    if elements.is_empty() {
        return "unknown".into();
    }
    let mut v = elements.to_vec();
    v.sort_by(|a, b| b.1.total_cmp(&a.1));
    let shown: Vec<String> = v
        .iter()
        .filter(|e| e.1 >= 0.01)
        .map(|&(z, f)| format!("{} {:.0}%", SYMBOLS[z as usize - 1], 100.0 * f))
        .collect();
    if shown.is_empty() {
        "traces".into()
    } else {
        shown.join(" ")
    }
}

impl MaterialsArgs {
    pub(crate) fn run(self, open: &crate::common::Open) -> Result<u8, String> {
        let l = load(&self.input, open)?;
        let g = &l.geometry;
        let looks = self.look.looks(g)?;
        let mut volumes = vec![0usize; g.materials.len()];
        for v in &g.volumes {
            if let VolumeKind::Solid { material, .. } = v.kind {
                volumes[material as usize] += 1;
            }
        }
        // Materials no volume uses are left out.
        let rows: Vec<usize> = (0..g.materials.len()).filter(|&m| volumes[m] > 0).collect();
        let hex = |rgb: [u8; 3]| format!("#{:02x}{:02x}{:02x}", rgb[0], rgb[1], rgb[2]);
        if self.format == Format::Json {
            let list: Vec<_> = rows
                .iter()
                .map(|&m| {
                    let mat = &g.materials[m];
                    let ml = &looks.materials[m];
                    let a = &ml.appearance;
                    json!({
                        "name": mat.name,
                        "density": mat.density,
                        "volumes": volumes[m],
                        "elements": mat.elements.iter()
                            .map(|&(z, f)| json!({"z": z, "symbol": SYMBOLS[z as usize - 1], "mass_fraction": f}))
                            .collect::<Vec<_>>(),
                        "parts": ml.mix.parts.iter()
                            .map(|&(c, f)| json!({"category": c.name(), "volume_fraction": f}))
                            .collect::<Vec<_>>(),
                        "category": a.category.name(),
                        "colour": hex(a.srgb()),
                        "roughness": a.roughness,
                        "metalness": a.metalness,
                        "clarity": a.clarity,
                        "spec": ml.spec.is_some(),
                    })
                })
                .collect();
            println!(
                "{}",
                serde_json::to_string_pretty(&json!({ "materials": list })).expect("json")
            );
            return Ok(0);
        }
        let width = rows
            .iter()
            .map(|&m| g.materials[m].name.chars().count())
            .max()
            .unwrap_or(4)
            .max(4);
        println!(
            "{:width$}  {:>9}  {:>7}  {:12}  {:7}  {:>5}  {:>5}  read as  /  made of",
            "name", "g/cm3", "volumes", "look", "colour", "rough", "metal"
        );
        for &m in &rows {
            let mat = &g.materials[m];
            let ml = &looks.materials[m];
            let a = &ml.appearance;
            let density = mat.density.map_or("-".to_string(), |d| format!("{d:.4}"));
            let look = format!(
                "{}{}",
                a.category.name(),
                if ml.spec.is_some() { "*" } else { "" }
            );
            println!(
                "{:width$}  {:>9}  {:>7}  {:12}  {:7}  {:>5.2}  {:>5.2}  {}  /  {}",
                mat.name,
                density,
                volumes[m],
                look,
                hex(a.srgb()),
                a.roughness,
                a.metalness,
                ml.mix,
                composition(&mat.elements),
            );
        }
        eprintln!(
            "{} materials used by volumes ({} defined); * marks a look set by --look or --looks",
            rows.len(),
            g.materials.len()
        );
        Ok(0)
    }
}
