//! TRIPOLI-4 nuclide parsing and material flattening into `(density_g_cm3, element_mass_fractions)`
//! for Talaia's realistic looks and material reporting.

use std::collections::BTreeMap;

use crate::model::{Composition, CompositionKind};

/// Avogadro's number in `10^24 mol^-1` (since TRIPOLI-4 `POINT_WISE` uses atoms per `1e-24 cm^3`).
const AVOGADRO_E24: f64 = 0.602_214_076;

/// `(symbol, standard_atomic_weight_g_per_mol)` for Z = 1..=118.
const ELEMENTS: [(&str, f64); 118] = [
    ("H", 1.008),
    ("He", 4.0026),
    ("Li", 6.94),
    ("Be", 9.0122),
    ("B", 10.81),
    ("C", 12.011),
    ("N", 14.007),
    ("O", 15.999),
    ("F", 18.998),
    ("Ne", 20.180),
    ("Na", 22.990),
    ("Mg", 24.305),
    ("Al", 26.982),
    ("Si", 28.085),
    ("P", 30.974),
    ("S", 32.06),
    ("Cl", 35.45),
    ("Ar", 39.948),
    ("K", 39.098),
    ("Ca", 40.078),
    ("Sc", 44.956),
    ("Ti", 47.867),
    ("V", 50.942),
    ("Cr", 51.996),
    ("Mn", 54.938),
    ("Fe", 55.845),
    ("Co", 58.933),
    ("Ni", 58.693),
    ("Cu", 63.546),
    ("Zn", 65.38),
    ("Ga", 69.723),
    ("Ge", 72.630),
    ("As", 74.922),
    ("Se", 78.971),
    ("Br", 79.904),
    ("Kr", 83.798),
    ("Rb", 85.468),
    ("Sr", 87.62),
    ("Y", 88.906),
    ("Zr", 91.224),
    ("Nb", 92.906),
    ("Mo", 95.95),
    ("Tc", 98.0),
    ("Ru", 101.07),
    ("Rh", 102.91),
    ("Pd", 106.42),
    ("Ag", 107.87),
    ("Cd", 112.41),
    ("In", 114.82),
    ("Sn", 118.71),
    ("Sb", 121.76),
    ("Te", 127.60),
    ("I", 126.90),
    ("Xe", 131.29),
    ("Cs", 132.91),
    ("Ba", 137.33),
    ("La", 138.91),
    ("Ce", 140.12),
    ("Pr", 140.91),
    ("Nd", 144.24),
    ("Pm", 145.0),
    ("Sm", 150.36),
    ("Eu", 151.96),
    ("Gd", 157.25),
    ("Tb", 158.93),
    ("Dy", 162.50),
    ("Ho", 164.93),
    ("Er", 167.26),
    ("Tm", 168.93),
    ("Yb", 173.05),
    ("Lu", 174.97),
    ("Hf", 178.49),
    ("Ta", 180.95),
    ("W", 183.84),
    ("Re", 186.21),
    ("Os", 190.23),
    ("Ir", 192.22),
    ("Pt", 195.08),
    ("Au", 196.97),
    ("Hg", 200.59),
    ("Tl", 204.38),
    ("Pb", 207.2),
    ("Bi", 208.98),
    ("Po", 209.0),
    ("At", 210.0),
    ("Rn", 222.0),
    ("Fr", 223.0),
    ("Ra", 226.0),
    ("Ac", 227.0),
    ("Th", 232.04),
    ("Pa", 231.04),
    ("U", 238.03),
    ("Np", 237.0),
    ("Pu", 244.0),
    ("Am", 243.0),
    ("Cm", 247.0),
    ("Bk", 247.0),
    ("Cf", 251.0),
    ("Es", 252.0),
    ("Fm", 257.0),
    ("Md", 258.0),
    ("No", 259.0),
    ("Lr", 266.0),
    ("Rf", 267.0),
    ("Db", 268.0),
    ("Sg", 269.0),
    ("Bh", 270.0),
    ("Hs", 277.0),
    ("Mt", 278.0),
    ("Ds", 281.0),
    ("Rg", 282.0),
    ("Cn", 285.0),
    ("Nh", 286.0),
    ("Fl", 289.0),
    ("Mc", 290.0),
    ("Lv", 293.0),
    ("Ts", 294.0),
    ("Og", 294.0),
];

/// Parse a TRIPOLI-4 nuclide or natural-element name (e.g. `U235`, `FE-NAT`, `C-NAT-SPLIT`,
/// `H1_H2O`, `SI`, `D`, `T`, `92235`, `92235.09c`) into `(Z, molar_mass_g_per_mol)`.
pub fn parse_nuclide(name: &str) -> Option<(u8, f64)> {
    let core = name.trim().split('.').next()?.trim();
    if let Ok(zaid) = core.parse::<u32>()
        && zaid >= 1000
    {
        let z = (zaid / 1000) as usize;
        let a = zaid % 1000;
        if (1..=ELEMENTS.len()).contains(&z) {
            let mass = if a > 0 { a as f64 } else { ELEMENTS[z - 1].1 };
            return Some((z as u8, mass));
        }
    }
    let clean = core.split(['_', '-']).next().unwrap_or(core).trim();
    if clean.eq_ignore_ascii_case("D") {
        return Some((1, 2.014));
    }
    if clean.eq_ignore_ascii_case("T") {
        return Some((1, 3.016));
    }
    let split_idx = clean
        .find(|c: char| c.is_ascii_digit())
        .unwrap_or(clean.len());
    let sym = &clean[..split_idx];
    let pos = ELEMENTS
        .iter()
        .position(|(e, _)| e.eq_ignore_ascii_case(sym))?;
    let z = (pos + 1) as u8;
    let a: u32 = if split_idx < clean.len() {
        let digits: String = clean[split_idx..]
            .chars()
            .take_while(|c| c.is_ascii_digit())
            .collect();
        digits.parse::<u32>().unwrap_or(0)
    } else {
        0
    };
    let mass = if a > 0 { a as f64 } else { ELEMENTS[pos].1 };
    Some((z, mass))
}

/// Flattened material properties ready for `talaia::Builder`: density (g/cm³) and
/// normalized `(Z, mass_fraction)` pairs sorted by `Z`.
#[derive(Clone, Debug, PartialEq)]
pub struct FlatMaterial {
    pub density: Option<f64>,
    pub elements: Vec<(u8, f64)>,
}

/// Flatten a TRIPOLI-4 [`Composition`] into density (g/cm³) and element mass fractions.
pub fn flatten_composition(comp: &Composition) -> FlatMaterial {
    if comp.name.eq_ignore_ascii_case("VOID") || comp.name.eq_ignore_ascii_case("VIDE") {
        return FlatMaterial {
            density: Some(0.0),
            elements: Vec::new(),
        };
    }
    match &comp.kind {
        CompositionKind::Density {
            density,
            nb_atom,
            nuclides,
        } => {
            let mut by_z: BTreeMap<u8, f64> = BTreeMap::new();
            for (name, val) in nuclides {
                if *val <= 0.0 {
                    continue;
                }
                if let Some((z, mass)) = parse_nuclide(name) {
                    let weight = if *nb_atom { *val * mass } else { *val };
                    *by_z.entry(z).or_insert(0.0) += weight;
                }
            }
            FlatMaterial {
                density: Some(density.abs()),
                elements: normalize_elements(by_z),
            }
        }
        CompositionKind::PointWise { nuclides } => {
            let mut by_z: BTreeMap<u8, f64> = BTreeMap::new();
            let mut rho = 0.0;
            for (name, n_atom) in nuclides {
                if *n_atom <= 0.0 {
                    continue;
                }
                if let Some((z, mass)) = parse_nuclide(name) {
                    let partial_rho = (*n_atom * mass) / AVOGADRO_E24;
                    rho += partial_rho;
                    *by_z.entry(z).or_insert(0.0) += partial_rho;
                }
            }
            FlatMaterial {
                density: (rho > 0.0).then_some(rho),
                elements: normalize_elements(by_z),
            }
        }
        CompositionKind::Homogeneous => FlatMaterial {
            density: None,
            elements: Vec::new(),
        },
    }
}

fn normalize_elements(by_z: BTreeMap<u8, f64>) -> Vec<(u8, f64)> {
    let total: f64 = by_z.values().sum();
    if total <= 0.0 {
        return Vec::new();
    }
    by_z.into_iter().map(|(z, w)| (z, w / total)).collect()
}
