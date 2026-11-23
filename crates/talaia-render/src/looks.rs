//! What materials look like in realistic images, after llevant's `materials` (design.md,
//! section 12, milestone 5): each material is sorted by what it is made of into
//! [`Category`]s (steel, concrete, water...) and given an [`Appearance`] for physically
//! based shading (linear albedo, roughness, metalness, clarity).
//!
//! The classification is a heuristic on the element mass fractions the readers flatten
//! each composition into ([`talaia::geometry::Material::elements`]):
//!
//! 1. Hydrogen and oxygen in the ratio of water are water.
//! 2. Oxygen left over oxidises the other elements, the most electropositive first (Ca,
//!    Mg, Na, K, Li, Ba, Sr, Al, Si, B, Ti, ..., then Fe and the other metals): those
//!    oxides are mineral, concrete when the material has calcium, ceramic otherwise.
//! 3. Hydrogen and carbon left are polymer (carbon with little hydrogen is carbon:
//!    graphite, carbides; boron, phosphorus and sulphur without oxygen go there too).
//!    Silicon without oxygen is silicon (sensors, chips).
//! 4. Metals left are steel (Fe, Cr, Ni, Mn, Co, V, Nb, rare ones), copper (Cu, Zn, Sn,
//!    Ag, Au), tungsten (W, Ta, Mo, Hf, Re), lead (Pb, Bi, Tl, Hg) or light metal (Al,
//!    Mg, Ti, Zr, Be, Li).
//! 5. A material lighter than 0.02 g/cm³, or a NIST gas named without a density, is gas.
//!    Noble elements in a heavier material are liquid (liquid argon in calorimeters),
//!    where llevant makes them gas whatever the density.
//!
//! Mixtures are not forced into one category: the parts are weighed by volume (mass over
//! a nominal density) and their appearances blended, water and gas counting less (they
//! are clear). The water may instead be bound, in a polymer or a mineral: the material's
//! density picks the reading whose parts at nominal densities come nearer.
//!
//! The heuristic will be wrong somewhere: a [`Spec`] per material overrides it
//! (`steel`, `copper roughness=0.2`, `colour=#806040 metalness=0`), see [`parse_specs`].
//! [`Looks`] belong to whoever draws the geometry: new specs make new looks.

use std::collections::HashMap;
use std::fmt;
use std::str::FromStr;

use talaia::Geometry;
use talaia::geometry::Material;

/// A kind of material, as it looks.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum Category {
    /// Lighter than 0.02 g/cm³, or a NIST gas.
    Gas,
    Water,
    /// Noble elements in a material at least as heavy as [`GAS_LOOK_DENSITY`]: liquid
    /// argon, xenon, krypton (calorimeters). llevant has none: its noble elements are
    /// always gas.
    Liquid,
    /// Hydrocarbons: polyethylene, resins, scintillators, kapton.
    Polymer,
    /// Oxides with calcium.
    Concrete,
    /// Other oxides: alumina, silica, glass, crystals.
    Ceramic,
    /// Graphite, carbides, boron, phosphorus, sulphur.
    Carbon,
    /// Silicon: sensors, chips.
    Silicon,
    /// Iron, chromium, nickel alloys and the metals that look like them.
    Steel,
    /// Copper and its alloys.
    Copper,
    /// Tungsten and other refractory metals.
    Tungsten,
    /// Lead, bismuth.
    Lead,
    /// Aluminium, magnesium, titanium, zirconium, beryllium, lithium.
    LightMetal,
    /// A material whose composition the input does not give.
    Unknown,
}

impl Category {
    pub const ALL: [Category; 14] = [
        Category::Gas,
        Category::Water,
        Category::Liquid,
        Category::Polymer,
        Category::Concrete,
        Category::Ceramic,
        Category::Carbon,
        Category::Silicon,
        Category::Steel,
        Category::Copper,
        Category::Tungsten,
        Category::Lead,
        Category::LightMetal,
        Category::Unknown,
    ];

    pub fn name(self) -> &'static str {
        match self {
            Category::Gas => "gas",
            Category::Water => "water",
            Category::Liquid => "liquid",
            Category::Polymer => "polymer",
            Category::Concrete => "concrete",
            Category::Ceramic => "ceramic",
            Category::Carbon => "carbon",
            Category::Silicon => "silicon",
            Category::Steel => "steel",
            Category::Copper => "copper",
            Category::Tungsten => "tungsten",
            Category::Lead => "lead",
            Category::LightMetal => "light-metal",
            Category::Unknown => "unknown",
        }
    }

    /// Density (g/cm³) used to turn the mass of a part into its volume.
    fn nominal_density(self) -> f64 {
        match self {
            // Air, argon: little mass, and they count little.
            Category::Gas => 0.1,
            Category::Water => 1.0,
            // Liquid argon; xenon is twice as heavy.
            Category::Liquid => 1.4,
            Category::Polymer => 1.1,
            Category::Concrete => 2.3,
            Category::Ceramic => 2.5,
            Category::Carbon => 2.0,
            Category::Silicon => 2.33,
            Category::Steel => 7.9,
            Category::Copper => 8.9,
            Category::Tungsten => 19.3,
            Category::Lead => 11.3,
            Category::LightMetal => 2.7,
            Category::Unknown => 1.0,
        }
    }

    /// [`Category::nominal_density`], minerals heavier for their share of iron oxide
    /// (5.2 g/cm³).
    fn density_with(self, iron_oxide: f64) -> f64 {
        let d = self.nominal_density();
        match self {
            Category::Concrete | Category::Ceramic => d + (5.2 - d) * iron_oxide,
            _ => d,
        }
    }

    /// How much a part shows in a blend, per unit volume: water and gas are clear.
    fn visual_weight(self) -> f64 {
        match self {
            Category::Water | Category::Liquid => 0.3,
            Category::Gas => 0.05,
            _ => 1.0,
        }
    }

    /// The look of the pure category.
    pub fn appearance(self) -> Appearance {
        // Albedos are linear; metals give their reflectance at normal incidence (F0).
        let (albedo, roughness, metalness) = match self {
            Category::Gas => ([0.80, 0.86, 0.92], 1.0, 0.0),
            // Water: the colour of the light it scatters back.
            Category::Water => ([0.012, 0.11, 0.17], 0.05, 0.0),
            // A colourless clear liquid: a dark depth under a glossy surface.
            Category::Liquid => ([0.05, 0.05, 0.055], 0.05, 0.0),
            Category::Polymer => ([0.74, 0.74, 0.66], 0.45, 0.0),
            Category::Concrete => ([0.36, 0.35, 0.32], 0.9, 0.0),
            Category::Ceramic => ([0.72, 0.70, 0.65], 0.55, 0.0),
            Category::Carbon => ([0.045, 0.045, 0.05], 0.7, 0.0),
            // A polished wafer: dark blue-grey, with a semiconductor's lustre.
            Category::Silicon => ([0.13, 0.14, 0.19], 0.25, 0.35),
            Category::Steel => ([0.56, 0.57, 0.58], 0.35, 1.0),
            Category::Copper => ([0.955, 0.64, 0.54], 0.3, 1.0),
            Category::Tungsten => ([0.50, 0.50, 0.48], 0.4, 1.0),
            Category::Lead => ([0.45, 0.46, 0.50], 0.6, 1.0),
            // Brushed or anodised rather than polished: grey with highlights.
            Category::LightMetal => ([0.75, 0.76, 0.77], 0.5, 1.0),
            Category::Unknown => ([0.4, 0.4, 0.4], 0.6, 0.0),
        };
        Appearance {
            albedo,
            roughness,
            metalness,
            // Water half clear: half the glossy depth, half an opaque surface.
            clarity: if matches!(self, Category::Water | Category::Liquid) {
                0.5
            } else {
                0.0
            },
            category: self,
        }
    }
}

impl fmt::Display for Category {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.name())
    }
}

impl FromStr for Category {
    type Err = String;
    fn from_str(s: &str) -> Result<Category, String> {
        let s = s.trim().to_ascii_lowercase().replace('_', "-");
        let alias = match s.as_str() {
            "aluminium" | "aluminum" => Some(Category::LightMetal),
            "graphite" => Some(Category::Carbon),
            "plastic" => Some(Category::Polymer),
            "air" => Some(Category::Gas),
            _ => None,
        };
        alias
            .or_else(|| Category::ALL.into_iter().find(|c| c.name() == s))
            .ok_or_else(|| {
                let names: Vec<&str> = Category::ALL.iter().map(|c| c.name()).collect();
                format!(
                    "unknown material category `{s}` (one of {})",
                    names.join(", ")
                )
            })
    }
}

/// How a surface looks under physically based shading.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Appearance {
    /// Linear RGB: diffuse colour, or reflectance at normal incidence for metals.
    pub albedo: [f32; 3],
    /// 0 (mirror) to 1 (matte).
    pub roughness: f32,
    /// 0 (dielectric) to 1 (metal).
    pub metalness: f32,
    /// 0 (opaque) to 1 (clear: a glossy surface over a coloured depth).
    pub clarity: f32,
    /// The main category.
    pub category: Category,
}

impl Appearance {
    /// The albedo as 8-bit sRGB (how slices show it).
    pub fn srgb(&self) -> [u8; 3] {
        self.albedo.map(linear_to_srgb8)
    }
}

/// sRGB-encoded fraction to linear.
pub fn srgb_to_linear(c: f32) -> f32 {
    if c <= 0.04045 {
        c / 12.92
    } else {
        ((c + 0.055) / 1.055).powf(2.4)
    }
}

/// Linear fraction to sRGB-encoded fraction.
pub fn linear_to_srgb(c: f32) -> f32 {
    let c = c.clamp(0.0, 1.0);
    if c <= 0.0031308 {
        12.92 * c
    } else {
        1.055 * c.powf(1.0 / 2.4) - 0.055
    }
}

fn linear_to_srgb8(c: f32) -> u8 {
    (linear_to_srgb(c) * 255.0 + 0.5) as u8
}

fn srgb_to_linear3(c: [u8; 3]) -> [f32; 3] {
    c.map(|x| srgb_to_linear(f32::from(x) / 255.0))
}

/// What a material is made of, by category: volume fractions (summing to 1, largest
/// first).
#[derive(Clone, Debug, PartialEq)]
pub struct Mix {
    pub parts: Vec<(Category, f64)>,
    /// Share of the mineral mass that is iron oxide (darkens concrete).
    pub iron_oxide: f64,
    /// Density (g/cm³) the parts would have at their nominal densities.
    pub nominal_density: f64,
}

impl Mix {
    pub fn single(c: Category) -> Mix {
        Mix {
            parts: vec![(c, 1.0)],
            iron_oxide: 0.0,
            nominal_density: c.nominal_density(),
        }
    }

    /// The category with the largest volume.
    pub fn main(&self) -> Category {
        self.parts.first().map_or(Category::Unknown, |p| p.0)
    }

    /// The parts' appearances blended by visible volume.
    pub fn appearance(&self) -> Appearance {
        let mut sum = 0.0f64;
        let mut albedo = [0.0f64; 3];
        let (mut rough, mut metal, mut clear) = (0.0f64, 0.0f64, 0.0f64);
        for &(c, v) in &self.parts {
            let mut a = c.appearance();
            if c == Category::Concrete || c == Category::Ceramic {
                // Iron oxides (heavy concrete, magnetite) darken and warm it.
                let k = (0.8 * self.iron_oxide) as f32;
                let rust = [0.09, 0.07, 0.06];
                for i in 0..3 {
                    a.albedo[i] += k * (rust[i] - a.albedo[i]);
                }
            }
            let w = v * c.visual_weight();
            sum += w;
            for i in 0..3 {
                albedo[i] += w * f64::from(a.albedo[i]);
            }
            rough += w * f64::from(a.roughness);
            metal += w * f64::from(a.metalness);
            clear += w * f64::from(a.clarity);
        }
        if !(sum > 0.0) {
            return Category::Unknown.appearance();
        }
        Appearance {
            albedo: albedo.map(|x| (x / sum) as f32),
            roughness: (rough / sum) as f32,
            metalness: (metal / sum) as f32,
            clarity: (clear / sum) as f32,
            category: self.main(),
        }
    }
}

impl fmt::Display for Mix {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let mut first = true;
        for &(c, v) in &self.parts {
            if v < 0.005 {
                continue;
            }
            if !first {
                f.write_str(" ")?;
            }
            first = false;
            write!(f, "{c} {:.0}%", 100.0 * v)?;
        }
        Ok(())
    }
}

/// Mass of oxygen bound per unit mass of each element in its usual oxide, in the order
/// oxygen is handed out.
const OXIDES: [(usize, f64); 30] = [
    (20, 0.399), // CaO
    (12, 0.658), // MgO
    (11, 0.348), // Na2O
    (19, 0.205), // K2O
    (3, 1.153),  // Li2O
    (56, 0.117), // BaO
    (38, 0.183), // SrO
    (13, 0.889), // Al2O3
    (14, 1.139), // SiO2
    (5, 2.220),  // B2O3
    (22, 0.668), // TiO2
    (15, 1.291), // P2O5
    (16, 1.497), // SO3
    (40, 0.351), // ZrO2
    (4, 1.775),  // BeO
    (26, 0.382), // Fe3O4
    (25, 0.291), // MnO
    (24, 0.462), // Cr2O3
    (28, 0.273), // NiO
    (27, 0.271), // CoO
    (23, 0.785), // V2O5
    (41, 0.431), // Nb2O5
    (42, 0.500), // MoO3
    (74, 0.261), // WO3
    (73, 0.221), // Ta2O5
    (29, 0.252), // CuO
    (30, 0.245), // ZnO
    (50, 0.270), // SnO2
    (82, 0.077), // PbO
    (83, 0.115), // Bi2O3
];

/// Category of an element as a metal (or what is left of it unoxidised).
fn metal_category(z: usize) -> Option<Category> {
    Some(match z {
        3 | 4 | 12 | 13 | 22 | 40 => Category::LightMetal,
        29 | 30 | 47 | 50 | 79 => Category::Copper,
        42 | 72 | 73 | 74 | 75 => Category::Tungsten,
        80..=83 => Category::Lead,
        5 | 15 | 16 | 6 => Category::Carbon,
        14 => Category::Silicon,
        2 | 10 | 18 | 36 | 54 | 86 => Category::Gas,
        // Halogens left over: not seen.
        9 | 17 | 35 | 53 => return None,
        _ => Category::Steel,
    })
}

/// Largest Z a composition may name.
const Z_MAX: usize = 118;

/// A material's mass split into categories.
struct Split {
    mass: HashMap<Category, f64>,
    /// Share of the mineral mass that is iron oxide.
    iron_oxide: f64,
}

impl Split {
    /// Density (g/cm³) of the parts at their nominal densities.
    fn density(&self) -> f64 {
        let (mut m, mut v) = (0.0, 0.0);
        for (&c, &x) in &self.mass {
            m += x;
            v += x / c.density_with(self.iron_oxide);
        }
        if v > 0.0 { m / v } else { f64::NAN }
    }
}

/// Classify a material by its element mass fractions `(Z, fraction)` (as
/// [`Material::elements`] holds them), used at `density` (g/cm³) when known.
///
/// Hydrogen and oxygen in the ratio of water are free water, unless they can be bound: in
/// a polymer at least as heavy as the water (its oxygen and hydrogen: epoxy, cellulose)
/// or in a mineral at least as heavy (water of hydration; carbon in a mineral four times
/// heavier is carbonate). In a mineral four times heavier than water and polymer together
/// (concrete) they are bound. Otherwise the reading whose density, from the parts'
/// nominal densities, is nearer `density` is kept; without a density, bound in a polymer,
/// free otherwise.
pub fn analyse(elements: &[(u32, f64)], density: Option<f64>) -> Mix {
    let mut w = [0.0f64; Z_MAX + 1];
    let mut total = 0.0;
    for &(z, f) in elements {
        let z = z as usize;
        if (1..=Z_MAX).contains(&z) && f.is_finite() && f > 0.0 {
            w[z] += f;
            total += f;
        }
    }
    if !(total > 0.0) {
        return Mix::single(Category::Unknown);
    }
    for x in w.iter_mut() {
        *x /= total;
    }
    // Noble elements are liquid in a material heavy enough not to be gas.
    let liquid = density.is_some_and(|d| d >= GAS_LOOK_DENSITY);
    let free = split(&w, liquid);
    let s = match bound(&free) {
        None => free,
        Some((b, true)) => b,
        Some((b, false)) => match density.filter(|r| *r > 0.0 && r.is_finite()) {
            Some(rho) => {
                let off = |s: &Split| (s.density() / rho).ln().abs();
                if off(&free) <= off(&b) { free } else { b }
            }
            None if b.mass.contains_key(&Category::Polymer) => b,
            None => free,
        },
    };
    finish(s)
}

/// The reading of `free` with its water bound, if it can be, and whether it surely is.
fn bound(free: &Split) -> Option<(Split, bool)> {
    let get = |c: Category| free.mass.get(&c).copied().unwrap_or(0.0);
    let water = get(Category::Water);
    if water <= 0.0 {
        return None;
    }
    let polymer = get(Category::Polymer);
    let mineral_cat = [Category::Concrete, Category::Ceramic]
        .into_iter()
        .find(|c| get(*c) > 0.0);
    let mineral = mineral_cat.map_or(0.0, get);
    let mut b = Split {
        mass: free.mass.clone(),
        iron_oxide: free.iron_oxide,
    };
    let sure = mineral >= 4.0 * (water + polymer);
    let mut to = |from: Category, into: Category, m: f64| {
        b.mass.remove(&from);
        *b.mass.entry(into).or_insert(0.0) += m;
    };
    match mineral_cat {
        Some(c) if polymer > 0.0 && mineral >= 4.0 * polymer && mineral >= water => {
            // Carbonate and water of hydration.
            to(Category::Polymer, c, polymer);
            to(Category::Water, c, water);
        }
        _ if polymer >= water => to(Category::Water, Category::Polymer, water),
        Some(c) if mineral >= water => to(Category::Water, c, water),
        _ => return None,
    }
    // Iron oxide's share of a mineral that took the water.
    if let Some(c) = mineral_cat {
        let after = b.mass.get(&c).copied().unwrap_or(0.0);
        if after > 0.0 {
            b.iron_oxide = free.iron_oxide * mineral / after;
        }
    }
    Some((b, sure))
}

/// Split element mass fractions `w` into categories, hydrogen and oxygen in the ratio of
/// water as free water.
fn split(w: &[f64; Z_MAX + 1], liquid: bool) -> Split {
    let mut w = *w;
    let calcium = w[20] > 0.0;
    // Hydrocarbons are told from graphite and carbides by the hydrogen before water
    // takes its share.
    let organic = w[1] > 0.0 && w[1] >= 0.03 * w[6];
    let mut parts: HashMap<Category, f64> = HashMap::new();
    let mut add = |c: Category, m: f64| {
        if m > 0.0 {
            *parts.entry(c).or_insert(0.0) += m;
        }
    };

    // 1. Water.
    let water = f64::min(w[1] / 0.1119, w[8] / 0.8881);
    w[1] -= 0.1119 * water;
    w[8] -= 0.8881 * water;
    add(Category::Water, water);

    // 2. Oxides.
    let mut mineral = 0.0;
    let mut iron = 0.0;
    for (z, per) in OXIDES {
        if w[8] <= 0.0 {
            break;
        }
        if w[z] <= 0.0 {
            continue;
        }
        let bound = f64::min(w[z], w[8] / per);
        w[8] -= bound * per;
        w[z] -= bound;
        mineral += bound * (1.0 + per);
        if z == 26 {
            iron += bound * (1.0 + 0.382);
        }
    }
    // Oxygen left over (peroxides, a composition short of cations) counts as mineral.
    mineral += w[8].max(0.0);
    w[8] = 0.0;
    if mineral > 0.0 {
        let c = if calcium {
            Category::Concrete
        } else {
            Category::Ceramic
        };
        add(c, mineral);
    }

    // 3. Hydrocarbons.
    if organic {
        add(Category::Polymer, w[1] + w[6] + w[7] + w[9] + w[17]);
        for z in [1, 6, 7, 9, 17] {
            w[z] = 0.0;
        }
    }
    // Nitrogen and hydrogen left (air's nitrogen, traces) are not seen.
    w[1] = 0.0;
    w[7] = 0.0;

    // 4. Metals and the rest. Carbon, boron, silicon, phosphorus and sulphur under a
    // tenth of the metals' mass are alloying elements: they join the main metal.
    let mut rest: HashMap<Category, f64> = HashMap::new();
    for (z, &m) in w.iter().enumerate().skip(1) {
        if m > 0.0
            && let Some(c) = metal_category(z)
        {
            let c = if liquid && c == Category::Gas {
                Category::Liquid
            } else {
                c
            };
            *rest.entry(c).or_insert(0.0) += m;
        }
    }
    let nonmetal = [Category::Carbon, Category::Silicon]
        .iter()
        .filter_map(|c| rest.get(c))
        .sum::<f64>();
    let is_metal = |c: &Category| {
        !matches!(
            c,
            Category::Carbon | Category::Silicon | Category::Gas | Category::Liquid
        )
    };
    let main_metal = rest
        .iter()
        .filter(|(c, _)| is_metal(c))
        .max_by(|a, b| a.1.total_cmp(b.1).then(b.0.cmp(a.0)))
        .map(|(c, _)| *c);
    let metals: f64 = rest
        .iter()
        .filter(|(c, _)| is_metal(c))
        .map(|(_, m)| m)
        .sum();
    if let Some(c) = main_metal
        && nonmetal > 0.0
        && nonmetal < 0.1 * metals
    {
        rest.remove(&Category::Carbon);
        rest.remove(&Category::Silicon);
        *rest.entry(c).or_insert(0.0) += nonmetal;
    }
    for (c, m) in rest {
        add(c, m);
    }
    Split {
        mass: parts,
        iron_oxide: if mineral > 0.0 { iron / mineral } else { 0.0 },
    }
}

/// The volume fractions of a split.
fn finish(s: Split) -> Mix {
    let nominal_density = s.density();
    let mut v: Vec<(Category, f64)> = s
        .mass
        .iter()
        .map(|(&c, &m)| (c, m / c.density_with(s.iron_oxide)))
        .collect();
    let total: f64 = v.iter().map(|p| p.1).sum();
    if !(total > 0.0) {
        return Mix::single(Category::Unknown);
    }
    for p in v.iter_mut() {
        p.1 /= total;
    }
    // Specks below 1% of the volume do not change the look.
    v.retain(|p| p.1 >= 0.01);
    let kept: f64 = v.iter().map(|p| p.1).sum();
    for p in v.iter_mut() {
        p.1 /= kept;
    }
    v.sort_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
    Mix {
        parts: v,
        iron_oxide: s.iron_oxide,
        nominal_density,
    }
}

/// Densities below this (g/cm³) look like gas, whatever the composition (llevant's).
pub const GAS_LOOK_DENSITY: f64 = 0.02;

/// Changes to the look of a material: a category to start from and any of colour,
/// roughness, metalness and clarity. Written `steel`, `copper roughness=0.2`,
/// `colour=#806040 metalness=0`, `albedo=0.2,0.2,0.25` (linear) or `roughness=0.8`.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Spec {
    pub category: Option<Category>,
    /// Linear RGB.
    pub albedo: Option<[f32; 3]>,
    pub roughness: Option<f32>,
    pub metalness: Option<f32>,
    pub clarity: Option<f32>,
}

impl Spec {
    /// `base` changed as the spec says.
    pub fn apply(&self, base: Appearance) -> Appearance {
        let mut a = match self.category {
            Some(c) => c.appearance(),
            None => base,
        };
        if let Some(x) = self.albedo {
            a.albedo = x;
        }
        if let Some(x) = self.roughness {
            a.roughness = x;
        }
        if let Some(x) = self.metalness {
            a.metalness = x;
        }
        if let Some(x) = self.clarity {
            a.clarity = x;
        }
        a
    }
}

impl FromStr for Spec {
    type Err = String;
    fn from_str(s: &str) -> Result<Spec, String> {
        let mut out = Spec::default();
        let bad = |m: String| format!("material look `{s}`: {m}");
        let unit = |k: &str, v: &str| -> Result<f32, String> {
            match v.parse::<f32>() {
                Ok(x) if (0.0..=1.0).contains(&x) => Ok(x),
                _ => Err(bad(format!("{k} must be a number from 0 to 1"))),
            }
        };
        for tok in s.split_whitespace() {
            match tok.split_once('=') {
                None => {
                    if out.category.is_some() {
                        return Err(bad(format!("two categories (`{tok}`)")));
                    }
                    out.category = Some(tok.parse().map_err(bad)?);
                }
                Some((k, v)) => match k.to_ascii_lowercase().as_str() {
                    "roughness" => out.roughness = Some(unit(k, v)?),
                    "metalness" => out.metalness = Some(unit(k, v)?),
                    "clarity" => out.clarity = Some(unit(k, v)?),
                    "colour" | "color" => {
                        let hex = v.trim_start_matches('#');
                        let n = u32::from_str_radix(hex, 16)
                            .ok()
                            .filter(|_| hex.len() == 6)
                            .ok_or_else(|| bad(format!("{k} must be #rrggbb")))?;
                        let rgb = [(n >> 16) as u8, (n >> 8) as u8, n as u8];
                        out.albedo = Some(srgb_to_linear3(rgb));
                    }
                    "albedo" => {
                        let v: Vec<f32> =
                            v.split(',').map(|x| unit(k, x)).collect::<Result<_, _>>()?;
                        if v.len() != 3 {
                            return Err(bad("albedo needs r,g,b".into()));
                        }
                        out.albedo = Some([v[0], v[1], v[2]]);
                    }
                    _ => return Err(bad(format!("unknown key `{k}`"))),
                },
            }
        }
        Ok(out)
    }
}

/// Read a file of looks: one material per line, `<name> <spec>` (`Iron steel
/// roughness=0.2`); `#` starts a comment, except right after `=` (`colour=#806040`).
pub fn parse_specs(text: &str) -> Result<Vec<(String, Spec)>, String> {
    let mut out = Vec::new();
    for (k, line) in text.lines().enumerate() {
        let line = strip_comment(line).trim();
        if line.is_empty() {
            continue;
        }
        let (name, spec) = line.split_once(char::is_whitespace).unwrap_or((line, ""));
        let spec: Spec = spec.parse().map_err(|e| format!("line {}: {e}", k + 1))?;
        out.push((name.to_string(), spec));
    }
    Ok(out)
}

/// A line without its comment: `#` starts one, except right after `=`.
fn strip_comment(line: &str) -> &str {
    let mut prev = ' ';
    for (i, ch) in line.char_indices() {
        if ch == '#' && prev != '=' {
            return &line[..i];
        }
        prev = ch;
    }
    line
}

/// The look of one material of a geometry.
#[derive(Clone, Debug)]
pub struct MaterialLook {
    pub mix: Mix,
    /// After the spec, if any.
    pub appearance: Appearance,
    pub spec: Option<Spec>,
}

/// The looks of a geometry's materials, by index in [`Geometry::materials`].
#[derive(Clone, Debug)]
pub struct Looks {
    pub materials: Vec<MaterialLook>,
}

/// Whether `name` matches `pattern`: as written, or without ROOT's `0x…` suffix.
fn names_match(name: &str, pattern: &str) -> bool {
    name == pattern || talaia::view::short_name(name) == pattern
}

impl Looks {
    /// Classify every material of `g`, then apply `specs` (by material name, as written
    /// or without ROOT's `0x…` suffix). An error for a spec that names no material.
    pub fn new(g: &Geometry, specs: &[(String, Spec)]) -> Result<Looks, String> {
        for (name, _) in specs {
            if !g.materials.iter().any(|m| names_match(&m.name, name)) {
                return Err(format!(
                    "material `{name}` has a look but is not in the geometry"
                ));
            }
        }
        let materials = g
            .materials
            .iter()
            .map(|m| {
                let spec = specs
                    .iter()
                    .rev()
                    .find(|(n, _)| names_match(&m.name, n))
                    .map(|(_, s)| s.clone());
                let mix = mix_of(m);
                let base = mix.appearance();
                MaterialLook {
                    appearance: spec.as_ref().map_or(base, |s| s.apply(base)),
                    mix,
                    spec,
                }
            })
            .collect();
        Ok(Looks { materials })
    }

    /// The look of material `m` (index in [`Geometry::materials`]).
    pub fn material(&self, m: u32) -> &Appearance {
        &self.materials[m as usize].appearance
    }
}

/// What material `m` is made of, by category: gas when light (or a NIST gas without a
/// density), else by its composition.
pub fn mix_of(m: &Material) -> Mix {
    let light = match m.density {
        Some(d) => d < GAS_LOOK_DENSITY,
        None => talaia::hit::is_gas(m),
    };
    if light {
        Mix::single(Category::Gas)
    } else {
        analyse(&m.elements, m.density)
    }
}

#[cfg(test)]
mod tests;
