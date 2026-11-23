//! llevant's classification tests (compositions by mass), and how looks find a
//! geometry's materials.

use super::*;
use talaia::Builder;
use talaia::geometry::{Volume, VolumeKind};
use talaia::solid::Solid;

/// Mass fractions from atom counts, with standard atomic weights.
fn atoms(v: &[(u32, f64)]) -> Vec<(u32, f64)> {
    let a = |z: u32| match z {
        1 => 1.008,
        3 => 6.94,
        5 => 10.81,
        6 => 12.011,
        8 => 15.999,
        13 => 26.982,
        82 => 207.2,
        _ => panic!("no weight for {z}"),
    };
    v.iter().map(|&(z, n)| (z, n * a(z))).collect()
}

#[test]
fn pure_materials() {
    let cases: Vec<(Vec<(u32, f64)>, Category)> = vec![
        (atoms(&[(1, 2.0), (8, 1.0)]), Category::Water),
        (atoms(&[(1, 2.0), (6, 1.0)]), Category::Polymer),
        (
            vec![(26, 0.68), (24, 0.17), (28, 0.12), (42, 0.025), (25, 0.005)],
            Category::Steel,
        ),
        // Stainless steel with its carbon, silicon, phosphorus.
        (
            vec![
                (26, 0.66),
                (24, 0.17),
                (28, 0.12),
                (14, 0.01),
                (6, 0.0008),
                (15, 0.0004),
            ],
            Category::Steel,
        ),
        (vec![(29, 1.0)], Category::Copper),
        (vec![(74, 1.0)], Category::Tungsten),
        (atoms(&[(82, 0.83), (3, 0.17)]), Category::Lead),
        (atoms(&[(5, 0.8), (6, 0.2)]), Category::Carbon),
        (atoms(&[(13, 2.0), (8, 3.0)]), Category::Ceramic),
        (vec![(4, 1.0)], Category::LightMetal),
        (vec![(2, 1.0)], Category::Gas),
        // An insulator: its oxygen and hydrogen are not water.
        (
            vec![(1, 0.027), (6, 0.69), (7, 0.074), (8, 0.21)],
            Category::Polymer,
        ),
    ];
    for (elements, want) in &cases {
        let mix = analyse(elements, None);
        assert_eq!(mix.main(), *want, "{elements:?}: {mix}");
        assert!(mix.parts[0].1 > 0.6, "{elements:?}: {mix}");
    }
    // The insulator's hydrogen and oxygen are bound in it.
    let insulator = analyse(&cases[11].0, Some(1.85));
    assert_eq!(insulator.parts.len(), 1, "{insulator}");
    assert_eq!(Category::Water.appearance().clarity, 0.5);
    assert_eq!(Category::Steel.appearance().clarity, 0.0);
    assert_eq!(analyse(&[], None).main(), Category::Unknown);
}

#[test]
fn water_bound_or_free_by_density() {
    // Silica and water, 2:1 by mass: wet sand (1.7 g/cm³) or a hydrated mineral.
    let (silica, water) = (2.0 / 3.0, 1.0 / 3.0);
    let card = vec![
        (14, silica * 0.4674),
        (8, silica * 0.5326 + water * 0.8881),
        (1, water * 0.1119),
    ];
    let has_water = |m: &Mix| m.parts.iter().any(|p| p.0 == Category::Water);
    let wet = analyse(&card, Some(1.7));
    assert!(has_water(&wet), "{wet}");
    assert!(
        (wet.nominal_density - 1.67).abs() < 0.05,
        "{}",
        wet.nominal_density
    );
    let hydrated = analyse(&card, Some(2.5));
    assert_eq!(hydrated.parts, vec![(Category::Ceramic, 1.0)], "{hydrated}");
    assert!(has_water(&analyse(&card, None)), "free without a density");
}

#[test]
fn concrete_and_heavy_concrete() {
    let normal = analyse(
        &[
            (1, 0.0039),
            (6, 0.059),
            (8, 0.489),
            (11, 0.0025),
            (12, 0.0057),
            (13, 0.0149),
            (14, 0.154),
            (19, 0.0041),
            (20, 0.252),
            (26, 0.0091),
        ],
        None,
    );
    assert_eq!(normal.main(), Category::Concrete, "{normal}");
    // Water of hydration and carbonate are concrete.
    assert_eq!(normal.parts.len(), 1, "{normal}");
    // Borated heavy concrete: 56% iron, all of it oxide.
    let heavy = analyse(
        &[
            (1, 0.003),
            (5, 0.0042),
            (8, 0.319),
            (14, 0.022),
            (20, 0.066),
            (26, 0.558),
        ],
        None,
    );
    assert_eq!(heavy.main(), Category::Concrete, "{heavy}");
    assert!(heavy.iron_oxide > 0.5);
    let (n, h) = (normal.appearance(), heavy.appearance());
    assert!(h.albedo[0] < n.albedo[0], "heavy concrete is darker");
    assert_eq!(h.metalness, 0.0);
}

#[test]
fn homogenised_steel_and_water() {
    // 60% steel, 40% water by volume.
    let (steel, water) = (0.6 * 7.9, 0.4 * 1.0);
    let total = steel + water;
    let mix = analyse(
        &[
            (26, steel / total),
            (1, 0.1119 * water / total),
            (8, 0.8881 * water / total),
        ],
        None,
    );
    assert_eq!(mix.main(), Category::Steel);
    assert!((mix.parts[0].1 - 0.6).abs() < 0.02, "{mix}");
    assert_eq!(mix.parts.len(), 2, "{mix}");
    assert_eq!(mix.parts[1].0, Category::Water);
    let a = mix.appearance();
    assert!(a.metalness > 0.7 && a.metalness < 1.0, "{a:?}");
}

#[test]
fn specs() {
    let s: Spec = "copper roughness=0.2".parse().unwrap();
    assert_eq!(s.category, Some(Category::Copper));
    assert_eq!(s.roughness, Some(0.2));
    let s: Spec = "colour=#ff0000 metalness=0".parse().unwrap();
    assert_eq!(s.albedo, Some([1.0, 0.0, 0.0]));
    assert!("steel copper".parse::<Spec>().is_err());
    assert!("roughness=2".parse::<Spec>().is_err());
    assert!("glass".parse::<Spec>().is_err());
    let v = parse_specs("# looks\nIron steel  # the vessel\nWood colour=#806040\n\n").unwrap();
    assert_eq!(v.len(), 2);
    assert_eq!(v[0].0, "Iron");
    assert_eq!(v[1].1.albedo.unwrap(), srgb_to_linear3([0x80, 0x60, 0x40]));
}

/// Light materials and NIST gases look like gas; specs find materials by name, also
/// without ROOT's `0x…` suffix, and name only materials the geometry has.
#[test]
fn looks_of_a_geometry() {
    let mut b = Builder::new();
    let air = b.add_material("Air0x55d0");
    b.set_density(air, Some(0.0012));
    b.set_elements(air, [(7, 0.755), (8, 0.232), (18, 0.013)]);
    let nist = b.add_material("G4_AIR");
    let iron = b.add_material("Iron0x1234");
    b.set_density(iron, Some(7.87));
    b.set_elements(iron, [(26, 1.0)]);
    let unknown = b.add_material("Mystery");
    b.set_density(unknown, Some(3.0));
    let solid = b.add_solid(
        "box",
        &Solid::Box {
            dx: 1.0,
            dy: 1.0,
            dz: 1.0,
        },
    );
    let world = b.add_volume(Volume {
        name: "world".into(),
        kind: VolumeKind::Solid {
            solid,
            material: air,
        },
        placements: 0..0,
    });
    let g = b.build(world).unwrap();
    let looks = Looks::new(&g, &[]).unwrap();
    assert_eq!(looks.material(air).category, Category::Gas);
    assert_eq!(looks.material(nist).category, Category::Gas);
    assert_eq!(looks.material(iron).category, Category::Steel);
    assert_eq!(looks.material(unknown).category, Category::Unknown);
    let specs = vec![("Iron".to_string(), "copper".parse().unwrap())];
    let looks = Looks::new(&g, &specs).unwrap();
    assert_eq!(looks.material(iron).category, Category::Copper);
    assert!(looks.materials[iron as usize].spec.is_some());
    let bad = vec![("Gold".to_string(), Spec::default())];
    assert!(Looks::new(&g, &bad).is_err());
}

#[test]
fn silicon_is_its_own_look_but_alloys_aluminium() {
    assert_eq!(analyse(&[(14, 1.0)], Some(2.33)).main(), Category::Silicon);
    // Chips: mostly silicon, some tin and aluminium.
    let chips = analyse(&[(14, 0.61), (50, 0.32), (13, 0.07)], Some(3.2));
    assert_eq!(chips.main(), Category::Silicon, "{chips}");
    // A cast aluminium alloy: its silicon joins the aluminium.
    let alloy = analyse(&[(13, 0.93), (14, 0.07)], Some(2.68));
    assert_eq!(alloy.main(), Category::LightMetal, "{alloy}");
    assert_eq!(alloy.parts.len(), 1, "{alloy}");
    assert_eq!("silicon".parse::<Category>(), Ok(Category::Silicon));
}

#[test]
fn dense_noble_elements_are_liquid_not_gas() {
    // Liquid argon, as ATLAS's calorimeter holds it (a difference from llevant, whose
    // noble elements are always gas).
    let lar = analyse(&[(18, 1.0)], Some(1.4));
    assert_eq!(lar.main(), Category::Liquid, "{lar}");
    assert!(Category::Liquid.appearance().clarity > 0.0);
    // Without a density nothing says it is liquid.
    assert_eq!(analyse(&[(18, 1.0)], None).main(), Category::Gas);
    // Argon in a tungsten mixture (a forward calorimeter: rods in liquid-argon gaps): 1%
    // of the mass is a tenth of the volume, no longer most of it as gas.
    let fcal = analyse(
        &[(74, 0.89), (29, 0.08), (28, 0.02), (18, 0.01)],
        Some(15.37),
    );
    assert_eq!(fcal.main(), Category::Tungsten, "{fcal}");
    let share = |c| fcal.parts.iter().find(|p| p.0 == c).map_or(0.0, |p| p.1);
    assert!(share(Category::Liquid) < 0.15, "{fcal}");
    assert_eq!(share(Category::Gas), 0.0, "{fcal}");
    assert_eq!("liquid".parse::<Category>(), Ok(Category::Liquid));
}
