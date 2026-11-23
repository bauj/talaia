//! The exporter's format as talaia-root reads it: version and unit checks, ROOT's units
//! converted, a box's origin, unsupported and run-time shapes reported.

use talaia::reference::{Status, locate};

fn doc(shapes: &str, volumes: &str) -> String {
    format!(
        r#"{{"format":"talaia-root","version":1,"root":"6.40/02","source":"t.C",
            "units":{{"length":"cm","angle":"deg","density":"g/cm3"}},"top":0,
            "shapes":[{shapes}],
            "materials":[{{"name":"Al","density":2.7,"a":26.98,"z":13,"state":0,
                          "temperature":293.15,"elements":[]}}],
            "volumes":[{volumes}]}}"#
    )
}

const TOP: &str = r#"{"name":"top","root_class":"TGeoBBox","kind":"box","dx":100,"dy":100,"dz":100,"origin":[0,0,0]}"#;

fn world(nodes: &str) -> String {
    format!(
        r#"{{"name":"top","shape":0,"material":0,"medium":"Al","nodes":[{nodes}],"division":null}}"#
    )
}

#[test]
fn converts_cm_and_degrees() {
    // A tube segment from 0° to 90°, placed at x = 10 cm (100 mm).
    let tube = r#"{"name":"t","root_class":"TGeoTubeSeg","kind":"tube","rmin":0,"rmax":5,"dz":5,"phi1":0,"phi2":90}"#;
    let text = doc(
        &format!("{TOP},{tube}"),
        &format!(
            r#"{},{{"name":"t","shape":1,"material":0,"medium":"Al","nodes":[],"division":null}}"#,
            world(
                r#"{"name":"t_1","copy":1,"volume":1,"matrix":{"r":[1,0,0,0,1,0,0,0,1],"t":[10,0,0]},"many":false}"#
            )
        ),
    );
    let d = talaia_root::read_str(&text).unwrap();
    let (g, notices) = talaia_root::build(&d).unwrap();
    assert!(notices.is_empty());
    // 49 mm from the axis at φ = 45°: inside. At φ = 135°, or 51 mm out: in the world.
    let r = 49.0 / 2f64.sqrt();
    assert_eq!(locate(&g, [100.0 + r, r, 0.0]).path, [0]);
    assert!(locate(&g, [100.0 - r, r, 0.0]).path.is_empty());
    assert!(locate(&g, [100.0 + 51.0, 0.1, 0.0]).path.is_empty());
    assert_eq!(locate(&g, [100.0 + 30.0, 0.1, 49.0]).path, [0]);
    assert!(locate(&g, [100.0 + 30.0, 0.1, 51.0]).path.is_empty());
}

#[test]
fn a_box_is_centred_on_its_origin() {
    let b = r#"{"name":"b","root_class":"TGeoBBox","kind":"box","dx":1,"dy":1,"dz":1,"origin":[5,0,0]}"#;
    let text = doc(
        &format!("{TOP},{b}"),
        &format!(
            r#"{},{{"name":"b","shape":1,"material":0,"medium":"Al","nodes":[],"division":null}}"#,
            world(r#"{"name":"b_1","copy":1,"volume":1,"matrix":null,"many":false}"#)
        ),
    );
    let (g, _) = talaia_root::build(&talaia_root::read_str(&text).unwrap()).unwrap();
    assert_eq!(locate(&g, [55.0, 0.0, 0.0]).path, [0]);
    assert!(locate(&g, [0.0, 0.0, 0.0]).path.is_empty());
}

#[test]
fn unsupported_and_runtime_shapes_are_reported() {
    let u = r#"{"name":"tess","root_class":"TGeoTessellated","kind":"unsupported","dx":1,"dy":1,"dz":1,"origin":[0,0,0]}"#;
    let r = r#"{"name":"rt","root_class":"TGeoConeSeg","runtime":true,"kind":"cone","dz":1,"rmin1":-1,"rmax1":-1,"rmin2":-1,"rmax2":-1,"phi1":0,"phi2":90}"#;
    let text = doc(
        &format!("{TOP},{u},{r}"),
        &format!(
            r#"{},{{"name":"tess","shape":1,"material":0,"medium":"Al","nodes":[],"division":null}}"#,
            world(r#"{"name":"tess_1","copy":1,"volume":1,"matrix":null,"many":false}"#)
        ),
    );
    let (g, notices) = talaia_root::build(&talaia_root::read_str(&text).unwrap()).unwrap();
    assert_eq!(notices.len(), 2, "{notices:?}");
    assert!(
        notices[0]
            .message
            .contains("TGeoTessellated is not supported")
    );
    assert!(notices[1].message.contains("run-time shape"));
    assert_eq!(locate(&g, [0.0, 0.0, 0.0]).status, Status::Unsupported);
}

#[test]
fn refuses_other_formats_versions_and_units() {
    let ok = doc(TOP, &world(""));
    let (_, n) = talaia_root::build(&talaia_root::read_str(&ok).unwrap()).unwrap();
    assert!(n.is_empty());
    let v2 = ok.replace(r#""version":1"#, r#""version":2"#);
    let e = talaia_root::build(&talaia_root::read_str(&v2).unwrap()).unwrap_err();
    assert!(e.contains("version 2"), "{e}");
    let mm = ok.replace(r#""length":"cm""#, r#""length":"mm""#);
    assert!(talaia_root::build(&talaia_root::read_str(&mm).unwrap()).is_err());
    let other = ok.replace(r#""format":"talaia-root""#, r#""format":"x""#);
    assert!(talaia_root::build(&talaia_root::read_str(&other).unwrap()).is_err());
    assert!(talaia_root::read_str("{").is_err());
}

#[test]
fn a_torus_with_rmin_above_rmax_is_empty_with_a_notice() {
    let t = r#"{"name":"t","root_class":"TGeoTorus","kind":"torus","r":20,"rmin":3,"rmax":2,"phi1":0,"dphi":360}"#;
    let text = doc(
        &format!("{TOP},{t}"),
        &format!(
            r#"{},{{"name":"t","shape":1,"material":0,"medium":"Al","nodes":[],"division":null}}"#,
            world(r#"{"name":"t_1","copy":1,"volume":1,"matrix":null,"many":false}"#)
        ),
    );
    let (g, notices) = talaia_root::build(&talaia_root::read_str(&text).unwrap()).unwrap();
    assert_eq!(notices.len(), 1, "{notices:?}");
    assert!(
        notices[0].message.contains("empty, as ROOT reads it"),
        "{notices:?}"
    );
    // On the torus's circle and between its radii: the world, as in ROOT.
    for p in [[200.0, 0.0, 0.0], [225.0, 0.0, 0.0], [0.0, 175.0, 0.0]] {
        let l = locate(&g, p);
        assert_eq!((l.status, l.path.len()), (Status::Inside, 0), "{p:?}");
    }
}

/// Compositions (design.md, section 4): a mixture by its elements' mass fractions, a
/// plain material by its Z; nothing for ROOT's vacuum (Z 0) or a fractional Z, an
/// average over elements the file does not give.
#[test]
fn compositions_become_element_mass_fractions() {
    let text = doc(TOP, &world("")).replace(
        r#""elements":[]}]"#,
        r#""elements":[]},
          {"name":"Water","density":1,"a":18,"z":10,"state":0,"temperature":293.15,
           "elements":[{"name":"H","z":1,"a":1.008,"w":0.1119},{"name":"O","z":8,"a":16,"w":0.8881}]},
          {"name":"Vac","density":1e-25,"a":0,"z":0,"state":0,"temperature":0,"elements":[]},
          {"name":"AIR","density":0.0012,"a":14.61,"z":7.3,"state":0,"temperature":0,"elements":[]}]"#,
    );
    let d = talaia_root::read_str(&text).unwrap();
    let (g, _) = talaia_root::build(&d).unwrap();
    let of = |name: &str| {
        &g.materials
            .iter()
            .find(|m| m.name == name)
            .unwrap()
            .elements
    };
    assert_eq!(of("Al"), &vec![(13, 1.0)]);
    let w = of("Water");
    assert_eq!(w.len(), 2);
    assert!(
        (w[0].1 - 0.1119).abs() < 1e-12 && w[0].0 == 1 && w[1].0 == 8,
        "{w:?}"
    );
    assert!(of("Vac").is_empty() && of("AIR").is_empty());
}
