use std::f64::consts::{FRAC_PI_6, PI, TAU};
use std::fs;
use std::path::PathBuf;
use std::sync::atomic::{AtomicUsize, Ordering};

use talaia::solid::{Phi, Solid, ZPlane};
use talaia::{Affine, Geometry, Vec3};
use talaia_tripoli::{
    TripoliEdit, apply_edits_file, apply_edits_str, build, read_file, read_str, save_as,
    save_in_place,
};

static TMP_COUNTER: AtomicUsize = AtomicUsize::new(0);

fn temp_dir(tag: &str) -> PathBuf {
    let n = TMP_COUNTER.fetch_add(1, Ordering::Relaxed);
    let dir = std::env::temp_dir().join(format!(
        "talaia_tripoli_wb_{}_{}_{}",
        std::process::id(),
        tag,
        n
    ));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).unwrap();
    dir
}

fn find_prim_solid_name(g: &Geometry, vol_id: i64) -> String {
    let prefix = format!("V{vol_id}_prim_");
    g.solids
        .iter()
        .find(|s| s.name.starts_with(&prefix))
        .unwrap_or_else(|| panic!("no primitive solid starting with {prefix}"))
        .name
        .clone()
}

fn vol_name_at(g: &Geometry, p: Vec3) -> String {
    let loc = g.locate(&[p]);
    let lbl = &loc.labels[loc.ids[0] as usize];
    match lbl.path.last() {
        Some(&pl) => g.volumes[g.placements[pl as usize].volume as usize]
            .name
            .clone(),
        None => "Outside".to_string(),
    }
}

fn translation_mm(dx: f64, dy: f64, dz: f64) -> Affine {
    Affine::from_local_to_parent(
        [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
        [dx, dy, dz],
    )
    .unwrap()
}

#[test]
fn lossless_preserves_comments_french_keywords_and_simulation_blocks() {
    let src = r#"/* Header comment
   /* nested comment */
   untouched verbatim */
// Single-line comment
COMMENT
  Free-form comment block with TYPE 99 BOX 1 2 3 inside!
COMMENT

GEOMETRIE
  TITRE Ma Geometrie Francaise
  TYPE 1 BOITE 10 20 30 // box comment
  TYPE 2 CYLINDRE 5 40 /* legacy full-height cylinder */
  TYPE 3 HEXAG 6 12    // legacy apothem hex
  VOLU 1 COMBI 1 0 0 0 NAME Boite FINV
  VOLU 2 COMBI 2 50 0 0 NAME Cylindre FINV
  VOLU 3 COMBI 3 -50 0 0 NAME Hexagone FINV
FIN_GEOM

COMPOSITION 1
  DENSITE 293.6 EAU 1.0 NB_ATOMES 2 H1 2 O16 1
END_COMPOSITION

GEOMCOMP
  EAU 3 1 2 3
END_GEOMCOMP

SOURCES
  /* Unrelated simulation block must remain untouched */
  SOURCE_TYPE POINT 0 0 0
END_SOURCES

SCORE
  1 FLUX NEUTRON
END_SCORE
"#;

    let doc = read_str(src).unwrap();
    let (g0, _) = build(&doc).unwrap();
    let box_prim = find_prim_solid_name(&g0, 1);
    let cyl_prim = find_prim_solid_name(&g0, 2);
    let hex_prim = find_prim_solid_name(&g0, 3);

    let edits = vec![
        // Resize box to 16 x 24 x 36 cm (half-sizes 80, 120, 180 mm)
        TripoliEdit::SetSolid {
            solid: box_prim,
            value: Solid::Box {
                dx: 80.0,
                dy: 120.0,
                dz: 180.0,
            },
        },
        // Resize CYLINDRE to r=8 cm (80 mm), half-height=25 cm (250 mm => full height 50 cm!)
        TripoliEdit::SetSolid {
            solid: cyl_prim,
            value: Solid::Tube {
                rmin: 0.0,
                rmax: 80.0,
                dz: 250.0,
                phi: Phi::FULL,
            },
        },
        // Resize HEXAG to apothem=9 cm (90 mm), height=18 cm (dz=90 mm)
        TripoliEdit::SetSolid {
            solid: hex_prim,
            value: Solid::Polyhedra {
                phi: Phi {
                    start: -FRAC_PI_6,
                    delta: TAU,
                },
                sides: 6,
                planes: vec![
                    ZPlane {
                        z: -90.0,
                        rmin: 0.0,
                        rmax: 90.0,
                    },
                    ZPlane {
                        z: 90.0,
                        rmin: 0.0,
                        rmax: 90.0,
                    },
                ],
            },
        },
        // Translate Boite by (+15 mm, -25 mm, +5 mm) = (+1.5, -2.5, +0.5) cm
        TripoliEdit::SetPlacement {
            mother: "World".into(),
            copy_number: 1,
            transform: translation_mm(15.0, -25.0, 5.0),
        },
    ];

    let patched = apply_edits_str(src, &edits).unwrap();

    // Verify comments, French keywords, and unrelated blocks are preserved verbatim.
    assert!(patched.contains("/* nested comment */"));
    assert!(patched.contains("// Single-line comment"));
    assert!(patched.contains("Free-form comment block with TYPE 99 BOX 1 2 3 inside!"));
    assert!(patched.contains("GEOMETRIE"));
    assert!(patched.contains("FIN_GEOM"));
    assert!(patched.contains("TYPE 1 BOITE 16 24 36 // box comment"));
    assert!(patched.contains("TYPE 2 CYLINDRE 8 50 /* legacy full-height cylinder */"));
    assert!(patched.contains("TYPE 3 HEXAG 9 18    // legacy apothem hex"));
    assert!(patched.contains("VOLU 1 COMBI 1 1.5 -2.5 0.5 NAME Boite FINV"));
    assert!(patched.contains("SOURCE_TYPE POINT 0 0 0"));
    assert!(patched.contains("1 FLUX NEUTRON"));

    // Round-trip re-parse & build and verify geometry.
    let doc2 = read_str(&patched).unwrap();
    let (g2, _) = build(&doc2).unwrap();
    // Boite now centered at (15, -25, 5) mm with half-extents (80, 120, 180) mm.
    assert_eq!(vol_name_at(&g2, [15.0 + 79.0, -25.0, 5.0]), "Boite");
    assert_ne!(vol_name_at(&g2, [15.0 + 81.0, -25.0, 5.0]), "Boite");
    // Cylindre at x=500 mm, r=80 mm, half-height=250 mm.
    assert_eq!(vol_name_at(&g2, [500.0 + 79.0, 0.0, 249.0]), "Cylindre");
    assert_ne!(vol_name_at(&g2, [500.0 + 79.0, 0.0, 251.0]), "Cylindre");
    // Hexagone at x=-500 mm, apothem=90 mm, half-height=90 mm.
    assert_eq!(vol_name_at(&g2, [-500.0 + 89.0, 0.0, 89.0]), "Hexagone");
    assert_ne!(vol_name_at(&g2, [-500.0 + 91.0, 0.0, 89.0]), "Hexagone");
}

#[test]
fn all_combi_primitives_and_shorthand_volu_roundtrip() {
    let src = r#"
GEOMETRY
  TYPE 1 SPHERE 10
  TYPE 2 CYLX 4 15
  TYPE 3 CYL 3 10 0 0 1
  TYPE 4 TORUS 0 0 1 20 5
  TYPE 5 HEXAZ 12 10 0
  VOLU 1 COMBI 1 ENDV
  VOLU 2 COMBI 2 0 100 0 ENDV
  VOLU 3 COMBI 3 0 200 0 ENDV
  VOLU 4 COMBI 4 0 300 0 ENDV
  VOLU 5 COMBI 5 0 400 0 ENDV
ENDGEOM
"#;

    let doc = read_str(src).unwrap();
    let (g0, _) = build(&doc).unwrap();
    let s1 = find_prim_solid_name(&g0, 1);
    let s2 = find_prim_solid_name(&g0, 2);
    let s3 = find_prim_solid_name(&g0, 3);
    let s4 = find_prim_solid_name(&g0, 4);
    let s5 = find_prim_solid_name(&g0, 5);

    let edits = vec![
        TripoliEdit::SetSolid {
            solid: s1,
            value: Solid::orb(125.0), // 12.5 cm
        },
        // Move shorthand VOLU 1 (had no x y z tokens!) by (30, 40, 50) mm = (3, 4, 5) cm.
        TripoliEdit::SetPlacement {
            mother: "World".into(),
            copy_number: 1,
            transform: translation_mm(30.0, 40.0, 50.0),
        },
        TripoliEdit::SetSolid {
            solid: s2,
            value: Solid::Tube {
                rmin: 0.0,
                rmax: 60.0,
                dz: 200.0,
                phi: Phi::FULL,
            },
        },
        TripoliEdit::SetSolid {
            solid: s3,
            value: Solid::Tube {
                rmin: 0.0,
                rmax: 45.0,
                dz: 120.0,
                phi: Phi::FULL,
            },
        },
        TripoliEdit::SetSolid {
            solid: s4,
            value: Solid::Torus {
                rmin: 0.0,
                rmax: 65.0,
                rtor: 250.0,
                phi: Phi::FULL,
            },
        },
        TripoliEdit::SetSolid {
            solid: s5,
            value: Solid::Polyhedra {
                phi: Phi {
                    start: -FRAC_PI_6,
                    delta: TAU,
                },
                sides: 6,
                planes: vec![
                    ZPlane {
                        z: -75.0,
                        rmin: 0.0,
                        rmax: 80.0,
                    },
                    ZPlane {
                        z: 75.0,
                        rmin: 0.0,
                        rmax: 80.0,
                    },
                ],
            },
        },
    ];

    let patched = apply_edits_str(src, &edits).unwrap();
    assert!(patched.contains("TYPE 1 SPHERE 12.5"));
    assert!(patched.contains("VOLU 1 COMBI 1 3 4 5 ENDV"));
    assert!(patched.contains("TYPE 2 CYLX 6 20"));
    assert!(patched.contains("TYPE 3 CYL 4.5 12 0 0 1"));
    assert!(patched.contains("TYPE 4 TORUS 0 0 1 25 6.5"));
    assert!(patched.contains("TYPE 5 HEXAZ 16 15 0"));

    // Verify clean re-parse & build.
    let doc2 = read_str(&patched).unwrap();
    let (g2, _) = build(&doc2).unwrap();
    assert_eq!(vol_name_at(&g2, [30.0 + 124.0, 40.0, 50.0]), "VOLU_1");
    assert_ne!(vol_name_at(&g2, [30.0 + 126.0, 40.0, 50.0]), "VOLU_1");
}

#[test]
fn shared_type_auto_clones_on_write_back() {
    let src = r#"
GEOMETRY
  TYPE 1 BOX 10 10 10 // shared cube
  TYPE 5 SPHERE 3
  VOLU 1 COMBI 1 0 0 0 NAME CubeA ENDV
  VOLU 2 COMBI 1 50 0 0 NAME CubeB ENDV
ENDGEOM
"#;
    let doc = read_str(src).unwrap();
    let (g0, _) = build(&doc).unwrap();
    let prim_a = find_prim_solid_name(&g0, 1);

    let patched = apply_edits_str(
        src,
        &[TripoliEdit::SetSolid {
            solid: prim_a,
            value: Solid::Box {
                dx: 100.0, // 20 cm
                dy: 50.0,  // 10 cm
                dz: 50.0,  // 10 cm
            },
        }],
    )
    .unwrap();

    // Original TYPE 1 stays 10 10 10; cloned TYPE 6 (max_id=5 -> 6) is inserted after TYPE 1;
    // VOLU 1 is re-pointed to TYPE 6 while VOLU 2 stays on TYPE 1.
    assert!(patched.contains("TYPE 1 BOX 10 10 10 // shared cube"));
    assert!(patched.contains("TYPE 6 BOX 20 10 10"));
    assert!(patched.contains("VOLU 1 COMBI 6 0 0 0 NAME CubeA ENDV"));
    assert!(patched.contains("VOLU 2 COMBI 1 50 0 0 NAME CubeB ENDV"));

    let doc2 = read_str(&patched).unwrap();
    let (g2, _) = build(&doc2).unwrap();
    // CubeA now has half-x = 100 mm; CubeB still has half-x = 50 mm.
    assert_eq!(vol_name_at(&g2, [95.0, 0.0, 0.0]), "CubeA");
    assert_eq!(vol_name_at(&g2, [500.0 + 49.0, 0.0, 0.0]), "CubeB");
    assert_ne!(vol_name_at(&g2, [500.0 + 51.0, 0.0, 0.0]), "CubeB");
}

#[test]
fn cone_edit_solid_and_face_shift_roundtrip() {
    let src = r#"
GEOMETRY
  TYPE 1 CONE 30 0 0 1
  VOLU 1 COMBI 1 0 0 0 10 NAME ConeA ENDV
ENDGEOM
"#;
    let doc = read_str(src).unwrap();
    let (g0, _) = build(&doc).unwrap();
    let cone_prim = find_prim_solid_name(&g0, 1);

    // 1. EditSolid only: change height from 10 cm (100 mm) to 20 cm (200 mm, dz=100 mm)
    //    and angle to 45 deg (rmax2 = 200 * tan(45°) = 200 mm).
    //    Because in-memory midpoint stayed at z=50 mm, apex shifts to 50 - 100 = -50 mm (-5 cm).
    let patched1 = apply_edits_str(
        src,
        &[TripoliEdit::SetSolid {
            solid: cone_prim.clone(),
            value: Solid::Cone {
                rmin1: 0.0,
                rmax1: 0.0,
                rmin2: 0.0,
                rmax2: 200.0,
                dz: 100.0,
                phi: Phi::FULL,
            },
        }],
    )
    .unwrap();
    let doc1 = read_str(&patched1).unwrap();
    let (g1, _) = build(&doc1).unwrap();
    // Cone spans z in [-50, 150] mm, base radius 200 mm at z=150 mm.
    assert_eq!(vol_name_at(&g1, [0.0, 0.0, 149.0]), "ConeA");
    assert_eq!(vol_name_at(&g1, [195.0, 0.0, 149.0]), "ConeA");
    assert_eq!(vol_name_at(&g1, [0.0, 0.0, -49.0]), "ConeA");
    assert_ne!(vol_name_at(&g1, [0.0, 0.0, -51.0]), "ConeA");

    // 2. EditFace dragging the base face (+Z): height 10 -> 20 cm AND placement shifts +50 mm Z.
    //    Apex stays at (0, 0, 0)!
    let patched2 = apply_edits_str(
        src,
        &[
            TripoliEdit::SetSolid {
                solid: cone_prim,
                value: Solid::Cone {
                    rmin1: 0.0,
                    rmax1: 0.0,
                    rmin2: 0.0,
                    rmax2: 200.0,
                    dz: 100.0,
                    phi: Phi::FULL,
                },
            },
            TripoliEdit::SetPlacement {
                mother: "World".into(),
                copy_number: 1,
                transform: translation_mm(0.0, 0.0, 50.0),
            },
        ],
    )
    .unwrap();
    assert!(patched2.contains("VOLU 1 COMBI 1 0 0 0 20 NAME ConeA ENDV"));
    assert!(patched2.contains("TYPE 1 CONE 45 0 0 1"));
}

#[test]
fn copy_root_move_and_daughter_refusal() {
    let src = r#"
GEOMETRY
  TYPE 1 BOX 10 10 10
  TYPE 2 SPHERE 3
  VOLU 1 COMBI 1 0 0 0 NAME Host ENDV
  VOLU 2 COMBI 2 0 0 0 SMASH 1 1 NAME Pin ENDV
  COPY 1 30 0 0 PLUS 100 ENDC
ENDGEOM
"#;
    // Move COPY root (VOLU 101 = 1 + 100) by (+50, +20, 0) mm = (+5, +2, 0) cm.
    let patched = apply_edits_str(
        src,
        &[TripoliEdit::SetPlacement {
            mother: "World".into(),
            copy_number: 101,
            transform: translation_mm(50.0, 20.0, 0.0),
        }],
    )
    .unwrap();
    assert!(patched.contains("COPY 1 35 2 0 PLUS 100 ENDC"));

    let doc2 = read_str(&patched).unwrap();
    let (g2, _) = build(&doc2).unwrap();
    assert_eq!(vol_name_at(&g2, [350.0, 20.0, 0.0]), "Pin_copy_102");
    assert_eq!(vol_name_at(&g2, [350.0 + 40.0, 20.0, 0.0]), "Host_copy_101");

    // Refusal: moving COPY daughter (VOLU 102 = 2 + 100).
    let err = apply_edits_str(
        src,
        &[TripoliEdit::SetPlacement {
            mother: "World".into(),
            copy_number: 102,
            transform: translation_mm(10.0, 0.0, 0.0),
        }],
    )
    .unwrap_err();
    assert!(err.contains("COPY daughter"), "unexpected error: {err}");

    // Refusal: editing solid of COPY root (VOLU 101).
    let err2 = apply_edits_str(
        src,
        &[TripoliEdit::SetSolid {
            solid: "V101_prim_0".into(),
            value: Solid::Box {
                dx: 60.0,
                dy: 50.0,
                dz: 50.0,
            },
        }],
    )
    .unwrap_err();
    assert!(err2.contains("COPY-generated"), "unexpected error: {err2}");
}

#[test]
fn v_origin_parent_move_compensates_direct_children_and_chains() {
    let src = r#"
GEOMETRY
  TYPE 1 BOX 10 10 10
  VOLU 1 COMBI 1 0 0 0 NAME Parent ENDV
  VOLU 2 COMBI 1 20 0 0 V_ORIGIN 1 NAME Child ENDV
  VOLU 3 COMBI 1 20 0 0 V_ORIGIN 2 NAME GrandChild ENDV
ENDGEOM
"#;
    // Move Parent by (+50, +10, 0) mm = (+5, +1, 0) cm.
    // Child's relative offset must counter-shift by (-5, -1, 0) cm -> (15, -1, 0).
    // GrandChild's relative offset must stay (20, 0, 0) because Child's world position didn't move!
    let patched = apply_edits_str(
        src,
        &[TripoliEdit::SetPlacement {
            mother: "World".into(),
            copy_number: 1,
            transform: translation_mm(50.0, 10.0, 0.0),
        }],
    )
    .unwrap();
    assert!(patched.contains("VOLU 1 COMBI 1 5 1 0 NAME Parent ENDV"));
    assert!(patched.contains("VOLU 2 COMBI 1 15 -1 0 V_ORIGIN 1 NAME Child ENDV"));
    assert!(patched.contains("VOLU 3 COMBI 1 20 0 0 V_ORIGIN 2 NAME GrandChild ENDV"));

    let doc2 = read_str(&patched).unwrap();
    let (g2, _) = build(&doc2).unwrap();
    assert_eq!(vol_name_at(&g2, [50.0, 10.0, 0.0]), "Parent");
    assert_eq!(vol_name_at(&g2, [200.0, 0.0, 0.0]), "Child");
    assert_eq!(vol_name_at(&g2, [400.0, 0.0, 0.0]), "GrandChild");
}

#[test]
fn file_includes_save_in_place_vs_save_as_refusal() {
    let dir = temp_dir("includes");
    let root_path = dir.join("main.t4");
    let types_path = dir.join("types.t4");
    let vols_path = dir.join("vols.t4");

    let types_src = "/* types file */\nTYPE 1 BOX 10 10 10\n";
    let vols_src = "/* vols file */\nVOLU 1 COMBI 1 0 0 0 NAME MainBox ENDV\n";
    let root_src = "GEOMETRY\n  FILE types.t4\n  FILE vols.t4\n  VOLU 2 COMBI 1 50 0 0 NAME RootBox ENDV\nENDGEOM\n";

    fs::write(&types_path, types_src).unwrap();
    fs::write(&vols_path, vols_src).unwrap();
    fs::write(&root_path, root_src).unwrap();

    // 1. Edit only VOLU 2 (in root file): Save As succeeds!
    let patched_root_only = apply_edits_file(
        &root_path,
        &[TripoliEdit::SetPlacement {
            mother: "World".into(),
            copy_number: 2,
            transform: translation_mm(100.0, 0.0, 0.0),
        }],
    )
    .unwrap();
    assert_eq!(patched_root_only.modified_files.len(), 1);
    assert_eq!(patched_root_only.modified_files[0].file_id, 0);
    let save_as_ok = dir.join("copy.t4");
    save_as(&patched_root_only, &save_as_ok).unwrap();
    assert!(
        fs::read_to_string(&save_as_ok)
            .unwrap()
            .contains("VOLU 2 COMBI 1 60 0 0 NAME RootBox ENDV")
    );

    // 2. Edit VOLU 1 (in vols.t4): Save As refuses, Save patches ONLY vols.t4 in place!
    let patched_inc = apply_edits_file(
        &root_path,
        &[TripoliEdit::SetPlacement {
            mother: "World".into(),
            copy_number: 1,
            transform: translation_mm(20.0, 30.0, 40.0),
        }],
    )
    .unwrap();
    let err = save_as(&patched_inc, &dir.join("refused.t4")).unwrap_err();
    assert!(
        err.contains("cannot Save As") && err.contains("vols.t4"),
        "unexpected Save As error: {err}"
    );

    let written = save_in_place(&patched_inc, &root_path).unwrap();
    assert_eq!(written.len(), 1);
    assert_eq!(written[0], vols_path);
    // Untouched files stay byte-for-byte identical.
    assert_eq!(fs::read_to_string(&types_path).unwrap(), types_src);
    assert_eq!(fs::read_to_string(&root_path).unwrap(), root_src);
    assert_eq!(
        fs::read_to_string(&vols_path).unwrap(),
        "/* vols file */\nVOLU 1 COMBI 1 2 3 4 NAME MainBox ENDV\n"
    );

    // Re-read from disk and verify geometry.
    let doc2 = read_file(&root_path).unwrap();
    let (g2, _) = build(&doc2).unwrap();
    assert_eq!(vol_name_at(&g2, [20.0, 30.0, 40.0]), "MainBox");

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn refusals_for_unsupported_edits_and_out_of_domain_params() {
    let src = r#"
GEOMETRY
  SURF 1 SPHERE 0 0 0 5
  TYPE 1 BOX 10 10 10
  TYPE 2 SPHERE 5
  TYPE 3 CYLZ 5 10
  TYPE 4 TORUS 0 0 1 20 5
  TYPE 5 HEXAZ 10 10 0
  TYPE 6 CONE 30 0 0 1
  VOLU 1 COMBI 1 0 0 0 ENDV
  VOLU 2 COMBI 2 30 0 0 ENDV
  VOLU 3 COMBI 3 60 0 0 ENDV
  VOLU 4 COMBI 4 100 0 0 ENDV
  VOLU 5 COMBI 5 150 0 0 ENDV
  VOLU 6 COMBI 6 200 0 0 10 ENDV
  VOLU 7 EQUA MINUS 1 1 ENDV
  VOLU 8 ROTATION VOLU 1 0 0 1 45 0 0 0 ENDV
ENDGEOM
"#;
    let doc = read_str(src).unwrap();
    let (g, _) = build(&doc).unwrap();

    // Non-trivial rotation on COMBI VOLU.
    let rot = Affine::from_local_to_parent(
        [[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]],
        [0.0; 3],
    )
    .unwrap();
    let err = apply_edits_str(
        src,
        &[TripoliEdit::SetPlacement {
            mother: "World".into(),
            copy_number: 1,
            transform: rot,
        }],
    )
    .unwrap_err();
    assert!(err.contains("rotation"), "unexpected: {err}");

    // Non-World mother (lattice cell).
    let err = apply_edits_str(
        src,
        &[TripoliEdit::SetPlacement {
            mother: "LATTICE_10".into(),
            copy_number: 1,
            transform: translation_mm(10.0, 0.0, 0.0),
        }],
    )
    .unwrap_err();
    assert!(err.contains("non-World"), "unexpected: {err}");

    // MakeUnique.
    let err = apply_edits_str(src, &[TripoliEdit::MakeUnique]).unwrap_err();
    assert!(err.contains("MakeUnique"), "unexpected: {err}");

    // EQUA move & solid edit.
    let err = apply_edits_str(
        src,
        &[TripoliEdit::SetPlacement {
            mother: "World".into(),
            copy_number: 7,
            transform: translation_mm(10.0, 0.0, 0.0),
        }],
    )
    .unwrap_err();
    assert!(err.contains("EQUA"), "unexpected: {err}");

    let err = apply_edits_str(
        src,
        &[TripoliEdit::SetSolid {
            solid: "V7_equa".into(),
            value: Solid::orb(50.0),
        }],
    )
    .unwrap_err();
    assert!(err.contains("EQUA"), "unexpected: {err}");

    // ROTATION move.
    let err = apply_edits_str(
        src,
        &[TripoliEdit::SetPlacement {
            mother: "World".into(),
            copy_number: 8,
            transform: translation_mm(10.0, 0.0, 0.0),
        }],
    )
    .unwrap_err();
    assert!(err.contains("ROTATION"), "unexpected: {err}");

    // Boolean wrapper solid edit.
    let err = apply_edits_str(
        src,
        &[TripoliEdit::SetSolid {
            solid: "V1_smashed_by_2".into(),
            value: Solid::orb(50.0),
        }],
    )
    .unwrap_err();
    assert!(err.contains("boolean or transformed"), "unexpected: {err}");

    // Out-of-domain solid params:
    let s2 = find_prim_solid_name(&g, 2);
    let err = apply_edits_str(
        src,
        &[TripoliEdit::SetSolid {
            solid: s2.clone(),
            value: Solid::Sphere {
                rmin: 10.0,
                rmax: 50.0,
                phi: Phi::FULL,
                theta_start: 0.0,
                theta_delta: PI,
            },
        }],
    )
    .unwrap_err();
    assert!(err.contains("rmin"), "unexpected: {err}");

    let err = apply_edits_str(
        src,
        &[TripoliEdit::SetSolid {
            solid: s2,
            value: Solid::Sphere {
                rmin: 0.0,
                rmax: 50.0,
                phi: Phi {
                    start: 0.0,
                    delta: PI,
                },
                theta_start: 0.0,
                theta_delta: PI,
            },
        }],
    )
    .unwrap_err();
    assert!(err.contains("partial phi"), "unexpected: {err}");

    let s3 = find_prim_solid_name(&g, 3);
    let err = apply_edits_str(
        src,
        &[TripoliEdit::SetSolid {
            solid: s3,
            value: Solid::Tube {
                rmin: 5.0,
                rmax: 50.0,
                dz: 100.0,
                phi: Phi::FULL,
            },
        }],
    )
    .unwrap_err();
    assert!(err.contains("rmin"), "unexpected: {err}");

    let s4 = find_prim_solid_name(&g, 4);
    let err = apply_edits_str(
        src,
        &[TripoliEdit::SetSolid {
            solid: s4,
            value: Solid::Torus {
                rmin: 1.0,
                rmax: 50.0,
                rtor: 200.0,
                phi: Phi::FULL,
            },
        }],
    )
    .unwrap_err();
    assert!(err.contains("rmin"), "unexpected: {err}");

    let s5 = find_prim_solid_name(&g, 5);
    let err = apply_edits_str(
        src,
        &[TripoliEdit::SetSolid {
            solid: s5,
            value: Solid::Polyhedra {
                phi: Phi::FULL,
                sides: 8,
                planes: vec![
                    ZPlane {
                        z: -50.0,
                        rmin: 0.0,
                        rmax: 50.0,
                    },
                    ZPlane {
                        z: 50.0,
                        rmin: 0.0,
                        rmax: 50.0,
                    },
                ],
            },
        }],
    )
    .unwrap_err();
    assert!(err.contains("sides == 6"), "unexpected: {err}");

    let s6 = find_prim_solid_name(&g, 6);
    let err = apply_edits_str(
        src,
        &[TripoliEdit::SetSolid {
            solid: s6,
            value: Solid::Cone {
                rmin1: 0.0,
                rmax1: 10.0,
                rmin2: 0.0,
                rmax2: 50.0,
                dz: 50.0,
                phi: Phi::FULL,
            },
        }],
    )
    .unwrap_err();
    assert!(err.contains("rmax1"), "unexpected: {err}");
}
