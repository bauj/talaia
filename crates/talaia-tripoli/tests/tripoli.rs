//! Integration tests for `talaia-tripoli`: every TRIPOLI-4 v12 geometry & material feature,
//! verified against analytic point-in-volume expectations, brute-force locate, and `talaia::check`.

use std::fs;

use talaia::check::CheckOptions;
use talaia::geometry::Geometry;
use talaia::reference::Status;
use talaia_tripoli::{build, read_file, read_str};

fn compile(src: &str) -> Geometry {
    let doc = read_str(src).unwrap_or_else(|e| panic!("parse failed: {e}"));
    let (g, _) = build(&doc).unwrap_or_else(|e| panic!("build failed: {e}"));
    g
}

fn check_opts(h: f64) -> CheckOptions {
    CheckOptions {
        h,
        probes: 4,
        seed: 1,
        min_depth: 1e-3,
        brute: false,
        edges: true,
        edge_reach: false,
    }
}

fn mat_at(g: &Geometry, p_cm: [f64; 3]) -> Option<String> {
    let p_mm = [p_cm[0] * 10.0, p_cm[1] * 10.0, p_cm[2] * 10.0];
    let loc = g.locate(&[p_mm]);
    let lbl = &loc.labels[loc.ids[0] as usize];
    assert_eq!(
        lbl.status,
        Status::Inside,
        "expected Inside at {p_cm:?} cm, got {:?}",
        lbl
    );
    let m = g.material_of(lbl)?;
    Some(g.materials[m as usize].name.clone())
}

fn vol_name_at(g: &Geometry, p_cm: [f64; 3]) -> Option<String> {
    let p_mm = [p_cm[0] * 10.0, p_cm[1] * 10.0, p_cm[2] * 10.0];
    let loc = g.locate(&[p_mm]);
    let lbl = &loc.labels[loc.ids[0] as usize];
    if lbl.status != Status::Inside {
        return None;
    }
    let v = g.placements[*lbl.path.last().unwrap() as usize].volume;
    Some(g.volumes[v as usize].name.clone())
}

#[test]
fn transform_matrix_matches_manual_7_5_16_example() {
    // Manual §7.5.16: TRANSFORM 2 on SPHERE 4 0 0 16 is identical to SPHERE -2 -6 0 16.
    let deck = r#"
GEOMETRY
  TITLE Transform verification
  TRANSFORM 2
  MATRIX
    -2 0 0
     0 1 0
    -1 0 0
     0 0 1
  SURF 1 TRANSFORM 2 SPHERE 4 0 0 16
  VOLU 1 EQUA MINUS 1 1 ENDV
ENDGEOM
GEOMCOMP
  MAT1 1 1
END_GEOMCOMP
"#;
    let g = compile(deck);
    // Center of transformed sphere is (-2, -6, 0), radius 16 cm.
    assert_eq!(mat_at(&g, [-2.0, -6.0, 0.0]).as_deref(), Some("MAT1"));
    assert_eq!(mat_at(&g, [-2.0, 9.0, 0.0]).as_deref(), Some("MAT1"));
    assert_eq!(mat_at(&g, [-2.0, -21.0, 0.0]).as_deref(), Some("MAT1"));
    // Outside: (-2, 11, 0) is at distance 17 > 16 from (-2, -6, 0).
    assert_eq!(vol_name_at(&g, [-2.0, 11.0, 0.0]), None);
    // And (13, 0, 0) would have been inside untransformed SPHERE(4,0,0,16), but is outside transformed.
    assert_eq!(vol_name_at(&g, [13.0, 0.0, 0.0]), None);
}

#[test]
fn all_8_combi_types_vorigin_rotation_and_copy() {
    let deck = r#"
GEOMETRY
  TITLE All 8 COMBI TYPE shapes + V_ORIGIN + ROTATION + COPY
  TYPE 1 SPHERE 2.0
  TYPE 2 BOX 4.0 6.0 8.0
  TYPE 3 CYLZ 2.0 3.0            // half-height = 3 cm => z in [-3, 3]
  TYPE 4 CYL 1.5 2.5 1 0 0       // axis X, half-height = 2.5 cm
  TYPE 5 CONE 26.565051 0 0 1    // tan(theta) = 0.5
  TYPE 6 PARALLELEPIPEDE 4 4 4  1 0 0  0.5 0.8660254 0  0 0 1
  TYPE 7 HEXAZ 4.0 6.0 0         // inscribed diameter D=4 (r=2), full height 6 (z in [-3,3])
  TYPE 8 TORUS 0 0 1 5.0 1.0     // R=5, r=1

  VOLU 1 COMBI 1  0  0 0 ENDV
  VOLU 2 COMBI 2 10  0 0 ENDV
  VOLU 3 COMBI 3 20  0 0 ENDV
  VOLU 4 COMBI 4 30  0 0 ENDV
  VOLU 5 COMBI 5 40  0 0 4.0 ENDV      // apex (40,0,0), height 4 => base z=4, r=2
  VOLU 6 COMBI 6 50  0 0 ENDV
  VOLU 7 COMBI 7 60  0 0 ENDV
  VOLU 8 COMBI 8 75  0 0 ENDV
  VOLU 9 COMBI 1  0 10 0 V_ORIGIN 1 ENDV   // sphere centered at (0, 10, 0)
  VOLU 10 ROTATION VOLU 9 0 0 1 90 0 0 0 ENDV // rotated +90 deg about Z => (-10, 0, 0)

  COPY 1  0 -10 0 PLUS 100 ENDC        // VOLU 101 sphere at (0, -10, 0)
ENDGEOM
"#;
    let g = compile(deck);
    assert_eq!(vol_name_at(&g, [0.0, 0.0, 0.0]).as_deref(), Some("VOLU_1"));
    assert_eq!(vol_name_at(&g, [11.5, 2.5, 3.5]).as_deref(), Some("VOLU_2"));
    assert_eq!(vol_name_at(&g, [20.0, 0.0, 2.9]).as_deref(), Some("VOLU_3"));
    assert_eq!(vol_name_at(&g, [20.0, 0.0, 3.2]), None); // half-height is 3, not 6
    assert_eq!(vol_name_at(&g, [32.0, 0.0, 0.0]).as_deref(), Some("VOLU_4"));
    assert_eq!(vol_name_at(&g, [40.0, 0.0, 3.5]).as_deref(), Some("VOLU_5"));
    assert_eq!(vol_name_at(&g, [41.5, 0.0, 3.5]).as_deref(), Some("VOLU_5"));
    assert_eq!(vol_name_at(&g, [40.0, 0.0, -0.5]), None);
    assert_eq!(vol_name_at(&g, [50.5, 0.8, 0.0]).as_deref(), Some("VOLU_6"));
    // HEXAZ D=4, theta=0 => flats at x = 60 ± 2, corners at y = ± 4/sqrt(3) ≈ ±2.309
    assert_eq!(vol_name_at(&g, [61.9, 0.0, 0.0]).as_deref(), Some("VOLU_7"));
    assert_eq!(vol_name_at(&g, [62.1, 0.0, 0.0]), None);
    assert_eq!(vol_name_at(&g, [60.0, 2.1, 0.0]).as_deref(), Some("VOLU_7"));
    // TORUS centered at (75,0,0), R=5, r=1 => (80,0,0) inside, (75,0,0) hole outside
    assert_eq!(vol_name_at(&g, [80.0, 0.0, 0.0]).as_deref(), Some("VOLU_8"));
    assert_eq!(vol_name_at(&g, [75.0, 0.0, 0.0]), None);
    // V_ORIGIN, ROTATION, COPY
    assert_eq!(vol_name_at(&g, [0.0, 10.0, 0.0]).as_deref(), Some("VOLU_9"));
    assert_eq!(vol_name_at(&g, [-10.0, 0.0, 0.0]).as_deref(), Some("VOLU_10"));
    assert_eq!(vol_name_at(&g, [0.0, -10.0, 0.0]).as_deref(), Some("VOLU_101"));

    let chk = g.check(None, &check_opts(50.0)).unwrap();
    assert!(chk.problems.is_empty(), "unexpected overlaps: {:?}", chk.problems);
}

#[test]
fn elliptic_torus_and_quadric_equa_surfaces() {
    let deck = r#"
GEOMETRY
  TITLE Elliptic torus and general quadric
  // Elliptic torus along Z: center (0,0,0), R=10, a=4 (along Z), b=2 (radial)
  SURF 1 TORUSZ 0 0 0 10 4 2
  // Ellipsoid via QUAD: (x-30)^2/16 + y^2/9 + z^2/4 - 1 = 0
  // => x^2/16 + y^2/9 + z^2/4 - 60/16 x + 900/16 - 1 = 0
  SURF 2 QUAD 0.0625 0.1111111111 0.25 0 0 0 -3.75 0 0 55.25
  VOLU 1 EQUA MINUS 1 1 ENDV
  VOLU 2 EQUA MINUS 1 2 ENDV
ENDGEOM
"#;
    let g = compile(deck);
    // Inside elliptic torus: (10, 0, 3.5) has rho=10, z=3.5 < a=4
    assert_eq!(vol_name_at(&g, [10.0, 0.0, 3.5]).as_deref(), Some("VOLU_1"));
    // Outside radial semi-axis b=2: (12.5, 0, 0)
    assert_eq!(vol_name_at(&g, [12.5, 0.0, 0.0]), None);
    // Inside quadric ellipsoid centered at (30,0,0) with semi-axes (4,3,2)
    assert_eq!(vol_name_at(&g, [33.5, 0.0, 0.0]).as_deref(), Some("VOLU_2"));
    assert_eq!(vol_name_at(&g, [30.0, 0.0, 2.5]), None);
}

#[test]
fn operators_left_to_right_and_fictive_gap_recovery() {
    // §7.8.1.2 Fig. 7.15: VOLU 3 (FICTIVE) smashes VOLU 2 which smashes VOLU 1 => center returns to VOLU 1!
    let deck = r#"
GEOMETRY
  TITLE Fictive gap recovery and operator order
  TYPE 1 BOX 4 4 4
  TYPE 2 BOX 2 2 2
  TYPE 3 BOX 1 1 1
  VOLU 1 COMBI 1 0 0 0 ENDV
  VOLU 2 COMBI 2 0 0 0 SMASH 1 1 ENDV
  VOLU 3 COMBI 3 0 0 0 SMASH 1 2 FICTIVE ENDV
ENDGEOM
GEOMCOMP
  OUTER 1 1
  MIDDLE 1 2
END_GEOMCOMP
"#;
    let g = compile(deck);
    assert_eq!(mat_at(&g, [1.5, 0.0, 0.0]).as_deref(), Some("OUTER"));
    assert_eq!(mat_at(&g, [0.75, 0.0, 0.0]).as_deref(), Some("MIDDLE"));
    assert_eq!(mat_at(&g, [0.0, 0.0, 0.0]).as_deref(), Some("OUTER"));

    let chk = g.check(None, &check_opts(5.0)).unwrap();
    assert!(chk.problems.is_empty(), "unexpected overlaps: {:?}", chk.problems);
}

#[test]
fn manual_ch5_equa_and_combi_benchmarks_agree_everywhere() {
    let equa = r#"
GEOMETRY
  TITLE Criticality chap 5 surface-based
  SURF 1 PLANEZ 0.
  SURF 2 PLANEZ 60.
  SURF 3 PLANEZ 185.
  SURF 4 PLANEZ 185.3
  SURF 5 PLANEZ 213.84
  SURF 6 PLANEZ 284.2
  SURF 7 PLANEZ 284.8
  SURF 8 PLANEZ 300.
  SURF 9 CYLZ -15.1 0. 14.55
  SURF 10 CYLZ -15.1 0. 14.85
  SURF 11 CYLZ 15.1 0. 14.55
  SURF 12 CYLZ 15.1 0. 14.85
  SURF 13 PLANEX -150.
  SURF 14 PLANEX 150.
  SURF 15 PLANEY -150.
  SURF 16 PLANEY 150.

  VOLU 11 EQUA PLUS 3 2 13 15 MINUS 3 3 14 16 FICTIVE ENDV
  VOLU 12 EQUA PLUS 3 7 13 15 MINUS 3 8 14 16 FICTIVE ENDV
  VOLU 1 EQUA PLUS 5 10 12 3 13 15 MINUS 3 7 14 16 UNION 2 11 12 ENDV
  VOLU 2 EQUA PLUS 3 1 13 15 MINUS 3 2 14 16 ENDV
  VOLU 31 EQUA PLUS 1 3 MINUS 2 4 10 FICTIVE ENDV
  VOLU 32 EQUA PLUS 2 4 9 MINUS 2 6 10 FICTIVE ENDV
  VOLU 3 EQUA PLUS 1 6 MINUS 2 10 7 UNION 2 31 32 ENDV
  VOLU 4 EQUA PLUS 1 5 MINUS 2 6 9 ENDV
  VOLU 5 EQUA PLUS 1 4 MINUS 2 9 5 ENDV
  VOLU 61 EQUA PLUS 1 3 MINUS 2 4 12 FICTIVE ENDV
  VOLU 62 EQUA PLUS 2 4 11 MINUS 2 6 12 FICTIVE ENDV
  VOLU 6 EQUA PLUS 1 6 MINUS 2 12 7 UNION 2 61 62 ENDV
  VOLU 7 EQUA PLUS 1 5 MINUS 2 6 11 ENDV
  VOLU 8 EQUA PLUS 1 4 MINUS 2 11 5 ENDV
ENDGEOM
COMPOSITION 4
  POINT_WISE 300 INOX_STEEL 2 FE56 5.6e-2 CR52 1.4e-2
  POINT_WISE 300 AIR 2 N14 1.9e-5 O16 9.7e-6
  POINT_WISE 300 SOLUTION_U 2 U235 2.8e-4 H1 6.1e-2
  POINT_WISE 300 CONCRETE 2 H1 1.4e-2 O16 4.6e-2
END_COMPOSITION
GEOMCOMP
  INOX_STEEL 2 3 6
  SOLUTION_U 2 5 8
  CONCRETE 1 2
  AIR 3 1 4 7
END_GEOMCOMP
"#;

    let combi = r#"
GEOMETRY
  TITLE Criticality chap 5 combinatorial
  TYPE 1 BOX 300 300 300
  TYPE 2 CYLZ 14.85 49.90
  TYPE 3 CYLZ 14.55 35.18
  TYPE 4 CYLZ 14.55 14.27
  TYPE 5 BOX 300 300 60

  VOLU 1 COMBI 1 0 0 150 ENDV
  VOLU 2 COMBI 5 0 0 30 SMASH 1 1 ENDV
  VOLU 3 COMBI 2 -15.1 0 234.75 SMASH 1 1 ENDV
  VOLU 4 COMBI 3 -15.1 0 249.02 SMASH 1 3 ENDV
  VOLU 5 COMBI 4 -15.1 0 199.57 SMASH 1 3 ENDV
  VOLU 6 COMBI 2 15.1 0 234.75 SMASH 1 1 ENDV
  VOLU 7 COMBI 3 15.1 0 249.02 SMASH 1 6 ENDV
  VOLU 8 COMBI 4 15.1 0 199.57 SMASH 1 6 ENDV
ENDGEOM
COMPOSITION 4
  POINT_WISE 300 INOX_STEEL 2 FE56 5.6e-2 CR52 1.4e-2
  POINT_WISE 300 AIR 2 N14 1.9e-5 O16 9.7e-6
  POINT_WISE 300 SOLUTION_U 2 U235 2.8e-4 H1 6.1e-2
  POINT_WISE 300 CONCRETE 2 H1 1.4e-2 O16 4.6e-2
END_COMPOSITION
GEOMCOMP
  INOX_STEEL 2 3 6
  SOLUTION_U 2 5 8
  CONCRETE 1 2
  AIR 3 1 4 7
END_GEOMCOMP
"#;

    let g_eq = compile(equa);
    let g_cb = compile(combi);

    // Check materials flattened from POINT_WISE have sensible physical densities.
    let steel = g_eq.materials.iter().find(|m| m.name == "INOX_STEEL").unwrap();
    assert!(steel.density.unwrap() > 5.0 && !steel.elements.is_empty());

    // Sample a 3D grid across both containers, steel walls, concrete floor, and air:
    // both representations must give the exact same material everywhere!
    let xs = [-100.0, -29.8, -15.1, -0.4, 0.0, 15.1, 29.8, 100.0];
    let ys = [-50.0, 0.0, 14.7, 50.0];
    let zs = [30.0, 100.0, 185.15, 200.0, 250.0, 284.5, 295.0];
    for &x in &xs {
        for &y in &ys {
            for &z in &zs {
                let p = [x, y, z];
                assert_eq!(
                    mat_at(&g_eq, p),
                    mat_at(&g_cb, p),
                    "EQUA vs COMBI mismatch at {p:?} cm"
                );
            }
        }
    }
}

#[test]
fn resc_and_resh_lattices_with_basis_except_keep_cell_and_vol_except() {
    // Manual §7.10.7.4 Case 1: 5x5x1 lattice 10 with 5 excluded cells filled by lattice 20.
    let deck = r#"
GEOMETRY
  TITLE RESC lattice with EXCEPT, CELL, BASIS, KEEP
  TYPE 1 BOX 2 2 2
  TYPE 2 BOX 1 1 1
  VOLU 1 COMBI 1 0 0 0 ENDV
  VOLU 2 COMBI 2 0 0 0 SMASH 1 1 ENDV
  VOLU 10 RESC VOLU 1 5 5 1
    EXCEPT 5
      2 2 1
      3 3 1
      3 4 1
      4 3 1
      4 4 1
  ENDV
  VOLU 3 CELL 2 2 1 LATTICE 10 REPLACE 1 ENDV
  VOLU 20 RESC VOLU 3 5 5 1
    BASIS 2 2 1
    KEEP 5
      2 2 1
      3 3 1
      3 4 1
      4 3 1
      4 4 1
  ENDV
ENDGEOM
GEOMCOMP
  MOD 1 1
  FUEL 1 2
  CTRL 1 3
END_GEOMCOMP
"#;
    let g = compile(deck);
    // Cell (1,1,1) is centered at (0,0,0) => FUEL inside inner box, MOD in outer ring
    assert_eq!(mat_at(&g, [0.0, 0.0, 0.0]).as_deref(), Some("FUEL"));
    assert_eq!(mat_at(&g, [0.8, 0.0, 0.0]).as_deref(), Some("MOD"));
    // Cell (2,2,1) is centered at (2,2,0) => replaced by CTRL (VOLU 3)
    assert_eq!(mat_at(&g, [2.0, 2.0, 0.0]).as_deref(), Some("CTRL"));
    // Cell (4,4,1) is centered at (6,6,0) => replaced by CTRL via lattice 20
    assert_eq!(mat_at(&g, [6.0, 6.0, 0.0]).as_deref(), Some("CTRL"));
    // Cell (5,5,1) is centered at (8,8,0) => normal lattice 10 cell (FUEL at center)
    assert_eq!(mat_at(&g, [8.0, 8.0, 0.0]).as_deref(), Some("FUEL"));

    let chk = g.check(None, &check_opts(5.0)).unwrap();
    assert!(chk.problems.is_empty(), "lattice overlaps: {:?}", chk.problems);
}

#[test]
fn file_includes_and_all_comment_styles() {
    let dir = std::env::temp_dir().join("talaia_tripoli_test_inc");
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).unwrap();
    let main_p = dir.join("main.t4");
    let sub_p = dir.join("compo.t4");

    fs::write(
        &sub_p,
        "COMPOSITION 1\n  DENSITY 300 WATER 1.0 NB_ATOM 2 H1 2.0 O16 1.0\nEND_COMPOSITION\n",
    )
    .unwrap();
    fs::write(
        &main_p,
        r#"
/* Outer comment
   /* Nested comment */
   Still comment
*/
GEOMETRY
  TITLE File include test // trailing comment
  COMMENT
    Old style comment block
  COMMENT
  TYPE 1 BOX 10 10 10
  VOLU 1 COMBI 1 0 0 0 ENDV
ENDGEOM
FILE compo.t4
GEOMCOMP
  WATER ALL_VOLUMES
END_GEOMCOMP
"#,
    )
    .unwrap();

    let doc = read_file(&main_p).expect("read_file with FILE include");
    let (g, _) = build(&doc).expect("build");
    assert_eq!(mat_at(&g, [0.0, 0.0, 0.0]).as_deref(), Some("WATER"));
    let water = g.materials.iter().find(|m| m.name == "WATER").unwrap();
    assert!((water.density.unwrap() - 1.0).abs() < 1e-9);
    assert_eq!(water.elements.len(), 2);

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn lattice_inherits_smash_from_ref_cell_and_omits_lower_cell() {
    let deck = r#"
GEOMETRY
  TITLE Inherited lattice SMASH and LOWER_CELL omission
  TYPE 1 BOX 60 60 30
  TYPE 2 BOX 2 2 4
  TYPE 3 BOX 1 1 4
  VOLU 1 COMBI 1 0 0 0 ENDV
  VOLU 10 COMBI 2 -6 -6 -4 SMASH 1 1 ENDV
  VOLU 11 COMBI 3 -6 -6 -4 SMASH 1 10 ENDV
  VOLU 100 RESC VOLU 10 2 2 2 ENDV
  VOLU 101 RESC VOLU 100 2 2 2 ENDV
  VOLU 102 RESC VOLU 101 2 2 1 ENDV
  VOLU 12 LOWER_CELL DEPTH 2
    LATTICE 101 VOLU 100 CELL 2 1 1
    LATTICE 102 VOLU 101 CELL 2 2 1
  ENDV
ENDGEOM
GEOMCOMP
  AIR 1 1
  WATER 1 10
  FUEL 1 11
  CTRL 1 12
END_GEOMCOMP
"#;
    let g = compile(deck);
    let chk = g.check(None, &check_opts(10.0)).unwrap();
    assert!(
        chk.problems.is_empty(),
        "inherited lattice SMASH + LOWER_CELL should have 0 overlaps: {:?}",
        chk.problems
    );
}

#[test]
fn unsmashed_overlap_is_detected_by_check() {
    let deck = r#"
GEOMETRY
  TITLE Intentional overlap
  TYPE 1 BOX 4 4 4
  VOLU 1 COMBI 1 0 0 0 ENDV
  VOLU 2 COMBI 1 2 0 0 ENDV
ENDGEOM
"#;
    let g = compile(deck);
    let chk = g.check(None, &check_opts(5.0)).unwrap();
    assert!(
        !chk.problems.is_empty(),
        "expected overlap between un-smashed boxes"
    );
}
