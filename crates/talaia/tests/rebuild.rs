use talaia::geometry::{Builder, Placement, Volume, VolumeKind};
use talaia::solid::{BoolOp, Phi, Solid};
use talaia::{Affine, Geometry, GridMode};

fn save_bytes(g: &Geometry) -> Vec<u8> {
    let mut out = Vec::new();
    g.save(&mut out).expect("save geometry");
    out
}

/// Build a two-branch detector (world -> left_mother, right_mother; each holds daughters)
/// with parameterized placement and solid edits so we can test targeted rebuild reuse.
fn build_two_branch(
    left_dx: f64,
    left_shift_x: f64,
    right_rmin: f64,
    bool_shift_z: f64,
) -> Builder {
    let mut b = Builder::new();
    let mat = b.add_material("Al");
    let s_world = b.add_solid(
        "world",
        &Solid::Box {
            dx: 500.0,
            dy: 500.0,
            dz: 500.0,
        },
    );
    let s_env = b.add_solid(
        "env",
        &Solid::Box {
            dx: 150.0,
            dy: 150.0,
            dz: 150.0,
        },
    );
    let s_left = b.add_solid(
        "left_box",
        &Solid::Box {
            dx: left_dx,
            dy: 20.0,
            dz: 20.0,
        },
    );
    let s_tube = b.add_solid(
        "right_tube",
        &Solid::Tube {
            rmin: right_rmin,
            rmax: 30.0,
            dz: 40.0,
            phi: Phi::FULL,
        },
    );
    let s_cut = b.add_solid(
        "cut_box",
        &Solid::Box {
            dx: 10.0,
            dy: 10.0,
            dz: 10.0,
        },
    );
    let s_bool = b.add_solid(
        "right_bool",
        &Solid::Boolean {
            op: BoolOp::Subtraction,
            a: s_tube,
            b: s_cut,
            ta: Affine::IDENTITY,
            tb: Affine::translation([0.0, 0.0, bool_shift_z]),
        },
    );

    let v_left_d = b.add_volume(Volume {
        name: "LeftDaughter".into(),
        kind: VolumeKind::Solid {
            solid: s_left,
            material: mat,
        },
        placements: 0..0,
    });
    let v_right_d = b.add_volume(Volume {
        name: "RightDaughter".into(),
        kind: VolumeKind::Solid {
            solid: s_bool,
            material: mat,
        },
        placements: 0..0,
    });

    let p_left = b.add_placements([Placement {
        name: "LD_0".into(),
        copy_number: 0,
        volume: v_left_d,
        transform: Affine::translation([-left_shift_x, 0.0, 0.0]),
        many: false,
    }]);
    let v_left_m = b.add_volume(Volume {
        name: "LeftMother".into(),
        kind: VolumeKind::Solid {
            solid: s_env,
            material: mat,
        },
        placements: p_left,
    });

    let p_right = b.add_placements([Placement {
        name: "RD_0".into(),
        copy_number: 0,
        volume: v_right_d,
        transform: Affine::IDENTITY,
        many: false,
    }]);
    let v_right_m = b.add_volume(Volume {
        name: "RightMother".into(),
        kind: VolumeKind::Solid {
            solid: s_env,
            material: mat,
        },
        placements: p_right,
    });

    let p_world = b.add_placements([
        Placement {
            name: "LM_0".into(),
            copy_number: 0,
            volume: v_left_m,
            transform: Affine::translation([200.0, 0.0, 0.0]),
            many: false,
        },
        Placement {
            name: "RM_0".into(),
            copy_number: 0,
            volume: v_right_m,
            transform: Affine::translation([-200.0, 0.0, 0.0]),
            many: false,
        },
    ]);
    b.add_volume(Volume {
        name: "World".into(),
        kind: VolumeKind::Solid {
            solid: s_world,
            material: mat,
        },
        placements: p_world,
    });
    b
}

#[test]
fn noop_and_targeted_edits_are_byte_identical_and_reuse_unchanged_levels() {
    let base = build_two_branch(20.0, 0.0, 0.0, 5.0).build(4).unwrap();

    // 1. No-op rebuild: every level with daughters is reused, 0 rebuilt, byte-identical.
    let (rebuilt_noop, stats_noop) = build_two_branch(20.0, 0.0, 0.0, 5.0)
        .build_against(4, &base)
        .unwrap();
    assert_eq!(stats_noop.levels_rebuilt, 0);
    assert_eq!(stats_noop.bvh_reused, 3); // World, LeftMother, RightMother
    assert_eq!(stats_noop.grid_reused, 3);
    assert_eq!(save_bytes(&rebuilt_noop), save_bytes(&base));

    // 2. Placement move inside LeftMother: World & RightMother reused, only LeftMother rebuilt.
    let fresh_move = build_two_branch(20.0, 15.0, 0.0, 5.0).build(4).unwrap();
    let (rebuilt_move, stats_move) = build_two_branch(20.0, 15.0, 0.0, 5.0)
        .build_against(4, &base)
        .unwrap();
    assert_eq!(stats_move.levels_rebuilt, 1);
    assert_eq!(stats_move.bvh_reused, 2);
    assert_eq!(stats_move.grid_reused, 2);
    assert_eq!(save_bytes(&rebuilt_move), save_bytes(&fresh_move));

    // 3. Solid parameter edit (rmin 0 -> 10 on RightMother's tube): boxes unchanged for World
    //    and LeftMother; RightMother's tube bbox is unchanged (same rmax/dz) so BVH is reused,
    //    while its solid program changed so grid is rebuilt.
    let fresh_solid = build_two_branch(20.0, 0.0, 10.0, 5.0).build(4).unwrap();
    let (rebuilt_solid, stats_solid) = build_two_branch(20.0, 0.0, 10.0, 5.0)
        .build_against(4, &base)
        .unwrap();
    assert_eq!(stats_solid.levels_rebuilt, 1);
    assert_eq!(stats_solid.grid_reused, 2);
    assert_eq!(save_bytes(&rebuilt_solid), save_bytes(&fresh_solid));

    // 4. Boolean operand transform edit: byte-identical to fresh build.
    let fresh_bool = build_two_branch(20.0, 0.0, 0.0, 12.0).build(4).unwrap();
    let (rebuilt_bool, stats_bool) = build_two_branch(20.0, 0.0, 0.0, 12.0)
        .build_against(4, &base)
        .unwrap();
    assert_eq!(stats_bool.levels_rebuilt, 1);
    assert_eq!(stats_bool.grid_reused, 2);
    assert_eq!(save_bytes(&rebuilt_bool), save_bytes(&fresh_bool));

    // 5. Solid bbox change on LeftMother's daughter (dx 20 -> 35): only LeftMother rebuilt.
    let fresh_dx = build_two_branch(35.0, 0.0, 0.0, 5.0).build(4).unwrap();
    let (rebuilt_dx, stats_dx) = build_two_branch(35.0, 0.0, 0.0, 5.0)
        .build_against(4, &base)
        .unwrap();
    assert_eq!(stats_dx.levels_rebuilt, 1);
    assert_eq!(stats_dx.bvh_reused, 2);
    assert_eq!(stats_dx.grid_reused, 2);
    assert_eq!(save_bytes(&rebuilt_dx), save_bytes(&fresh_dx));
}

#[test]
fn make_unique_then_rebuild_search_is_byte_identical() {
    let mut base = build_two_branch(20.0, 0.0, 0.0, 5.0).build(4).unwrap();
    base.set_grid_mode(GridMode::Always);
    let mut edited = base.clone();
    // Move placement inside LeftMother (placement 0), then rebuild against base.
    edited.placements[0].transform = Affine::translation([5.0, 0.0, 0.0]);
    let mut fresh = edited.clone();
    fresh.set_grid_mode(GridMode::Always);
    let stats = edited.rebuild_search(&base, GridMode::Always);
    assert_eq!(stats.levels_rebuilt, 1);
    assert_eq!(stats.grid_reused, 2);
    assert_eq!(save_bytes(&edited), save_bytes(&fresh));
}
