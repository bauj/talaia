//! Headless application tests driven by `egui_kittest` on wgpu (after llevant
//! `tests/app/`): open a geometry, orbit, pick in 3D and in the slice and compare with
//! `Geometry::locate_point`, inspector shows the path, undo/redo of a colouring change,
//! and backend switch from CPU to GPU.

use std::path::PathBuf;
use std::sync::Mutex;
use std::time::{Duration, Instant};

use egui_kittest::Harness;
use egui_kittest::kittest::Queryable;
use talaia::{Cutaway, Status};
use talaia_render::colours::ColourBy;
use talaia_scene::Rule;
use talaia_viewer::pick::pick_pixel;
use talaia_viewer::scene::Edit;
use talaia_viewer::{BackendChoice, DevOptions, ViewerApp, wgpu_options};

fn test_data(rel: &str) -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("..")
        .join(rel)
}

fn serial() -> std::sync::MutexGuard<'static, ()> {
    static ONE: Mutex<()> = Mutex::new(());
    ONE.lock().unwrap_or_else(|e| e.into_inner())
}

fn adapter_available() -> bool {
    let instance = wgpu::Instance::default();
    pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
        power_preference: wgpu::PowerPreference::HighPerformance,
        compatible_surface: None,
        force_fallback_adapter: false,
        ..Default::default()
    }))
    .is_ok()
}

fn step_until(h: &mut Harness<'_, ViewerApp>, what: &str, done: impl Fn(&ViewerApp) -> bool) {
    let start = Instant::now();
    while !done(h.state()) {
        assert!(
            start.elapsed() < Duration::from_secs(60),
            "timed out waiting for {what}"
        );
        h.step();
        std::thread::sleep(Duration::from_millis(5));
    }
}

fn click(h: &mut Harness<'_, ViewerApp>, pos: egui::Pos2) {
    h.event(egui::Event::PointerMoved(pos));
    h.step();
    for pressed in [true, false] {
        h.event(egui::Event::PointerButton {
            pos,
            button: egui::PointerButton::Primary,
            pressed,
            modifiers: egui::Modifiers::NONE,
        });
        h.step();
    }
    h.run_steps(2);
}

fn middle_drag(h: &mut Harness<'_, ViewerApp>, from: egui::Pos2, to: egui::Pos2) {
    h.event(egui::Event::PointerMoved(from));
    h.step();
    h.event(egui::Event::PointerButton {
        pos: from,
        button: egui::PointerButton::Middle,
        pressed: true,
        modifiers: egui::Modifiers::NONE,
    });
    h.step();
    for k in 1..=6 {
        let p = from + (to - from) * (k as f32 / 6.0);
        h.event(egui::Event::PointerMoved(p));
        h.step();
    }
    h.event(egui::Event::PointerButton {
        pos: to,
        button: egui::PointerButton::Middle,
        pressed: false,
        modifiers: egui::Modifiers::NONE,
    });
    h.run_steps(2);
}

fn shortcut(h: &mut Harness<'_, ViewerApp>, key: egui::Key, modifiers: egui::Modifiers) {
    h.key_press_modifiers(modifiers, key);
    h.run_steps(2);
}

#[test]
fn open_orbit_pick_inspector_undo_and_backend_switch() {
    let _one = serial();
    if !adapter_available() {
        eprintln!("skipped: no GPU adapter available");
        return;
    }
    let path = test_data("talaia-root/tests/data/rootgeom.talaia.json");
    let mut h = Harness::builder()
        .with_size(egui::vec2(1200.0, 700.0))
        .wgpu_setup(wgpu_options().wgpu_setup)
        .build_eframe(move |cc| {
            ViewerApp::new(cc, Some(path.clone()), BackendChoice::Auto, DevOptions::default())
        });

    // 1. Opens: rootgeom.talaia.json has medium "Root Material" != material "Al",
    //    so the ROOT materials popup appears first; clicking Open uses Material.
    step_until(&mut h, "ROOT materials popup", |a| {
        a.awaiting_root_materials() || a.document().is_some() || a.error().is_some()
    });
    assert!(h.state().awaiting_root_materials(), "expected ROOT materials popup");
    h.get_by_label("Open").click();
    h.run_steps(2);
    step_until(&mut h, "geometry to load", |a| {
        a.document().is_some() || a.error().is_some()
    });
    assert!(h.state().error().is_none(), "{:?}", h.state().error());
    step_until(&mut h, "GPU backend and initial traces", |a| {
        a.document().is_some_and(|d| {
            !d.gpu_pending() && d.view3d.shot().is_some() && d.slice.shot().is_some()
        })
    });

    // 2. Orbit by middle-dragging on the 3D view.
    let rect_3d = h.get_by_label("3D view").rect();
    let yaw_before = h.state().document().unwrap().orbit.state.yaw_deg;
    middle_drag(
        &mut h,
        rect_3d.center(),
        rect_3d.center() + egui::vec2(60.0, -25.0),
    );
    let yaw_after = h.state().document().unwrap().orbit.state.yaw_deg;
    assert!(
        (yaw_after - yaw_before).abs() > 1.0,
        "middle drag should orbit: before={yaw_before}, after={yaw_after}"
    );

    // 3. Pick in 3D and verify against pick_pixel + inspector shows the picked volume.
    let (click_3d, expected_3d) = {
        let doc = h.state().document().unwrap();
        let cam = doc.orbit.camera(
            rect_3d.width().round() as usize,
            rect_3d.height().round() as usize,
            Cutaway::none(),
        );
        let (i, j, expected) = (0..cam.height)
            .step_by(4)
            .flat_map(|j| (0..cam.width).step_by(4).map(move |i| (i, j)))
            .find_map(|(i, j)| pick_pixel(&doc.g, &cam, &doc.compiled_hiding, i, j).map(|p| (i, j, p)))
            .expect("a visible solid pixel in 3D");
        (
            rect_3d.min + egui::vec2(i as f32 + 0.5, j as f32 + 0.5),
            expected,
        )
    };
    click(&mut h, click_3d);
    step_until(&mut h, "3D pick to land", |a| {
        a.document().and_then(|d| d.picked.as_ref()).is_some()
    });
    let picked_vol_name = {
        let doc = h.state().document().unwrap();
        let got = doc.picked.as_ref().unwrap();
        assert_eq!(got.label, expected_3d.label);
        let v = got.label.volume(&doc.g).unwrap();
        doc.g.volumes[v as usize].name.clone()
    };
    // Inspector renders the picked volume name (and status bar shows the path).
    h.run_steps(2);
    assert!(
        h.query_all_by_label(&picked_vol_name).next().is_some(),
        "inspector should show picked volume `{picked_vol_name}`"
    );

    // 4. Esc clears the pick.
    shortcut(&mut h, egui::Key::Escape, egui::Modifiers::NONE);
    assert!(h.state().document().unwrap().picked.is_none());

    // 5. Pick in the slice and verify against Geometry::locate_point.
    let rect_sl = h.get_by_label("slice view").rect();
    let (click_sl, expected_sl) = {
        let doc = h.state().document().unwrap();
        let mpp = doc.slice.state.width / rect_sl.width().max(1.0) as f64;
        let c = rect_sl.center();
        let (pos, label) = (4..rect_sl.height() as usize - 4)
            .step_by(8)
            .flat_map(|dy| {
                (4..rect_sl.width() as usize - 4)
                    .step_by(8)
                    .map(move |dx| (dx, dy))
            })
            .find_map(|(dx, dy)| {
                let pos = rect_sl.min + egui::vec2(dx as f32 + 0.5, dy as f32 + 0.5);
                let p = doc.slice.state.point([
                    doc.slice.state.centre[0] + (pos.x - c.x) as f64 * mpp,
                    doc.slice.state.centre[1] - (pos.y - c.y) as f64 * mpp,
                ]);
                let l = doc.g.locate_point(p);
                (l.status == Status::Inside && !l.path.is_empty()).then_some((pos, l))
            })
            .expect("a solid pixel in slice");
        (pos, label)
    };
    click(&mut h, click_sl);
    step_until(&mut h, "slice pick to land", |a| {
        a.document().and_then(|d| d.picked.as_ref()).is_some()
    });
    assert_eq!(
        h.state().document().unwrap().picked.as_ref().unwrap().label,
        expected_sl
    );

    // 6. Undo / redo of a colouring change via keyboard shortcuts.
    h.state_mut()
        .document_mut()
        .unwrap()
        .apply(Edit::Colour(ColourBy::Material));
    h.step();
    assert_eq!(
        h.state().document().unwrap().colour_by(),
        ColourBy::Material
    );
    let ctrl = egui::Modifiers::COMMAND;
    shortcut(&mut h, egui::Key::Z, ctrl);
    assert_eq!(h.state().document().unwrap().colour_by(), ColourBy::Volume);
    shortcut(&mut h, egui::Key::Z, ctrl | egui::Modifiers::SHIFT);
    assert_eq!(
        h.state().document().unwrap().colour_by(),
        ColourBy::Material
    );

    // 7. Selection rule, Hide (H), Undo/Redo, Isolate (Shift+H), Show all (Alt+H),
    //    Materials toggle, Level, and Esc clearing selection.
    let target_vol = {
        let doc = h.state().document().unwrap();
        doc.g
            .volumes
            .iter()
            .enumerate()
            .find(|&(i, _)| i as u32 != doc.g.world)
            .map(|(_, v)| v.name.clone())
            .expect("a non-world volume")
    };
    let rule = Rule::Volumes(vec![target_vol]);
    h.state_mut()
        .document_mut()
        .unwrap()
        .select_rule(rule.clone())
        .expect("select rule");
    h.step();
    assert!(
        h.state()
            .document()
            .unwrap()
            .selection
            .as_ref()
            .is_some_and(|s| !s.volume_list.is_empty())
    );

    // H hides the selected rule (with contents), Ctrl+Z undoes, Ctrl+Shift+Z redoes.
    shortcut(&mut h, egui::Key::H, egui::Modifiers::NONE);
    assert_eq!(h.state().document().unwrap().scene.hiding.hide.len(), 1);
    shortcut(&mut h, egui::Key::Z, ctrl);
    assert!(h.state().document().unwrap().scene.hiding.hide.is_empty());
    shortcut(&mut h, egui::Key::Z, ctrl | egui::Modifiers::SHIFT);
    assert_eq!(h.state().document().unwrap().scene.hiding.hide.len(), 1);

    // Shift+H isolates the selected rule.
    shortcut(&mut h, egui::Key::H, egui::Modifiers::SHIFT);
    assert_eq!(
        h.state().document().unwrap().scene.hiding.isolate.as_ref(),
        Some(&rule)
    );

    // Alt+H shows all (clears hide & isolate).
    shortcut(&mut h, egui::Key::H, egui::Modifiers::ALT);
    assert!(!h.state().document().unwrap().scene.hiding.hides_more_than_air());

    // Material toggle and Level change sync into compiled_hiding and undo cleanly.
    let mat_name = h.state().document().unwrap().g.materials[0].name.clone();
    h.state_mut()
        .document_mut()
        .unwrap()
        .apply(Edit::ToggleMaterial(mat_name.clone()));
    h.state_mut()
        .document_mut()
        .unwrap()
        .apply(Edit::Level(Some(0)));
    h.step();
    {
        let doc = h.state().document().unwrap();
        assert!(doc.scene.hiding.is_material_hidden(&mat_name));
        assert_eq!(doc.compiled_hiding.level, Some(0));
    }
    shortcut(&mut h, egui::Key::Z, ctrl);
    assert_eq!(h.state().document().unwrap().compiled_hiding.level, None);

    // Esc clears rule selection too.
    shortcut(&mut h, egui::Key::Escape, egui::Modifiers::NONE);
    assert!(h.state().document().unwrap().selection.is_none());

    // 8. Cutaways (add, select, Esc deselects cut first, toggle off, undo) + radial slice
    //    + slice plane in 3D + cut 3D at the slice.
    {
        let doc = h.state_mut().document_mut().unwrap();
        let plane = talaia_viewer::cuts::plane_facing(doc, doc.region.center());
        doc.apply(Edit::AddCut(plane));
        assert_eq!(doc.scene.cuts.len(), 1);
        assert_eq!(doc.cut_selected, Some(0));
        assert!(!doc.cutaway().is_empty());
        let p = talaia_viewer::cuts::default_axis_point(&doc.region);
        doc.slice
            .set_radial(talaia_viewer::slice::Radial::about_z(p, 45.0), 1.0);
        doc.slice_in_3d = true;
        doc.set_cut_at_slice(true);
    }
    h.run_steps(3);
    // Esc deselects the active cut.
    shortcut(&mut h, egui::Key::Escape, egui::Modifiers::NONE);
    assert_eq!(h.state().document().unwrap().cut_selected, None);
    // Disable cut and undo.
    h.state_mut()
        .document_mut()
        .unwrap()
        .apply(Edit::CutOn(0, false));
    h.step();
    assert!(!h.state().document().unwrap().scene.cut_on(0));
    shortcut(&mut h, egui::Key::Z, ctrl);
    assert!(h.state().document().unwrap().scene.cut_on(0));
}

#[test]
fn root_materials_popup_medium_and_skip_when_identical() {
    let _one = serial();
    // 1. Choosing Medium in the popup names materials from TGeoMedium ("Root Material").
    let path = test_data("talaia-root/tests/data/rootgeom.talaia.json");
    let mut h = Harness::builder()
        .with_size(egui::vec2(900.0, 600.0))
        .build_eframe(move |cc| {
            ViewerApp::new(
                cc,
                Some(path.clone()),
                BackendChoice::Cpu,
                DevOptions::default(),
            )
        });
    step_until(&mut h, "ROOT materials popup", |a| {
        a.awaiting_root_materials() || a.document().is_some() || a.error().is_some()
    });
    assert!(h.state().awaiting_root_materials());
    h.get_by_label("Medium (TGeoMedium) — 2 names").click();
    h.step();
    h.get_by_label("Open").click();
    h.run_steps(2);
    step_until(&mut h, "geometry in medium mode", |a| {
        a.document().is_some() || a.error().is_some()
    });
    assert!(h.state().error().is_none(), "{:?}", h.state().error());
    let doc = h.state().document().unwrap();
    assert!(
        doc.g.materials.iter().any(|m| m.name == "Root Material"),
        "expected TGeoMedium name in materials: {:?}",
        doc.g.materials.iter().map(|m| &m.name).collect::<Vec<_>>()
    );
    assert!(
        !doc.g.materials.iter().any(|m| m.name == "Al"),
        "expected TGeoMaterial name Al to be replaced by medium name"
    );

    // 2. When every volume's medium matches its material name, the popup is skipped.
    let identical_path = std::env::temp_dir().join(format!(
        "talaia_identical_medium_{}.talaia.json",
        std::process::id()
    ));
    let json = r#"{"format":"talaia-root","version":1,"root":"6.40.02","source":"id.root","units":{"length":"cm","angle":"deg","density":"g/cm3"},"top":0,"shapes":[{"name":"B","root_class":"TGeoBBox","kind":"box","dx":10.0,"dy":10.0,"dz":10.0,"origin":[0.0,0.0,0.0]}],"materials":[{"name":"Al","density":2.7,"a":26.98,"z":13.0,"state":1,"temperature":293.15,"elements":[]}],"volumes":[{"name":"TOP","shape":0,"material":0,"medium":"Al","nodes":[],"division":null}]}"#;
    std::fs::write(&identical_path, json).unwrap();
    let p2 = identical_path.clone();
    let mut h2 = Harness::builder()
        .with_size(egui::vec2(900.0, 600.0))
        .build_eframe(move |cc| {
            ViewerApp::new(
                cc,
                Some(p2.clone()),
                BackendChoice::Cpu,
                DevOptions::default(),
            )
        });
    step_until(&mut h2, "identical medium geometry to open directly", |a| {
        assert!(
            !a.awaiting_root_materials(),
            "popup should be skipped when medium names match material names"
        );
        a.document().is_some() || a.error().is_some()
    });
    let _ = std::fs::remove_file(&identical_path);
    assert!(h2.state().error().is_none(), "{:?}", h2.state().error());
    assert!(
        h2.state()
            .document()
            .unwrap()
            .g
            .materials
            .iter()
            .any(|m| m.name == "Al")
    );
}
