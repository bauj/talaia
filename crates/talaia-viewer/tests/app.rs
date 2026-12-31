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
        let plane = talaia_viewer::cuts::plane_facing(doc, doc.region.center(), Some(doc.region));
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

#[test]
fn problems_panel_check_slice_seen_go_and_overlay() {
    let _one = serial();
    let path = std::env::temp_dir().join(format!(
        "talaia_overlap_test_{}.gdml",
        std::process::id()
    ));
    let gdml = r#"<?xml version="1.0" encoding="UTF-8"?>
<gdml>
  <materials>
    <material name="Air" Z="7"><D value="0.0012"/><atom value="14.0"/></material>
    <material name="Iron" Z="26"><D value="7.87"/><atom value="55.85"/></material>
  </materials>
  <solids>
    <box name="world_s" x="200" y="200" z="200" lunit="mm"/>
    <box name="box_s" x="40" y="40" z="40" lunit="mm"/>
  </solids>
  <structure>
    <volume name="BoxA"><materialref ref="Iron"/><solidref ref="box_s"/></volume>
    <volume name="BoxB"><materialref ref="Iron"/><solidref ref="box_s"/></volume>
    <volume name="World">
      <materialref ref="Air"/><solidref ref="world_s"/>
      <physvol name="pa"><volumeref ref="BoxA"/><position name="p1" x="-10" y="0" z="0" unit="mm"/></physvol>
      <physvol name="pb"><volumeref ref="BoxB"/><position name="p2" x="10" y="0" z="0" unit="mm"/></physvol>
    </volume>
  </structure>
  <setup name="Default" version="1.0"><world ref="World"/></setup>
</gdml>"#;
    std::fs::write(&path, gdml).unwrap();

    let p = path.clone();
    let mut h = Harness::builder()
        .with_size(egui::vec2(1100.0, 650.0))
        .build_eframe(move |cc| {
            ViewerApp::new(cc, Some(p.clone()), BackendChoice::Cpu, DevOptions::default())
        });
    step_until(&mut h, "overlapping GDML to load and trace", |a| {
        a.document()
            .is_some_and(|d| !d.busy() && d.slice.shot().is_some())
            || a.error().is_some()
    });
    let _ = std::fs::remove_file(&path);
    assert!(h.state().error().is_none(), "{:?}", h.state().error());

    // 1. Slice at z = 0 passes through the overlap [-10..10, -20..20, -20..20], so
    //    `slice.seen` records it automatically.
    assert!(
        !h.state().document().unwrap().slice.seen.is_empty(),
        "expected slice.seen to record the planted overlap"
    );

    // 2. Run a background check from Document and wait for it to finish.
    let mut opts = talaia::check::CheckOptions::new(10.0);
    opts.edges = true;
    h.state_mut()
        .document_mut()
        .unwrap()
        .start_check(false, opts);
    step_until(&mut h, "background check to finish", |a| {
        a.document().is_some_and(|d| d.check_run.is_some())
    });
    let (wpt, wbox) = {
        let doc = h.state().document().unwrap();
        let run = doc.check_run.as_ref().unwrap();
        assert_eq!(run.check.problems.len(), 1, "{:?}", run.check.problems);
        let p = &run.check.problems[0];
        assert!(p.depth > 15.0 && p.depth < 25.0, "depth={}", p.depth);
        let (_, wpt) = p.world.as_ref().expect("world point");
        (*wpt, run.world_boxes[0])
    };

    // 3. Toggle 3D overlay and step to ensure drawing problem boxes + seen markers works.
    h.state_mut().document_mut().unwrap().problems_on_top = true;
    h.run_steps(2);

    // 4. Go to problem: frames box, slices through point, and selects involved volumes.
    h.state_mut()
        .document_mut()
        .unwrap()
        .go_to_problem(wpt, wbox, vec!["BoxA".into(), "BoxB".into()]);
    h.run_steps(2);
    let doc = h.state().document().unwrap();
    let sel = doc.selection.as_ref().expect("selection set by go_to_problem");
    assert_eq!(sel.volume_list.len(), 2);
}

#[test]
fn ruler_tool_two_points_layers_and_esc() {
    let _one = serial();
    let path = test_data("talaia-root/tests/data/rootgeom.talaia.json");
    let dev = DevOptions {
        root_materials: Some(talaia_scene::open::MaterialSource::Material),
        ..Default::default()
    };
    let mut h = Harness::builder()
        .with_size(egui::vec2(1200.0, 720.0))
        .build_eframe(move |cc| {
            ViewerApp::new(cc, Some(path.clone()), BackendChoice::Cpu, dev.clone())
        });
    step_until(&mut h, "document to load", |a| {
        a.document()
            .is_some_and(|d| !d.busy() && d.camera.is_some() && d.slice.shot().is_some())
            || a.error().is_some()
    });
    assert!(h.state().error().is_none(), "{:?}", h.state().error());

    // 1. M activates Ruler tool.
    shortcut(&mut h, egui::Key::M, egui::Modifiers::NONE);
    assert_eq!(
        h.state().document().unwrap().tool,
        talaia_viewer::ruler::Tool::Ruler
    );

    // 2. Click two points in the upper half of the slice view (clear of the floating
    //    Ruler window) to measure a TwoPoints ruler.
    let sl_rect = h.get_by_label("slice view").rect();
    let y = sl_rect.top() + 80.0;
    let p1 = egui::pos2(sl_rect.center().x - 40.0, y);
    let p2 = egui::pos2(sl_rect.center().x + 40.0, y);
    click(&mut h, p1);
    assert!(
        h.state().document().unwrap().ruler_anchor.is_some(),
        "first click sets ruler anchor"
    );
    click(&mut h, p2);
    step_until(&mut h, "two-point ruler to land", |a| {
        a.document().and_then(|d| d.ruler.as_ref()).is_some()
    });
    {
        let doc = h.state().document().unwrap();
        let r = doc.ruler.as_ref().unwrap();
        assert_eq!(r.mode, talaia_viewer::ruler::RulerMode::TwoPoints);
        assert!(r.length() > 0.0);
        assert!(!r.stretches.is_empty());
        assert!(r.csv(&doc.g).starts_with("volume,material,from_mm,to_mm,length_mm\n"));
    }

    // 3. Through the layers from a 3D hit.
    let hit_px = {
        let doc = h.state().document().unwrap();
        let cam = doc.camera.as_ref().unwrap();
        let mut found = None;
        'search: for j in (0..cam.height).step_by(8) {
            for i in (0..cam.width).step_by(8) {
                if talaia_viewer::pick::pick_pixel(&doc.g, cam, &doc.compiled_hiding, i, j)
                    .is_some()
                {
                    found = Some((i, j));
                    break 'search;
                }
            }
        }
        found.expect("a visible 3D pixel")
    };
    {
        let doc = h.state_mut().document_mut().unwrap();
        doc.ruler_mode = talaia_viewer::ruler::RulerMode::Layers;
        doc.ruler_layers_3d(hit_px.0, hit_px.1);
    }
    step_until(&mut h, "layers ruler to land", |a| {
        a.document()
            .and_then(|d| d.ruler.as_ref())
            .is_some_and(|r| r.mode == talaia_viewer::ruler::RulerMode::Layers)
    });
    {
        let doc = h.state().document().unwrap();
        let r = doc.ruler.as_ref().unwrap();
        assert!(r.length() > 0.0);
        assert!(!r.stretches.is_empty());
    }

    // 4. Esc returns to Select tool; Clear removes the ruler.
    shortcut(&mut h, egui::Key::Escape, egui::Modifiers::NONE);
    assert_eq!(
        h.state().document().unwrap().tool,
        talaia_viewer::ruler::Tool::Select
    );
    h.state_mut().document_mut().unwrap().clear_ruler();
    h.step();
    assert!(h.state().document().unwrap().ruler.is_none());
}

#[test]
fn saved_views_pins_and_view_file_round_trip() {
    let _g = serial();
    let input_path = test_data("talaia-root/tests/data/rootgeom.talaia.json");
    let dir = std::env::temp_dir().join(format!("talaia-app-views-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let view_file = dir.join("rootgeom.view.json");

    // 1. Open geometry, set up scene + saved view + pin, save view file.
    let saved_yaw;
    let pin_pt;
    {
        let input = input_path.clone();
        let dev = DevOptions {
            root_materials: Some(talaia_scene::open::MaterialSource::Material),
            ..Default::default()
        };
        let mut h = Harness::builder()
            .with_size(egui::vec2(1200.0, 720.0))
            .build_eframe(move |cc| ViewerApp::new(cc, Some(input), BackendChoice::Cpu, dev));
        step_until(&mut h, "geometry to open", |a| a.document().is_some());
        h.run_steps(2);

        {
            let doc = h.state_mut().document_mut().unwrap();
            doc.apply(Edit::Colour(ColourBy::Material));
            let cut = talaia_viewer::cuts::plane_facing(doc, doc.region.center(), Some(doc.region));
            doc.apply(Edit::AddCut(cut));
            doc.orbit.state.yaw_deg = 123.0;
            doc.slice.state.at = 15.0;
            saved_yaw = doc.orbit.state.yaw_deg;
            doc.save_named_view("overview".into());

            // Add a pin and note, then change colour so current scene differs from "overview".
            pin_pt = doc.region.center();
            doc.add_pin(pin_pt);
            doc.apply(Edit::PinNote(0, "centre".into()));
            doc.apply(Edit::Colour(ColourBy::Depth));
        }
        step_until(&mut h, "pin info to resolve", |a| {
            a.document()
                .is_some_and(|d| d.pin_info.first().is_some_and(|o| o.is_some()))
        });

        // Switch to Places tab and step UI to ensure it renders without panics.
        h.get_by_label("Places").click();
        h.run_steps(2);

        h.state_mut()
            .save_view_to(Some(view_file.clone()))
            .expect("save view file");
    }

    // 2. Reopen with --state pointing at the saved view file.
    {
        let input = input_path.clone();
        let state_path = view_file.clone();
        let mut h = Harness::builder()
            .with_size(egui::vec2(1200.0, 720.0))
            .build_eframe(move |cc| {
                ViewerApp::new(
                    cc,
                    Some(input),
                    BackendChoice::Cpu,
                    DevOptions {
                        root_materials: Some(talaia_scene::open::MaterialSource::Material),
                        state: Some(state_path),
                        backend_explicit: true,
                        ..DevOptions::default()
                    },
                )
            });
        step_until(&mut h, "reopened geometry with state", |a| {
            a.document().is_some()
        });
        step_until(&mut h, "reopened pin info to resolve", |a| {
            a.document()
                .is_some_and(|d| d.pin_info.first().is_some_and(|o| o.is_some()))
        });
        {
            let doc = h.state().document().unwrap();
            assert_eq!(doc.colour_by(), ColourBy::Depth);
            assert_eq!(doc.scene.cuts.len(), 1);
            assert!((doc.orbit.state.yaw_deg - saved_yaw).abs() < 1e-6);
            assert!((doc.slice.state.at - 15.0).abs() < 1e-6);
            assert_eq!(doc.views.len(), 1);
            assert_eq!(doc.views[0].name, "overview");
            assert_eq!(doc.scene.pins.len(), 1);
            assert_eq!(doc.scene.pins[0].note, "centre");
        }

        // 3. Go to saved view "overview": restores Material colouring, keeps pins intact, undoable.
        h.state_mut().document_mut().unwrap().go_to_view(0);
        h.step();
        {
            let doc = h.state().document().unwrap();
            assert_eq!(doc.colour_by(), ColourBy::Material);
            assert_eq!(doc.scene.pins.len(), 1);
            assert_eq!(doc.scene.pins[0].note, "centre");
        }
        shortcut(&mut h, egui::Key::Z, egui::Modifiers::COMMAND);
        assert_eq!(h.state().document().unwrap().colour_by(), ColourBy::Depth);

        // 4. Go to pin 0: slices through pin and picks it.
        h.state_mut().document_mut().unwrap().go_to_pin(0);
        h.step();
        {
            let doc = h.state().document().unwrap();
            assert!((doc.slice.state.at - pin_pt[2]).abs() < 1e-6);
            assert!(doc.picked.is_some());
        }
    }

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn ghost_shading_ui_undo_and_view_file() {
    let _one = serial();
    let path = test_data("talaia-root/tests/data/rootgeom.talaia.json");
    let dir = std::env::temp_dir().join(format!("talaia_ghost_app_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let state_file = dir.join("ghost.view.json");

    let mut h = Harness::builder()
        .with_size(egui::vec2(1000.0, 650.0))
        .build_eframe(move |cc| {
            ViewerApp::new(
                cc,
                Some(path.clone()),
                BackendChoice::Cpu,
                DevOptions {
                    root_materials: Some(talaia_scene::open::MaterialSource::Material),
                    ..DevOptions::default()
                },
            )
        });
    step_until(&mut h, "geometry to open", |a| {
        a.document().is_some() || a.error().is_some()
    });
    assert!(h.state().error().is_none(), "{:?}", h.state().error());

    // Select a non-world volume and press G to ghost it.
    let vname = {
        let doc = h.state().document().unwrap();
        doc.g
            .volumes
            .iter()
            .enumerate()
            .find(|&(i, _)| i as u32 != doc.g.world)
            .map(|(_, v)| v.name.clone())
            .unwrap()
    };
    let rule: talaia_scene::Rule = format!("lv \"{vname}\"").parse().unwrap();
    h.state_mut()
        .document_mut()
        .unwrap()
        .select_rule(rule)
        .unwrap();
    h.step();
    let gen_before = h
        .state()
        .document()
        .and_then(|d| d.view3d.shot())
        .map_or(0, |s| s.generation);
    shortcut(&mut h, egui::Key::G, egui::Modifiers::NONE);
    step_until(&mut h, "ghosted 3D frame to finish", |a| {
        a.document().is_some_and(|d| {
            d.compiled_hiding.has_ghosts()
                && d.view3d
                    .shot()
                    .is_some_and(|s| s.complete && !s.preview && s.generation > gen_before)
        })
    });
    {
        let doc = h.state().document().unwrap();
        assert_eq!(doc.scene.hiding.ghost.len(), 1);
        assert!(doc.compiled_hiding.has_ghosts());
        assert!(
            !doc.view3d
                .shot()
                .unwrap()
                .hits
                .as_ref()
                .expect("cpu backend provides hits")
                .ghosts
                .is_empty(),
            "ghost records should be attached to the shot"
        );
    }

    // Save to view file and verify `ghost` round-trips.
    h.state_mut()
        .save_view_to(Some(state_file.clone()))
        .expect("save view file");
    let loaded = talaia_viewer::state::ViewState::load(&state_file).unwrap();
    assert_eq!(loaded.scene.ghost.len(), 1);

    // Clear ghosts via Edit::ClearGhosts, then undo to restore.
    h.state_mut()
        .document_mut()
        .unwrap()
        .apply(Edit::ClearGhosts);
    h.step();
    assert!(!h.state().document().unwrap().compiled_hiding.has_ghosts());
    shortcut(&mut h, egui::Key::Z, egui::Modifiers::COMMAND);
    assert!(h.state().document().unwrap().compiled_hiding.has_ghosts());

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn placement_editing_move_make_unique_and_undo() {
    let _one = serial();
    let path = test_data("talaia-root/tests/data/rootgeom.talaia.json");
    let mut h = Harness::builder()
        .with_size(egui::vec2(1000.0, 650.0))
        .build_eframe(move |cc| {
            ViewerApp::new(
                cc,
                Some(path.clone()),
                BackendChoice::Cpu,
                DevOptions {
                    root_materials: Some(talaia_scene::open::MaterialSource::Material),
                    ..Default::default()
                },
            )
        });
    step_until(&mut h, "geometry to open", |a| {
        a.document().is_some() || a.error().is_some()
    });
    assert!(h.state().error().is_none(), "{:?}", h.state().error());
    let ctrl = egui::Modifiers::COMMAND;

    // Pick a placement inside a repeated mother (rootgeom has 4 REPLICA copies).
    let shared_path: Vec<u32> = {
        let doc = h.state().document().unwrap();
        let g = &doc.g;
        let mut found = None;
        for p0 in g.volumes[g.world as usize].placements.clone() {
            let v1 = g.placements[p0 as usize].volume;
            for p1 in g.volumes[v1 as usize].placements.clone() {
                if g.placement_instance_count(p1) > 1 {
                    found = Some(vec![p0, p1]);
                    break;
                }
            }
            if found.is_some() {
                break;
            }
        }
        found.expect("expected a shared placement in rootgeom")
    };

    {
        let doc = h.state_mut().document_mut().unwrap();
        let label = talaia::Label {
            status: talaia::Status::Inside,
            path: shared_path.clone(),
            involved: Vec::new(),
        };
        let world_box = talaia_viewer::pick::instance_box(&doc.g, &shared_path);
        doc.picked = Some(talaia_viewer::pick::Picked {
            point: world_box.map_or([0.0; 3], |b| b.center()),
            label,
            world_box,
            normal: None,
            face: None,
        });
    }
    h.run_steps(2);

    // Click "Make unique" in the inspector.
    h.get_by_label("Make unique").click();
    h.run_steps(2);
    let (unique_p, orig_tf) = {
        let doc = h.state().document().unwrap();
        let pk = doc.picked.as_ref().unwrap();
        let p = *pk.label.path.last().unwrap();
        assert_eq!(doc.g.placement_instance_count(p), 1);
        assert!(
            doc.undo_name().is_some_and(|n| n.starts_with("make unique")),
            "undo_name = {:?}",
            doc.undo_name()
        );
        (p, doc.g.placements[p as usize].transform)
    };

    // Switch to Move tool via T shortcut.
    shortcut(&mut h, egui::Key::T, egui::Modifiers::NONE);
    assert_eq!(
        h.state().document().unwrap().tool,
        talaia_viewer::ruler::Tool::Move
    );

    // Move the unique placement by +25 mm in X and +30° around Z.
    let orig_pos = orig_tf.local_to_parent_origin();
    let moved_tf = orig_tf
        .with_mother_translation([orig_pos[0] + 25.0, orig_pos[1], orig_pos[2]])
        .rotate_around_axis([0.0, 0.0, 1.0], 30.0f64.to_radians());
    h.state_mut()
        .document_mut()
        .unwrap()
        .set_placement_transform(unique_p, moved_tf);
    h.run_steps(2);
    assert_eq!(
        h.state().document().unwrap().g.placements[unique_p as usize].transform,
        moved_tf
    );

    // Undo move -> restores orig_tf; undo make unique -> restores shared count > 1.
    shortcut(&mut h, egui::Key::Z, ctrl);
    h.step();
    assert_eq!(
        h.state().document().unwrap().g.placements[unique_p as usize].transform,
        orig_tf
    );
    shortcut(&mut h, egui::Key::Z, ctrl);
    h.step();
    {
        let doc = h.state().document().unwrap();
        let p = *doc.picked.as_ref().unwrap().label.path.last().unwrap();
        assert!(doc.g.placement_instance_count(p) > 1);
    }

    // Redo make unique + redo move -> restores moved_tf.
    shortcut(&mut h, egui::Key::Y, ctrl);
    h.step();
    shortcut(&mut h, egui::Key::Y, ctrl);
    h.step();
    assert_eq!(
        h.state().document().unwrap().g.placements[unique_p as usize].transform,
        moved_tf
    );
}

#[test]
fn placement_save_and_discard_round_trip() {
    let _g = serial();
    let src = test_data("talaia-gdml/tests/data/points/ellipsoids.gdml");
    let dir = std::env::temp_dir().join(format!("talaia-app-save-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let copy = dir.join("ellipsoids.gdml");
    std::fs::copy(&src, &copy).unwrap();

    let open_path = copy.clone();
    let mut h = Harness::builder()
        .with_size(egui::vec2(1200.0, 720.0))
        .build_eframe(move |cc| {
            ViewerApp::new(
                cc,
                Some(open_path.clone()),
                BackendChoice::Cpu,
                DevOptions::default(),
            )
        });
    step_until(&mut h, "ellipsoids.gdml to load", |a| {
        a.document()
            .is_some_and(|d| !d.busy() && d.camera.is_some() && d.slice.shot().is_some())
            || a.error().is_some()
    });
    assert!(h.state().error().is_none(), "{:?}", h.state().error());

    // Pick placement 0 and move it.
    let (p, orig_tf) = {
        let doc = h.state().document().unwrap();
        assert!(!doc.is_dirty());
        let p = doc.g.volumes[doc.g.world as usize].placements.start;
        (p, doc.g.placements[p as usize].transform)
    };
    let orig_pos = orig_tf.local_to_parent_origin();
    let moved_tf = orig_tf
        .with_mother_translation([orig_pos[0] + 12.5, orig_pos[1] - 7.5, orig_pos[2] + 3.0])
        .with_xyz_euler_deg([0.0, 15.0, -25.0]);
    h.state_mut()
        .document_mut()
        .unwrap()
        .set_placement_transform(p, moved_tf);
    h.run_steps(2);
    assert!(h.state().document().unwrap().is_dirty());
    assert_eq!(h.state().document().unwrap().unsaved_edit_count(), 1);

    // Click "Save" in the unsaved-edits banner.
    h.get_by_label("Save").click();
    h.run_steps(2);
    assert!(!h.state().document().unwrap().is_dirty());

    // After Save, the in-memory geometry's Search is refreshed and byte-identical to a
    // clean fresh Search::build.
    {
        let doc = h.state().document().unwrap();
        let mut fresh = (*doc.g).clone();
        fresh.set_grid_mode(talaia::GridMode::Auto);
        let mut a = Vec::new();
        let mut b = Vec::new();
        doc.g.save(&mut a).unwrap();
        fresh.save(&mut b).unwrap();
        assert_eq!(a, b, "viewer Save did not produce clean Search bytes");
    }

    // Re-read the saved GDML file from disk and verify the transform persisted.
    let saved_text = std::fs::read_to_string(&copy).unwrap();
    let (loaded, _) = talaia_scene::open::open_with(
        &copy,
        &talaia_scene::Store::none(),
        talaia_scene::open::OpenOptions::default(),
    )
    .unwrap();
    let reread_tf = loaded.geometry.placements[p as usize].transform;
    let rp = reread_tf.local_to_parent_origin();
    let mp = moved_tf.local_to_parent_origin();
    for i in 0..3 {
        assert!(
            (rp[i] - mp[i]).abs() < 1e-9,
            "saved GDML origin[{i}] differs: {rp:?} vs {mp:?}\n{saved_text}"
        );
    }

    // Make a second edit, then click "Discard" -> reverts to saved_tf and clears dirty.
    let temp_tf = moved_tf.with_mother_translation([mp[0] + 50.0, mp[1], mp[2]]);
    h.state_mut()
        .document_mut()
        .unwrap()
        .set_placement_transform(p, temp_tf);
    h.run_steps(2);
    assert!(h.state().document().unwrap().is_dirty());

    h.get_by_label("Discard").click();
    h.run_steps(2);
    assert!(!h.state().document().unwrap().is_dirty());
    let after_discard = h.state().document().unwrap().g.placements[p as usize]
        .transform
        .local_to_parent_origin();
    for i in 0..3 {
        assert!(
            (after_discard[i] - mp[i]).abs() < 1e-9,
            "discard did not restore saved transform: {after_discard:?} vs {mp:?}"
        );
    }

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn local_check_suggestions_and_mother_recheck() {
    let _g = serial();
    let gdml = r#"<?xml version="1.0"?>
<gdml>
  <materials>
    <material name="Air" Z="7"><D value="0.0012"/><atom value="14"/></material>
    <material name="Lead" Z="82"><D value="11.35"/><atom value="207.2"/></material>
  </materials>
  <solids>
    <box name="WorldBox" x="200" y="200" z="200" lunit="mm"/>
    <box name="B" x="20" y="20" z="20" lunit="mm"/>
  </solids>
  <structure>
    <volume name="BoxA"><materialref ref="Lead"/><solidref ref="B"/></volume>
    <volume name="BoxB"><materialref ref="Lead"/><solidref ref="B"/></volume>
    <volume name="World">
      <materialref ref="Air"/><solidref ref="WorldBox"/>
      <physvol name="A_0"><volumeref ref="BoxA"/></physvol>
      <physvol name="B_1">
        <volumeref ref="BoxB"/>
        <position x="15" y="0" z="0" unit="mm"/>
      </physvol>
    </volume>
  </structure>
  <setup name="Default" version="1.0"><world ref="World"/></setup>
</gdml>"#;
    let dir = std::env::temp_dir().join(format!("talaia-app-localchk-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("overlap.gdml");
    std::fs::write(&path, gdml).unwrap();

    let open_path = path.clone();
    let mut h = Harness::builder()
        .with_size(egui::vec2(1200.0, 720.0))
        .build_eframe(move |cc| {
            ViewerApp::new(
                cc,
                Some(open_path.clone()),
                BackendChoice::Cpu,
                DevOptions::default(),
            )
        });
    step_until(&mut h, "overlap.gdml to load", |a| {
        a.document()
            .is_some_and(|d| !d.busy() && d.camera.is_some() && d.slice.shot().is_some())
            || a.error().is_some()
    });
    assert!(h.state().error().is_none(), "{:?}", h.state().error());

    // 1. Run full check -> 1 overlap problem in check_run.
    let opts = talaia::check::CheckOptions::new(10.0);
    h.state_mut().document_mut().unwrap().start_check(false, opts);
    step_until(&mut h, "check_run to finish", |a| {
        a.document().is_some_and(|d| d.check_run.is_some())
    });
    assert_eq!(
        h.state()
            .document()
            .unwrap()
            .check_run
            .as_ref()
            .unwrap()
            .check
            .problems
            .len(),
        1
    );

    // 2. Pick BoxB (placement 1) and run local check + suggestions.
    let p_b = {
        let doc = h.state_mut().document_mut().unwrap();
        let p = doc.g.volumes[doc.g.world as usize].placements.start + 1;
        let path = vec![p];
        let world_box = talaia_viewer::pick::instance_box(&doc.g, &path);
        doc.picked = Some(talaia_viewer::pick::Picked {
            point: [15.0, 0.0, 0.0],
            label: talaia::Label {
                status: talaia::Status::Inside,
                path,
                involved: Vec::new(),
            },
            world_box,
            normal: None,
            face: None,
        });
        doc.refresh_local_check(true);
        p
    };
    step_until(&mut h, "local_check and suggestions to land", |a| {
        a.document()
            .is_some_and(|d| d.local_check.is_some() && !d.local_fixes.is_empty())
    });
    let fix_tf = {
        let doc = h.state().document().unwrap();
        let chk = doc.local_check.as_ref().unwrap();
        assert_eq!(chk.problems.len(), 1);
        let best = &doc.local_fixes[0];
        assert_eq!(best.remaining_problems, 0, "best={best:?}");
        best.transform
    };

    // 3. Apply the top suggestion -> local check turns Clear AND check_run refreshes to 0.
    h.state_mut()
        .document_mut()
        .unwrap()
        .set_placement_transform(p_b, fix_tf);
    step_until(&mut h, "local_check and check_run to clear", |a| {
        a.document().is_some_and(|d| {
            d.local_check
                .as_ref()
                .is_some_and(|c| c.problems.is_empty())
                && d.check_run
                    .as_ref()
                    .is_some_and(|r| r.check.problems.is_empty())
        })
    });
    assert!(h.state().document().unwrap().is_dirty());

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn solid_parameter_edit_make_unique_undo_and_save_round_trip() {
    let _g = serial();
    let dir = std::env::temp_dir().join(format!("talaia-app-solid-edit-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let gdml_path = dir.join("shared.gdml");
    std::fs::write(
        &gdml_path,
        r#"<?xml version="1.0" encoding="UTF-8"?>
<gdml>
  <materials>
    <material name="Air" Z="7"><D value="0.0012"/><atom value="14.0"/></material>
    <material name="Lead" Z="82"><D value="11.35"/><atom value="207.2"/></material>
  </materials>
  <solids>
    <box name="WorldBox" x="400" y="400" z="400" lunit="mm"/>
    <box name="BlockBox" x="40" y="40" z="40" lunit="mm"/>
  </solids>
  <structure>
    <volume name="Block">
      <materialref ref="Lead"/>
      <solidref ref="BlockBox"/>
    </volume>
    <volume name="World">
      <materialref ref="Air"/>
      <solidref ref="WorldBox"/>
      <physvol name="B0"><volumeref ref="Block"/><position x="-60" y="0" z="0" unit="mm"/></physvol>
      <physvol name="B1"><volumeref ref="Block"/><position x="60" y="0" z="0" unit="mm"/></physvol>
    </volume>
  </structure>
  <setup name="Default" version="1.0"><world ref="World"/></setup>
</gdml>
"#,
    )
    .unwrap();

    let input = gdml_path.clone();
    let mut h = Harness::builder()
        .with_size(egui::vec2(1200.0, 720.0))
        .build_eframe(move |cc| {
            ViewerApp::new(cc, Some(input), BackendChoice::Cpu, DevOptions::default())
        });
    step_until(&mut h, "shared GDML to open", |a| {
        a.document().is_some() || a.error().is_some()
    });
    assert!(h.state().error().is_none(), "{:?}", h.state().error());

    // 1. Pick B1 (second copy of Block) and Make unique (solid).
    {
        let doc = h.state_mut().document_mut().unwrap();
        let p_b1 = doc.g.volumes[doc.g.world as usize].placements.start + 1;
        let path = vec![p_b1];
        let world_box = talaia_viewer::pick::instance_box(&doc.g, &path);
        doc.picked = Some(talaia_viewer::pick::Picked {
            point: [60.0, 0.0, 0.0],
            label: talaia::Label {
                status: talaia::Status::Inside,
                path,
                involved: Vec::new(),
            },
            world_box,
            normal: None,
            face: None,
        });
        doc.make_unique_solid_picked();
    }
    h.run_steps(2);

    // 2. Edit the cloned solid's dx from 20 -> 35 mm.
    let edited_solid_id = {
        let doc = h.state().document().unwrap();
        let v = doc.picked.as_ref().unwrap().volume(&doc.g).unwrap();
        let talaia::geometry::VolumeKind::Solid { solid, .. } = doc.g.volumes[v as usize].kind
        else {
            panic!("expected solid");
        };
        assert_eq!(doc.g.solids[solid as usize].name, "BlockBox_u1");
        solid
    };
    let target_solid = talaia::solid::Solid::Box {
        dx: 35.0,
        dy: 20.0,
        dz: 20.0,
    };
    h.state_mut()
        .document_mut()
        .unwrap()
        .set_solid(edited_solid_id, target_solid.clone());
    h.run_steps(2);
    assert_eq!(
        h.state().document().unwrap().g.solids[edited_solid_id as usize].solid,
        target_solid
    );
    assert!(h.state().document().unwrap().is_dirty());

    // 3. Undo restores original dx = 20; Redo restores dx = 35.
    h.state_mut().document_mut().unwrap().undo();
    h.run_steps(1);
    assert_eq!(
        h.state().document().unwrap().g.solids[edited_solid_id as usize].solid,
        talaia::solid::Solid::Box {
            dx: 20.0,
            dy: 20.0,
            dz: 20.0,
        }
    );
    h.state_mut().document_mut().unwrap().redo();
    h.run_steps(1);
    assert_eq!(
        h.state().document().unwrap().g.solids[edited_solid_id as usize].solid,
        target_solid
    );

    // 4. Save GDML and verify on disk: original BlockBox untouched (dx=20), BlockBox_u1 has dx=35.
    let saved = h
        .state_mut()
        .document_mut()
        .unwrap()
        .save_geometry(None)
        .unwrap();
    assert_eq!(saved, gdml_path);
    assert!(!h.state().document().unwrap().is_dirty());

    let (loaded, _) =
        talaia_scene::open::open(&gdml_path, &talaia_scene::Store::none()).unwrap();
    let g2 = loaded.geometry;
    let find = |n: &str| g2.solids.iter().find(|s| s.name == n).unwrap().solid.clone();
    assert_eq!(
        find("BlockBox"),
        talaia::solid::Solid::Box {
            dx: 20.0,
            dy: 20.0,
            dz: 20.0,
        }
    );
    assert_eq!(find("BlockBox_u1"), target_solid);

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn face_edit_atomic_undo_and_save_round_trip() {
    let _one = serial();
    let dir = std::env::temp_dir().join(format!("talaia_face_edit_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let gdml_path = dir.join("box.gdml");
    let gdml = r#"<?xml version="1.0" encoding="UTF-8"?>
<gdml>
  <materials>
    <element name="Fe" formula="Fe" Z="26"><atom value="55.85"/></element>
    <material name="Iron" Z="26"><D value="7.87"/><atom value="55.85"/></material>
    <material name="G4_AIR" Z="7"><D value="0.0012"/><atom value="14.0"/></material>
  </materials>
  <solids>
    <box name="WorldBox" x="200" y="200" z="200" lunit="mm"/>
    <box name="BlkBox" x="20" y="20" z="20" lunit="mm"/>
  </solids>
  <structure>
    <volume name="Blk">
      <materialref ref="Iron"/>
      <solidref ref="BlkBox"/>
    </volume>
    <volume name="World">
      <materialref ref="G4_AIR"/>
      <solidref ref="WorldBox"/>
      <physvol name="Blk_0">
        <volumeref ref="Blk"/>
        <position name="p0" x="0" y="0" z="0" unit="mm"/>
      </physvol>
    </volume>
  </structure>
  <setup name="Default" version="1.0"><world ref="World"/></setup>
</gdml>
"#;
    std::fs::write(&gdml_path, gdml).unwrap();

    let p_clone = gdml_path.clone();
    let mut h = Harness::builder()
        .with_size(egui::vec2(1000.0, 650.0))
        .build_eframe(move |cc| {
            ViewerApp::new(cc, Some(p_clone.clone()), BackendChoice::Cpu, DevOptions::default())
        });
    step_until(&mut h, "geometry to open", |a| {
        a.document().is_some() || a.error().is_some()
    });
    assert!(h.state().error().is_none(), "{:?}", h.state().error());

    let (s_blk, p_blk) = {
        let doc = h.state().document().unwrap();
        let p = 0u32;
        let v = doc.g.placements[p as usize].volume;
        let talaia::geometry::VolumeKind::Solid { solid, .. } = doc.g.volumes[v as usize].kind else {
            panic!("expected solid");
        };
        (solid, p)
    };

    // Simulate dragging +X face by +10 mm -> dx: 10 -> 15, shift +5 -> X spans [-10, +20].
    let fe = talaia::solid::apply_face_drag(
        &h.state().document().unwrap().g.solids[s_blk as usize].solid,
        1,
        [10.0, 0.0, 0.0],
        [1.0, 0.0, 0.0],
        10.0,
    )
    .unwrap();
    let new_tf = talaia::draft::placement_with_local_shift(
        &h.state().document().unwrap().g.placements[p_blk as usize].transform,
        fe.local_shift,
    );
    h.state_mut().document_mut().unwrap().apply_face_edit(
        s_blk,
        fe.solid.clone(),
        Some((p_blk, new_tf)),
        fe.label,
    );
    h.run_steps(2);
    {
        let doc = h.state().document().unwrap();
        assert_eq!(doc.g.solids[s_blk as usize].solid, fe.solid);
        assert_eq!(doc.g.placements[p_blk as usize].transform, new_tf);
        assert_eq!(doc.unsaved_edit_count(), 1);
    }

    // Single atomic Undo restores BOTH solid and placement.
    h.state_mut().document_mut().unwrap().undo();
    h.run_steps(1);
    {
        let doc = h.state().document().unwrap();
        assert_eq!(
            doc.g.solids[s_blk as usize].solid,
            talaia::solid::Solid::Box { dx: 10.0, dy: 10.0, dz: 10.0 }
        );
        assert_eq!(doc.g.placements[p_blk as usize].transform, talaia::Affine::IDENTITY);
        assert!(!doc.is_dirty());
    }

    // Redo + Save GDML round-trip verifies both <box> and <physvol><position> written!
    h.state_mut().document_mut().unwrap().redo();
    h.run_steps(1);
    h.state_mut()
        .document_mut()
        .unwrap()
        .save_geometry(None)
        .unwrap();
    let (loaded, _) =
        talaia_scene::open::open(&gdml_path, &talaia_scene::Store::none()).unwrap();
    let g2 = loaded.geometry;
    let blk_v = g2.volumes.iter().position(|v| v.name == "Blk").unwrap() as u32;
    assert_eq!(g2.locate_point([-9.5, 0.0, 0.0]).volume(&g2), Some(blk_v));
    assert_eq!(g2.locate_point([19.5, 0.0, 0.0]).volume(&g2), Some(blk_v));
    assert_ne!(g2.locate_point([-10.5, 0.0, 0.0]).volume(&g2), Some(blk_v));

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn boolean_tree_operand_edit_undo_and_save_round_trip() {
    let _one = serial();
    let dir = std::env::temp_dir().join(format!("talaia_bool_edit_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let gdml_path = dir.join("bool.gdml");
    let gdml = r#"<?xml version="1.0" encoding="UTF-8"?>
<gdml>
  <materials>
    <material name="G4_AIR" Z="7"><D value="0.0012"/><atom value="14.0"/></material>
    <material name="Iron" Z="26"><D value="7.87"/><atom value="55.85"/></material>
  </materials>
  <solids>
    <box name="WorldBox" x="200" y="200" z="200" lunit="mm"/>
    <box name="Base" x="60" y="60" z="60" lunit="mm"/>
    <box name="Hole" x="16" y="16" z="80" lunit="mm"/>
    <subtraction name="Plate">
      <first ref="Base"/>
      <second ref="Hole"/>
      <position name="p0" x="0" y="0" z="0" unit="mm"/>
    </subtraction>
  </solids>
  <structure>
    <volume name="PlateV">
      <materialref ref="Iron"/>
      <solidref ref="Plate"/>
    </volume>
    <volume name="World">
      <materialref ref="G4_AIR"/>
      <solidref ref="WorldBox"/>
      <physvol name="Plate_0"><volumeref ref="PlateV"/></physvol>
    </volume>
  </structure>
  <setup name="Default" version="1.0"><world ref="World"/></setup>
</gdml>
"#;
    std::fs::write(&gdml_path, gdml).unwrap();

    let p_clone = gdml_path.clone();
    let mut h = Harness::builder()
        .with_size(egui::vec2(1000.0, 650.0))
        .build_eframe(move |cc| {
            ViewerApp::new(cc, Some(p_clone.clone()), BackendChoice::Cpu, DevOptions::default())
        });
    step_until(&mut h, "geometry to open", |a| {
        a.document().is_some() || a.error().is_some()
    });
    assert!(h.state().error().is_none(), "{:?}", h.state().error());

    let (s_plate, s_hole, orig_plate) = {
        let doc = h.state().document().unwrap();
        let sp = doc.g.solids.iter().position(|s| s.name == "Plate").unwrap() as u32;
        let sh = doc.g.solids.iter().position(|s| s.name == "Hole").unwrap() as u32;
        (sp, sh, doc.g.solids[sp as usize].solid.clone())
    };
    // Originally origin (0,0,0) is inside the Hole cutout -> Air (World).
    let world_v = h.state().document().unwrap().g.world;
    let plate_v = h
        .state()
        .document()
        .unwrap()
        .g
        .volumes
        .iter()
        .position(|v| v.name == "PlateV")
        .unwrap() as u32;
    assert_eq!(
        h.state().document().unwrap().g.locate_point([0.0, 0.0, 0.0]).volume(&h.state().document().unwrap().g),
        Some(world_v)
    );

    // Move operand B (Hole) to x = +20 mm -> origin becomes PlateV, (20,0,0) becomes World!
    let talaia::solid::Solid::Boolean { op, a, b, ta, .. } = orig_plate else {
        panic!("expected boolean");
    };
    let shifted_plate = talaia::solid::Solid::Boolean {
        op,
        a,
        b,
        ta,
        tb: talaia::Affine::IDENTITY.with_mother_translation([20.0, 0.0, 0.0]),
    };
    h.state_mut()
        .document_mut()
        .unwrap()
        .set_solid(s_plate, shifted_plate);
    h.run_steps(2);
    {
        let doc = h.state().document().unwrap();
        assert_eq!(doc.g.locate_point([0.0, 0.0, 0.0]).volume(&doc.g), Some(plate_v));
        assert_eq!(doc.g.locate_point([20.0, 0.0, 0.0]).volume(&doc.g), Some(world_v));
    }

    // Also resize operand primitive Hole (dx: 8 -> 4 mm) -> (26,0,0) becomes PlateV!
    h.state_mut().document_mut().unwrap().set_solid(
        s_hole,
        talaia::solid::Solid::Box {
            dx: 4.0,
            dy: 8.0,
            dz: 40.0,
        },
    );
    h.run_steps(2);
    {
        let doc = h.state().document().unwrap();
        assert_eq!(doc.g.locate_point([26.0, 0.0, 0.0]).volume(&doc.g), Some(plate_v));
    }

    // Undo restores Hole dx = 8, Save writes shifted Plate to GDML, re-read matches.
    h.state_mut().document_mut().unwrap().undo();
    h.run_steps(1);
    h.state_mut()
        .document_mut()
        .unwrap()
        .save_geometry(None)
        .unwrap();
    let (loaded, _) =
        talaia_scene::open::open(&gdml_path, &talaia_scene::Store::none()).unwrap();
    let g2 = loaded.geometry;
    let pv2 = g2.volumes.iter().position(|v| v.name == "PlateV").unwrap() as u32;
    assert_eq!(g2.locate_point([0.0, 0.0, 0.0]).volume(&g2), Some(pv2));
    assert_eq!(g2.locate_point([20.0, 0.0, 0.0]).volume(&g2), Some(g2.world));

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn solid_fix_suggestion_clears_overlap_and_undoes() {
    let _one = serial();
    let dir = std::env::temp_dir().join(format!("talaia_solid_fix_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let gdml_path = dir.join("tubes.gdml");
    let gdml = r#"<?xml version="1.0" encoding="UTF-8"?>
<gdml>
  <materials>
    <material name="G4_AIR" Z="7"><D value="0.0012"/><atom value="14.0"/></material>
    <material name="Iron" Z="26"><D value="7.87"/><atom value="55.85"/></material>
  </materials>
  <solids>
    <box name="WorldBox" x="200" y="200" z="200" lunit="mm"/>
    <tube name="InnerTube" rmin="0" rmax="12" z="40" deltaphi="360" lunit="mm" aunit="deg"/>
    <tube name="OuterTube" rmin="10" rmax="20" z="40" deltaphi="360" lunit="mm" aunit="deg"/>
  </solids>
  <structure>
    <volume name="InnerV"><materialref ref="Iron"/><solidref ref="InnerTube"/></volume>
    <volume name="OuterV"><materialref ref="Iron"/><solidref ref="OuterTube"/></volume>
    <volume name="World">
      <materialref ref="G4_AIR"/>
      <solidref ref="WorldBox"/>
      <physvol name="Inner_0"><volumeref ref="InnerV"/></physvol>
      <physvol name="Outer_0"><volumeref ref="OuterV"/></physvol>
    </volume>
  </structure>
  <setup name="Default" version="1.0"><world ref="World"/></setup>
</gdml>
"#;
    std::fs::write(&gdml_path, gdml).unwrap();

    let p_clone = gdml_path.clone();
    let mut h = Harness::builder()
        .with_size(egui::vec2(1000.0, 650.0))
        .build_eframe(move |cc| {
            ViewerApp::new(cc, Some(p_clone.clone()), BackendChoice::Cpu, DevOptions::default())
        });
    step_until(&mut h, "geometry to open", |a| {
        a.document().is_some() || a.error().is_some()
    });
    assert!(h.state().error().is_none(), "{:?}", h.state().error());

    // Pick Inner_0 (placement 0) and wait for local_solid_fixes.
    {
        let doc = h.state_mut().document_mut().unwrap();
        doc.pick_path(vec![0], Some([5.0, 0.0, 0.0]));
    }
    step_until(&mut h, "solid fix suggestions to land", |a| {
        a.document()
            .is_some_and(|d| d.local_check.is_some() && !d.local_solid_fixes.is_empty())
    });

    let fix = h.state().document().unwrap().local_solid_fixes[0].clone();
    assert_eq!(fix.remaining_problems, 0);
    h.state_mut().document_mut().unwrap().apply_face_edit(
        fix.solid,
        fix.new_solid,
        fix.placement,
        fix.label,
    );
    step_until(&mut h, "local check to turn clear", |a| {
        a.document()
            .is_some_and(|d| d.local_check.as_ref().is_some_and(|c| c.problems.is_empty()))
    });

    // Undo restores the overlap.
    h.state_mut().document_mut().unwrap().undo();
    step_until(&mut h, "local check to report overlap again", |a| {
        a.document()
            .is_some_and(|d| d.local_check.as_ref().is_some_and(|c| !c.problems.is_empty()))
    });

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn make_unique_replaces_isolated_volume_with_clone_and_undoes() {
    let _one = serial();
    let dir = std::env::temp_dir().join(format!("talaia_iso_unique_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let gdml_path = dir.join("shared.gdml");
    let gdml = r#"<?xml version="1.0" encoding="UTF-8"?>
<gdml>
  <materials>
    <material name="G4_AIR" Z="7"><D value="0.0012"/><atom value="14.0"/></material>
    <material name="Iron" Z="26"><D value="7.87"/><atom value="55.85"/></material>
  </materials>
  <solids>
    <box name="WorldBox" x="200" y="200" z="200" lunit="mm"/>
    <box name="BlkBox" x="20" y="20" z="20" lunit="mm"/>
  </solids>
  <structure>
    <volume name="Blk"><materialref ref="Iron"/><solidref ref="BlkBox"/></volume>
    <volume name="World">
      <materialref ref="G4_AIR"/>
      <solidref ref="WorldBox"/>
      <physvol name="Blk_0"><volumeref ref="Blk"/><position name="p0" x="-30" y="0" z="0" unit="mm"/></physvol>
      <physvol name="Blk_1"><volumeref ref="Blk"/><position name="p1" x="30" y="0" z="0" unit="mm"/></physvol>
    </volume>
  </structure>
  <setup name="Default" version="1.0"><world ref="World"/></setup>
</gdml>
"#;
    std::fs::write(&gdml_path, gdml).unwrap();

    let p_clone = gdml_path.clone();
    let mut h = Harness::builder()
        .with_size(egui::vec2(1000.0, 650.0))
        .build_eframe(move |cc| {
            ViewerApp::new(cc, Some(p_clone.clone()), BackendChoice::Cpu, DevOptions::default())
        });
    step_until(&mut h, "geometry to open", |a| {
        a.document().is_some() || a.error().is_some()
    });
    assert!(h.state().error().is_none(), "{:?}", h.state().error());

    // Isolate `Blk` (2 instances), pick Blk_1, and click Make solid unique.
    {
        let doc = h.state_mut().document_mut().unwrap();
        doc.apply(Edit::Isolate(Some(talaia_scene::Rule::Volumes(vec![
            "Blk".into(),
        ]))));
        doc.pick_path(vec![1], Some([30.0, 0.0, 0.0]));
        doc.make_unique_solid_picked();
    }
    h.run_steps(2);
    {
        let doc = h.state().document().unwrap();
        assert_eq!(
            doc.scene.hiding.isolate,
            Some(talaia_scene::Rule::Volumes(vec!["Blk_u1".into()]))
        );
        // Blk_u1 (placement 1) is visible; original Blk (placement 0) is hidden by isolation.
        assert!(doc.compiled_hiding.is_path_visible(&doc.g, &[1]));
        assert!(!doc.compiled_hiding.is_path_visible(&doc.g, &[0]));
    }

    // Undo restores original `isolate = Blk`.
    h.state_mut().document_mut().unwrap().undo();
    h.run_steps(1);
    {
        let doc = h.state().document().unwrap();
        assert_eq!(
            doc.scene.hiding.isolate,
            Some(talaia_scene::Rule::Volumes(vec!["Blk".into()]))
        );
        assert!(doc.compiled_hiding.is_path_visible(&doc.g, &[0]));
        assert!(doc.compiled_hiding.is_path_visible(&doc.g, &[1]));
    }

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn multi_union_edit_save_and_undo() {
    let _one = serial();
    let dir = std::env::temp_dir().join(format!("talaia_mu_edit_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let gdml_path = dir.join("mu.gdml");
    let gdml = r#"<?xml version="1.0" encoding="UTF-8"?>
<gdml>
  <materials>
    <material name="G4_AIR" Z="7"><D value="0.0012"/><atom value="14.0"/></material>
    <material name="Iron" Z="26"><D value="7.87"/><atom value="55.85"/></material>
  </materials>
  <solids>
    <box name="WorldBox" x="200" y="200" z="200" lunit="mm"/>
    <box name="B1" x="20" y="20" z="20" lunit="mm"/>
    <box name="B2" x="20" y="20" z="20" lunit="mm"/>
    <multiUnion name="MU">
      <multiUnionNode name="n0"><solid ref="B1"/></multiUnionNode>
      <multiUnionNode name="n1">
        <solid ref="B2"/>
        <position x="30" y="0" z="0" unit="mm"/>
      </multiUnionNode>
    </multiUnion>
  </solids>
  <structure>
    <volume name="MUV"><materialref ref="Iron"/><solidref ref="MU"/></volume>
    <volume name="World">
      <materialref ref="G4_AIR"/>
      <solidref ref="WorldBox"/>
      <physvol name="MU_0"><volumeref ref="MUV"/></physvol>
    </volume>
  </structure>
  <setup name="Default" version="1.0"><world ref="World"/></setup>
</gdml>
"#;
    std::fs::write(&gdml_path, gdml).unwrap();

    let p_clone = gdml_path.clone();
    let mut h = Harness::builder()
        .with_size(egui::vec2(1000.0, 650.0))
        .build_eframe(move |cc| {
            ViewerApp::new(cc, Some(p_clone.clone()), BackendChoice::Cpu, DevOptions::default())
        });
    step_until(&mut h, "geometry to open", |a| {
        a.document().is_some() || a.error().is_some()
    });
    assert!(h.state().error().is_none(), "{:?}", h.state().error());

    let (s_mu, mu_v, world_v, orig_nodes) = {
        let doc = h.state().document().unwrap();
        let s_mu = doc.g.solids.iter().position(|s| s.name == "MU").unwrap() as u32;
        let mu_v = doc.g.volumes.iter().position(|v| v.name == "MUV").unwrap() as u32;
        let talaia::solid::Solid::MultiUnion(nodes) = doc.g.solids[s_mu as usize].solid.clone()
        else {
            panic!("expected MultiUnion");
        };
        (s_mu, mu_v, doc.g.world, nodes)
    };

    // Pick MU_0 and select node 1 in the inspector; verify UI renders cleanly.
    {
        let doc = h.state_mut().document_mut().unwrap();
        doc.pick_path(vec![0], Some([0.0, 0.0, 0.0]));
        doc.edit_operand = Some(talaia_viewer::document::OperandTarget {
            root_solid: s_mu,
            bool_solid: s_mu,
            side: talaia_viewer::document::OperandSide::Node(1),
            operand_solid: orig_nodes[1].0,
        });
    }
    h.run_steps(2);

    // Move node 1 from x = 30 to x = 55 -> (30,0,0) becomes World, (55,0,0) becomes MUV.
    let mut shifted = orig_nodes.clone();
    shifted[1].1 = talaia::Affine::IDENTITY.with_mother_translation([55.0, 0.0, 0.0]);
    h.state_mut()
        .document_mut()
        .unwrap()
        .set_solid(s_mu, talaia::solid::Solid::MultiUnion(shifted));
    h.run_steps(2);
    {
        let doc = h.state().document().unwrap();
        assert_eq!(doc.g.locate_point([30.0, 0.0, 0.0]).volume(&doc.g), Some(world_v));
        assert_eq!(doc.g.locate_point([55.0, 0.0, 0.0]).volume(&doc.g), Some(mu_v));
    }

    // Save to GDML and re-read.
    h.state_mut()
        .document_mut()
        .unwrap()
        .save_geometry(None)
        .unwrap();
    let (loaded, _) =
        talaia_scene::open::open(&gdml_path, &talaia_scene::Store::none()).unwrap();
    let g2 = loaded.geometry;
    let mv2 = g2.volumes.iter().position(|v| v.name == "MUV").unwrap() as u32;
    assert_eq!(g2.locate_point([30.0, 0.0, 0.0]).volume(&g2), Some(g2.world));
    assert_eq!(g2.locate_point([55.0, 0.0, 0.0]).volume(&g2), Some(mv2));

    // Undo restores node 1 to x = 30.
    h.state_mut().document_mut().unwrap().undo();
    h.run_steps(1);
    {
        let doc = h.state().document().unwrap();
        assert_eq!(doc.g.locate_point([30.0, 0.0, 0.0]).volume(&doc.g), Some(mu_v));
        assert_eq!(doc.g.locate_point([55.0, 0.0, 0.0]).volume(&doc.g), Some(world_v));
    }

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn picking_long_volume_does_not_retrace_3d_view() {
    let _g = serial();
    let dir = std::env::temp_dir().join(format!("talaia-app-pick-no-retrace-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let gdml_path = dir.join("long_name.gdml");
    std::fs::write(
        &gdml_path,
        r#"<?xml version="1.0" encoding="UTF-8"?>
<gdml>
  <materials>
    <material name="G4_AIR" Z="7"><D value="0.0012"/><atom value="14.0"/></material>
    <material name="VeryLongMaterialNameForInspectorOverflowCheck_CarbonFiber" Z="6"><D value="2.0"/><atom value="12.0"/></material>
  </materials>
  <solids>
    <box name="WorldBox" x="200" y="200" z="200" lunit="mm"/>
    <box name="VeryLongSolidNameThatExceedsDefaultInspectorPanelWidth_BoxSolid" x="40" y="40" z="40" lunit="mm"/>
  </solids>
  <structure>
    <volume name="VeryLongLogicalVolumeNameThatExceedsDefaultInspectorPanelWidth_0x12345678">
      <materialref ref="VeryLongMaterialNameForInspectorOverflowCheck_CarbonFiber"/>
      <solidref ref="VeryLongSolidNameThatExceedsDefaultInspectorPanelWidth_BoxSolid"/>
    </volume>
    <volume name="World">
      <materialref ref="G4_AIR"/>
      <solidref ref="WorldBox"/>
      <physvol name="LongPhysVol_0">
        <volumeref ref="VeryLongLogicalVolumeNameThatExceedsDefaultInspectorPanelWidth_0x12345678"/>
      </physvol>
    </volume>
  </structure>
  <setup name="Default" version="1.0"><world ref="World"/></setup>
</gdml>"#,
    )
    .unwrap();

    let open_path = gdml_path.clone();
    let mut h = Harness::builder()
        .with_size(egui::vec2(1200.0, 720.0))
        .build_eframe(move |cc| {
            ViewerApp::new(
                cc,
                Some(open_path.clone()),
                BackendChoice::Cpu,
                DevOptions::default(),
            )
        });
    step_until(&mut h, "long_name.gdml to settle", |a| {
        a.document()
            .is_some_and(|d| !d.busy() && d.camera.is_some() && d.view3d.stats.fulls >= 1)
            || a.error().is_some()
    });
    assert!(h.state().error().is_none(), "{:?}", h.state().error());

    let (before_previews, before_fulls, before_cam) = {
        let doc = h.state().document().unwrap();
        (
            doc.view3d.stats.previews,
            doc.view3d.stats.fulls,
            doc.camera.clone().unwrap(),
        )
    };

    // Pick the volume with the very long name and step several frames.
    h.state_mut()
        .document_mut()
        .unwrap()
        .pick_path(vec![0], Some([0.0, 0.0, 0.0]));
    h.run_steps(5);
    step_until(&mut h, "idle after pick", |a| {
        a.document().is_some_and(|d| !d.busy())
    });

    let doc = h.state().document().unwrap();
    assert_eq!(doc.camera.as_ref(), Some(&before_cam));
    assert_eq!(doc.view3d.stats.previews, before_previews);
    assert_eq!(doc.view3d.stats.fulls, before_fulls);

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn inspector_path_context_menu_isolates_ancestor() {
    let _g = serial();
    let dir = std::env::temp_dir().join(format!("talaia-app-path-ctx-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let gdml_path = dir.join("nested.gdml");
    std::fs::write(
        &gdml_path,
        r#"<?xml version="1.0" encoding="UTF-8"?>
<gdml>
  <materials>
    <material name="G4_AIR" Z="7"><D value="0.0012"/><atom value="14.0"/></material>
    <material name="G4_Si" Z="14"><D value="2.33"/><atom value="28.08"/></material>
  </materials>
  <solids>
    <box name="WorldBox" x="200" y="200" z="200" lunit="mm"/>
    <box name="OuterBox" x="100" y="100" z="100" lunit="mm"/>
    <box name="InnerBox" x="20" y="20" z="20" lunit="mm"/>
  </solids>
  <structure>
    <volume name="InnerVol">
      <materialref ref="G4_Si"/>
      <solidref ref="InnerBox"/>
    </volume>
    <volume name="OuterVol">
      <materialref ref="G4_AIR"/>
      <solidref ref="OuterBox"/>
      <physvol name="InnerPV">
        <volumeref ref="InnerVol"/>
      </physvol>
    </volume>
    <volume name="World">
      <materialref ref="G4_AIR"/>
      <solidref ref="WorldBox"/>
      <physvol name="OuterPV">
        <volumeref ref="OuterVol"/>
      </physvol>
    </volume>
  </structure>
  <setup name="Default" version="1.0"><world ref="World"/></setup>
</gdml>"#,
    )
    .unwrap();

    let open_path = gdml_path.clone();
    let mut h = Harness::builder()
        .with_size(egui::vec2(1200.0, 720.0))
        .build_eframe(move |cc| {
            ViewerApp::new(
                cc,
                Some(open_path.clone()),
                BackendChoice::Cpu,
                DevOptions::default(),
            )
        });
    step_until(&mut h, "nested.gdml to load", |a| {
        a.document().is_some_and(|d| !d.busy() && d.camera.is_some()) || a.error().is_some()
    });
    assert!(h.state().error().is_none(), "{:?}", h.state().error());

    // Pick InnerVol at the origin (path: [OuterPV, InnerPV]).
    let path = {
        let doc = h.state().document().unwrap();
        doc.g.locate_point([0.0, 0.0, 0.0]).path
    };
    assert_eq!(path.len(), 2);
    h.state_mut()
        .document_mut()
        .unwrap()
        .pick_path(path, Some([0.0, 0.0, 0.0]));
    h.run_steps(2);

    // Right-click the ancestor OuterPV entry in the Inspector's Path list and click Isolate
    // (the popup menu's button is the last "Isolate" button in the tree).
    h.get_by_label_contains("OuterPV").click_secondary();
    h.run_steps(2);
    let btns: Vec<_> = h.get_all_by_label("Isolate").collect();
    assert!(btns.len() >= 2, "expected context menu Isolate button");
    btns.last().unwrap().click();
    h.run_steps(2);

    let doc = h.state().document().unwrap();
    assert_eq!(
        doc.scene.hiding.isolate,
        Some(talaia_scene::Rule::Volumes(vec!["OuterVol".into()]))
    );

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn tripoli_save_and_save_as_syncs_smash_holes() {
    let _g = serial();
    let dir = std::env::temp_dir().join(format!(
        "talaia-app-tripoli-save-{}",
        std::process::id()
    ));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let t4_path = dir.join("reactor.t4");
    std::fs::write(
        &t4_path,
        r#"/* Header comment preserved */
GEOMETRY
  TYPE 1 BOX 20 20 20
  TYPE 2 SPHERE 1
  VOLU 1 COMBI 1 0 0 0 NAME Host ENDV
  VOLU 2 COMBI 2 0 0 0 SMASH 1 1 NAME Pin ENDV
ENDGEOM
"#,
    )
    .unwrap();

    let open_path = t4_path.clone();
    let mut h = Harness::builder()
        .with_size(egui::vec2(1200.0, 720.0))
        .build_eframe(move |cc| {
            ViewerApp::new(
                cc,
                Some(open_path.clone()),
                BackendChoice::Cpu,
                DevOptions::default(),
            )
        });
    step_until(&mut h, "reactor.t4 to load", |a| {
        a.document().is_some_and(|d| !d.busy() && d.camera.is_some()) || a.error().is_some()
    });
    assert!(h.state().error().is_none(), "{:?}", h.state().error());

    // Find Pin placement (copy_number == 2) in World and shift it +20 mm (+2 cm) along X.
    let pin_p = {
        let doc = h.state().document().unwrap();
        let w = doc.g.world;
        doc.g.volumes[w as usize]
            .placements
            .clone()
            .find(|&p| doc.g.placements[p as usize].copy_number == 2)
            .expect("Pin placement")
    };
    let moved_tf = talaia::Affine::IDENTITY.with_mother_translation([20.0, 0.0, 0.0]);
    h.state_mut()
        .document_mut()
        .unwrap()
        .set_placement_transform(pin_p, moved_tf);
    h.run_steps(2);
    assert!(h.state().document().unwrap().is_dirty());

    // Save in place.
    let saved = h
        .state_mut()
        .document_mut()
        .unwrap()
        .save_geometry(None)
        .unwrap();
    assert_eq!(saved, t4_path);
    assert!(!h.state().document().unwrap().is_dirty());

    let text = std::fs::read_to_string(&t4_path).unwrap();
    assert!(text.contains("/* Header comment preserved */"));
    assert!(text.contains("VOLU 2 COMBI 2 2 0 0 SMASH 1 1 NAME Pin ENDV"));

    // Verify immediate SMASH hole sync in the rebuilt viewer geometry:
    // (0, 0, 0) is now Host (no stale hole) and (20, 0, 0) is Pin!
    {
        let doc = h.state().document().unwrap();
        let host_v = doc.g.volumes.iter().position(|v| v.name == "Host").unwrap() as u32;
        let pin_v = doc.g.volumes.iter().position(|v| v.name == "Pin").unwrap() as u32;
        assert_eq!(
            doc.g.locate_point([0.0, 0.0, 0.0]).volume(&doc.g),
            Some(host_v)
        );
        assert_eq!(
            doc.g.locate_point([20.0, 0.0, 0.0]).volume(&doc.g),
            Some(pin_v)
        );
    }

    // Second edit + Save As: shift Pin another +10 mm (+1 cm) -> total x = 3 cm (no double-counting).
    let pin_p2 = {
        let doc = h.state().document().unwrap();
        let w = doc.g.world;
        doc.g.volumes[w as usize]
            .placements
            .clone()
            .find(|&p| doc.g.placements[p as usize].copy_number == 2)
            .expect("Pin placement after rebuild")
    };
    let moved_tf2 = talaia::Affine::IDENTITY.with_mother_translation([10.0, 0.0, 0.0]);
    h.state_mut()
        .document_mut()
        .unwrap()
        .set_placement_transform(pin_p2, moved_tf2);
    h.run_steps(2);

    let save_as_path = dir.join("reactor_v2.t4");
    let saved2 = h
        .state_mut()
        .document_mut()
        .unwrap()
        .save_geometry(Some(save_as_path.clone()))
        .unwrap();
    assert_eq!(saved2, save_as_path);
    let text2 = std::fs::read_to_string(&save_as_path).unwrap();
    assert!(text2.contains("VOLU 2 COMBI 2 3 0 0 SMASH 1 1 NAME Pin ENDV"));

    let _ = std::fs::remove_dir_all(&dir);
}
