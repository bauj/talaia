//! Integration tests for `talaia-viewer`: 3D images against `talaia render`, slices
//! against `talaia slice`, 3D and slice picks against `Geometry::locate`, and backend
//! cancellation.

use std::path::PathBuf;
use std::sync::Arc;
use std::time::{Duration, Instant};

use talaia::{Axis, Cutaway, Depth, Geometry, Status, Visibility};
use talaia_render::colours::{ColourBy, Outlines, Paint, slice_rgb};
use talaia_render::looks::Looks;
use talaia_render::render::render_rgb;
use talaia_scene::{CompiledHiding, Hiding, Rule, Store};
use talaia_viewer::camera::Orbit;
use talaia_viewer::pick::{pick_pixel, pick_point};
use talaia_viewer::slice::{self, SliceLook, SliceShot, SliceState};
use talaia_viewer::view3d::backend::{Batch, CpuBackend, Landed, TraceBackend};
use talaia_viewer::view3d::{BACKGROUND, Look, Shot, compose};

fn test_data(rel: &str) -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("..")
        .join(rel)
}

fn load(rel: &str) -> (Arc<Geometry>, Arc<Looks>) {
    let store = Store::none();
    let (loaded, _) = talaia_scene::open::open(&test_data(rel), &store).expect("open test file");
    let g = Arc::new(loaded.geometry);
    let looks = Arc::new(Looks::new(&g, &[]).expect("looks"));
    (g, looks)
}

fn wait_one(backend: &mut dyn TraceBackend) -> talaia_viewer::view3d::backend::Finished {
    let deadline = Instant::now() + Duration::from_secs(30);
    loop {
        for landed in backend.poll() {
            match landed {
                Landed::Done(f) if f.complete => return *f,
                Landed::Done(_) => {}
                Landed::Failed(e) => panic!("backend failed: {e}"),
            }
        }
        assert!(Instant::now() < deadline, "timed out waiting for backend");
        std::thread::sleep(Duration::from_millis(5));
    }
}

#[test]
fn cpu_3d_image_matches_cli_render() {
    let file = "talaia-root/tests/data/rootgeom.talaia.json";
    let (g, looks) = load(file);
    let region = talaia_scene::contents_box(&g).expect("region");
    let orbit = Orbit::fit(&region, 160.0 / 120.0);
    let cam = orbit.camera(160, 120, Cutaway::none());

    let mut backend = CpuBackend::new(g.clone(), None);
    backend.start(Batch {
        generation: 1,
        camera: cam.clone(),
        preview: false,
        hiding: Arc::new(CompiledHiding::solid(&g)),
    });
    let fin = wait_one(&mut backend);
    assert_eq!(fin.generation, 1);
    assert!(!fin.preview);

    let vis = Visibility::solid(&g);
    let cli_hits = g.render(&cam, &vis).expect("cli render");
    assert!(
        cli_hits.ids.iter().any(|&id| id != talaia::hit::NO_HIT),
        "expected visible hits on {file}"
    );
    assert_eq!(fin.hits.ids, cli_hits.ids);
    assert_eq!(fin.hits.labels, cli_hits.labels);

    let shot = Shot::new(&g, fin.generation, fin.camera, fin.preview, fin.hits);

    for by in [
        ColourBy::Volume,
        ColourBy::Material,
        ColourBy::Depth,
        ColourBy::Realistic,
    ] {
        let img = compose(
            &g,
            &looks,
            &shot,
            &Look {
                by,
                picked_volume: None,
                hovered_volume: None,
                selection_gen: 0,
                selected_volumes: None,
            },
        );
        let paint = Paint::new(&g, by).with_looks(&looks);
        let mut expected = render_rgb(&paint, &cli_hits, &cam);
        if by != ColourBy::Realistic {
            for (k, &id) in cli_hits.ids.iter().enumerate() {
                if id == talaia::hit::NO_HIT {
                    expected[3 * k..3 * k + 3].copy_from_slice(&BACKGROUND);
                }
            }
        }
        let got: Vec<u8> = img.pixels.iter().flat_map(|c| [c.r(), c.g(), c.b()]).collect();
        assert_eq!(got, expected, "mismatch on {file} ({by:?})");
    }
}

#[test]
fn slice_image_and_picks_match_engine() {
    let (g, looks) = load("talaia-gdml/tests/data/points/ellipsoids.gdml");
    let region = talaia_scene::contents_box(&g).expect("region");
    let state = SliceState::fit(&region, Axis::Z, 120.0 / 90.0);
    let sl = state.slice(120, 90);
    let tr = g.slice(&sl).expect("slice");
    let ids = sl.pixels(&tr);
    let labels = tr.labels;
    let shot = SliceShot {
        state,
        slice: sl.clone(),
        labels: labels.clone(),
        ids: ids.clone(),
        seconds: 0.0,
    };

    for by in [ColourBy::Volume, ColourBy::Material, ColourBy::Depth] {
        let img = slice::compose(
            &g,
            &looks,
            &shot,
            &SliceLook {
                by,
                picked: None,
                hovered: None,
                selection_gen: 0,
                selection: None,
            },
        );
        let paint = Paint::new(&g, by).with_looks(&looks);
        let mut expected = slice_rgb(&paint, &sl, &labels, &ids, Some(Outlines::Volume));
        let white = talaia_render::colours::BACKGROUND;
        for (k, &id) in ids.iter().enumerate() {
            let px = &mut expected[3 * k..3 * k + 3];
            if labels[id as usize].status == Status::Outside && px == white {
                px.copy_from_slice(&BACKGROUND);
            }
        }
        let got: Vec<u8> = img.pixels.iter().flat_map(|c| [c.r(), c.g(), c.b()]).collect();
        assert_eq!(got, expected, "slice mismatch ({by:?})");
    }

    // Check picks at a grid of pixel centres agree with Geometry::locate_point.
    let mut hits = 0usize;
    for j in (5..sl.ny).step_by(10) {
        for i in (5..sl.nx).step_by(10) {
            let u = (i as f64 + 0.5) / sl.nx as f64 * sl.width;
            let v = (sl.ny as f64 - (j as f64 + 0.5)) / sl.ny as f64 * sl.height;
            let p = [0, 1, 2].map(|k| sl.origin[k] + u * sl.u[k] + v * sl.v[k]);
            let from_shot = shot.label_at(p).expect("in slice");
            let located = g.locate_point(p);
            assert_eq!(*from_shot, located, "slice label differs at ({i},{j})");
            let pick = pick_point(&g, p, Depth::All);
            assert_eq!(pick.label, located);
            if pick.label.status == Status::Inside {
                hits += 1;
                if let Some(b) = pick.world_box {
                    for k in 0..3 {
                        assert!(
                            p[k] >= b.lo[k] - 1e-3 && p[k] <= b.hi[k] + 1e-3,
                            "point {p:?} outside picked box {b:?}"
                        );
                    }
                }
            }
        }
    }
    assert!(hits > 0, "expected at least one solid pick in slice");
}

#[test]
fn pick_3d_matches_first_hits_and_box() {
    let (g, _) = load("talaia-root/tests/data/rootgeom.talaia.json");
    let region = talaia_scene::contents_box(&g).expect("region");
    let orbit = Orbit::fit(&region, 120.0 / 90.0);
    let cam = orbit.camera(120, 90, Cutaway::none());
    let vis = Visibility::solid(&g);
    let full = g.render(&cam, &vis).expect("full render");

    let hiding = CompiledHiding::solid(&g);
    let mut picked = 0usize;
    for j in (5..cam.height).step_by(10) {
        for i in (5..cam.width).step_by(10) {
            let k = j * cam.width + i;
            let expected_id = full.ids[k];
            let p = pick_pixel(&g, &cam, &hiding, i, j);
            if expected_id == talaia::hit::NO_HIT {
                assert!(p.is_none(), "unexpected pick at background pixel ({i},{j})");
            } else {
                let p = p.expect("expected pick on hit pixel");
                picked += 1;
                assert_eq!(p.label, full.labels[expected_id as usize]);
                if let Some(b) = p.world_box {
                    for axis in 0..3 {
                        assert!(
                            p.point[axis] >= b.lo[axis] - 1e-2
                                && p.point[axis] <= b.hi[axis] + 1e-2,
                            "hit {:?} outside instance box {b:?}",
                            p.point
                        );
                    }
                }
            }
        }
    }
    assert!(picked > 0, "expected at least one 3D pick");
}

#[test]
fn stale_batches_are_dropped_and_cancelled() {
    let (g, _) = load("talaia-root/tests/data/rootgeom.talaia.json");
    let region = talaia_scene::contents_box(&g).expect("region");
    let orbit = Orbit::fit(&region, 1.0);
    let hiding = Arc::new(CompiledHiding::solid(&g));
    let mut backend = CpuBackend::new(g, None);

    // Generation 1 starts immediately; 2 and 3 queue behind it, with 3 replacing 2.
    backend.start(Batch {
        generation: 1,
        camera: orbit.camera(64, 64, Cutaway::none()),
        preview: true,
        hiding: hiding.clone(),
    });
    backend.start(Batch {
        generation: 2,
        camera: orbit.camera(64, 64, Cutaway::none()),
        preview: false,
        hiding: hiding.clone(),
    });
    backend.cancel_full_before(3);
    backend.start(Batch {
        generation: 3,
        camera: orbit.camera(32, 32, Cutaway::none()),
        preview: true,
        hiding,
    });

    let deadline = Instant::now() + Duration::from_secs(15);
    let mut seen = Vec::new();
    while Instant::now() < deadline {
        for l in backend.poll() {
            match l {
                Landed::Done(f) => seen.push(f.generation),
                Landed::Failed(e) => panic!("failed: {e}"),
            }
        }
        if seen.contains(&3) && !backend.busy() {
            break;
        }
        std::thread::sleep(Duration::from_millis(5));
    }
    assert!(seen.contains(&3), "latest batch must land, saw {seen:?}");
    assert!(!seen.contains(&2), "cancelled full batch 2 must not land, saw {seen:?}");
}

#[test]
fn gpu_backend_matches_talaia_gpu_when_adapter_present() {
    let instance = wgpu::Instance::default();
    let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
        power_preference: wgpu::PowerPreference::HighPerformance,
        compatible_surface: None,
        force_fallback_adapter: false,
        ..Default::default()
    }));
    let Ok(adapter) = adapter else {
        eprintln!("skipped: no GPU adapter available in this environment");
        return;
    };
    let (g, _) = load("talaia-root/tests/data/rootgeom.talaia.json");
    let ready = talaia_viewer::view3d::backend::prepare_gpu(&g, &adapter, true)
        .expect("prepare_gpu");
    let region = talaia_scene::contents_box(&g).expect("region");
    let orbit = Orbit::fit(&region, 128.0 / 96.0);
    let cam = orbit.camera(128, 96, Cutaway::none());

    let mut backend = talaia_viewer::view3d::backend::GpuBackend::new(&ready, None);
    backend.start(Batch {
        generation: 1,
        camera: cam.clone(),
        preview: false,
        hiding: Arc::new(CompiledHiding::solid(&g)),
    });
    let fin = wait_one(&mut backend);

    let frame = ready
        .geometry
        .render(&ready.gpu, &cam)
        .expect("direct gpu render");
    let direct = ready.geometry.to_hits(&frame.hits);
    assert!(
        direct.ids.iter().any(|&id| id != talaia::hit::NO_HIT),
        "expected visible GPU hits"
    );
    assert_eq!(fin.hits.ids, direct.ids);
    assert_eq!(fin.hits.labels, direct.labels);
}

#[test]
fn hide_isolate_and_level_match_engine_and_pick_through() {
    let (g, _) = load("talaia-root/tests/data/rootgeom.talaia.json");
    let region = talaia_scene::contents_box(&g).expect("region");
    let orbit = Orbit::fit(&region, 120.0 / 90.0);
    let cam = orbit.camera(120, 90, Cutaway::none());

    // Find a visible pixel and its volume.
    let solid = CompiledHiding::solid(&g);
    let (hi, hj, first_pick) = (0..cam.height)
        .step_by(3)
        .flat_map(|j| (0..cam.width).step_by(3).map(move |i| (i, j)))
        .find_map(|(i, j)| pick_pixel(&g, &cam, &solid, i, j).map(|p| (i, j, p)))
        .expect("a visible pixel");
    let v = first_pick.volume(&g).expect("volume");
    let vname = g.volumes[v as usize].name.clone();

    // Hiding that volume (and contents) lets pick_pixel see through it.
    let mut h_hide = Hiding::default();
    h_hide
        .hide
        .push(Rule::Inside(Box::new(Rule::Volumes(vec![vname.clone()]))));
    let compiled_hide = Arc::new(h_hide.compile(&g).expect("compile hide"));
    let through = pick_pixel(&g, &cam, &compiled_hide, hi, hj);
    assert_ne!(
        through.as_ref().and_then(|p| p.volume(&g)),
        Some(v),
        "picking through hidden volume should not hit it"
    );

    // CpuBackend with hide, isolate, and level matches Geometry::render directly.
    let h_iso = Hiding {
        isolate: Some(Rule::Volumes(vec![vname])),
        ..Hiding::default()
    };
    let compiled_iso = Arc::new(h_iso.compile(&g).expect("compile isolate"));

    let h_lvl = Hiding {
        level: Some(0),
        ..Hiding::default()
    };
    let compiled_lvl = Arc::new(h_lvl.compile(&g).expect("compile level"));

    let mut backend = CpuBackend::new(g.clone(), None);
    for (gen_id, ch) in [
        (1, compiled_hide),
        (2, compiled_iso),
        (3, compiled_lvl),
    ] {
        backend.start(Batch {
            generation: gen_id,
            camera: cam.clone(),
            preview: false,
            hiding: ch.clone(),
        });
        let fin = wait_one(&mut backend);
        let expected = ch
            .with_visibility(&g, |vis| g.render(&cam, vis))
            .expect("engine render");
        assert_eq!(fin.hits.ids, expected.ids);
        assert_eq!(fin.hits.labels, expected.labels);
    }
}
