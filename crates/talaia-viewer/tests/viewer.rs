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
    let fin_hits = fin.hits.expect("cpu backend provides hits");
    assert_eq!(fin_hits.ids, cli_hits.ids);
    assert_eq!(fin_hits.labels, cli_hits.labels);

    let shot = Shot::new(&g, fin.generation, fin.camera, fin.preview, fin_hits);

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
                picked_volumes: Vec::new(),
                hovered_volumes: Vec::new(),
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
        for outlines in [Some(Outlines::Volume), Some(Outlines::Material), None] {
            let img = slice::compose(
                &g,
                &looks,
                &shot,
                &SliceLook {
                    by,
                    outlines,
                    picked: None,
                    hovered: None,
                    selection_gen: 0,
                    selection: None,
                },
            );
            let paint = Paint::new(&g, by).with_looks(&looks);
            let mut expected = slice_rgb(&paint, &sl, &labels, &ids, outlines);
            let white = talaia_render::colours::BACKGROUND;
            for (k, &id) in ids.iter().enumerate() {
                let px = &mut expected[3 * k..3 * k + 3];
                if labels[id as usize].status == Status::Outside && px == white {
                    px.copy_from_slice(&BACKGROUND);
                }
            }
            let got: Vec<u8> = img.pixels.iter().flat_map(|c| [c.r(), c.g(), c.b()]).collect();
            assert_eq!(got, expected, "slice mismatch ({by:?}, {outlines:?})");
        }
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

    let mut backend = talaia_viewer::view3d::backend::GpuBackend::new(&ready, None, true);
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
    let fin_hits = fin.hits.expect("need_cpu_hits=true provides hits");
    assert_eq!(fin_hits.ids, direct.ids);
    assert_eq!(fin_hits.labels, direct.labels);

    // Also verify the GPU-display incremental-blocks path (`need_cpu_hits = false`):
    // skips building CPU `Hits` and covers every 8×8 block of the image exactly once.
    let mut inc = talaia_viewer::view3d::backend::GpuBackend::new(&ready, None, false);
    inc.start(Batch {
        generation: 2,
        camera: cam.clone(),
        preview: false,
        hiding: Arc::new(CompiledHiding::solid(&g)),
    });
    let bx = cam.width.div_ceil(8);
    let by = cam.height.div_ceil(8);
    let mut seen = vec![false; bx * by];
    let mut resets = 0usize;
    let deadline = Instant::now() + Duration::from_secs(30);
    loop {
        let mut done = false;
        for landed in inc.poll() {
            match landed {
                Landed::Done(f) => {
                    assert!(f.hits.is_none(), "incremental GPU path should skip CPU Hits");
                    match f.payload {
                        talaia_viewer::view3d::backend::ShotPayload::Blocks {
                            blocks,
                            reset_mask,
                        } => {
                            if reset_mask {
                                resets += 1;
                            }
                            for b in blocks {
                                let k = b.by as usize * bx + b.bx as usize;
                                assert!(!seen[k], "block ({}, {}) sent twice", b.bx, b.by);
                                seen[k] = true;
                            }
                        }
                        talaia_viewer::view3d::backend::ShotPayload::Full(_)
                        | talaia_viewer::view3d::backend::ShotPayload::GpuBuffer { .. }
                        | talaia_viewer::view3d::backend::ShotPayload::GpuBlocks { .. } => {
                            panic!("expected incremental Blocks payload");
                        }
                    }
                    if f.complete {
                        done = true;
                    }
                }
                Landed::Failed(why) => panic!("incremental GPU backend failed: {why}"),
            }
        }
        if done {
            break;
        }
        assert!(Instant::now() < deadline, "timed out waiting for incremental GPU backend");
        std::thread::sleep(Duration::from_millis(2));
    }
    assert_eq!(resets, 1, "mask should be reset exactly once on the first chunk");
    assert!(seen.iter().all(|&b| b), "every 8×8 block should be delivered");

    // Verify the zero-copy shared-device path end-to-end (`prepare_gpu_shared`,
    // `shared_device = true`, `need_cpu_hits = false`): emits `ShotPayload::GpuBuffer`
    // for previews and `ShotPayload::GpuBlocks` with a complete block mask for
    // full-resolution, and its `resolve.wgsl` output matches CPU-packed hits bit-for-bit.
    let rs = pollster::block_on(egui_wgpu::RenderState::create(
        &talaia_viewer::app::wgpu_options(),
        &instance,
        None,
        egui_wgpu::RendererOptions::default(),
    ))
    .expect("RenderState::create");
    let shared_ready = talaia_viewer::view3d::backend::prepare_gpu_shared(&g, &rs, true)
        .expect("prepare_gpu_shared");
    assert!(shared_ready.shared_device);
    let mut zc = talaia_viewer::view3d::backend::GpuBackend::new(&shared_ready, None, false);
    zc.start(Batch {
        generation: 3,
        camera: cam.clone(),
        preview: true,
        hiding: Arc::new(CompiledHiding::solid(&g)),
    });
    let prev_fin = wait_one(&mut zc);
    assert!(prev_fin.hits.is_none());
    let (prev_buf, prev_ev) = match prev_fin.payload {
        talaia_viewer::view3d::backend::ShotPayload::GpuBuffer { buffer, entry_vol } => {
            (buffer, entry_vol)
        }
        _ => panic!("expected zero-copy GpuBuffer payload for preview"),
    };

    zc.start(Batch {
        generation: 4,
        camera: cam.clone(),
        preview: false,
        hiding: Arc::new(CompiledHiding::solid(&g)),
    });
    let deadline = Instant::now() + Duration::from_secs(30);
    let mut last_full = None;
    loop {
        let mut done = false;
        for landed in zc.poll() {
            match landed {
                Landed::Done(f) => {
                    assert!(f.hits.is_none());
                    match f.payload {
                        talaia_viewer::view3d::backend::ShotPayload::GpuBlocks {
                            buffer,
                            entry_vol,
                            mask,
                        } => {
                            if f.complete {
                                assert_eq!(mask.len(), bx * by);
                                assert!(mask.iter().all(|&m| m == 1), "all blocks must be marked");
                                last_full = Some((buffer, entry_vol, mask));
                                done = true;
                            }
                        }
                        _ => panic!("expected zero-copy GpuBlocks payload for full-res"),
                    }
                }
                Landed::Failed(why) => panic!("zero-copy GPU backend failed: {why}"),
            }
        }
        if done {
            break;
        }
        assert!(Instant::now() < deadline, "timed out waiting for zero-copy full-res");
        std::thread::sleep(Duration::from_millis(2));
    }
    let (full_buf, full_ev, full_mask) = last_full.expect("zero-copy full-res landed");

    // Run `resolve.wgsl` on the shared device and compare `gbuf` bit-for-bit against
    // CPU-packed `upload_shot`.
    let mut disp_zc = talaia_viewer::view3d::passes::GpuDisplay::new(rs.clone(), g.depth() as u32);
    let mut disp_cpu = talaia_viewer::view3d::passes::GpuDisplay::new(rs, g.depth() as u32);

    // Full-res zero-copy vs CPU-packed full-res:
    let packed_full =
        talaia_viewer::view3d::passes::pack_gpu_hits(&shared_ready.geometry, &frame.hits, &[]);
    disp_cpu.upload_shot(
        &packed_full,
        cam.width as u32,
        cam.height as u32,
        cam.width as u32,
        cam.height as u32,
        false,
        false,
        None,
        &cam,
    );
    disp_zc.set_gpu_blocks(
        full_buf,
        full_ev,
        &full_mask,
        cam.width as u32,
        cam.height as u32,
        false,
        &cam,
    );
    assert_eq!(
        disp_zc.read_gbuf_words(),
        disp_cpu.read_gbuf_words(),
        "zero-copy full-res gbuf must match CPU-packed gbuf bit-for-bit"
    );

    // Preview zero-copy vs CPU-packed preview:
    disp_zc.set_gpu_preview(
        prev_buf,
        prev_ev,
        cam.width as u32,
        cam.height as u32,
        cam.width as u32,
        cam.height as u32,
        false,
        &cam,
    );
    let zc_prev_words = disp_zc.read_gbuf_words();
    assert_eq!(zc_prev_words.len(), 8 * cam.width * cam.height);
    assert!(
        zc_prev_words.chunks_exact(8).any(|w| w[3] == 0 && w[1] != talaia_gpu::NONE),
        "zero-copy preview gbuf must resolve entry indices to real volume ids"
    );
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
        let fin_hits = fin.hits.expect("cpu backend provides hits");
        assert_eq!(fin_hits.ids, expected.ids);
        assert_eq!(fin_hits.labels, expected.labels);
    }
}

#[test]
fn cutaways_and_radial_slice_match_engine_and_pick_behind_cut() {
    let (g, _) = load("talaia-root/tests/data/rootgeom.talaia.json");
    let region = talaia_scene::contents_box(&g).expect("region");
    let orbit = Orbit::fit(&region, 120.0 / 90.0);
    let solid = Arc::new(CompiledHiding::solid(&g));
    let vis = Visibility::solid(&g);

    // Test plane, wedge, and section box cutaways through CpuBackend.
    let centre = region.center();
    let plane_cut = talaia_viewer::cuts::CutState::Plane {
        point: centre,
        normal: orbit.forward().map(|x| -x),
        max_radius: None,
    };
    let wedge_cut = talaia_viewer::cuts::CutState::Wedge {
        point: centre,
        axis: [0.0, 0.0, 1.0],
        zero: [1.0, 0.0, 0.0],
        from: -45.0,
        to: 45.0,
        max_radius: None,
    };
    let box_cut = talaia_viewer::cuts::CutState::Box {
        lo: [0, 1, 2].map(|k| centre[k] - 0.25 * (region.hi[k] - region.lo[k])),
        hi: [0, 1, 2].map(|k| centre[k] + 0.25 * (region.hi[k] - region.lo[k])),
        keep: true,
    };

    let mut backend = CpuBackend::new(g.clone(), None);
    for (gen_id, cut) in [
        (1, plane_cut.cutaway()),
        (2, wedge_cut.cutaway()),
        (3, box_cut.cutaway()),
    ] {
        let cam = orbit.camera(120, 90, cut);
        backend.start(Batch {
            generation: gen_id,
            camera: cam.clone(),
            preview: false,
            hiding: solid.clone(),
        });
        let fin = wait_one(&mut backend);
        let expected = g.render(&cam, &vis).expect("engine render with cut");
        let fin_hits = fin.hits.expect("cpu backend provides hits");
        assert_eq!(fin_hits.ids, expected.ids);
        assert_eq!(fin_hits.labels, expected.labels);
    }

    // Picking with a plane cut through the centre sees behind the front half.
    let cam_uncut = orbit.camera(120, 90, Cutaway::none());
    let cam_cut = orbit.camera(120, 90, plane_cut.cutaway());
    let fwd = orbit.forward();
    let cut_n = fwd.map(|x| -x);
    let depth_of = |p: talaia::Vec3| -> f64 { (0..3).map(|k| (p[k] - cam_cut.eye[k]) * fwd[k]).sum() };
    let mut saw_cut_pick = false;
    for j in (5..cam_cut.height).step_by(8) {
        for i in (5..cam_cut.width).step_by(8) {
            if let Some(p_cut) = pick_pixel(&g, &cam_cut, &solid, i, j) {
                let side: f64 = (0..3).map(|k| (p_cut.point[k] - centre[k]) * cut_n[k]).sum();
                assert!(
                    side <= 1e-3,
                    "picked point {:?} should not lie in the cut-away half-space (side={side})",
                    p_cut.point
                );
                if let Some(p_uncut) = pick_pixel(&g, &cam_uncut, &solid, i, j)
                    && depth_of(p_cut.point) > depth_of(p_uncut.point) + 1.0
                {
                    saw_cut_pick = true;
                }
            }
        }
    }
    assert!(saw_cut_pick, "expected at least one pixel where cut revealed a deeper hit");

    // Radial slice matches Geometry::locate_point across its pixel centres.
    let radial = talaia_viewer::slice::Radial::about_z(
        talaia_viewer::cuts::default_axis_point(&region),
        30.0,
    );
    let state = SliceState::fit_radial(&region, Axis::Z, radial, 120.0 / 90.0);
    let sl = state.slice(120, 90);
    let tr = g.slice(&sl).expect("radial slice");
    let ids = sl.pixels(&tr);
    let shot = SliceShot {
        state,
        slice: sl.clone(),
        labels: tr.labels,
        ids,
        seconds: 0.0,
    };
    let mut hits = 0usize;
    for j in (5..sl.ny).step_by(10) {
        for i in (5..sl.nx).step_by(10) {
            let p = sl.pixel_centre(i, j);
            let from_shot = shot.label_at(p).expect("in radial slice");
            let located = g.locate_point(p);
            assert_eq!(*from_shot, located, "radial slice label differs at ({i},{j})");
            if located.status == Status::Inside {
                hits += 1;
            }
        }
    }
    assert!(hits > 0, "expected solid hits in radial slice");
}
