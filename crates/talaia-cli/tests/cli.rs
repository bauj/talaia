//! The `talaia` command run as a program, on the inputs kept in the repository: exit
//! statuses, the JSON every command shares, images (design.md, section 7.3).

use std::path::PathBuf;
use std::process::{Command, Output};

use serde_json::Value;

fn data(rel: &str) -> String {
    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("..");
    root.join(rel).to_string_lossy().into_owned()
}

/// Nine ellipsoids in a 1200 × 200 × 200 mm world, at x = −540, −420 … 540.
fn gdml() -> String {
    data("talaia-gdml/tests/data/points/ellipsoids.gdml")
}

/// ROOT's rootgeom.C through the exporter.
fn root() -> String {
    data("talaia-root/tests/data/rootgeom.talaia.json")
}

fn talaia(args: &[&str]) -> Output {
    Command::new(env!("CARGO_BIN_EXE_talaia"))
        .args(args)
        // A cache of the tests' own, never the user's.
        .env("TALAIA_CACHE_DIR", scratch("cache"))
        .output()
        .expect("run talaia")
}

fn json(o: &Output) -> Value {
    serde_json::from_slice(&o.stdout).expect("JSON on stdout")
}

fn scratch(name: &str) -> PathBuf {
    let d = PathBuf::from(env!("CARGO_TARGET_TMPDIR"));
    std::fs::create_dir_all(&d).unwrap();
    d.join(name)
}

#[test]
fn info_counts_what_the_geometry_holds() {
    let o = talaia(&["info", &gdml(), "--format", "json"]);
    assert_eq!(
        o.status.code(),
        Some(0),
        "{}",
        String::from_utf8_lossy(&o.stderr)
    );
    let v = json(&o);
    assert_eq!(v["reader"], "gdml");
    assert_eq!(v["world"], "World");
    assert_eq!(v["placements"], 9);
    assert_eq!(v["instances"], 9);
    assert_eq!(v["depth"], 1);
    assert_eq!(v["box"]["hi"][0].as_f64().unwrap().round(), 600.0);
    let o = talaia(&["info", &root()]);
    assert_eq!(o.status.code(), Some(0));
    assert!(String::from_utf8_lossy(&o.stdout).contains("(root reader)"));
}

#[test]
fn root_materials_flag_switches_between_material_and_medium() {
    let o_mat = talaia(&["materials", &root(), "--format", "json"]);
    assert_eq!(o_mat.status.code(), Some(0));
    let v_mat = json(&o_mat);
    let names_mat: Vec<&str> = v_mat["materials"]
        .as_array()
        .unwrap()
        .iter()
        .filter_map(|m| m["name"].as_str())
        .collect();
    assert!(names_mat.contains(&"Al"), "{names_mat:?}");
    assert!(!names_mat.contains(&"Root Material"), "{names_mat:?}");

    let o_med = talaia(&[
        "materials",
        &root(),
        "--root-materials",
        "medium",
        "--format",
        "json",
    ]);
    assert_eq!(o_med.status.code(), Some(0));
    let v_med = json(&o_med);
    let med_entry = v_med["materials"]
        .as_array()
        .unwrap()
        .iter()
        .find(|m| m["name"].as_str() == Some("Root Material"))
        .expect("expected Root Material in medium mode");
    assert_eq!(med_entry["density"].as_f64(), Some(2.7));
}

#[test]
fn locate_gives_labels_in_every_format() {
    // The centre of the first ellipsoid, and the world beside it.
    let o = talaia(&[
        "locate",
        &gdml(),
        "-540",
        "0",
        "0",
        "-480",
        "90",
        "0",
        "--format",
        "json",
    ]);
    assert_eq!(o.status.code(), Some(0));
    let v = json(&o);
    assert_eq!(v[0]["status"], "inside");
    assert_eq!(v[0]["volume"], "v_none");
    assert_eq!(v[0]["path"][0]["placement"], "pv_none");
    assert_eq!(v[0]["text"], "inside /World/pv_none[0]");
    assert_eq!(v[0]["point"][0], -540.0);
    assert_eq!(v[1]["volume"], "World");
    assert_eq!(v[1]["path"].as_array().unwrap().len(), 0);
    assert_eq!(v[1]["density"], 1e-20);
    let o = talaia(&["locate", &gdml(), "0", "0", "500", "--format", "csv"]);
    let text = String::from_utf8(o.stdout).unwrap();
    assert_eq!(
        text,
        "x,y,z,status,volume,material,label\n0,0,500,outside,,,outside\n"
    );
    // Points from stdin, one per line, with comments.
    let mut child = Command::new(env!("CARGO_BIN_EXE_talaia"))
        .env("TALAIA_CACHE_DIR", scratch("cache"))
        .args(["locate", &gdml(), "--points", "-"])
        .stdin(std::process::Stdio::piped())
        .stdout(std::process::Stdio::piped())
        .stderr(std::process::Stdio::null())
        .spawn()
        .unwrap();
    use std::io::Write;
    child
        .stdin
        .take()
        .unwrap()
        .write_all(b"# two points\n-540 0 0\n\n540,0,20  # the last\n")
        .unwrap();
    let out = String::from_utf8(child.wait_with_output().unwrap().stdout).unwrap();
    assert_eq!(out.lines().count(), 2, "{out}");
    assert!(out.lines().nth(1).unwrap().contains("pv_pos[0]"), "{out}");
}

#[test]
fn trace_covers_each_line() {
    // Two lines along x, below and above z = 0: the cuts keep E_hi0 and E_lo_hi0 below,
    // E_lo0 and E_pos (10 ≤ z ≤ 30) above.
    let lines = scratch("lines.txt");
    std::fs::write(&lines, "-600 0 -5  600 0 -5\n-600,0,12,600,0,12\n").unwrap();
    let o = talaia(&[
        "trace",
        &gdml(),
        "--lines",
        lines.to_str().unwrap(),
        "--format",
        "json",
    ]);
    assert_eq!(
        o.status.code(),
        Some(0),
        "{}",
        String::from_utf8_lossy(&o.stderr)
    );
    let v = json(&o);
    let mut hit = std::collections::BTreeSet::new();
    for line in v.as_array().unwrap() {
        let segs = line["segments"].as_array().unwrap();
        assert_eq!(segs.first().unwrap()["t0"], 0.0);
        assert_eq!(segs.last().unwrap()["t1"], 1200.0);
        assert!(segs.first().unwrap()["surface_in"].is_null());
        assert!(segs.last().unwrap()["surface_out"].is_null());
        for w in segs.windows(2) {
            assert_eq!(w[0]["t1"], w[1]["t0"]);
            // Inner ends are on a surface, named by its solid and face.
            assert_eq!(w[0]["surface_out"], w[1]["surface_in"]);
            assert!(w[1]["surface_in"]["solid"].is_string(), "{}", w[1]);
            assert!(w[1]["surface_in"]["face"].is_u64(), "{}", w[1]);
        }
        for s in segs {
            if let Some(n) = s["label"]["volume"].as_str() {
                hit.insert(n.to_string());
            }
        }
    }
    hit.remove("World");
    assert_eq!(hit.len(), 9, "{hit:?}");
    // One line, as text.
    let o = talaia(&["trace", &gdml(), "--from", "-600,0,12", "--to", "-500,0,12"]);
    let text = String::from_utf8(o.stdout).unwrap();
    assert!(text.contains("inside /World/pv_none[0]"), "{text}");
}

#[test]
fn slice_writes_a_png() {
    let out = scratch("ellipsoids.png");
    let labels = scratch("ellipsoids.csv");
    let o = talaia(&[
        "slice",
        &gdml(),
        "--plane",
        "z=0.5",
        "--px",
        "240",
        "--colour",
        "material",
        "--labels",
        labels.to_str().unwrap(),
        "-o",
        out.to_str().unwrap(),
    ]);
    assert_eq!(
        o.status.code(),
        Some(0),
        "{}",
        String::from_utf8_lossy(&o.stderr)
    );
    let png = std::fs::read(&out).unwrap();
    assert_eq!(&png[1..4], b"PNG");
    // IHDR: width and height, big-endian, after the signature and chunk header. The
    // world is 1200 × 200 mm; its box is padded a little.
    let w = u32::from_be_bytes(png[16..20].try_into().unwrap());
    let h = u32::from_be_bytes(png[20..24].try_into().unwrap());
    assert_eq!((w, h), (240, 40));
    let rows = std::fs::read_to_string(&labels).unwrap();
    assert_eq!(rows.lines().count(), 1 + 240 * 40);
    // The ROOT reader too, at a region given.
    let o = talaia(&[
        "slice",
        &root(),
        "--plane",
        "x=1",
        "--region",
        "-100,-2700,-1200,100,2700,1200",
        "--px",
        "100",
        "-o",
        scratch("rootgeom.png").to_str().unwrap(),
    ]);
    assert_eq!(
        o.status.code(),
        Some(0),
        "{}",
        String::from_utf8_lossy(&o.stderr)
    );
}

#[test]
fn errors_exit_with_2() {
    let o = talaia(&["info", "geometry.root"]);
    assert_eq!(o.status.code(), Some(2));
    assert!(String::from_utf8_lossy(&o.stderr).contains("export.py"));
    // With JSON output the error is also on stdout.
    let o = talaia(&["locate", "missing.gdml", "0", "0", "0", "--format", "json"]);
    assert_eq!(o.status.code(), Some(2));
    assert!(json(&o)["error"].as_str().unwrap().contains("missing.gdml"));
    let o = talaia(&["locate", &gdml(), "1", "2"]);
    assert_eq!(o.status.code(), Some(2));
    let o = talaia(&["slice", &gdml(), "--plane", "w=3", "-o", "x.png"]);
    assert_eq!(o.status.code(), Some(2));
    assert!(String::from_utf8_lossy(&o.stderr).contains("unknown axis"));
    let o = talaia(&["trace", &gdml(), "--from", "0,0,0", "--to", "0,0,0"]);
    assert_eq!(o.status.code(), Some(2));
}

#[test]
fn level_stops_at_a_level_of_the_hierarchy() {
    // rootgeom's diagonal reaches /TOP/REPLICA_1[1]/ROOT_3[3] (level 1).
    let input = root();
    let run = |level: &str| {
        let mut args = vec![
            "trace",
            &input,
            "--from",
            "-1000,-1000,-1000",
            "--to",
            "1000,1000,1000",
            "--format",
            "json",
        ];
        if !level.is_empty() {
            args.extend(["--level", level]);
        }
        let o = talaia(&args);
        assert_eq!(
            o.status.code(),
            Some(0),
            "{}",
            String::from_utf8_lossy(&o.stderr)
        );
        json(&o)[0]["segments"].as_array().unwrap().clone()
    };
    let (full, top) = (run(""), run("0"));
    let deepest = |segs: &[Value]| {
        segs.iter()
            .map(|s| s["label"]["path"].as_array().unwrap().len())
            .max()
            .unwrap()
    };
    assert_eq!(deepest(&full), 2);
    assert_eq!(deepest(&top), 1);
    assert!(top.len() < full.len());
    let o = talaia(&[
        "locate", &input, "-800", "-800", "-800", "--level", "0", "--format", "json",
    ]);
    let v = json(&o);
    assert_eq!(v[0]["text"], "inside /TOP/REPLICA_1[1]", "{v}");
}

#[test]
fn volume_opens_one_volume_as_the_geometry() {
    let o = talaia(&["info", &root(), "--volume", "REPLICA", "--format", "json"]);
    assert_eq!(
        o.status.code(),
        Some(0),
        "{}",
        String::from_utf8_lossy(&o.stderr)
    );
    let v = json(&o);
    assert_eq!(v["world"], "REPLICA");
    assert_eq!(
        (v["depth"].as_u64(), v["instances"].as_u64()),
        (Some(3), Some(120))
    );
    // Located in REPLICA's own frame, the path starting below it.
    let o = talaia(&[
        "--volume",
        "REPLICA",
        "locate",
        &root(),
        "0",
        "0",
        "0",
        "--format",
        "json",
    ]);
    let text = json(&o)[0]["text"].as_str().unwrap().to_string();
    assert!(text.starts_with("inside /REPLICA"), "{text}");
    let o = talaia(&["info", &root(), "--volume", "NOPE", "--format", "json"]);
    assert_eq!(o.status.code(), Some(2));
    assert!(
        json(&o)["error"]
            .as_str()
            .unwrap()
            .contains("no volume named NOPE")
    );
}

#[test]
fn bbox_frames_what_a_rule_selects() {
    let o = talaia(&[
        "bbox",
        &gdml(),
        "--select",
        "lv v_none | lv v_lo",
        "--format",
        "json",
    ]);
    assert_eq!(
        o.status.code(),
        Some(0),
        "{}",
        String::from_utf8_lossy(&o.stderr)
    );
    let v = json(&o);
    assert_eq!(v["instances"].as_array().unwrap().len(), 2);
    assert_eq!(v["instances"][0]["path"], "/World/pv_none[0]");
    // v_none at x = −540, v_lo at −420: the box spans both.
    let lo = v["box"]["lo"][0].as_f64().unwrap();
    let hi = v["box"]["hi"][0].as_f64().unwrap();
    assert!(lo < -540.0 && hi > -420.0 && hi < -300.0, "{v}");
    // Text gives a --region ready to paste.
    let o = talaia(&["bbox", &gdml(), "--select", "pv pv_none"]);
    let text = String::from_utf8(o.stdout).unwrap();
    assert!(text.contains("--region=-570.000,"), "{text}");
    // Nothing selected: status 1. A bad rule or name: 2.
    let o = talaia(&["bbox", &gdml(), "--select", "lv v_none & not all"]);
    assert_eq!(o.status.code(), Some(1));
    let o = talaia(&[
        "bbox",
        &gdml(),
        "--select",
        "lv nothing",
        "--format",
        "json",
    ]);
    assert_eq!(o.status.code(), Some(2));
    assert!(
        json(&o)["error"]
            .as_str()
            .unwrap()
            .contains("no volume named")
    );
    let o = talaia(&["bbox", &gdml(), "--select", "lv ("]);
    assert_eq!(o.status.code(), Some(2));
}

#[test]
fn labels_carry_density_and_instance() {
    // Inside v_none (Vac, 1e-20 g/cm3), then the world's own material.
    let o = talaia(&[
        "locate",
        &gdml(),
        "-540",
        "0",
        "0",
        "-580",
        "0",
        "0",
        "--format",
        "json",
    ]);
    let v = json(&o);
    assert_eq!(v[0]["density"], 1e-20);
    assert_eq!(v[1]["text"], "inside /World");
    let (a, b) = (v[0]["instance"].as_u64(), v[1]["instance"].as_u64());
    assert!(a.is_some() && b.is_some() && a != b, "{v}");
    // Outside: both null.
    let o = talaia(&["locate", &gdml(), "0", "0", "5000", "--format", "json"]);
    let v = json(&o);
    assert!(
        v[0]["density"].is_null() && v[0]["instance"].is_null(),
        "{v}"
    );
}

#[test]
fn a_second_run_reads_the_geometry_back_from_the_cache() {
    let dir = scratch("cache-hit");
    let _ = std::fs::remove_dir_all(&dir);
    let run = || {
        let o = Command::new(env!("CARGO_BIN_EXE_talaia"))
            .args(["info", &root(), "--format", "json"])
            .env("TALAIA_CACHE_DIR", &dir)
            .output()
            .unwrap();
        assert_eq!(o.status.code(), Some(0));
        json(&o)
    };
    let (first, second) = (run(), run());
    assert_eq!(
        (first["cached"].as_bool(), second["cached"].as_bool()),
        (Some(false), Some(true))
    );
    // The same answers either way.
    for k in ["instances", "depth", "placements", "box", "notices"] {
        assert_eq!(first[k], second[k], "{k}");
    }
    // Off: built every time.
    let o = Command::new(env!("CARGO_BIN_EXE_talaia"))
        .args(["info", &root(), "--format", "json"])
        .env("TALAIA_CACHE_DIR", &dir)
        .env("TALAIA_CACHE", "off")
        .output()
        .unwrap();
    assert_eq!(json(&o)["cached"], false);
}

#[test]
fn check_finds_the_zoo_protrusion_and_passes_clean_geometries() {
    // ROOT's TGeoChecker finds one extrusion in root_zoo.C: refld_1 out of refl.
    let zoo = data("talaia-root/tests/data/root_zoo.talaia.json");
    let o = talaia(&["check", &zoo, "--h", "5", "--format", "json"]);
    assert_eq!(
        o.status.code(),
        Some(1),
        "{}",
        String::from_utf8_lossy(&o.stderr)
    );
    let v = json(&o);
    let p = v["problems"].as_array().unwrap();
    assert_eq!(p.len(), 1, "{v}");
    assert_eq!(p[0]["kind"], "protrusion");
    assert_eq!(p[0]["volume"], "refl");
    assert_eq!(p[0]["daughters"][0], "refld_1[1]");
    assert_eq!(p[0]["many"][0], false);
    assert!(p[0]["depth"].as_f64().unwrap() > 0.5);
    assert!(
        p[0]["world"]["path"]
            .as_str()
            .unwrap()
            .starts_with("/TOP/refl_1")
    );
    // Text and CSV, the same problem.
    let o = talaia(&["check", &zoo, "--h", "5", "--format", "csv"]);
    let csv = String::from_utf8_lossy(&o.stdout);
    assert_eq!(csv.lines().count(), 2, "{csv}");
    assert!(
        csv.lines()
            .nth(1)
            .unwrap()
            .starts_with("protrusion,lines,refl,refld_1[1],")
    );
    let o = talaia(&["check", &zoo, "--h", "5"]);
    assert!(String::from_utf8_lossy(&o.stdout).contains("protrusion      refl: refld_1[1]"));
    // tank.C places everything MANY, much of it out of its world box: listed apart, not
    // counted unless --many.
    let tank = data("talaia-root/tests/data/tank.talaia.json");
    let o = talaia(&["check", &tank, "--h", "20", "--format", "json"]);
    assert_eq!(
        o.status.code(),
        Some(0),
        "{}",
        String::from_utf8_lossy(&o.stderr)
    );
    let v = json(&o);
    assert!(v["problems"].as_array().unwrap().is_empty());
    let many = v["many"].as_array().unwrap();
    assert!(!many.is_empty());
    assert_eq!(many[0]["kind"], "many-protrusion");
    let o = talaia(&["check", &tank, "--h", "20", "--many"]);
    assert_eq!(o.status.code(), Some(1));
    // Nothing in the ellipsoids; `--select` checks only the volumes of the instances
    // a rule selects.
    let o = talaia(&["check", &gdml(), "--h", "2"]);
    assert_eq!(
        o.status.code(),
        Some(0),
        "{}",
        String::from_utf8_lossy(&o.stderr)
    );
    let o = talaia(&[
        "check", &zoo, "--h", "5", "--select", "lv refl", "--format", "json",
    ]);
    assert_eq!(json(&o)["checked"], 1);
    assert_eq!(o.status.code(), Some(1));
    let o = talaia(&[
        "check",
        &zoo,
        "--h",
        "5",
        "--select",
        "not lv refl",
        "--format",
        "json",
    ]);
    assert_eq!(o.status.code(), Some(0), "{}", json(&o));
    // A thicker threshold hides it.
    let o = talaia(&[
        "check",
        &zoo,
        "--h",
        "5",
        "--depth-min",
        "100",
        "--format",
        "json",
    ]);
    assert_eq!(o.status.code(), Some(0));
    assert_eq!(json(&o)["below"], 1);
    let o = talaia(&["check", &zoo, "--h", "0"]);
    assert_eq!(o.status.code(), Some(2));
}

/// `materials` lists each material's look and why; `--look` changes one by name; a
/// realistic render writes its image; a look for a material the geometry lacks is an
/// error before any tracing.
#[test]
fn materials_and_realistic_renders() {
    let o = talaia(&["materials", &root(), "--format", "json"]);
    assert_eq!(
        o.status.code(),
        Some(0),
        "{}",
        String::from_utf8_lossy(&o.stderr)
    );
    let v = json(&o);
    let list = v["materials"].as_array().unwrap();
    let al = list.iter().find(|m| m["name"] == "Al").unwrap();
    assert_eq!(al["category"], "light-metal");
    assert_eq!(al["elements"][0]["symbol"], "Al");
    assert_eq!(al["spec"], false);
    let vacuum = list.iter().find(|m| m["name"] == "Vacuum").unwrap();
    assert_eq!(vacuum["category"], "gas");
    let o = talaia(&[
        "materials",
        &root(),
        "--format",
        "json",
        "--look",
        "Al=copper roughness=0.2",
    ]);
    let v = json(&o);
    let al = v["materials"]
        .as_array()
        .unwrap()
        .iter()
        .find(|m| m["name"] == "Al")
        .unwrap()
        .clone();
    assert_eq!(
        (al["category"].as_str(), al["spec"].as_bool()),
        (Some("copper"), Some(true))
    );
    assert!((al["roughness"].as_f64().unwrap() - 0.2).abs() < 1e-6);

    let out = scratch("rootgeom-realistic.png");
    let o = talaia(&[
        "render",
        &root(),
        "--colour",
        "realistic",
        "--size",
        "64x48",
        "-o",
        out.to_str().unwrap(),
    ]);
    assert_eq!(
        o.status.code(),
        Some(0),
        "{}",
        String::from_utf8_lossy(&o.stderr)
    );
    assert_eq!(&std::fs::read(&out).unwrap()[1..4], b"PNG");
    let o = talaia(&[
        "render",
        &root(),
        "--colour",
        "realistic",
        "--look",
        "Gold=copper",
        "-o",
        out.to_str().unwrap(),
    ]);
    assert_eq!(o.status.code(), Some(2));
    assert!(String::from_utf8_lossy(&o.stderr).contains("Gold"));
}
