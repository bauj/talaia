use super::*;
use talaia::Builder;
use talaia::geometry::{Volume, VolumeKind};
use talaia::solid::Solid;

/// A world box of half size `h`, from the "input" bytes.
fn build(bytes: &[u8]) -> Result<Built, String> {
    let h: f64 = std::str::from_utf8(bytes)
        .unwrap()
        .trim()
        .parse()
        .map_err(|_| "bad")?;
    let mut b = Builder::new();
    b.add_material("m");
    let s = b.add_solid(
        "box",
        &Solid::Box {
            dx: h,
            dy: h,
            dz: h,
        },
    );
    let w = b.add_volume(Volume {
        name: "World".into(),
        kind: VolumeKind::Solid {
            solid: s,
            material: 0,
        },
        placements: 0..0,
    });
    Ok(Built {
        geometry: b.build(w)?,
        notices: vec![format!("built {h}")],
    })
}

fn scratch(name: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("talaia-store-{}-{name}", std::process::id()));
    let _ = fs::remove_dir_all(&d);
    fs::create_dir_all(&d).unwrap();
    d
}

#[test]
fn a_second_load_reads_the_entry_back() {
    let d = scratch("hit");
    let input = d.join("in.txt");
    fs::write(&input, "3").unwrap();
    let store = Store::at(d.join("cache"), 1 << 30);
    let a = store.load(&input, "test", build).unwrap();
    assert!(!a.cached);
    let b = store
        .load(&input, "test", |_| -> Result<Built, String> {
            panic!("built again")
        })
        .unwrap();
    assert!(b.cached);
    assert_eq!(b.notices, ["built 3"]);
    assert_eq!(
        a.geometry.locate_point([2.0, 0.0, 0.0]),
        b.geometry.locate_point([2.0, 0.0, 0.0])
    );
    assert_eq!(
        store.last(&input).as_deref().and_then(Path::parent),
        store.dir()
    );
    // Another reader, or changed bytes: built again.
    assert!(!store.load(&input, "other", build).unwrap().cached);
    fs::write(&input, "4").unwrap();
    let c = store.load(&input, "test", build).unwrap();
    assert!(!c.cached && c.notices == ["built 4"]);
    // An entry that does not read back is ignored and replaced.
    for e in fs::read_dir(d.join("cache")).unwrap().flatten() {
        if e.path().extension().is_some_and(|x| x == EXT) {
            fs::write(e.path(), b"garbage").unwrap();
        }
    }
    let again = store.load(&input, "test", build).unwrap();
    assert!(!again.cached);
    assert!(store.load(&input, "test", build).unwrap().cached);
    // Errors from the build come through; no cache at all still loads.
    fs::write(&input, "x").unwrap();
    assert!(store.load(&input, "test", build).is_err());
    fs::write(&input, "5").unwrap();
    assert!(!Store::none().load(&input, "test", build).unwrap().cached);
    let _ = fs::remove_dir_all(&d);
}

#[test]
fn old_entries_go_beyond_the_budget() {
    let d = scratch("budget");
    // A budget of one small entry: each new one pushes the older out.
    let store = Store::at(d.join("cache"), 1);
    let input = d.join("in.txt");
    for h in 1..=4 {
        fs::write(&input, h.to_string()).unwrap();
        store.load(&input, "test", build).unwrap();
    }
    let n = fs::read_dir(d.join("cache"))
        .unwrap()
        .flatten()
        .filter(|e| e.path().extension().is_some_and(|x| x == EXT))
        .count();
    assert_eq!(n, 1);
    // The newest is the one kept.
    assert!(store.load(&input, "test", build).unwrap().cached);
    let _ = fs::remove_dir_all(&d);
}

#[test]
fn trim_evicts_old_pipeline_caches_beyond_budget() {
    let d = scratch("pipelines");
    let cache_dir = d.join("cache");
    let pipelines_dir = cache_dir.join(PIPELINES);
    fs::create_dir_all(&pipelines_dir).unwrap();

    let old = pipelines_dir.join("old.bin");
    let new = pipelines_dir.join("new.bin");
    fs::write(&old, vec![1u8; 80]).unwrap();
    fs::write(&new, vec![2u8; 80]).unwrap();
    let old_time = SystemTime::now() - std::time::Duration::from_secs(60);
    fs::OpenOptions::new()
        .write(true)
        .open(&old)
        .unwrap()
        .set_modified(old_time)
        .unwrap();

    let store = Store::at(&cache_dir, 100);
    store.trim();

    assert!(new.is_file(), "newest pipeline cache should be kept");
    assert!(!old.exists(), "oldest pipeline cache should be evicted");
    let _ = fs::remove_dir_all(&d);
}

#[test]
fn load_against_rebuilds_from_last_and_is_byte_identical_to_fresh() {
    let d = scratch("rebuild");
    let gdml = d.join("scene.gdml");
    let v1 = r#"<?xml version="1.0" encoding="UTF-8"?>
<gdml>
  <materials>
    <material name="Al" Z="13"><D value="2.7"/><atom value="26.98"/></material>
  </materials>
  <solids>
    <box name="w" x="1000" y="1000" z="1000" lunit="mm"/>
    <box name="m" x="200" y="200" z="200" lunit="mm"/>
    <box name="b" x="20" y="20" z="20" lunit="mm"/>
  </solids>
  <structure>
    <volume name="Leaf"><materialref ref="Al"/><solidref ref="b"/></volume>
    <volume name="Left">
      <materialref ref="Al"/><solidref ref="m"/>
      <physvol name="L0"><volumeref ref="Leaf"/><position x="0" y="0" z="0" unit="mm"/></physvol>
    </volume>
    <volume name="Right">
      <materialref ref="Al"/><solidref ref="m"/>
      <physvol name="R0"><volumeref ref="Leaf"/><position x="0" y="0" z="0" unit="mm"/></physvol>
    </volume>
    <volume name="World">
      <materialref ref="Al"/><solidref ref="w"/>
      <physvol name="LM"><volumeref ref="Left"/><position x="-250" y="0" z="0" unit="mm"/></physvol>
      <physvol name="RM"><volumeref ref="Right"/><position x="250" y="0" z="0" unit="mm"/></physvol>
    </volume>
  </structure>
  <setup name="Default" version="1.0"><world ref="World"/></setup>
</gdml>"#;
    fs::write(&gdml, v1).unwrap();
    let store = Store::at(d.join("cache"), 1 << 30);

    // First load: no previous entry.
    let mut saw_prev = false;
    let first = store
        .load_against(&gdml, "gdml-test", |bytes, prev| {
            saw_prev = prev.is_some();
            let doc = talaia_gdml::read_str(std::str::from_utf8(bytes).unwrap())
                .map_err(|e| e.to_string())?;
            let (g, _) = talaia_gdml::build_against(&doc, prev)?;
            Ok(Built {
                geometry: g,
                notices: Vec::new(),
            })
        })
        .unwrap();
    assert!(!first.cached);
    assert!(!saw_prev);

    // Edit Left's placement on disk and reload: cache misses, prev comes from `last/`.
    let v2 = v1.replace(
        r#"<physvol name="L0"><volumeref ref="Leaf"/><position x="0" y="0" z="0" unit="mm"/></physvol>"#,
        r#"<physvol name="L0"><volumeref ref="Leaf"/><position x="25" y="0" z="0" unit="mm"/></physvol>"#,
    );
    fs::write(&gdml, &v2).unwrap();

    let mut saw_prev_v2 = false;
    let rebuilt = store
        .load_against(&gdml, "gdml-test", |bytes, prev| {
            saw_prev_v2 = prev.is_some();
            let doc = talaia_gdml::read_str(std::str::from_utf8(bytes).unwrap())
                .map_err(|e| e.to_string())?;
            let (g, _) = talaia_gdml::build_against(&doc, prev)?;
            Ok(Built {
                geometry: g,
                notices: Vec::new(),
            })
        })
        .unwrap();
    assert!(!rebuilt.cached);
    assert!(saw_prev_v2);

    // Compare saved bytes with a completely fresh build.
    let fresh = Store::none()
        .load(&gdml, "gdml-test", |bytes| {
            let doc = talaia_gdml::read_str(std::str::from_utf8(bytes).unwrap())
                .map_err(|e| e.to_string())?;
            let (g, _) = talaia_gdml::build(&doc)?;
            Ok(Built {
                geometry: g,
                notices: Vec::new(),
            })
        })
        .unwrap();
    let mut b_rebuilt = Vec::new();
    let mut b_fresh = Vec::new();
    rebuilt.geometry.save(&mut b_rebuilt).unwrap();
    fresh.geometry.save(&mut b_fresh).unwrap();
    assert_eq!(b_rebuilt, b_fresh);
    let _ = fs::remove_dir_all(&d);
}
