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
