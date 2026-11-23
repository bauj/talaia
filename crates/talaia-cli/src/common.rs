//! Helpers every command uses: loading a geometry, numbers and boxes from arguments,
//! and how values are written out.

use std::path::Path;

use talaia::{Aabb, Geometry};

/// How to open the geometry once built: options every command shares.
pub(crate) struct Open {
    /// `--volume`: a logical volume opened as the world.
    pub(crate) volume: Option<String>,
}

/// A geometry with what its reader and build had to say.
pub(crate) struct Loaded {
    pub(crate) geometry: Geometry,
    /// `gdml` or `root`.
    pub(crate) reader: &'static str,
    pub(crate) notices: Vec<String>,
    /// Read back from the cache of built geometries (design.md, section 8.7).
    pub(crate) cached: bool,
    pub(crate) read_s: f64,
    pub(crate) build_s: f64,
}

/// Read and build `path`, or read it back from the cache (`TALAIA_CACHE=off` turns it
/// off): `.gdml` through the GDML reader, `.talaia.json` (the PyROOT exporter's file)
/// through talaia-root. A `.root` file is refused with the command that exports it.
pub(crate) fn load(path: &Path, open: &Open) -> Result<Loaded, String> {
    let name = path.to_string_lossy().to_ascii_lowercase();
    let text = |bytes: &[u8]| -> Result<String, String> {
        String::from_utf8(bytes.to_vec()).map_err(|e| format!("{}: {e}", path.display()))
    };
    let store = talaia_scene::Store::from_env();
    let (loaded, reader) = if name.ends_with(".gdml") {
        let key = format!("gdml {}", talaia_gdml::READER_HASH);
        let l = store.load(path, &key, |bytes| {
            let doc = talaia_gdml::read_str(&text(bytes)?)
                .map_err(|e| format!("{}: {e}", path.display()))?;
            let (g, built) =
                talaia_gdml::build(&doc).map_err(|e| format!("{}: {e}", path.display()))?;
            let notices = doc
                .notices
                .iter()
                .map(|n| n.message.clone())
                .chain(built.into_iter().map(|n| n.message))
                .collect();
            Ok(talaia_scene::store::Built {
                geometry: g,
                notices,
            })
        })?;
        (l, "gdml")
    } else if name.ends_with(".json") {
        let key = format!("root {}", talaia_root::READER_HASH);
        let l = store.load(path, &key, |bytes| {
            let doc = talaia_root::read_str(&text(bytes)?)
                .map_err(|e| format!("{}: {e}", path.display()))?;
            let (g, built) =
                talaia_root::build(&doc).map_err(|e| format!("{}: {e}", path.display()))?;
            Ok(talaia_scene::store::Built {
                geometry: g,
                notices: built.into_iter().map(|n| n.message).collect(),
            })
        })?;
        (l, "root")
    } else if name.ends_with(".root") {
        return Err(format!(
            "{}: export it first with ROOT: python3 tools/root-export/export.py {} \
             -o geometry.talaia.json",
            path.display(),
            path.display()
        ));
    } else {
        return Err(format!(
            "{}: expected a .gdml file or a .talaia.json export",
            path.display()
        ));
    };
    let talaia_scene::store::Loaded {
        geometry,
        notices,
        cached,
        read_s,
        build_s,
        store_s,
    } = loaded;
    let mut geometry = geometry;
    if let Some(name) = &open.volume {
        let found = geometry.volumes_named(name);
        let Some(&v) = found.first() else {
            return Err(format!("--volume: no volume named {name}"));
        };
        if found.len() > 1 {
            eprintln!(
                "{} volumes are named {name} (division cells, or names ROOT repeats): \
                 opened the first",
                found.len()
            );
        }
        geometry.open_volume(v)?;
    }
    eprintln!(
        "loaded {} ({} volumes, {} placements) in {:.2} s{}",
        path.display(),
        geometry.volumes.len(),
        geometry.placements.len(),
        read_s + build_s,
        if cached {
            " from the cache".to_string()
        } else if store_s > 0.0 {
            format!(", then cached in {store_s:.2} s")
        } else {
            String::new()
        }
    );
    if open.volume.is_some() {
        eprintln!(
            "opened volume {} ({} instances below it)",
            geometry.volumes[geometry.world as usize].name,
            geometry.instances()
        );
    }
    if !notices.is_empty() {
        eprintln!(
            "{} notices (talaia info {} lists them)",
            notices.len(),
            path.display()
        );
    }
    Ok(Loaded {
        geometry,
        reader,
        notices,
        cached,
        read_s,
        build_s,
    })
}

pub(crate) fn numbers(s: &str, n: usize, what: &str) -> Result<Vec<f64>, String> {
    let v: Vec<f64> = s
        .split([',', ' ', '\t'])
        .filter(|x| !x.is_empty())
        .map(|x| x.trim().parse::<f64>())
        .collect::<Result<_, _>>()
        .map_err(|_| format!("{what}: expected {n} numbers, got `{s}`"))?;
    if v.len() != n {
        return Err(format!("{what}: expected {n} numbers, got `{s}`"));
    }
    Ok(v)
}

pub(crate) fn vec3(s: &str, what: &str) -> Result<[f64; 3], String> {
    let v = numbers(s, 3, what)?;
    Ok([v[0], v[1], v[2]])
}

/// `--region x0,y0,z0,x1,y1,z1`, or the geometry's box ([`Geometry::bounds`]).
pub(crate) fn region(g: &Geometry, s: &Option<String>) -> Result<Aabb, String> {
    match s {
        Some(s) => {
            let v = numbers(s, 6, "--region")?;
            let b = Aabb {
                lo: [v[0], v[1], v[2]],
                hi: [v[3], v[4], v[5]],
            };
            if (0..3).any(|i| !(b.lo[i] < b.hi[i])) {
                return Err(format!("--region: empty box `{s}`"));
            }
            Ok(b)
        }
        None => {
            let b = g.bounds();
            if b.is_empty() || !b.is_finite() {
                return Err("the geometry has no finite box; give --region".into());
            }
            eprintln!(
                "region {} .. {} mm (the world's box; --region to change)",
                fmt_point(b.lo),
                fmt_point(b.hi)
            );
            Ok(b)
        }
    }
}

/// A point to 0.1 mm, as the messages give boxes.
pub(crate) fn fmt_point(p: [f64; 3]) -> String {
    format!("[{:.1}, {:.1}, {:.1}]", p[0], p[1], p[2])
}

pub(crate) fn csv_field(s: &str) -> String {
    if s.contains([',', '"', '\n']) {
        format!("\"{}\"", s.replace('"', "\"\""))
    } else {
        s.to_string()
    }
}

/// The rows of `N` numbers in a file (`-`: stdin; spaces or commas between them), with
/// their 1-based line numbers; blank lines and `#` comments are skipped.
pub(crate) fn read_rows<const N: usize>(f: &Path) -> Result<Vec<(usize, [f64; N])>, String> {
    let text = if f.as_os_str() == "-" {
        std::io::read_to_string(std::io::stdin()).map_err(|e| format!("stdin: {e}"))?
    } else {
        std::fs::read_to_string(f).map_err(|e| format!("{}: {e}", f.display()))?
    };
    text.lines()
        .enumerate()
        .map(|(k, l)| (k, l.split('#').next().unwrap_or("")))
        .filter(|(_, l)| !l.trim().is_empty())
        .map(|(k, l)| {
            let v = numbers(l, N, &format!("{}:{}", f.display(), k + 1))?;
            Ok((k + 1, v.try_into().expect("N numbers")))
        })
        .collect()
}

/// `--level`: how deep queries go.
pub(crate) fn depth(level: Option<u32>) -> talaia::Depth {
    level.map_or(talaia::Depth::All, talaia::Depth::Level)
}
