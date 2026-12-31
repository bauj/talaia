//! A disk cache of built geometries (design.md, section 8.7), after llevant's
//! `llevant-scene::store`: opening an input built before reads the built geometry back
//! ([`Geometry::from_bytes`]) instead of reading and building the input.
//!
//! - An entry's key is a BLAKE3 hash of the input's bytes, what reads them (the
//!   reader's name, its `READER_HASH` and any options) and the engine build
//!   ([`ENGINE_HASH`]), so any change to one of them misses.
//! - Entries are written to a temporary file and renamed, never changed in place, which
//!   is what makes reading them from a memory map sound.
//! - The most recently used entries are kept within a budget (8 GB by default).
//! - A cache that cannot be read or written is ignored: loading then builds.
//! - `last/` remembers the last entry of each input path, for rebuilds against it
//!   (section 8.4, later).
//!
//! An entry holds the reader's notices too, so that a cached load reports them: a
//! section (`u64` length, bitcode) before the saved geometry.

use std::fs::{self, File};
use std::io::{BufWriter, Write};
use std::path::{Path, PathBuf};
use std::time::{Instant, SystemTime};

use talaia::Geometry;
use talaia::saved::{ENGINE_HASH, FORMAT_VERSION};

/// Default budget for all entries, in GB.
const BUDGET_GB: f64 = 8.0;
const EXT: &str = "talaia";
/// Subdirectory under the cache root holding GPU shader pipeline caches (`*.bin`).
pub const PIPELINES: &str = "pipelines";

/// A geometry as a reader builds it, with what the reader had to say.
pub struct Built {
    pub geometry: Geometry,
    pub notices: Vec<String>,
}

/// A geometry loaded through a [`Store`].
pub struct Loaded {
    pub geometry: Geometry,
    pub notices: Vec<String>,
    /// Read back from the cache.
    pub cached: bool,
    /// Seconds: reading the input's bytes (and hashing them).
    pub read_s: f64,
    /// Seconds: reading the entry back, or building.
    pub build_s: f64,
    /// Seconds spent writing the entry (0 when cached or not caching).
    pub store_s: f64,
}

/// Where built geometries are cached, if anywhere, and how much they may take.
#[derive(Clone, Debug)]
pub struct Store {
    dir: Option<PathBuf>,
    budget_bytes: u64,
}

impl Store {
    /// The cache the environment asks for: none with `TALAIA_CACHE=off`; else entries in
    /// `TALAIA_CACHE_DIR`, or the user's cache directory (`%LOCALAPPDATA%\talaia\cache`,
    /// `$XDG_CACHE_HOME/talaia` or `~/.cache/talaia`), within `TALAIA_CACHE_GB` (8 GB).
    pub fn from_env() -> Store {
        if std::env::var("TALAIA_CACHE").as_deref() == Ok("off") {
            return Store::none();
        }
        let budget = std::env::var("TALAIA_CACHE_GB")
            .ok()
            .and_then(|v| v.parse::<f64>().ok())
            .unwrap_or(BUDGET_GB);
        Store {
            dir: user_dir(),
            budget_bytes: (budget * 1e9) as u64,
        }
    }

    /// No cache: every load builds.
    pub fn none() -> Store {
        Store {
            dir: None,
            budget_bytes: 0,
        }
    }

    /// Entries in `dir`, the most recently used kept within `budget_bytes`.
    pub fn at(dir: impl Into<PathBuf>, budget_bytes: u64) -> Store {
        Store {
            dir: Some(dir.into()),
            budget_bytes,
        }
    }

    /// The directory of the entries, if caching.
    pub fn dir(&self) -> Option<&Path> {
        self.dir.as_deref()
    }

    /// The geometry of the input at `path`: read back from the cache, or built by
    /// `build` from the input's bytes and then stored. `reader` names what reads the
    /// input (its name, `READER_HASH` and options), as part of the key.
    pub fn load(
        &self,
        path: &Path,
        reader: &str,
        build: impl FnOnce(&[u8]) -> Result<Built, String>,
    ) -> Result<Loaded, String> {
        self.load_against(path, reader, |bytes, _prev| build(bytes))
    }

    /// Like [`Store::load`], but on a cache miss loads the previous cached entry for
    /// `path` (from `last/`, if still present and readable) and passes it to `build` so
    /// unchanged search structures can be reused incrementally (design.md §8.4).
    pub fn load_against(
        &self,
        path: &Path,
        reader: &str,
        build: impl FnOnce(&[u8], Option<&Geometry>) -> Result<Built, String>,
    ) -> Result<Loaded, String> {
        let t = Instant::now();
        let bytes = fs::read(path).map_err(|e| format!("{}: {e}", path.display()))?;
        let read_s = t.elapsed().as_secs_f64();
        self.load_bytes_against(path, bytes, read_s, reader, build)
    }

    /// Like [`Store::load_against`], but hashes and passes caller-provided `bytes`
    /// (for multi-file inputs such as TRIPOLI-4 decks with `FILE` includes).
    pub fn load_bytes_against(
        &self,
        path: &Path,
        bytes: Vec<u8>,
        read_s: f64,
        reader: &str,
        build: impl FnOnce(&[u8], Option<&Geometry>) -> Result<Built, String>,
    ) -> Result<Loaded, String> {
        let t = Instant::now();
        let entry = self.dir.as_ref().map(|d| d.join(key(&bytes, reader)));
        let read_s = read_s + t.elapsed().as_secs_f64();
        if let Some(e) = &entry {
            let t = Instant::now();
            if let Some((geometry, notices)) = read_entry(e) {
                self.remember(path, e);
                return Ok(Loaded {
                    geometry,
                    notices,
                    cached: true,
                    read_s,
                    build_s: t.elapsed().as_secs_f64(),
                    store_s: 0.0,
                });
            }
        }
        let t = Instant::now();
        let prev = self
            .last(path)
            .and_then(|e| read_entry(&e))
            .map(|(g, _)| g);
        let built = build(&bytes, prev.as_ref())?;
        drop(prev);
        let build_s = t.elapsed().as_secs_f64();
        // The input is not needed any more while the entry is written.
        drop(bytes);
        let mut store_s = 0.0;
        if let Some(e) = &entry {
            let t = Instant::now();
            if self.store(e, &built) {
                self.remember(path, e);
            }
            store_s = t.elapsed().as_secs_f64();
        }
        Ok(Loaded {
            geometry: built.geometry,
            notices: built.notices,
            cached: false,
            read_s,
            build_s,
            store_s,
        })
    }

    /// The file naming the last entry of input `path`.
    fn last_file(&self, path: &Path) -> Option<PathBuf> {
        let dir = self.dir.as_ref()?;
        let path = fs::canonicalize(path).unwrap_or_else(|_| path.to_path_buf());
        let name = blake3::hash(path.to_string_lossy().as_bytes()).to_hex();
        Some(dir.join("last").join(name.as_str()))
    }

    /// The last entry stored or read for input `path`, if it is still there: what a
    /// changed input will be rebuilt against (section 8.4).
    pub fn last(&self, path: &Path) -> Option<PathBuf> {
        let name = fs::read_to_string(self.last_file(path)?).ok()?;
        let entry = self.dir.as_ref()?.join(name.trim());
        entry.is_file().then_some(entry)
    }

    /// Remember `entry` as the last of input `path`.
    fn remember(&self, path: &Path, entry: &Path) {
        let (Some(file), Some(name)) = (self.last_file(path), entry.file_name()) else {
            return;
        };
        let Some(dir) = file.parent() else { return };
        if fs::create_dir_all(dir).is_err() {
            return;
        }
        let tmp = file.with_extension(format!("{}.tmp", std::process::id()));
        if fs::write(&tmp, name.to_string_lossy().as_bytes()).is_err()
            || fs::rename(&tmp, &file).is_err()
        {
            let _ = fs::remove_file(&tmp);
        }
    }

    /// Write `built` to `entry` (to a temporary file, then renamed, so a reader never
    /// sees half an entry), and drop the least recently used entries beyond the
    /// budget. Whether it was written.
    fn store(&self, entry: &Path, built: &Built) -> bool {
        let Some(dir) = entry.parent() else {
            return false;
        };
        if fs::create_dir_all(dir).is_err() {
            return false;
        }
        let tmp = entry.with_extension(format!("{}.tmp", std::process::id()));
        let written = File::create(&tmp).ok().and_then(|f| {
            let mut w = BufWriter::with_capacity(1 << 22, f);
            let notices = bitcode::serialize(&built.notices).ok()?;
            w.write_all(&(notices.len() as u64).to_le_bytes()).ok()?;
            w.write_all(&notices).ok()?;
            built.geometry.save(&mut w).ok()?;
            w.flush().ok()
        });
        if written.is_none() || fs::rename(&tmp, entry).is_err() {
            let _ = fs::remove_file(&tmp);
            return false;
        }
        self.trim_keeping(Some(entry));
        true
    }
}

impl Store {
    /// Drop the least recently used entries, ROOT exports and GPU pipeline caches beyond
    /// the budget: they share it.
    pub fn trim(&self) {
        self.trim_keeping(None);
    }

    /// [`Store::trim`], always keeping `keep` (an entry just written).
    fn trim_keeping(&self, keep: Option<&Path>) {
        let Some(dir) = &self.dir else { return };
        let list = |d: &Path, ext: &str| -> Vec<(SystemTime, u64, PathBuf)> {
            let Ok(entries) = fs::read_dir(d) else {
                return Vec::new();
            };
            entries
                .flatten()
                .filter(|e| e.path().extension().is_some_and(|x| x == ext))
                .filter_map(|e| {
                    let m = e.metadata().ok()?;
                    Some((m.modified().ok()?, m.len(), e.path()))
                })
                .collect()
        };
        let mut entries = list(dir, EXT);
        entries.extend(list(&dir.join(crate::root_export::EXPORTS), "json"));
        entries.extend(list(&dir.join(PIPELINES), "bin"));
        entries.sort_by_key(|e| std::cmp::Reverse(e.0));
        let mut used = 0u64;
        for (_, len, path) in entries {
            used += len;
            let kept = keep.is_some_and(|k| k == path) || used == len;
            if used > self.budget_bytes && !kept {
                let _ = fs::remove_file(path);
            }
        }
    }
}

/// The key of an input read by `reader`, as a file name.
fn key(input: &[u8], reader: &str) -> String {
    let mut h = blake3::Hasher::new();
    h.update(ENGINE_HASH.as_bytes());
    h.update(&FORMAT_VERSION.to_le_bytes());
    h.update(&(reader.len() as u64).to_le_bytes());
    h.update(reader.as_bytes());
    h.update_rayon(input);
    format!("{}.{EXT}", h.finalize().to_hex())
}

fn user_dir() -> Option<PathBuf> {
    if let Some(d) = std::env::var_os("TALAIA_CACHE_DIR") {
        return Some(PathBuf::from(d));
    }
    if cfg!(windows) {
        return std::env::var_os("LOCALAPPDATA")
            .map(|d| PathBuf::from(d).join("talaia").join("cache"));
    }
    if let Some(d) = std::env::var_os("XDG_CACHE_HOME") {
        return Some(PathBuf::from(d).join("talaia"));
    }
    std::env::var_os("HOME").map(|d| PathBuf::from(d).join(".cache").join("talaia"))
}

/// The geometry and notices saved at `entry`, if there is a readable one. Decoded from
/// a memory map of the file: its bytes are the file's pages, not a copy on the heap.
fn read_entry(entry: &Path) -> Option<(Geometry, Vec<String>)> {
    // Writable, to mark it used (setting the time needs write access on Windows);
    // read-only if that is all there is.
    let file = fs::OpenOptions::new()
        .read(true)
        .write(true)
        .open(entry)
        .or_else(|_| File::open(entry))
        .ok()?;
    // SAFETY: entries are never changed in place: `Store::store` writes a temporary
    // file and renames it over the entry, which leaves this mapping on the file it
    // had. Another program writing into the cache directory is outside what the cache
    // supports.
    let map = unsafe { memmap2::Mmap::map(&file) }.ok()?;
    let len = u64::from_le_bytes(map.get(..8)?.try_into().ok()?);
    let end = 8usize.checked_add(usize::try_from(len).ok()?)?;
    let notices: Vec<String> = bitcode::deserialize(map.get(8..end)?).ok()?;
    let geometry = Geometry::from_bytes(map.get(end..)?).ok()?;
    drop(map);
    // Most recently used: kept longest.
    let _ = file.set_modified(SystemTime::now());
    Some((geometry, notices))
}

#[cfg(test)]
mod tests;
