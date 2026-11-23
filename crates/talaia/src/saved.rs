//! Built geometries as bytes ([`Geometry::save`], [`Geometry::read`],
//! [`Geometry::from_bytes`]): what frontends keep in a disk cache, so that opening an
//! input built before takes a read instead of a build (design.md, section 8.7). After
//! llevant's `saved.rs` (its decision 0004).
//!
//! The bytes are a header (magic, [`FORMAT_VERSION`], [`ENGINE_HASH`]) and then
//! sections, each a little-endian `u64` length and that many bytes of bitcode:
//!
//! - the geometry without its octrees;
//! - the number of levels with an octree;
//! - for each of them: its index, then the octree's root box and its arrays, each array
//!   as its length and then pieces of at most [`PIECE`] items.
//!
//! Sections are made and written one by one, so saving needs about one piece more than
//! the geometry itself, not a second copy of it; reading decodes from a slice (a memory
//! map of the file, say). Only geometries saved by this very build of the engine are
//! read back: another build may build differently, and there is no migration. The
//! instance numbering is not saved: it is made again on first use.

use std::io::{Read, Write};

use serde::{Serialize, de::DeserializeOwned};

use crate::geometry::Geometry;
use crate::octree::Octree;

const MAGIC: &[u8; 8] = b"talaia\0\0";

/// Version of the layout [`Geometry::save`] writes (the header and the sections; what
/// is inside them is tied to [`ENGINE_HASH`]).
pub const FORMAT_VERSION: u32 = 4;

/// Digest of this build of the engine: its source, version and dependency versions
/// (`build.rs`). Saved geometries carry it, and one saved by a build with another
/// digest is not read. Caches put it in their keys.
pub const ENGINE_HASH: &str = env!("TALAIA_SOURCE_HASH");

/// Items of an array per section: 4 M `u32` words make 16 MB pieces.
const PIECE: usize = 1 << 22;

fn format(what: impl std::fmt::Display) -> String {
    format!("saved geometry: {what}")
}

/// Writes sections to `w`.
struct Sections<'w, W: Write>(&'w mut W);

impl<W: Write> Sections<'_, W> {
    fn value<T: Serialize + ?Sized>(&mut self, v: &T) -> Result<(), String> {
        let bytes = bitcode::serialize(v).map_err(format)?;
        self.0
            .write_all(&(bytes.len() as u64).to_le_bytes())
            .map_err(format)?;
        self.0.write_all(&bytes).map_err(format)
    }

    fn array<T: Serialize>(&mut self, a: &[T]) -> Result<(), String> {
        self.value(&(a.len() as u64))?;
        for piece in a.chunks(PIECE) {
            self.value(piece)?;
        }
        Ok(())
    }
}

/// Reads sections from a slice.
struct Reader<'a>(&'a [u8]);

impl<'a> Reader<'a> {
    fn take(&mut self, n: usize) -> Result<&'a [u8], String> {
        if self.0.len() < n {
            return Err(format("cut short"));
        }
        let (a, b) = self.0.split_at(n);
        self.0 = b;
        Ok(a)
    }

    fn value<T: DeserializeOwned>(&mut self) -> Result<T, String> {
        let len = u64::from_le_bytes(self.take(8)?.try_into().unwrap());
        let len = usize::try_from(len).map_err(format)?;
        bitcode::deserialize(self.take(len)?).map_err(format)
    }

    fn array<T: DeserializeOwned>(&mut self) -> Result<Vec<T>, String> {
        let len = usize::try_from(self.value::<u64>()?).map_err(format)?;
        // All at once, so the pieces never make it grow; a bad length fails here.
        let mut out: Vec<T> = Vec::new();
        out.try_reserve_exact(len).map_err(format)?;
        while out.len() < len {
            let piece: Vec<T> = self.value()?;
            if piece.is_empty() || out.len() + piece.len() > len {
                return Err(format("a bad array"));
            }
            out.extend(piece);
        }
        Ok(out)
    }
}

impl Geometry {
    /// Write the geometry to `w`, to be read back with [`Geometry::read`] or
    /// [`Geometry::from_bytes`] by the same build of the engine.
    pub fn save(&self, w: &mut impl Write) -> Result<(), String> {
        let hash = ENGINE_HASH.as_bytes();
        let mut head = Vec::with_capacity(8 + 4 + 4 + hash.len());
        head.extend_from_slice(MAGIC);
        head.extend_from_slice(&FORMAT_VERSION.to_le_bytes());
        head.extend_from_slice(&(hash.len() as u32).to_le_bytes());
        head.extend_from_slice(hash);
        w.write_all(&head).map_err(format)?;
        let mut s = Sections(w);
        // `Level::grid` is not serialized: the octrees follow, one by one.
        s.value(self)?;
        let grids: Vec<(u32, &Octree)> = self
            .search
            .levels
            .iter()
            .enumerate()
            .filter_map(|(i, l)| l.grid.as_ref().map(|g| (i as u32, g)))
            .collect();
        s.value(&(grids.len() as u64))?;
        for (i, g) in grids {
            s.value(&i)?;
            s.value(&g.root)?;
            s.array(&g.nodes)?;
            s.array(&g.items)?;
        }
        Ok(())
    }

    /// Read a geometry written by [`Geometry::save`]: an error for bytes that are not
    /// one saved by this build of the engine. Reads all the bytes first;
    /// [`Geometry::from_bytes`] on a memory map of a file needs no copy of them.
    pub fn read(r: &mut impl Read) -> Result<Geometry, String> {
        let mut bytes = Vec::new();
        r.read_to_end(&mut bytes).map_err(format)?;
        Geometry::from_bytes(&bytes)
    }

    /// The geometry saved in `bytes` by [`Geometry::save`]: an error for bytes that are
    /// not one saved by this build of the engine, or not all of one.
    pub fn from_bytes(bytes: &[u8]) -> Result<Geometry, String> {
        let mut r = Reader(bytes);
        if r.take(8).ok() != Some(&MAGIC[..]) {
            return Err(format("not a saved talaia geometry"));
        }
        let version = u32::from_le_bytes(r.take(4)?.try_into().unwrap());
        if version != FORMAT_VERSION {
            return Err(format(format_args!(
                "format {version}, this build reads {FORMAT_VERSION}"
            )));
        }
        let len = u32::from_le_bytes(r.take(4)?.try_into().unwrap()) as usize;
        if len != ENGINE_HASH.len() || r.take(len)? != ENGINE_HASH.as_bytes() {
            return Err(format("saved by another build of talaia"));
        }
        let mut g: Geometry = r.value()?;
        let grids: u64 = r.value()?;
        for _ in 0..grids {
            let i: u32 = r.value()?;
            let root = r.value()?;
            let (nodes, items) = (r.array()?, r.array()?);
            let level = g
                .search
                .levels
                .get_mut(i as usize)
                .filter(|l| l.grid.is_none())
                .ok_or_else(|| format("an octree of no level"))?;
            level.grid = Some(Octree { root, nodes, items });
        }
        if !r.0.is_empty() {
            return Err(format("bytes after its end"));
        }
        Ok(g)
    }
}

#[cfg(test)]
mod tests;
