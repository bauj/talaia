//! `CSGR_SOURCE_HASH`: [`csgr_gdml::READER_HASH`], a digest of the reader's source, version
//! and dependencies, which cache keys carry beside the engine's.

include!("../../tools/build/source_hash.rs");

fn main() {
    source_hash("CSGR_SOURCE_HASH");
}
