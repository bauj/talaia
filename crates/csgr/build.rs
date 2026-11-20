//! `CSGR_SOURCE_HASH`: [`csgr::saved::ENGINE_HASH`], a digest of the engine's source,
//! version and dependencies.

include!("../../tools/build/source_hash.rs");

fn main() {
    source_hash("CSGR_SOURCE_HASH");
}
