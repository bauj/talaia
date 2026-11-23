//! `info`: what the geometry holds.

use std::collections::BTreeMap;
use std::path::PathBuf;

use serde_json::json;

use crate::args::Format;
use crate::common::{fmt_point, load};
use crate::json;

#[derive(clap::Args)]
pub(crate) struct InfoArgs {
    /// The geometry: a .gdml file or a .talaia.json export.
    input: PathBuf,
    /// Print every notice, not just the first 20 (JSON has them all).
    #[arg(long)]
    all: bool,
    /// Text, or JSON (`csv` is taken as text: there is no table).
    #[arg(long, value_enum, default_value = "text")]
    pub(crate) format: Format,
}

impl InfoArgs {
    pub(crate) fn run(self, open: &crate::common::Open) -> Result<u8, String> {
        let l = load(&self.input, open)?;
        let g = &l.geometry;
        let world = &g.volumes[g.world as usize];
        let assembly_world = matches!(world.kind, talaia::geometry::VolumeKind::Assembly);
        let bounds = g.bounds();
        // Unsupported solids, by reason.
        let mut unsupported: BTreeMap<&str, usize> = BTreeMap::new();
        for s in &g.solids {
            if let Some(why) = &s.unsupported {
                *unsupported.entry(why.as_str()).or_default() += 1;
            }
        }
        let (instances, depth) = (g.instances(), g.depth());
        if self.format == Format::Json {
            let v = json!({
                "input": self.input,
                "reader": l.reader,
                "read_s": l.read_s,
                "build_s": l.build_s,
                "cached": l.cached,
                "world": world.name,
                "world_is_assembly": assembly_world,
                "volumes": g.volumes.len(),
                "solids": g.solids.len(),
                "placements": g.placements.len(),
                "instances": instances,
                "depth": depth,
                "materials_used": g.materials.len(),
                "box": json::bbox(&bounds),
                "unsupported": unsupported
                    .iter()
                    .map(|(why, n)| json!({"reason": why, "solids": n}))
                    .collect::<Vec<_>>(),
                "notices": l.notices,
            });
            println!("{}", serde_json::to_string_pretty(&v).expect("json"));
            return Ok(0);
        }
        println!("input       {} ({} reader)", self.input.display(), l.reader);
        if l.cached {
            println!(
                "read        {:.3} s, read back from the cache {:.3} s",
                l.read_s, l.build_s
            );
        } else {
            println!("read        {:.3} s, build {:.3} s", l.read_s, l.build_s);
        }
        println!(
            "world       {}{}",
            world.name,
            if assembly_world { " (an assembly)" } else { "" }
        );
        println!("volumes     {}", g.volumes.len());
        println!("solids      {}", g.solids.len());
        println!("placements  {}", g.placements.len());
        println!("instances   {instances} (physical nodes below the world)");
        println!("depth       {depth} levels below the world");
        println!("materials   {} used by volumes", g.materials.len());
        if bounds.is_empty() {
            println!("box         empty");
        } else {
            let size = [0, 1, 2].map(|k| bounds.hi[k] - bounds.lo[k]);
            println!(
                "box         {} .. {} mm, size {} mm",
                fmt_point(bounds.lo),
                fmt_point(bounds.hi),
                fmt_point(size)
            );
        }
        if unsupported.is_empty() {
            println!("unsupported none");
        } else {
            println!("unsupported");
            for (why, n) in &unsupported {
                println!("  {n} × {why}");
            }
        }
        println!("notices     {}", l.notices.len());
        let shown = if self.all { l.notices.len() } else { 20 };
        for n in l.notices.iter().take(shown) {
            println!("  {n}");
        }
        if l.notices.len() > shown {
            println!("  … {} more (--all)", l.notices.len() - shown);
        }
        Ok(0)
    }
}
