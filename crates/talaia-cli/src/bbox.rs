//! `bbox`: where the instances a rule selects are, to frame a view or give `--region`.

use std::path::PathBuf;
use std::time::Instant;

use talaia::Aabb;
use talaia_scene::Rule;
use talaia_scene::bounds::{for_each_placed, union_box};
use serde_json::{Value, json};

use crate::args::Format;
use crate::common::{Open, csv_field, load};
use crate::json;

#[derive(clap::Args)]
pub(crate) struct BboxArgs {
    /// The geometry: a .gdml file or a .talaia.json export.
    input: PathBuf,
    /// The instances, as a rule: `lv "ECAL*"`, `pv A & mat G4_AIR`, `in path /World/ITS`
    /// (design.md, section 8.1).
    #[arg(long)]
    select: String,
    /// Text: a line per instance too.
    #[arg(long)]
    all: bool,
    /// Output: a text table, CSV, or JSON (design.md, section 7.3).
    #[arg(long, value_enum, default_value = "text")]
    pub(crate) format: Format,
}

/// `x0,y0,z0,x1,y1,z1`, as `--region` takes it.
fn region_arg(b: &Aabb) -> String {
    let v = [b.lo, b.hi].concat();
    v.iter()
        .map(|x| format!("{x:.3}"))
        .collect::<Vec<_>>()
        .join(",")
}

impl BboxArgs {
    pub(crate) fn run(self, open: &Open) -> Result<u8, String> {
        let rule: Rule = self
            .select
            .parse()
            .map_err(|e| format!("--select `{}`: {e}", self.select))?;
        let l = load(&self.input, open)?;
        let g = &l.geometry;
        let m = rule
            .compile(g)
            .map_err(|e| format!("--select `{rule}`: {e}"))?;
        let t = Instant::now();
        // Boxes are kept only when they are listed.
        let keep = self.all || self.format != Format::Text;
        let (mut boxes, mut union, mut count) = (Vec::new(), Aabb::EMPTY, 0usize);
        let mut volumes = std::collections::BTreeSet::new();
        let mut loose = 0usize;
        for_each_placed(g, &m, |path, v, _, placed| {
            let b = placed.global;
            union = union.union(&b);
            count += 1;
            loose += usize::from(!placed.exact);
            volumes.insert(v);
            if keep {
                boxes.push((path.to_vec(), v, b, placed.exact));
            }
        });
        eprintln!(
            "boxed {count} instances of {} volumes in {:.2} s",
            volumes.len(),
            t.elapsed().as_secs_f64()
        );
        let union = union_box([&union]);
        match self.format {
            Format::Text => {
                let Some(u) = union else {
                    println!("nothing: `{rule}` selects no instance");
                    return Ok(1);
                };
                let size = [0, 1, 2].map(|k| u.hi[k] - u.lo[k]);
                println!("box      {:.3?} .. {:.3?}", u.lo, u.hi);
                println!("size     {size:.3?} mm");
                println!("centre   {:.3?}", u.center());
                println!("region   --region={}", region_arg(&u));
                println!(
                    "         {count} instances of {} volumes; each bounded where it is \
                     placed, within its mother, padded outward",
                    volumes.len()
                );
                if loose > 0 {
                    println!(
                        "         {loose} of them only by their solid's own box \
                         (unsupported solids)"
                    );
                }
                for (p, _, b, _) in &boxes {
                    println!("{}  {:.3?} .. {:.3?}", g.path_text(p), b.lo, b.hi);
                }
            }
            Format::Csv => {
                println!("path,volume,x0,y0,z0,x1,y1,z1,exact");
                let row = |p: &str, v: &str, b: &Aabb, exact: bool| {
                    println!(
                        "{},{},{},{},{},{},{},{},{exact}",
                        csv_field(p),
                        csv_field(v),
                        b.lo[0],
                        b.lo[1],
                        b.lo[2],
                        b.hi[0],
                        b.hi[1],
                        b.hi[2]
                    )
                };
                for (p, v, b, exact) in &boxes {
                    row(&g.path_text(p), &g.volumes[*v as usize].name, b, *exact);
                }
                if let Some(u) = union {
                    row("all", "", &u, loose == 0);
                }
            }
            Format::Json => {
                let v = json!({
                    "rule": rule.to_string(),
                    "box": union.map_or(Value::Null, |u| json::bbox(&u)),
                    "volumes": volumes.len(),
                    "instances": boxes.iter().map(|(p, v, b, exact)| json!({
                        "path": g.path_text(p),
                        "volume": g.volumes[*v as usize].name,
                        "box": json::bbox(b),
                        "exact": exact,
                    })).collect::<Vec<_>>(),
                });
                println!("{}", serde_json::to_string_pretty(&v).expect("json"));
            }
        }
        Ok(if count == 0 { 1 } else { 0 })
    }
}
