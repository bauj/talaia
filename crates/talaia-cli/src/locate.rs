//! `locate` and `trace`: where points are, and what lines cross.

use std::path::PathBuf;

use serde_json::{Value, json};
use talaia::{Depth, Geometry, Line, describe};

use crate::args::Format;
use crate::common::{csv_field, depth, load, read_rows, vec3};
use crate::json;

#[derive(clap::Args)]
pub(crate) struct LocateArgs {
    /// The geometry: a .gdml file or a .talaia.json export.
    input: PathBuf,
    /// Coordinates in mm: x y z [x y z ...].
    #[arg(allow_negative_numbers = true)]
    coords: Vec<f64>,
    /// Read points from a file instead (`-`: stdin), one `x y z` (or `x,y,z`) per line;
    /// blank lines and `#` comments are skipped.
    #[arg(long, conflicts_with = "coords")]
    points: Option<PathBuf>,
    /// Stop at this level of the hierarchy (0: the world's daughters), as ROOT's
    /// SetVisLevel: a point below it is inside the volume at that level.
    #[arg(long)]
    level: Option<u32>,
    /// Output: a text table, CSV, or JSON (design.md, section 7.3).
    #[arg(long, value_enum, default_value = "text")]
    pub(crate) format: Format,
}

impl LocateArgs {
    pub(crate) fn run(self, open: &crate::common::Open) -> Result<u8, String> {
        let pts: Vec<[f64; 3]> = match &self.points {
            Some(f) => read_rows::<3>(f)?.into_iter().map(|(_, p)| p).collect(),
            None => {
                if self.coords.is_empty() || !self.coords.len().is_multiple_of(3) {
                    return Err("locate: give x y z triples or --points".into());
                }
                self.coords.chunks(3).map(|c| [c[0], c[1], c[2]]).collect()
            }
        };
        if pts.is_empty() {
            return Err("locate: no points".into());
        }
        let l = load(&self.input, open)?;
        locate(&l.geometry, &pts, depth(self.level), self.format);
        Ok(0)
    }
}

#[derive(clap::Args)]
pub(crate) struct TraceArgs {
    /// The geometry: a .gdml file or a .talaia.json export.
    input: PathBuf,
    /// Start point x,y,z (mm).
    #[arg(
        long,
        allow_hyphen_values = true,
        requires = "to",
        conflicts_with = "lines"
    )]
    from: Option<String>,
    /// End point x,y,z (mm).
    #[arg(long, allow_hyphen_values = true, requires = "from")]
    to: Option<String>,
    /// Trace many lines instead, read from a file (`-`: stdin): one `x0 y0 z0 x1 y1 z1`
    /// (or comma separated) per line, from the first point to the second; blank lines
    /// and `#` comments are skipped.
    #[arg(long, conflicts_with = "to")]
    lines: Option<PathBuf>,
    /// Stop at this level of the hierarchy (0: the world's daughters), as ROOT's
    /// SetVisLevel: segments below it are inside the volume at that level.
    #[arg(long)]
    level: Option<u32>,
    /// Output: a text table, CSV, or JSON (design.md, section 7.3).
    #[arg(long, value_enum, default_value = "text")]
    pub(crate) format: Format,
}

impl TraceArgs {
    pub(crate) fn run(self, open: &crate::common::Open) -> Result<u8, String> {
        let ends: Vec<[[f64; 3]; 2]> = match (&self.from, &self.to, &self.lines) {
            (Some(a), Some(b), None) => {
                let (a, b) = (vec3(a, "--from")?, vec3(b, "--to")?);
                if a == b {
                    return Err("trace: --from and --to are the same point".into());
                }
                vec![[a, b]]
            }
            (None, None, Some(f)) => {
                let mut ends = Vec::new();
                for (k, r) in read_rows::<6>(f)? {
                    let (a, b) = ([r[0], r[1], r[2]], [r[3], r[4], r[5]]);
                    if a == b {
                        return Err(format!(
                            "{}:{k}: the line's two ends are the same point",
                            f.display()
                        ));
                    }
                    ends.push([a, b]);
                }
                if ends.is_empty() {
                    return Err(format!("{}: no lines", f.display()));
                }
                ends
            }
            _ => return Err("trace: give --from and --to, or --lines".into()),
        };
        let l = load(&self.input, open)?;
        trace(&l.geometry, &ends, depth(self.level), self.format)?;
        Ok(0)
    }
}

fn locate(g: &Geometry, pts: &[[f64; 3]], depth: Depth, format: Format) {
    let res = g.locate_to(pts, depth);
    let label = |k: usize| res.label(k);
    let names = |k: usize| {
        let l = label(k);
        (
            l.volume(g)
                .map_or(String::new(), |v| g.volumes[v as usize].name.clone()),
            g.material_of(l)
                .map_or(String::new(), |m| g.materials[m as usize].name.clone()),
        )
    };
    match format {
        Format::Text => {
            for (k, p) in pts.iter().enumerate() {
                let (volume, material) = names(k);
                if volume.is_empty() {
                    println!("{} {} {}: {}", p[0], p[1], p[2], describe(g, label(k)));
                } else {
                    println!(
                        "{} {} {}: {}  volume {volume} material {material}",
                        p[0],
                        p[1],
                        p[2],
                        describe(g, label(k))
                    );
                }
            }
        }
        Format::Csv => {
            println!("x,y,z,status,volume,material,label");
            for (k, p) in pts.iter().enumerate() {
                let (volume, material) = names(k);
                println!(
                    "{},{},{},{},{},{},{}",
                    p[0],
                    p[1],
                    p[2],
                    label(k).status.name(),
                    csv_field(&volume),
                    csv_field(&material),
                    csv_field(&describe(g, label(k)))
                );
            }
        }
        Format::Json => {
            let labels: Vec<Value> = res.labels.iter().map(|l| json::label(g, l)).collect();
            let rows: Vec<Value> = pts
                .iter()
                .enumerate()
                .map(|(k, p)| {
                    let mut r = labels[res.ids[k] as usize].clone();
                    r["point"] = json!(p);
                    r
                })
                .collect();
            println!("{}", serde_json::to_string_pretty(&rows).expect("json"));
        }
    }
}

/// Trace each line `[from, to]`, in one batch.
fn trace(g: &Geometry, ends: &[[[f64; 3]; 2]], depth: Depth, format: Format) -> Result<(), String> {
    let lines: Vec<Line> = ends.iter().map(|&[a, b]| Line::between(a, b)).collect();
    let tr = g.trace_to(&lines, depth)?;
    match format {
        Format::Text => {
            for (i, [a, b]) in ends.iter().enumerate() {
                if ends.len() > 1 {
                    if i > 0 {
                        println!();
                    }
                    println!("# line {i}: {a:?} .. {b:?}");
                }
                println!(
                    "{:>14} {:>14} {:>14} {:>16} {:>16}  label",
                    "t0", "t1", "length", "in", "out"
                );
                for k in tr.segments(i) {
                    let s = tr.segment(k);
                    println!(
                        "{:>14.6} {:>14.6} {:>14.6} {:>16} {:>16}  {}",
                        s.t0,
                        s.t1,
                        s.t1 - s.t0,
                        surface_name(g, s.surface_in),
                        surface_name(g, s.surface_out),
                        describe(g, &s.label)
                    );
                }
            }
        }
        Format::Csv => {
            println!("line,t0,t1,length,surface_in,surface_out,status,volume,label");
            for i in 0..ends.len() {
                for k in tr.segments(i) {
                    let l = &tr.labels[tr.ids[k] as usize];
                    let volume = l
                        .volume(g)
                        .map_or(String::new(), |v| g.volumes[v as usize].name.clone());
                    let s = tr.segment(k);
                    println!(
                        "{i},{},{},{},{},{},{},{},{}",
                        tr.t0[k],
                        tr.t1[k],
                        tr.t1[k] - tr.t0[k],
                        csv_field(&surface_name(g, s.surface_in)),
                        csv_field(&surface_name(g, s.surface_out)),
                        l.status.name(),
                        csv_field(&volume),
                        csv_field(&describe(g, l))
                    );
                }
            }
        }
        Format::Json => {
            // Each distinct label once, as the engine interns them.
            let labels: Vec<Value> = tr.labels.iter().map(|l| json::label(g, l)).collect();
            let rows: Vec<Value> = ends
                .iter()
                .enumerate()
                .map(|(i, [a, b])| {
                    let segs: Vec<Value> = tr
                        .segments(i)
                        .map(|k| {
                            json!({
                                "t0": tr.t0[k],
                                "t1": tr.t1[k],
                                "length": tr.t1[k] - tr.t0[k],
                                "surface_in": json::surface(g, tr.segment(k).surface_in),
                                "surface_out": json::surface(g, tr.segment(k).surface_out),
                                "label": labels[tr.ids[k] as usize],
                            })
                        })
                        .collect();
                    json!({"from": a, "to": b, "segments": segs})
                })
                .collect();
            println!("{}", serde_json::to_string_pretty(&rows).expect("json"));
        }
    }
    Ok(())
}

/// A surface as text: `SOLID:FACE`, or `-` at a line's ends.
fn surface_name(g: &Geometry, shape: Option<u32>) -> String {
    match shape {
        None => "-".into(),
        Some(s) => {
            let f = g.faces[s as usize];
            format!("{}:{}", g.solids[f.solid as usize].name, f.face)
        }
    }
}
