//! `slice`: an image of a plane through the geometry, with exact boundaries along rows.

use std::path::PathBuf;
use std::time::Instant;

use talaia::{Axis, Slice, describe};
use talaia_render::colours::{self, Paint};
use talaia_render::png::write_png;

use crate::args::{Colour, LookArgs, OutlineBy};
use crate::common::{csv_field, depth, load, region};

#[derive(clap::Args)]
pub(crate) struct SliceArgs {
    /// The geometry: a .gdml file or a .talaia.json export.
    input: PathBuf,
    /// The plane: x=…, y=… or z=… (mm).
    #[arg(long, allow_hyphen_values = true)]
    plane: String,
    /// Box to show, x0,y0,z0,x1,y1,z1 in mm (default: the world's box).
    #[arg(long, allow_hyphen_values = true)]
    region: Option<String>,
    /// Image width in pixels (the height keeps pixels square).
    #[arg(long, default_value_t = 1000)]
    px: usize,
    /// What the colours show.
    #[arg(long, value_enum, default_value = "volume")]
    colour: Colour,
    #[command(flatten)]
    look: LookArgs,
    /// No lines along boundaries.
    #[arg(help_heading = "Outlines", long)]
    no_outline: bool,
    /// Which boundaries the lines are along: between placed volumes, or between
    /// materials.
    #[arg(
        help_heading = "Outlines",
        long,
        value_enum,
        default_value = "volume",
        conflicts_with = "no_outline"
    )]
    outline_by: OutlineBy,
    /// Stop at this level of the hierarchy (0: the world's daughters), as ROOT's
    /// SetVisLevel: what lies below a volume at that level is not shown.
    #[arg(long)]
    level: Option<u32>,
    /// Also write the label of every pixel as CSV.
    #[arg(long)]
    labels: Option<PathBuf>,
    /// The PNG image to write.
    #[arg(short, long)]
    output: PathBuf,
}

impl SliceArgs {
    pub(crate) fn run(self, open: &crate::common::Open) -> Result<u8, String> {
        let (axis, at) = parse_plane(&self.plane)?;
        if self.px == 0 {
            return Err("--px: at least 1".into());
        }
        let l = load(&self.input, open)?;
        let g = &l.geometry;
        // Bad looks fail before any tracing.
        let looks = self.look.looks(g)?;
        let s = Slice::axis(axis, at, &region(g, &self.region)?, self.px);
        let t = Instant::now();
        let tr = g.slice_to(&s, depth(self.level))?;
        let ids = s.pixels(&tr);
        eprintln!(
            "sliced {}×{} in {:.0} ms",
            s.nx,
            s.ny,
            1e3 * t.elapsed().as_secs_f64()
        );
        let paint = Paint::new(g, self.colour.into()).with_looks(&looks);
        let outline = (!self.no_outline).then_some(self.outline_by.into());
        let img = colours::slice_rgb(&paint, &s, &tr.labels, &ids, outline);
        write_png(&self.output, s.nx, s.ny, &img)?;
        let problems = ids
            .iter()
            .filter(|&&id| colours::is_problem(&tr.labels[id as usize]))
            .count();
        if problems > 0 {
            eprintln!(
                "{problems} pixels show problems (overlaps, unsupported solids, nesting too \
                 deep): striped magenta"
            );
        }
        if let Some(f) = &self.labels {
            let text: Vec<String> = tr.labels.iter().map(|l| describe(g, l)).collect();
            let mut out = String::from("i,j,x,y,z,label\n");
            for j in 0..s.ny {
                for i in 0..s.nx {
                    let p = s.pixel_centre(i, j);
                    out += &format!(
                        "{i},{j},{},{},{},{}\n",
                        p[0],
                        p[1],
                        p[2],
                        csv_field(&text[ids[j * s.nx + i] as usize])
                    );
                }
            }
            std::fs::write(f, out).map_err(|e| format!("{}: {e}", f.display()))?;
        }
        eprintln!("wrote {}", self.output.display());
        Ok(0)
    }
}

fn parse_plane(s: &str) -> Result<(Axis, f64), String> {
    let (a, v) = s
        .split_once('=')
        .ok_or_else(|| format!("--plane: expected x=…, y=… or z=…, got `{s}`"))?;
    let axis = match a.trim().to_ascii_lowercase().as_str() {
        "x" => Axis::X,
        "y" => Axis::Y,
        "z" => Axis::Z,
        _ => return Err(format!("--plane: unknown axis `{a}`")),
    };
    let at = v
        .trim()
        .parse()
        .map_err(|_| format!("--plane: bad position `{v}`"))?;
    Ok((axis, at))
}
