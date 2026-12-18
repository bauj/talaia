//! `talaia`: queries and images of GDML and ROOT geometries from the command line
//! (design.md, section 7.3), after llevant's command. The queries come from the `talaia`
//! engine, images from `talaia-render`; this crate parses arguments, formats tables and
//! writes files: a module per command (or pair of commands), with the arguments they
//! share in `args` and the helpers in `common`; `json` builds the shapes every JSON
//! output shares (a label, a box).

mod args;
mod bbox;
mod check;
mod common;
mod info;
mod json;
mod locate;
mod materials;
mod render;
mod slice;
#[cfg(feature = "viewer")]
mod view;

use clap::{Parser, Subcommand};

use args::{Format, RootMaterials};

#[derive(Parser)]
#[command(
    name = "talaia",
    version,
    about = "Exact queries and images of GDML and ROOT geometries"
)]
struct Cli {
    /// Worker threads (default: all cores).
    #[arg(long, global = true)]
    threads: Option<usize>,
    /// Open one logical volume as the geometry, in its own frame, with everything it
    /// holds (a name as written, or without ROOT's 0x… suffix).
    #[arg(long, global = true)]
    volume: Option<String>,
    /// For ROOT inputs, name materials from TGeoMaterial (`material`) or TGeoMedium
    /// (`medium`, keeping the underlying material's density and composition).
    #[arg(long, global = true)]
    root_materials: Option<RootMaterials>,
    #[command(subcommand)]
    cmd: Cmd,
}

#[derive(Subcommand)]
enum Cmd {
    /// Geometry summary: sizes, depth, extent, unsupported solids, the readers' notices.
    Info(info::InfoArgs),
    /// Boxes of the instances a rule selects, and the box around them all.
    Bbox(bbox::BboxArgs),
    /// Where points are: the path of placements, volume and material.
    Locate(locate::LocateArgs),
    /// Segments of lines: where each is in each volume.
    Trace(locate::TraceArgs),
    /// Image of a plane through the geometry (exact boundaries along rows).
    Slice(slice::SliceArgs),
    /// 3D view: the first visible volume along each pixel's ray, shaded (CPU, exact).
    Render(Box<render::RenderArgs>),
    /// What each material looks like in realistic colours, and why: its composition and
    /// the parts it is read as.
    Materials(materials::MaterialsArgs),
    /// Overlaps and protrusions, each logical volume once, exact along lines. Exits
    /// with 1 when it finds any.
    Check(check::CheckArgs),
    /// Interactive viewer window (built with `--features viewer`).
    #[cfg(feature = "viewer")]
    View(view::ViewArgs),
}

/// Runs the command line `args` (the first is the program name) and returns the exit
/// status: 0; 1 when the answer is "no" (`check` found a problem, `bbox` nothing); 2 for errors (bad arguments included), which with JSON output are also
/// `{"error": "..."}` on stdout.
pub fn run_cli<I, T>(args: I) -> u8
where
    I: IntoIterator<Item = T>,
    T: Into<std::ffi::OsString> + Clone,
{
    let cli = match Cli::try_parse_from(args) {
        Ok(c) => c,
        Err(e) => {
            let _ = e.print();
            return e.exit_code() as u8;
        }
    };
    let cmd = cli.cmd;
    let json = cmd.json();
    let root_materials_opt = cli.root_materials.map(Into::into);
    let open = common::Open {
        volume: cli.volume,
        root_materials: root_materials_opt.unwrap_or_default(),
    };
    // A pool for this run only, so every call in one process gets the threads it asks
    // for.
    let result = match cli.threads {
        Some(n) => rayon::ThreadPoolBuilder::new()
            .num_threads(n)
            .build()
            .map_err(|e| format!("--threads: {e}"))
            .and_then(|pool| pool.install(move || run(cmd, &open, root_materials_opt))),
        None => run(cmd, &open, root_materials_opt),
    };
    match result {
        Ok(code) => code,
        Err(e) => {
            eprintln!("talaia: {e}");
            // A reader of JSON on stdout gets the error there too.
            if json {
                println!("{}", serde_json::json!({ "error": e }));
            }
            2
        }
    }
}

impl Cmd {
    /// Whether the output asked for is JSON.
    fn json(&self) -> bool {
        let f = match self {
            Cmd::Info(a) => a.format,
            Cmd::Bbox(a) => a.format,
            Cmd::Locate(a) => a.format,
            Cmd::Trace(a) => a.format,
            Cmd::Check(a) => a.format,
            Cmd::Materials(a) => a.format,
            Cmd::Slice(_) | Cmd::Render(_) => return false,
            #[cfg(feature = "viewer")]
            Cmd::View(_) => return false,
        };
        f == Format::Json
    }
}

fn run(
    cmd: Cmd,
    open: &common::Open,
    #[cfg_attr(not(feature = "viewer"), allow(unused_variables))]
    root_materials_opt: Option<talaia_scene::open::MaterialSource>,
) -> Result<u8, String> {
    match cmd {
        Cmd::Info(a) => a.run(open),
        Cmd::Bbox(a) => a.run(open),
        Cmd::Locate(a) => a.run(open),
        Cmd::Trace(a) => a.run(open),
        Cmd::Slice(a) => a.run(open),
        Cmd::Render(a) => a.run(open),
        Cmd::Check(a) => a.run(open),
        Cmd::Materials(a) => a.run(open),
        #[cfg(feature = "viewer")]
        Cmd::View(a) => a.run(root_materials_opt),
    }
}
