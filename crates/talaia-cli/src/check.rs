//! `check`: overlaps and protrusions, each logical volume once (design.md, section 7;
//! pass 1, exact along lines).

use std::collections::BTreeSet;
use std::path::PathBuf;
use std::time::Instant;

use talaia::check::{CheckOptions, Pass, Problem, ProblemKind, REPORT_DEPTH};
use talaia::{Geometry, Vec3};
use talaia_scene::Rule;
use talaia_scene::bounds::for_each_instance;
use serde_json::{Value, json};

use crate::args::Format;
use crate::common::{Open, csv_field, load};
use crate::json;

#[derive(clap::Args)]
pub(crate) struct CheckArgs {
    /// The geometry: a .gdml file or a .talaia.json export.
    input: PathBuf,
    /// Line spacing in mm: as many lines as three axis-parallel families this far apart,
    /// over each volume's daughters.
    #[arg(long)]
    h: f64,
    /// Independent lattices of parallel lines, each in a random direction.
    #[arg(long, default_value_t = talaia::lattice::DEFAULT_PROBES)]
    probes: usize,
    /// Draws the lattices: the same seed gives the same lines.
    #[arg(long, default_value_t = 1)]
    seed: u64,
    /// Problems thinner than this (mm) are counted, not reported.
    #[arg(long, default_value_t = REPORT_DEPTH)]
    depth_min: f64,
    /// Protrusions of MANY daughters count as problems (exit status 1); without it they
    /// are listed apart, as `many-protrusion`, and only counted (TGeoChecker does not
    /// check MANY nodes for extrusion).
    #[arg(long)]
    many: bool,
    /// Pass 1 alone: no edges, no finer lines around what they find.
    #[arg(long)]
    no_edges: bool,
    /// With the edges: also measure each reach from the stretches of edge found, report
    /// what no finer line meets (`edges-alone`: reach measured, depth and volume not),
    /// and report a problem when its depth or its reach is at least --depth-min.
    #[arg(long, conflicts_with = "no_edges")]
    edge_reach: bool,
    /// Only the volumes of the instances a rule selects (`lv "ECAL*"`, `in path
    /// /World/ITS`; design.md, section 8.1).
    #[arg(long)]
    select: Option<String>,
    /// Output: a text table, CSV, or JSON (design.md, section 7.3).
    #[arg(long, value_enum, default_value = "text")]
    pub(crate) format: Format,
}

/// A chain of placements below a volume: `A_1[0]/B_2[3]`.
fn chain_text(g: &Geometry, chain: &[u32]) -> String {
    chain
        .iter()
        .map(|&p| {
            let pl = &g.placements[p as usize];
            format!("{}[{}]", pl.name, pl.copy_number)
        })
        .collect::<Vec<_>>()
        .join("/")
}

fn kind_name(p: &Problem) -> &'static str {
    match p.kind {
        ProblemKind::Overlap { .. } => "overlap",
        ProblemKind::Protrusion { .. } if p.many => "many-protrusion",
        ProblemKind::Protrusion { .. } => "protrusion",
    }
}

fn fmt3(p: Vec3) -> String {
    format!("({:.4}, {:.4}, {:.4})", p[0], p[1], p[2])
}

impl CheckArgs {
    pub(crate) fn run(self, open: &Open) -> Result<u8, String> {
        let l = load(&self.input, open)?;
        let g = &l.geometry;
        let volumes: Option<Vec<u32>> = match &self.select {
            None => None,
            Some(s) => {
                let rule: Rule = s.parse().map_err(|e| format!("--select `{s}`: {e}"))?;
                let m = rule
                    .compile(g)
                    .map_err(|e| format!("--select `{rule}`: {e}"))?;
                let mut set = BTreeSet::new();
                for_each_instance(g, &m, |_, v, _| {
                    set.insert(v);
                });
                if set.is_empty() {
                    return Err(format!("--select `{rule}` selects no instance"));
                }
                Some(set.into_iter().collect())
            }
        };
        let opts = CheckOptions {
            h: self.h,
            probes: self.probes,
            seed: self.seed,
            min_depth: self.depth_min,
            brute: false,
            edges: !self.no_edges,
            edge_reach: self.edge_reach,
        };
        let t = Instant::now();
        let r = g.check(volumes.as_deref(), &opts)?;
        eprintln!(
            "checked {} volumes: {} lines over their daughters, {} pieces traced, in {:.2} s \
             (h = {} mm, {} probes)",
            r.checked,
            r.lines,
            r.pieces,
            t.elapsed().as_secs_f64(),
            self.h,
            self.probes
        );
        eprintln!(
            "passes: lines {:.2} s; edges {:.2} s ({} segments traced, {} seeds); finer lines \
             {:.2} s ({} lines), {} seeds met by no finer line",
            r.seconds[0],
            r.seconds[1],
            r.edge_segments,
            r.seeds,
            r.seconds[2],
            r.seed_lines,
            r.unmet.len()
                + r.problems
                    .iter()
                    .chain(&r.many)
                    .chain(&r.below)
                    .filter(|p| p.found_by == Pass::EdgesAlone)
                    .count()
        );
        if !r.unsupported.is_empty() {
            let names: Vec<&str> = r
                .unsupported
                .iter()
                .take(10)
                .map(|&v| g.volumes[v as usize].name.as_str())
                .collect();
            eprintln!(
                "{} volumes hold unsupported solids, left undecided where they decide: {}{}",
                r.unsupported.len(),
                names.join(" "),
                if r.unsupported.len() > 10 { " …" } else { "" }
            );
        }
        let world = |p: &Problem| p.world.clone();
        let listed: Vec<&Problem> = r.problems.iter().chain(&r.many).collect();
        match self.format {
            Format::Text => {
                println!(
                    "{} problems at least {} mm {}, and {} protrusions of MANY daughters \
                     ({}); {} {}, not listed (--depth-min 0 lists them)",
                    r.problems.len(),
                    self.depth_min,
                    if self.edge_reach {
                        "thick or reaching"
                    } else {
                        "thick"
                    },
                    r.many.len(),
                    if self.many {
                        "counted as problems"
                    } else {
                        "listed last, not counted as problems: --many counts them"
                    },
                    r.below.len(),
                    if self.edge_reach { "less" } else { "thinner" },
                );
                for p in &listed {
                    let who = p
                        .chains
                        .iter()
                        .map(|c| chain_text(g, c))
                        .collect::<Vec<_>>()
                        .join(" with ");
                    println!(
                        "{:<15} {}: {who} (by {})",
                        kind_name(p),
                        g.volumes[p.volume as usize].name,
                        p.found_by.name()
                    );
                    if p.found_by == Pass::EdgesAlone {
                        print!(
                            "                reaching {:.4} mm (no finer line met it: thickness \
                             and volume not measured), {} instances, at {}",
                            p.reach,
                            p.instances,
                            fmt3(p.point)
                        );
                    } else {
                        print!(
                            "                {:.4} mm thick, reaching {:.4} mm, {:.4e} ± {:.1e} \
                             mm3, {} instances, at {}",
                            p.depth,
                            p.reach,
                            p.estimate,
                            p.sigma,
                            p.instances,
                            fmt3(p.point)
                        );
                    }
                    match world(p) {
                        Some((path, w)) => println!(" = {} in {}", fmt3(w), g.path_text(&path)),
                        None => println!(),
                    }
                }
            }
            Format::Csv => {
                println!(
                    "kind,found_by,volume,daughters,depth,reach,measured,volume_mm3,sigma,segments,instances,\
                     x,y,z,world_path,world_x,world_y,world_z,x0,y0,z0,x1,y1,z1,edge_reach"
                );
                for p in &listed {
                    let who = p
                        .chains
                        .iter()
                        .map(|c| chain_text(g, c))
                        .collect::<Vec<_>>()
                        .join(" ");
                    let (wp, w) = match world(p) {
                        Some((path, w)) => (g.path_text(&path), w.map(|x| x.to_string())),
                        None => (String::new(), [(); 3].map(|_| String::new())),
                    };
                    println!(
                        "{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{}",
                        kind_name(p),
                        p.found_by.name(),
                        csv_field(&g.volumes[p.volume as usize].name),
                        csv_field(&who),
                        p.depth,
                        p.reach,
                        p.measured,
                        p.estimate,
                        p.sigma,
                        p.segments,
                        p.instances,
                        p.point[0],
                        p.point[1],
                        p.point[2],
                        csv_field(&wp),
                        w[0],
                        w[1],
                        w[2],
                        p.bbox.lo[0],
                        p.bbox.lo[1],
                        p.bbox.lo[2],
                        p.bbox.hi[0],
                        p.bbox.hi[1],
                        p.bbox.hi[2],
                        p.edge_reach
                    );
                }
            }
            Format::Json => {
                let row = |p: &Problem| -> Value {
                    let w = world(p);
                    let alone = p.found_by == Pass::EdgesAlone;
                    let unless = |x: f64| if alone { Value::Null } else { json!(x) };
                    json!({
                        "kind": kind_name(p),
                        "found_by": p.found_by.name(),
                        "volume": g.volumes[p.volume as usize].name,
                        "volumes": p.volumes.iter().map(|&v| &g.volumes[v as usize].name).collect::<Vec<_>>(),
                        "daughters": p.chains.iter().map(|c| chain_text(g, c)).collect::<Vec<_>>(),
                        "many": p.chains.iter().map(|c| c.iter().any(|&q| g.placements[q as usize].many)).collect::<Vec<_>>(),
                        "depth": unless(p.depth),
                        "reach": p.reach,
                        "edge_reach": p.edge_reach,
                        "measured": p.measured,
                        "volume_mm3": unless(p.estimate),
                        "sigma": unless(p.sigma),
                        "segments": p.segments,
                        "instances": p.instances,
                        "point": p.point,
                        "world": w.as_ref().map_or(Value::Null, |(path, x)| json!({
                            "path": g.path_text(path),
                            "point": x,
                        })),
                        "box": json::bbox(&p.bbox),
                    })
                };
                let v = json!({
                    "h": self.h,
                    "probes": self.probes,
                    "seed": self.seed,
                    "depth_min": self.depth_min,
                    "checked": r.checked,
                    "problems": r.problems.iter().map(row).collect::<Vec<_>>(),
                    "many": r.many.iter().map(row).collect::<Vec<_>>(),
                    "below": r.below.len(),
                    "edges": !self.no_edges,
                    "edge_reach": self.edge_reach,
                    "unmet": r.unmet.iter().map(|u| json!({
                        "kind": match u.kind {
                            ProblemKind::Overlap { .. } => "overlap",
                            ProblemKind::Protrusion { .. } if u.many => "many-protrusion",
                            ProblemKind::Protrusion { .. } => "protrusion",
                        },
                        "volume": g.volumes[u.volume as usize].name,
                        "daughters": u.chains.iter().map(|c| chain_text(g, c)).collect::<Vec<_>>(),
                        "point": u.point,
                        "length": u.length,
                    })).collect::<Vec<_>>(),
                    "unsupported": r.unsupported.iter().map(|&v| &g.volumes[v as usize].name).collect::<Vec<_>>(),
                });
                println!("{}", serde_json::to_string_pretty(&v).expect("json"));
            }
        }
        let found = !r.problems.is_empty() || (self.many && !r.many.is_empty());
        Ok(if found { 1 } else { 0 })
    }
}
