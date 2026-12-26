//! `render`: a 3D view, the first visible volume along each pixel's ray, shaded flat
//! (design.md, section 12, milestone 5). On the CPU, exact, by default; with
//! `--backend gpu` (or `auto`) on the GPU, fast and approximate (section 7.2). After
//! llevant's `render`.

use std::path::PathBuf;
use std::time::Instant;

use talaia::hit::Visibility;
use talaia::vec3::{norm, scale};
use talaia::{Aabb, Camera, Clip, Cutaway, Geometry};
use talaia_render::colours::Paint;
use talaia_render::png::write_png;
use talaia_render::render::{problem_pixels, render_rgb};
use talaia_scene::Rule;
use talaia_scene::bounds::for_each_placed;
use talaia_scene::rule::Matcher;

use crate::args::{Colour, LookArgs};
use crate::common::{fmt_point, load, numbers, region, vec3};

/// `render --from` when it is not given (llevant's).
const DEFAULT_FROM: [f64; 3] = [-0.6, -0.7, 0.4];

#[derive(clap::Args)]
pub(crate) struct RenderArgs {
    /// The geometry: a .gdml file or a .talaia.json export.
    input: PathBuf,
    /// Eye position x,y,z in mm (with --target; default: fit the region).
    #[arg(
        help_heading = "Camera",
        long,
        allow_hyphen_values = true,
        requires = "target"
    )]
    eye: Option<String>,
    /// The point looked at, x,y,z in mm (with --eye).
    #[arg(help_heading = "Camera", long, allow_hyphen_values = true)]
    target: Option<String>,
    /// Direction from the region's centre towards the eye, when fitting (default
    /// -0.6,-0.7,0.4).
    #[arg(help_heading = "Camera", long, allow_hyphen_values = true)]
    from: Option<String>,
    /// Box to frame, x0,y0,z0,x1,y1,z1 in mm (default: around what --isolate selects,
    /// or the world's daughters).
    #[arg(help_heading = "Camera", long, allow_hyphen_values = true)]
    region: Option<String>,
    /// Image size WxH in pixels.
    #[arg(help_heading = "Camera", long, default_value = "1000x1000")]
    size: String,
    /// Vertical field of view in degrees (with --eye).
    #[arg(help_heading = "Camera", long, default_value_t = 30.0)]
    fov: f64,
    /// See it straight on: an orthographic view this many mm high.
    #[arg(help_heading = "Camera", long)]
    ortho: Option<f64>,
    /// The image's up direction x,y,z (with --eye; default z, or y when looking along z).
    #[arg(help_heading = "Camera", long, allow_hyphen_values = true)]
    up: Option<String>,
    /// Cut away the half-space in front of a plane: px,py,pz,nx,ny,nz (mm; the normal
    /// points into the part removed). May be repeated.
    #[arg(help_heading = "Cuts", long, allow_hyphen_values = true)]
    clip: Vec<String>,
    /// Cut away a wedge about an axis: px,py,pz,ax,ay,az,from,to (the axis through p
    /// along a; angles in degrees, right-handed about the axis, from x, or from y for an
    /// axis along x). May be repeated.
    #[arg(help_heading = "Cuts", long, allow_hyphen_values = true)]
    wedge: Vec<String>,
    /// Keep only what is inside a box: x0,y0,z0,x1,y1,z1.
    #[arg(help_heading = "Cuts", long = "box", allow_hyphen_values = true)]
    keep_box: Option<String>,
    /// Cut away what is inside a box: x0,y0,z0,x1,y1,z1. May be repeated.
    #[arg(help_heading = "Cuts", long, allow_hyphen_values = true)]
    remove_box: Vec<String>,
    /// Hide the instances a rule selects (`lv "ECAL*"`, `mat G4_Fe`; `in lv X` hides X
    /// and everything inside it; design.md, section 8.1). Their daughters stay unless
    /// the rule selects them too. May be repeated.
    #[arg(help_heading = "Hiding", long)]
    hide: Vec<String>,
    /// Draw matching volumes as semi-transparent ghost shells over what lies behind
    /// them (`lv "CRYO*"`, `mat G4_Al`). May be repeated.
    #[arg(help_heading = "Hiding", long)]
    ghost: Vec<String>,
    /// Show only the instances a rule selects and what they hold; only their overlaps
    /// are drawn. The view is framed on them (`talaia bbox` gives the box).
    #[arg(help_heading = "Hiding", long)]
    isolate: Option<String>,
    /// Draw air and vacuum too (see-through by default: under 0.01 g/cm3, or NIST gases).
    #[arg(help_heading = "Hiding", long)]
    show_air: bool,
    /// Stop at this level of the hierarchy (0: the world's daughters), as ROOT's
    /// SetVisLevel: a volume at that level is drawn solid, nothing below it.
    #[arg(help_heading = "Hiding", long)]
    level: Option<u32>,
    /// What the colours show.
    #[arg(long, value_enum, default_value = "volume")]
    colour: Colour,
    /// Where to trace: on the CPU, exact (the default); on the GPU, fast and
    /// approximate (f32; overlaps not detected, the first placement drawn); auto: the
    /// GPU on a hardware adapter, else the CPU (design.md, section 7.2).
    #[arg(long, value_enum, default_value = "cpu")]
    backend: Backend,
    #[command(flatten)]
    look: LookArgs,
    /// The PNG image to write.
    #[arg(short, long)]
    output: PathBuf,
}

/// Where `render` traces.
#[derive(Clone, Copy, Debug, PartialEq, Eq, clap::ValueEnum)]
pub(crate) enum Backend {
    Cpu,
    Gpu,
    Auto,
}

/// The view's first hits on the GPU: `Ok(None)` when `auto` should trace on the CPU
/// instead (said why on stderr), an error when `--backend gpu` cannot.
fn gpu_hits(
    g: &Geometry,
    cam: &Camera,
    vis: &Visibility<'_>,
    rules: &talaia_gpu::InstanceRules<'_>,
    backend: Backend,
) -> Result<Option<talaia::Hits>, String> {
    let auto = backend == Backend::Auto;
    let fallback = |why: String| -> Result<Option<talaia::Hits>, String> {
        if auto {
            eprintln!("tracing on the CPU: {why}");
            Ok(None)
        } else {
            Err(format!("--backend gpu: {why}"))
        }
    };
    let gpu = match talaia_gpu::Gpu::new() {
        Ok(gpu) => gpu,
        Err(e) => return fallback(e.to_string()),
    };
    if auto && gpu.info.device_type == wgpu::DeviceType::Cpu {
        return fallback(format!("{} is a software adapter", gpu.info.name));
    }
    let e = g.export();
    let gvis = match talaia_gpu::GpuVisibility::with_rules(g, &e, vis, rules) {
        Ok(v) => v,
        Err(talaia_gpu::Unsupported(why)) => return fallback(why),
    };
    let t = Instant::now();
    let gg = match talaia_gpu::GpuGeometry::new(&gpu, &e) {
        Ok(gg) => gg,
        Err(err) => return fallback(err.to_string()),
    };
    let upload = t.elapsed().as_secs_f64();
    gg.set_visibility(&gpu, &e, &gvis)
        .map_err(|e| e.to_string())?;
    let frame = match gg.render(&gpu, cam) {
        Ok(f) => f,
        Err(err) => return fallback(err.to_string()),
    };
    let gave_up = frame
        .hits
        .iter()
        .filter(|h| h.status == talaia_gpu::Status::Steps)
        .count();
    eprintln!(
        "traced on the GPU, {} ({:?}): upload and shader {:.2} s (the driver caches the \
         shader after its first compile), frame {:.3} s",
        gpu.info.name, gpu.info.backend, upload, frame.gpu_seconds
    );
    if gave_up > 0 {
        eprintln!("{gave_up} rays gave up (too many steps): drawn as problems");
    }
    Ok(Some(gg.to_hits_with_ghosts(&frame.hits, frame.ghosts)))
}

fn parse_rule(text: &str, what: &str, g: &Geometry) -> Result<Matcher, String> {
    let rule: Rule = text.parse().map_err(|e| format!("{what} `{text}`: {e}"))?;
    rule.compile(g).map_err(|e| format!("{what} `{rule}`: {e}"))
}

fn parse_box(s: &str, what: &str) -> Result<Aabb, String> {
    let v = numbers(s, 6, what)?;
    let b = Aabb {
        lo: [v[0], v[1], v[2]],
        hi: [v[3], v[4], v[5]],
    };
    if (0..3).any(|i| !(b.lo[i] < b.hi[i])) {
        return Err(format!("{what}: empty box `{s}`"));
    }
    Ok(b)
}

fn parse_size(s: &str) -> Result<(usize, usize), String> {
    let (w, h) = s
        .split_once(['x', 'X'])
        .ok_or_else(|| format!("--size: expected WxH, got `{s}`"))?;
    let p = |x: &str| x.trim().parse::<usize>().ok().filter(|&n| n > 0);
    match (p(w), p(h)) {
        (Some(w), Some(h)) => Ok((w, h)),
        _ => Err(format!("--size: expected WxH, got `{s}`")),
    }
}

impl RenderArgs {
    pub(crate) fn run(self, open: &crate::common::Open) -> Result<u8, String> {
        let (width, height) = parse_size(&self.size)?;
        let l = load(&self.input, open)?;
        let g = &l.geometry;
        // Bad looks fail before any tracing.
        let looks = self.look.looks(g)?;
        let hide: Vec<Matcher> = self
            .hide
            .iter()
            .map(|r| parse_rule(r, "--hide", g))
            .collect::<Result<_, _>>()?;
        let ghost: Vec<Matcher> = self
            .ghost
            .iter()
            .map(|r| parse_rule(r, "--ghost", g))
            .collect::<Result<_, _>>()?;
        // Isolating keeps what the rule selects and everything inside it.
        let isolate = match &self.isolate {
            Some(r) => {
                let rule: Rule = r.parse().map_err(|e| format!("--isolate `{r}`: {e}"))?;
                let m = rule
                    .clone()
                    .compile(g)
                    .map_err(|e| format!("--isolate `{rule}`: {e}"))?;
                let inside = Rule::Inside(Box::new(rule))
                    .compile(g)
                    .map_err(|e| format!("--isolate: {e}"))?;
                Some((m, inside))
            }
            None => None,
        };
        // The box framed.
        let framed = match (&self.region, &isolate) {
            (Some(_), _) => region(g, &self.region)?,
            (None, Some((m, _))) => {
                let mut b = Aabb::EMPTY;
                let mut n = 0usize;
                for_each_placed(g, m, |_, _, _, placed| {
                    b = b.union(&placed.global);
                    n += 1;
                });
                if b.is_empty() || !b.is_finite() {
                    return Err("--isolate selects nothing that has a box".into());
                }
                eprintln!(
                    "framed {n} instances isolated: {} .. {} mm",
                    fmt_point(b.lo),
                    fmt_point(b.hi)
                );
                b
            }
            (None, None) => match talaia_scene::contents_box(g) {
                Some(b) => b,
                None => region(g, &None)?,
            },
        };
        let mut cam = match (&self.eye, &self.target) {
            (Some(e), Some(t)) => {
                let (eye, target) = (vec3(e, "--eye")?, vec3(t, "--target")?);
                let d = talaia::vec3::sub(target, eye);
                let up = match &self.up {
                    Some(u) => vec3(u, "--up")?,
                    None if d[2].abs() > 0.99 * norm(d) => [0.0, 1.0, 0.0],
                    None => [0.0, 0.0, 1.0],
                };
                // Far enough to cross the framed box from the eye.
                let reach = norm(talaia::vec3::sub(framed.center(), eye))
                    + norm(talaia::vec3::sub(framed.hi, framed.lo));
                Camera {
                    eye,
                    target,
                    up,
                    fov_deg: self.fov,
                    width,
                    height,
                    reach,
                    cut: Cutaway::none(),
                    ortho: None,
                }
            }
            _ => {
                let from = match &self.from {
                    Some(f) => vec3(f, "--from")?,
                    None => DEFAULT_FROM,
                };
                if norm(from) == 0.0 {
                    return Err("--from: a zero direction".into());
                }
                Camera::fit(&framed, scale(from, -1.0), width, height)
            }
        };
        cam.ortho = self.ortho;
        let mut cut = Cutaway::none();
        for c in &self.clip {
            let v = numbers(c, 6, "--clip")?;
            cut = cut.union(Cutaway::plane(Clip {
                point: [v[0], v[1], v[2]],
                normal: [v[3], v[4], v[5]],
            }));
        }
        for w in &self.wedge {
            let v = numbers(w, 8, "--wedge")?;
            let axis = [v[3], v[4], v[5]];
            let zero = if axis[0].abs() > 0.9 * norm(axis) {
                [0.0, 1.0, 0.0]
            } else {
                [1.0, 0.0, 0.0]
            };
            cut = cut.union(Cutaway::wedge([v[0], v[1], v[2]], axis, zero, v[6], v[7]));
        }
        if let Some(b) = &self.keep_box {
            cut = cut.union(Cutaway::keep_box(&parse_box(b, "--box")?));
        }
        for b in &self.remove_box {
            cut = cut.union(Cutaway::remove_box(&parse_box(b, "--remove-box")?));
        }
        cam.cut = cut;
        cam.check().map_err(|e| format!("camera: {e}"))?;

        let drawn = |path: &[u32]| {
            !hide.iter().any(|m| m.selects_path(g, path))
                && isolate
                    .as_ref()
                    .is_none_or(|(_, inside)| inside.selects_path(g, path))
        };
        let problems_of = |path: &[u32]| {
            isolate
                .as_ref()
                .is_none_or(|(_, inside)| inside.selects_path(g, path))
        };
        let mut vis = if self.show_air {
            Visibility::all(g)
        } else {
            Visibility::solid(g)
        };
        if !ghost.is_empty() {
            let mut flags = vec![false; g.volumes.len()];
            for m in &ghost {
                for (dst, src) in flags.iter_mut().zip(m.matching_volumes(g)) {
                    *dst |= src;
                }
            }
            flags[g.world as usize] = false;
            if flags.iter().any(|&b| b) {
                vis.ghosts = flags;
            }
        }
        vis.level = self.level;
        if !hide.is_empty() || isolate.is_some() {
            vis.instances = Some(&drawn);
        }
        if isolate.is_some() {
            vis.problems_of = Some(&problems_of);
        }
        let t = Instant::now();
        let rules = talaia_gpu::InstanceRules {
            hide: &hide,
            only: isolate.as_ref().map(|(_, inside)| inside),
        };
        let on_gpu = match self.backend {
            Backend::Cpu => None,
            b => gpu_hits(g, &cam, &vis, &rules, b)?,
        };
        let hits = match on_gpu {
            Some(h) => {
                eprintln!(
                    "rendered {width}×{height} in {:.2} s on the GPU",
                    t.elapsed().as_secs_f64()
                );
                h
            }
            None => {
                let t = Instant::now();
                let hits = g.render(&cam, &vis)?;
                let secs = t.elapsed().as_secs_f64();
                let rays = width * height;
                eprintln!(
                    "rendered {width}×{height} in {:.2} s ({:.2e} rays/s, {} threads)",
                    secs,
                    rays as f64 / secs,
                    rayon::current_num_threads()
                );
                hits
            }
        };
        let paint = Paint::new(g, self.colour.into()).with_looks(&looks);
        let img = render_rgb(&paint, &hits, &cam);
        write_png(&self.output, width, height, &img)?;
        let problems = problem_pixels(&hits);
        if problems > 0 {
            eprintln!(
                "{problems} pixels show problems (overlaps, unsupported solids, nesting too \
                 deep): striped magenta; `talaia check` lists them"
            );
        }
        eprintln!("wrote {}", self.output.display());
        Ok(0)
    }
}
