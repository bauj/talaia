//! Views of a geometry, after llevant's `view.rs`: 2D slices, one [`Geometry::trace`]
//! line per image row, so boundaries are exact along rows (design.md, section 7).
//! Colours and image files are left to the caller (`talaia-render`).
//!
//! Also what frames a view and describes what it shows: [`Geometry::bounds`],
//! [`Geometry::instances`], [`Geometry::depth`] and [`describe`].

use crate::bbox::Aabb;
use crate::geometry::{Geometry, VolumeKind};
use crate::reference::{Depth, Label, Status};
use crate::trace::{Line, Tracing};
use crate::vec3::{Vec3, add, cross, dot, norm, scale, sub};

mod camera;
pub use camera::{Camera, Clip, Cutaway, Kept};

/// A coordinate axis.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Axis {
    X,
    Y,
    Z,
}

impl Axis {
    /// 0, 1 or 2.
    pub fn index(self) -> usize {
        self as usize
    }
}

/// A rectangle of a plane, sampled by `nx × ny` pixels: points `origin + a·u + b·v` for
/// `a` in `[0, width]`, `b` in `[0, height]` (mm). `u` and `v` are orthogonal unit
/// vectors. Pixel rows run along `u`; row 0 is at the top (largest `b`).
#[derive(Clone, Debug, PartialEq)]
pub struct Slice {
    pub origin: Vec3,
    pub u: Vec3,
    pub v: Vec3,
    pub width: f64,
    pub height: f64,
    pub nx: usize,
    pub ny: usize,
}

impl Slice {
    /// The plane `x = at`, `y = at` or `z = at` across `region`, `nx` pixels wide and as
    /// many rows as keep pixels square. The image axes are (y, z) for `x = at`, (x, z)
    /// for `y = at` and (x, y) for `z = at`, as in ROOT's and MCNP's plots.
    pub fn axis(axis: Axis, at: f64, region: &Aabb, nx: usize) -> Slice {
        let (a, b) = match axis {
            Axis::X => (1, 2),
            Axis::Y => (0, 2),
            Axis::Z => (0, 1),
        };
        let axis = axis.index();
        let mut origin = [0.0; 3];
        origin[axis] = at;
        origin[a] = region.lo[a];
        origin[b] = region.lo[b];
        let mut u = [0.0; 3];
        u[a] = 1.0;
        let mut v = [0.0; 3];
        v[b] = 1.0;
        let width = region.hi[a] - region.lo[a];
        let height = region.hi[b] - region.lo[b];
        Slice {
            origin,
            u,
            v,
            width,
            height,
            nx,
            ny: rows_for(nx, width, height),
        }
    }

    /// A `width × height` rectangle of any plane, centred on `centre`, its rows along
    /// `u` and its columns up along `v` (made orthogonal to `u` and unit), `nx` pixels
    /// wide and as many rows as keep pixels square. `None` if `u` and `v` do not span a
    /// plane.
    pub fn plane(
        centre: Vec3,
        u: Vec3,
        v: Vec3,
        width: f64,
        height: f64,
        nx: usize,
    ) -> Option<Slice> {
        let u = normalized(u)?;
        let v = normalized(sub(v, scale(u, dot(v, u))))?;
        let origin = sub(centre, add(scale(u, 0.5 * width), scale(v, 0.5 * height)));
        Some(Slice {
            origin,
            u,
            v,
            width,
            height,
            nx,
            ny: rows_for(nx, width, height),
        })
    }

    /// The plane through the axis through `point` along `axis`, at angle `phi` (degrees,
    /// right-handed about the axis, from `zero` projected normal to it): rows along the
    /// radius at `phi`, columns up the axis, centred on `point`. `None` if `zero` is
    /// along the axis.
    pub fn radial(
        point: Vec3,
        axis: Vec3,
        zero: Vec3,
        phi: f64,
        width: f64,
        height: f64,
        nx: usize,
    ) -> Option<Slice> {
        let a = normalized(axis)?;
        let e0 = normalized(sub(zero, scale(a, dot(zero, a))))?;
        let e90 = cross(a, e0);
        let (s, c) = phi.to_radians().sin_cos();
        let radius = add(scale(e0, c), scale(e90, s));
        Slice::plane(point, radius, a, width, height, nx)
    }

    /// One line per pixel row, from the top, through the centres of its pixels: `t`
    /// from 0 to `width`.
    pub fn rows(&self) -> Vec<Line> {
        (0..self.ny)
            .map(|j| Line {
                origin: add(self.origin, scale(self.v, self.row_b(j))),
                dir: self.u,
                t_min: 0.0,
                t_max: self.width,
            })
            .collect()
    }

    fn row_b(&self, j: usize) -> f64 {
        self.height * (1.0 - (j as f64 + 0.5) / self.ny as f64)
    }

    fn column_a(&self, i: usize) -> f64 {
        self.width * (i as f64 + 0.5) / self.nx as f64
    }

    /// The point at the centre of pixel `(i, j)` (column `i`, row `j` from the top).
    pub fn pixel_centre(&self, i: usize, j: usize) -> Vec3 {
        add(
            self.origin,
            add(
                scale(self.u, self.column_a(i)),
                scale(self.v, self.row_b(j)),
            ),
        )
    }

    /// Label id (into `tr.labels`) of the segment that holds each pixel centre, row by
    /// row from the top: `nx · ny` ids. `tr` is the slice's tracing
    /// ([`Geometry::slice`]).
    ///
    /// # Panics
    ///
    /// If `tr` does not have one line per row.
    pub fn pixels(&self, tr: &Tracing) -> Vec<u32> {
        assert_eq!(tr.line_count(), self.ny, "one traced line per row");
        let mut out = Vec::with_capacity(self.nx * self.ny);
        for j in 0..self.ny {
            let range = tr.segments(j);
            let (mut k, end) = (range.start, range.end);
            for i in 0..self.nx {
                let t = self.column_a(i);
                // Segments are ordered and cover [0, width]; a centre on a boundary goes
                // to the segment that starts there.
                while k + 1 < end && tr.t1[k] <= t {
                    k += 1;
                }
                out.push(tr.ids[k]);
            }
        }
        out
    }
}

fn rows_for(nx: usize, width: f64, height: f64) -> usize {
    ((nx as f64 * height / width).round() as usize).max(1)
}

fn normalized(n: Vec3) -> Option<Vec3> {
    let len = norm(n);
    (len > 0.0 && len.is_finite()).then(|| scale(n, 1.0 / len))
}

impl Geometry {
    /// Trace the rows of a slice ([`Slice::rows`]); [`Slice::pixels`] samples the
    /// result. An error if the slice is empty or not finite.
    pub fn slice(&self, slice: &Slice) -> Result<Tracing, String> {
        self.slice_to(slice, Depth::All)
    }

    /// [`Geometry::slice`] down to `depth` ([`Geometry::trace_to`]).
    pub fn slice_to(&self, slice: &Slice, depth: Depth) -> Result<Tracing, String> {
        if slice.nx == 0 || !(slice.width > 0.0 && slice.height > 0.0) {
            return Err(format!(
                "empty slice: {} px across {} × {} mm",
                slice.nx, slice.width, slice.height
            ));
        }
        self.trace_to(&slice.rows(), depth)
    }

    /// Volumes named `name`; failing that, those whose name is `name` once a ROOT
    /// `0x…` suffix is taken off.
    pub fn volumes_named(&self, name: &str) -> Vec<u32> {
        let find = |f: &dyn Fn(&str) -> bool| -> Vec<u32> {
            (0..self.volumes.len() as u32)
                .filter(|&v| f(&self.volumes[v as usize].name))
                .collect()
        };
        let exact = find(&|n| n == name);
        if exact.is_empty() {
            find(&|n| short_name(n) == name)
        } else {
            exact
        }
    }

    /// Open volume `v` as the geometry (`--volume`): it becomes the world, in its own
    /// frame, with everything it holds; labels start below it. An assembly opened so
    /// bounds nothing but its daughters, as an assembly world does.
    pub fn open_volume(&mut self, v: u32) -> Result<(), String> {
        if v as usize >= self.volumes.len() {
            return Err(format!("volume {v} does not exist"));
        }
        self.world = v;
        self.ids = Default::default();
        if self.search.level_of(v).is_none() {
            // An assembly gets a level only as the world.
            self.search = crate::locate::Search::build(self, crate::locate::GridMode::Auto);
        }
        Ok(())
    }

    /// The box around the geometry, in the world frame: the world solid's box, or for
    /// an assembly world the boxes of what it holds. Conservative.
    pub fn bounds(&self) -> Aabb {
        self.volume_bounds(self.world, 0)
    }

    /// Box of volume `v` in its own frame: its solid's, or its daughters' for an
    /// assembly. Conservative.
    pub fn volume_box(&self, v: u32) -> Aabb {
        self.volume_bounds(v, 0)
    }

    fn volume_bounds(&self, v: u32, depth: usize) -> Aabb {
        match self.volumes[v as usize].kind {
            VolumeKind::Solid { solid, .. } => self.solids[solid as usize].bbox,
            VolumeKind::Assembly if depth > crate::reference::MAX_DEPTH => Aabb::EMPTY,
            VolumeKind::Assembly => {
                let mut b = Aabb::EMPTY;
                for p in self.placements_of(v) {
                    let inner = self.volume_bounds(p.volume, depth + 1);
                    b = b.union(&inner.transformed(&p.transform.inverse()));
                }
                b
            }
        }
    }

    /// Physical instances: every node below the world, assemblies included, the world
    /// itself not (ROOT's count of physical nodes, 29,046,948 on ATLAS). Saturates at
    /// `u64::MAX`.
    pub fn instances(&self) -> u64 {
        let mut memo = vec![None; self.volumes.len()];
        self.instances_of(self.world, &mut memo) - 1
    }

    fn instances_of(&self, v: u32, memo: &mut [Option<u64>]) -> u64 {
        if let Some(n) = memo[v as usize] {
            return n;
        }
        let mut n = 1u64;
        for p in self.placements_of(v) {
            n = n.saturating_add(self.instances_of(p.volume, memo));
        }
        memo[v as usize] = Some(n);
        n
    }

    /// Levels below the world: 0 when it holds nothing, assemblies counted as levels.
    pub fn depth(&self) -> usize {
        let mut memo = vec![None; self.volumes.len()];
        self.depth_of(self.world, &mut memo)
    }

    fn depth_of(&self, v: u32, memo: &mut [Option<usize>]) -> usize {
        if let Some(d) = memo[v as usize] {
            return d;
        }
        let d = self
            .placements_of(v)
            .iter()
            .map(|p| 1 + self.depth_of(p.volume, memo))
            .max()
            .unwrap_or(0);
        memo[v as usize] = Some(d);
        d
    }

    /// The material of the volume holding a point labelled `l`, for
    /// [`Status::Inside`] (index in [`Geometry::materials`]).
    pub fn material_of(&self, l: &Label) -> Option<u32> {
        match self.volumes[l.volume(self)? as usize].kind {
            VolumeKind::Solid { material, .. } => Some(material),
            VolumeKind::Assembly => None,
        }
    }

    /// A path of placements as text: `/World/ECAL_1[3]/Crystal_7[12]`, the world
    /// volume's name first, then each placement's name and copy number.
    pub fn path_text(&self, path: &[u32]) -> String {
        let mut s = format!("/{}", self.volumes[self.world as usize].name);
        for &p in path {
            let pl = &self.placements[p as usize];
            s += &format!("/{}[{}]", pl.name, pl.copy_number);
        }
        s
    }
}

/// `name` without a ROOT `0x…` suffix.
pub fn short_name(name: &str) -> &str {
    match name.rfind("0x") {
        Some(i) if i + 2 < name.len() && name[i + 2..].chars().all(|c| c.is_ascii_hexdigit()) => {
            &name[..i]
        }
        _ => name,
    }
}

/// A label as text: `inside /World/ECAL_1[3]/Crystal_7[12]`; for overlaps, on-surface and
/// unsupported points the daughters involved follow, `overlap /World/A[0]: B[0], C[1]`.
pub fn describe(g: &Geometry, l: &Label) -> String {
    if l.status == Status::Outside && l.path.is_empty() {
        return l.status.name().to_string();
    }
    let mut s = format!("{} {}", l.status.name(), g.path_text(&l.path));
    if !l.involved.is_empty() {
        let chains: Vec<String> = l
            .involved
            .iter()
            .map(|c| {
                c.iter()
                    .map(|&p| {
                        let pl = &g.placements[p as usize];
                        format!("{}[{}]", pl.name, pl.copy_number)
                    })
                    .collect::<Vec<_>>()
                    .join("/")
            })
            .collect();
        s += ": ";
        s += &chains.join(", ");
    }
    s
}

#[cfg(test)]
mod tests;
