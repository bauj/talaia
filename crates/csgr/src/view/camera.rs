//! Cameras and cutaways for 3D views, after llevant's `view.rs` (design.md, section 12,
//! milestone 5): a [`Camera`] gives each pixel's ray, its [`Cutaway`] the parts of it
//! that are kept. Lengths are in mm.

use crate::bbox::Aabb;
use crate::trace::Line;
use crate::vec3::{Vec3, add, cross, dot, norm, normalize, scale, sub};

/// A plane that cuts away the half-space its normal points into: points `p` with
/// `(p - point)·normal > 0` are removed from a view.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Clip {
    pub point: Vec3,
    pub normal: Vec3,
}

/// Space cut away from a view: the union of `regions`, each the intersection of the
/// half-spaces its [`Clip`]s remove. One region of one plane is a clip plane; others
/// make wedges about an axis ([`Cutaway::wedge`]), boxes kept ([`Cutaway::keep_box`]) or
/// removed ([`Cutaway::remove_box`]). A clip with a zero normal removes nothing.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Cutaway {
    pub regions: Vec<Vec<Clip>>,
}

/// Part of a ray a [`Cutaway`] keeps: `t` from `t0` to `t1`, and the normal of the cut
/// face the ray leaves the removed space through at `t0` (facing the ray), `None` where
/// the part starts at the ray's own start.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Kept {
    pub t0: f64,
    pub t1: f64,
    pub normal: Option<Vec3>,
}

impl Cutaway {
    /// Nothing cut away.
    pub fn none() -> Cutaway {
        Cutaway::default()
    }

    /// The half-space of one plane.
    pub fn plane(c: Clip) -> Cutaway {
        Cutaway {
            regions: vec![vec![c]],
        }
    }

    pub fn is_empty(&self) -> bool {
        self.regions.iter().all(|r| r.is_empty())
    }

    /// Both cut away.
    pub fn union(mut self, other: Cutaway) -> Cutaway {
        self.regions.extend(other.regions);
        self
    }

    /// The wedge about the axis through `point` along `axis` from angle `from` to angle
    /// `to` (degrees, turning about `axis` by the right-hand rule, from the direction
    /// `zero` projected normal to the axis; `to` taken past `from`, so 350° to 10° is the
    /// 20° across the zero). A wedge of 360° or more cuts away everything; none,
    /// nothing.
    pub fn wedge(point: Vec3, axis: Vec3, zero: Vec3, from: f64, to: f64) -> Cutaway {
        let a = normalize(axis);
        let u = normalize(sub(zero, scale(a, dot(zero, a))));
        let v = cross(a, u);
        let span = (to - from).rem_euclid(360.0);
        let span = if span == 0.0 && to != from {
            360.0
        } else {
            span
        };
        if span == 0.0 || !u.iter().all(|x| x.is_finite()) {
            return Cutaway::none();
        }
        // The normal of the half-plane at angle φ, towards larger angles.
        let side = |deg: f64| {
            let (s, c) = deg.to_radians().sin_cos();
            add(scale(u, -s), scale(v, c))
        };
        let after = Clip {
            point,
            normal: side(from),
        };
        let before = Clip {
            point,
            normal: scale(side(from + span), -1.0),
        };
        if span >= 360.0 {
            // Everything: the two sides of one plane.
            let n = side(from);
            Cutaway {
                regions: vec![
                    vec![Clip { point, normal: n }],
                    vec![Clip {
                        point,
                        normal: scale(n, -1.0),
                    }],
                ],
            }
        } else if span <= 180.0 {
            Cutaway {
                regions: vec![vec![after, before]],
            }
        } else {
            // More than a half-turn: all but the wedge from `to` to `from`, which is less
            // than one.
            Cutaway {
                regions: vec![vec![after], vec![before]],
            }
        }
    }

    /// Everything outside `b`.
    pub fn keep_box(b: &Aabb) -> Cutaway {
        let mut regions = Vec::new();
        for k in 0..3 {
            let mut n = [0.0; 3];
            n[k] = 1.0;
            regions.push(vec![Clip {
                point: b.hi,
                normal: n,
            }]);
            n[k] = -1.0;
            regions.push(vec![Clip {
                point: b.lo,
                normal: n,
            }]);
        }
        Cutaway { regions }
    }

    /// Everything inside `b`.
    pub fn remove_box(b: &Aabb) -> Cutaway {
        let mut region = Vec::new();
        for k in 0..3 {
            let mut n = [0.0; 3];
            n[k] = -1.0;
            region.push(Clip {
                point: b.hi,
                normal: n,
            });
            n[k] = 1.0;
            region.push(Clip {
                point: b.lo,
                normal: n,
            });
        }
        Cutaway {
            regions: vec![region],
        }
    }

    /// Whether `p` is cut away (on a cut plane counts as kept).
    pub fn removes(&self, p: Vec3) -> bool {
        self.regions.iter().any(|r| {
            !r.is_empty()
                && r.iter().all(|c| {
                    let n = normalized(c.normal);
                    n.is_some_and(|n| dot(sub(p, c.point), n) > 0.0)
                })
        })
    }

    /// The parts of the ray `origin + t·dir`, `t` in `[t_min, t_max]`, that are kept, in
    /// order.
    pub fn kept(&self, origin: Vec3, dir: Vec3, t_min: f64, t_max: f64) -> Vec<Kept> {
        // Where the ray is in each region, and the plane it leaves it by.
        let mut removed: Vec<(f64, f64, Option<Vec3>)> = Vec::new();
        for r in &self.regions {
            if r.is_empty() {
                continue;
            }
            let (mut a, mut b, mut exit) = (t_min, t_max, None);
            let mut inside = true;
            for c in r {
                let Some(n) = normalized(c.normal) else {
                    inside = false;
                    break;
                };
                let s0 = dot(sub(origin, c.point), n);
                let ds = dot(dir, n);
                if ds == 0.0 {
                    if s0 <= 0.0 {
                        inside = false;
                        break;
                    }
                    continue;
                }
                let t = -s0 / ds;
                if ds > 0.0 {
                    a = a.max(t);
                } else if t < b {
                    b = t;
                    exit = Some(n);
                }
            }
            if inside && a < b {
                removed.push((a, b, exit));
            }
        }
        removed.sort_by(|x, y| x.0.total_cmp(&y.0));
        let mut out = Vec::new();
        let (mut t, mut normal) = (t_min, None);
        for (a, b, exit) in removed {
            if b <= t {
                continue;
            }
            if a > t {
                out.push(Kept {
                    t0: t,
                    t1: a,
                    normal,
                });
            }
            t = b;
            normal = exit;
        }
        if t < t_max {
            out.push(Kept {
                t0: t,
                t1: t_max,
                normal,
            });
        }
        out
    }
}

impl From<Clip> for Cutaway {
    fn from(c: Clip) -> Cutaway {
        Cutaway::plane(c)
    }
}

fn normalized(n: Vec3) -> Option<Vec3> {
    let len = norm(n);
    (len > 0.0 && len.is_finite()).then(|| scale(n, 1.0 / len))
}

/// How much of the image [`Camera::fit`] leaves around the framed box, as a fraction
/// of its half-height (and half-width).
pub const FIT_MARGIN: f64 = 0.05;

/// A camera: `width × height` pixels looking from `eye` at `target`, `up` any vector not
/// along the view direction, rays reaching `reach` mm. A pinhole with `fov_deg` the
/// vertical field of view, or with `ortho` the height of the view (mm) seen straight on,
/// every ray parallel. `cut` is cut away from what it shows.
#[derive(Clone, Debug, PartialEq)]
pub struct Camera {
    pub eye: Vec3,
    pub target: Vec3,
    pub up: Vec3,
    pub fov_deg: f64,
    pub width: usize,
    pub height: usize,
    pub reach: f64,
    pub cut: Cutaway,
    pub ortho: Option<f64>,
}

impl Camera {
    /// A camera looking along `dir` at the centre of `region` that frames all of it
    /// (fov 30°, `up` along z unless `dir` is): the eye as close as it can be with each
    /// of the box's corners inside the image on both axes, with a margin of
    /// [`FIT_MARGIN`].
    pub fn fit(region: &Aabb, dir: Vec3, width: usize, height: usize) -> Camera {
        let dir = normalize(dir);
        let centre = region.center();
        let radius = 0.5 * norm(sub(region.hi, region.lo));
        let fov_deg: f64 = 30.0;
        let up = if dir[2].abs() > 0.99 {
            [0.0, 1.0, 0.0]
        } else {
            [0.0, 0.0, 1.0]
        };
        // The image's right and up, as `basis` gives them.
        let r = normalize(cross(dir, up));
        let u = cross(r, dir);
        let ty = (0.5 * fov_deg).to_radians().tan() * (1.0 - FIT_MARGIN);
        let tx = ty * width as f64 / height as f64;
        // A corner at `x` right, `y` up and `z` beyond the centre is in the image when
        // |x| ≤ tx·(dist + z) and |y| ≤ ty·(dist + z). It also keeps the eye in front
        // of every corner.
        let mut dist: f64 = 0.0;
        for i in 0..8 {
            let c = [
                if i & 1 == 0 {
                    region.lo[0]
                } else {
                    region.hi[0]
                },
                if i & 2 == 0 {
                    region.lo[1]
                } else {
                    region.hi[1]
                },
                if i & 4 == 0 {
                    region.lo[2]
                } else {
                    region.hi[2]
                },
            ];
            let rel = sub(c, centre);
            let (x, y, z) = (dot(rel, r), dot(rel, u), dot(rel, dir));
            dist = dist.max((x.abs() / tx).max(y.abs() / ty) - z);
        }
        Camera {
            eye: sub(centre, scale(dir, dist)),
            target: centre,
            up,
            fov_deg,
            width,
            height,
            reach: dist + radius,
            cut: Cutaway::none(),
            ortho: None,
        }
    }

    /// An error for a camera no ray can be made from: an empty image, the eye at the
    /// target, `up` along the view, a field of view or height that is not positive, or
    /// a reach that is not.
    pub fn check(&self) -> Result<(), String> {
        let f = sub(self.target, self.eye);
        let finite = |v: Vec3| v.iter().all(|x| x.is_finite());
        if self.width == 0 || self.height == 0 {
            return Err("the image is empty".into());
        }
        if !(finite(self.eye) && finite(self.target) && finite(self.up)) || norm(f) == 0.0 {
            return Err("the eye is at the target, or not finite".into());
        }
        if norm(cross(f, self.up)) <= 1e-12 * norm(f) * norm(self.up) {
            return Err("`up` is along the view direction".into());
        }
        let ok = match self.ortho {
            Some(h) => h > 0.0 && h.is_finite(),
            None => self.fov_deg > 0.0 && self.fov_deg < 180.0,
        };
        if !ok {
            return Err("the field of view (or the orthographic height) is not valid".into());
        }
        if !(self.reach > 0.0 && self.reach.is_finite()) {
            return Err("the reach is not positive".into());
        }
        Ok(())
    }

    /// Forward, right and up unit vectors of the image.
    pub fn basis(&self) -> [Vec3; 3] {
        let f = normalize(sub(self.target, self.eye));
        let r = normalize(cross(f, self.up));
        let u = cross(r, f);
        [f, r, u]
    }

    /// Pixel `(i, j)`'s centre on the image, from -1 to 1 across its height (`x` right,
    /// `y` up; `x` reaches the aspect ratio).
    fn image_xy(&self, i: usize, j: usize) -> (f64, f64) {
        let aspect = self.width as f64 / self.height as f64;
        let x = (2.0 * (i as f64 + 0.5) / self.width as f64 - 1.0) * aspect;
        let y = 1.0 - 2.0 * (j as f64 + 0.5) / self.height as f64;
        (x, y)
    }

    /// Where the ray through pixel `(i, j)` starts: the eye, or with an orthographic
    /// camera its point of the plane through the eye.
    pub fn origin(&self, i: usize, j: usize) -> Vec3 {
        match self.ortho {
            None => self.eye,
            Some(h) => {
                let [_, r, u] = self.basis();
                let (x, y) = self.image_xy(i, j);
                add(self.eye, add(scale(r, 0.5 * h * x), scale(u, 0.5 * h * y)))
            }
        }
    }

    /// Unit direction of the ray through the centre of pixel `(i, j)` (column `i`, row
    /// `j` from the top), whatever is cut away.
    pub fn direction(&self, i: usize, j: usize) -> Vec3 {
        let [f, r, u] = self.basis();
        if self.ortho.is_some() {
            return f;
        }
        let h = (0.5 * self.fov_deg).to_radians().tan();
        let (x, y) = self.image_xy(i, j);
        normalize(add(f, add(scale(r, x * h), scale(u, y * h))))
    }

    /// The point `t` along the ray of pixel `(i, j)`.
    pub fn point(&self, i: usize, j: usize, t: f64) -> Vec3 {
        add(self.origin(i, j), scale(self.direction(i, j), t))
    }

    /// The parts of pixel `(i, j)`'s ray (from its origin to `reach`) that `cut` keeps,
    /// in order, with the normal of the cut face each starts on.
    pub fn segments(&self, i: usize, j: usize) -> Vec<(Line, Option<Vec3>)> {
        let (origin, dir) = (self.origin(i, j), self.direction(i, j));
        self.cut
            .kept(origin, dir, 0.0, self.reach)
            .into_iter()
            .map(|k| {
                let line = Line {
                    origin,
                    dir,
                    t_min: k.t0,
                    t_max: k.t1,
                };
                (line, k.normal)
            })
            .collect()
    }
}
