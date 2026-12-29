//! Points, circles and balls whose convex hull holds a solid. A solid's box in any frame
//! is then the box of their images: exact for a box, an arb8 or a full tube under any
//! rotation, and quick, where bounding the solid's program again
//! ([`crate::bbox::Bounder`], llevant's LP) costs microseconds and circumscribes curved
//! surfaces by octagons. Solids without one (curved surfaces bulging between their
//! ends, cut tubes, half-spaces) are bounded from their programs (design.md, section 7).

use crate::bbox::Aabb;
use crate::solid::Solid;
use crate::transform::{Affine, Kind};
use crate::vec3::{Vec3, normalize};

/// A circle: centre, unit normal and radius. The disc it bounds is in the hull.
#[derive(Clone, Copy, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct Circle {
    pub centre: Vec3,
    pub axis: Vec3,
    pub r: f64,
}

/// A ball: centre and radius.
#[derive(Clone, Copy, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct Ball {
    pub centre: Vec3,
    pub r: f64,
}

/// What a solid lies within the convex hull of, in the solid's frame.
#[derive(Clone, Debug, Default, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct Hull {
    pub points: Vec<Vec3>,
    pub circles: Vec<Circle>,
    pub balls: Vec<Ball>,
}

impl Hull {
    /// The hull of solid `s` from its parameters; `None` for the solids without one, and
    /// for booleans and moved solids (the builder makes theirs from their operands').
    /// φ ranges and inner radii are left out: the hull holds the whole turn.
    pub fn of(s: &Solid) -> Option<Hull> {
        let circle = |z: f64, r: f64| Circle {
            centre: [0.0, 0.0, z],
            axis: [0.0, 0.0, 1.0],
            r,
        };
        let circles = |c: Vec<Circle>| {
            Some(Hull {
                circles: c,
                ..Hull::default()
            })
        };
        let points = |p: Vec<Vec3>| {
            Some(Hull {
                points: p,
                ..Hull::default()
            })
        };
        match s {
            Solid::Box { dx, dy, dz } => points(
                (0..8)
                    .map(|k| {
                        let f = |bit: usize, h: f64| if k & bit == 0 { -h } else { h };
                        [f(1, *dx), f(2, *dy), f(4, *dz)]
                    })
                    .collect(),
            ),
            // A twisted face is ruled between its edges, so it stays within the corners'
            // hull too.
            Solid::Arb8 { .. } | Solid::Trd { .. } | Solid::Para { .. } | Solid::Trap { .. } => {
                let (vertices, dz) = s.arb8_vertices().expect("arb8-like");
                points(
                    vertices
                        .iter()
                        .enumerate()
                        .map(|(k, v)| [v[0], v[1], if k < 4 { -dz } else { dz }])
                        .collect(),
                )
            }
            Solid::Tube { rmax, dz, .. } => circles(vec![circle(-dz, *rmax), circle(*dz, *rmax)]),
            Solid::Cone {
                rmax1, rmax2, dz, ..
            } => circles(vec![circle(-dz, *rmax1), circle(*dz, *rmax2)]),
            // Each section between two planes is a frustum between their circles.
            Solid::Polycone { planes, .. } => {
                circles(planes.iter().map(|p| circle(p.z, p.rmax)).collect())
            }
            // Radii are apothems: the corners are at rmax / cos(half a side's angle).
            Solid::Polyhedra { phi, sides, planes } => {
                let c = (phi.delta / (*sides).max(1) as f64 / 2.0).cos();
                if c <= 1e-6 {
                    return None;
                }
                circles(
                    planes
                        .iter()
                        .map(|p| circle(p.z, p.rmax / c * (1.0 + 1e-12)))
                        .collect(),
                )
            }
            // Each outline point is a combination of the outline's vertices, at its angle.
            Solid::GenericPolycone { points, .. } => {
                circles(points.iter().map(|p| circle(p[1], p[0])).collect())
            }
            // The tube of radius rmax around the ring lies in the slab of the ring's
            // outer circles at ±rmax.
            Solid::Torus { rmax, rtor, .. } => {
                circles(vec![circle(-rmax, rtor + rmax), circle(*rmax, rtor + rmax)])
            }
            Solid::Sphere { rmax, .. } => Some(Hull {
                balls: vec![Ball {
                    centre: [0.0; 3],
                    r: *rmax,
                }],
                ..Hull::default()
            }),
            Solid::Xtru { polygon, sections } => points(
                sections
                    .iter()
                    .flat_map(|x| {
                        polygon.iter().map(move |v| {
                            [
                                x.offset[0] + x.scale * v[0],
                                x.offset[1] + x.scale * v[1],
                                x.z,
                            ]
                        })
                    })
                    .collect(),
            ),
            _ => None,
        }
    }

    /// The hull written in the frame `t` maps from (`t`: that frame → this one). `None`
    /// for circles or balls under a scaling map, which are no longer circles or balls.
    pub fn moved(&self, t: &Affine) -> Option<Hull> {
        if t.kind() == Kind::General && !(self.circles.is_empty() && self.balls.is_empty()) {
            return None;
        }
        Some(Hull {
            points: self.points.iter().map(|&p| t.apply_inv(p)).collect(),
            circles: self
                .circles
                .iter()
                .map(|c| Circle {
                    centre: t.apply_inv(c.centre),
                    axis: normalize(t.apply_dir_inv(c.axis)),
                    r: c.r,
                })
                .collect(),
            balls: self
                .balls
                .iter()
                .map(|b| Ball {
                    centre: t.apply_inv(b.centre),
                    r: b.r,
                })
                .collect(),
        })
    }

    /// Both hulls together: the hull of a union.
    pub fn with(mut self, o: &Hull) -> Hull {
        self.points.extend_from_slice(&o.points);
        self.circles.extend_from_slice(&o.circles);
        self.balls.extend_from_slice(&o.balls);
        self
    }

    /// The box, in the frame `t` maps from, of the solid this hull holds; padded
    /// outward. `None` as for [`Hull::moved`].
    pub fn bbox_in(&self, t: &Affine) -> Option<Aabb> {
        if t.kind() == Kind::General && !(self.circles.is_empty() && self.balls.is_empty()) {
            return None;
        }
        let mut b = Aabb::EMPTY;
        for &p in &self.points {
            b.grow_point(t.apply_inv(p));
        }
        for c in &self.circles {
            let centre = t.apply_inv(c.centre);
            let n = normalize(t.apply_dir_inv(c.axis));
            for i in 0..3 {
                // A circle of radius r reaches r·√(1 − nᵢ²) from its centre along axis i.
                let h = c.r * (1.0 - n[i] * n[i]).max(0.0).sqrt();
                b.lo[i] = b.lo[i].min(centre[i] - h);
                b.hi[i] = b.hi[i].max(centre[i] + h);
            }
        }
        for ball in &self.balls {
            let centre = t.apply_inv(ball.centre);
            for i in 0..3 {
                b.lo[i] = b.lo[i].min(centre[i] - ball.r);
                b.hi[i] = b.hi[i].max(centre[i] + ball.r);
            }
        }
        Some(b.widen())
    }
}

#[cfg(test)]
mod tests;
