//! The orbit camera of the 3D view (llevant `camera.rs`, in mm): a target, a distance,
//! yaw and pitch. Gives [`talaia::Camera`]s for any image size.

use serde::{Deserialize, Serialize};
use talaia::{Aabb, Camera, Cutaway, Vec3};

/// Where the camera is: what a saved view will keep.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct CameraState {
    pub target: Vec3,
    /// From the eye to the target, mm.
    pub distance: f64,
    /// About z from +x, degrees: where the eye sits seen from the target.
    pub yaw_deg: f64,
    /// Above the xy plane, degrees.
    pub pitch_deg: f64,
    /// Vertical field of view, degrees.
    pub fov_deg: f64,
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub ortho: bool,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Orbit {
    pub state: CameraState,
    /// Radius of the geometry's bounding sphere (mm): how far rays reach past the target.
    pub radius: f64,
}

fn add(a: Vec3, b: Vec3) -> Vec3 {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}

fn scale(a: Vec3, s: f64) -> Vec3 {
    [a[0] * s, a[1] * s, a[2] * s]
}

/// `v` turned by `angle` radians about the unit `axis` (Rodrigues).
fn rotate(v: Vec3, axis: Vec3, angle: f64) -> Vec3 {
    let (s, c) = angle.sin_cos();
    let d = v[0] * axis[0] + v[1] * axis[1] + v[2] * axis[2];
    let x = [
        axis[1] * v[2] - axis[2] * v[1],
        axis[2] * v[0] - axis[0] * v[2],
        axis[0] * v[1] - axis[1] * v[0],
    ];
    [0, 1, 2].map(|i| v[i] * c + x[i] * s + axis[i] * d * (1.0 - c))
}

/// The view direction `talaia render` uses by default (from the eye's side).
pub const DEFAULT_FROM: Vec3 = [-0.6, -0.7, 0.4];

impl Orbit {
    /// Framing all of `region` for an image of `aspect` = width / height, seen from
    /// [`DEFAULT_FROM`], as `talaia render` frames it ([`Camera::fit`]).
    pub fn fit(region: &Aabb, aspect: f64) -> Orbit {
        let d = [0, 1, 2].map(|i| region.hi[i] - region.lo[i]);
        let radius = (0.5 * (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt()).max(1e-3);
        let h = 1000usize;
        let w = ((h as f64 * aspect).round() as usize).max(1);
        let dir = scale(DEFAULT_FROM, -1.0);
        let cam = Camera::fit(region, dir, w, h);
        let off = [0, 1, 2].map(|i| cam.eye[i] - cam.target[i]);
        let dist = (off[0] * off[0] + off[1] * off[1] + off[2] * off[2]).sqrt();
        Orbit {
            state: CameraState {
                target: cam.target,
                distance: dist.max(1e-3),
                yaw_deg: off[1].atan2(off[0]).to_degrees().rem_euclid(360.0),
                pitch_deg: (off[2] / dist).clamp(-1.0, 1.0).asin().to_degrees(),
                fov_deg: cam.fov_deg,
                ortho: false,
            },
            radius,
        }
    }

    /// Unit vector from the eye towards the target.
    pub fn forward(&self) -> Vec3 {
        let (y, p) = (
            self.state.yaw_deg.to_radians(),
            self.state.pitch_deg.to_radians(),
        );
        [-p.cos() * y.cos(), -p.cos() * y.sin(), -p.sin()]
    }

    pub fn eye(&self) -> Vec3 {
        add(self.state.target, scale(self.forward(), -self.state.distance))
    }

    /// Right and up unit vectors of the image.
    fn right_up(&self) -> (Vec3, Vec3) {
        let y = self.state.yaw_deg.to_radians();
        let p = self.state.pitch_deg.to_radians();
        let right = [-y.sin(), y.cos(), 0.0];
        let up = [-p.sin() * y.cos(), -p.sin() * y.sin(), p.cos()];
        (right, up)
    }

    /// The camera for an image of `width × height` pixels, `cut` cut away.
    pub fn camera(&self, width: usize, height: usize, cut: Cutaway) -> Camera {
        let (_, up) = self.right_up();
        let s = &self.state;
        let ortho = s
            .ortho
            .then(|| 2.0 * s.distance * (0.5 * s.fov_deg).to_radians().tan());
        Camera {
            eye: self.eye(),
            target: s.target,
            up,
            fov_deg: s.fov_deg,
            width: width.max(1),
            height: height.max(1),
            reach: s.distance + 2.0 * self.radius,
            cut,
            ortho,
        }
    }

    /// Move the target with a drag of `(dx, dy)` pixels in an image `height` pixels
    /// tall, so that a point at `depth` mm in front of the eye follows the cursor 1:1.
    pub fn pan_at(&mut self, dx: f64, dy: f64, height: f64, depth: f64) {
        let (right, up) = self.right_up();
        let per_pixel = 2.0 * depth.max(1e-3) * (0.5 * self.state.fov_deg).to_radians().tan()
            / height.max(1.0);
        let shift = add(scale(right, -dx * per_pixel), scale(up, dy * per_pixel));
        self.state.target = add(self.state.target, shift);
    }

    /// Move the target with a drag of `(dx, dy)` pixels in an image `height` pixels
    /// tall, so that the point under the cursor at the target's depth follows it.
    pub fn pan(&mut self, dx: f64, dy: f64, height: f64) {
        self.pan_at(dx, dy, height, self.state.distance);
    }

    /// Move eye and target together by `(right, up, forward)` mm along the image's axes.
    pub fn fly(&mut self, right: f64, up: f64, forward: f64) {
        let (r, u) = self.right_up();
        let f = self.forward();
        let step = add(add(scale(r, right), scale(u, up)), scale(f, forward));
        self.state.target = add(self.state.target, step);
    }

    /// Turn the view about the eye by a drag of `(dx, dy)` pixels.
    pub fn look(&mut self, dx: f64, dy: f64) {
        let eye = self.eye();
        self.state.yaw_deg = (self.state.yaw_deg - 0.15 * dx).rem_euclid(360.0);
        self.state.pitch_deg = (self.state.pitch_deg + 0.15 * dy).clamp(-89.0, 89.0);
        self.state.target = add(eye, scale(self.forward(), self.state.distance));
    }

    /// Move the eye towards `p` by the fraction `1 - exp(-0.002 · amount)` of the way
    /// (away for a negative amount), keeping the view direction; never reaches `p`. The
    /// target moves to `p`'s depth, so turning afterwards turns about what was
    /// approached.
    pub fn towards(&mut self, p: Vec3, amount: f64) {
        let eye = self.eye();
        let f = (1.0 - (-0.002 * amount).exp()).min(0.9);
        let to = [0, 1, 2].map(|i| p[i] - eye[i]);
        let eye = add(eye, scale(to, f));
        let fw = self.forward();
        let depth = (0..3).map(|i| (p[i] - eye[i]) * fw[i]).sum::<f64>();
        self.state.distance = depth.max(1e-3);
        self.state.target = add(eye, scale(fw, self.state.distance));
    }

    /// Orbit about `pivot` by a drag of `(dx, dy)` pixels, without re-centring on it.
    pub fn orbit_about(&mut self, pivot: Vec3, dx: f64, dy: f64) {
        let (yaw, pitch) = ((-0.3 * dx).to_radians(), (0.3 * dy).to_radians());
        let new_pitch = self.state.pitch_deg + pitch.to_degrees();
        let pitch = if new_pitch.abs() < 89.0 { pitch } else { 0.0 };
        let (right, _) = self.right_up();
        let turn = |v: Vec3| rotate(rotate(v, right, -pitch), [0.0, 0.0, 1.0], yaw);
        let eye = self.eye();
        let rel = [0, 1, 2].map(|i| eye[i] - pivot[i]);
        let eye = add(pivot, turn(rel));
        let f = turn(self.forward());
        self.state.pitch_deg = (-f[2]).clamp(-1.0, 1.0).asin().to_degrees();
        self.state.yaw_deg = (-f[1]).atan2(-f[0]).to_degrees().rem_euclid(360.0);
        self.state.target = add(eye, scale(self.forward(), self.state.distance));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn close(a: Vec3, b: Vec3, tol: f64) -> bool {
        (0..3).all(|i| (a[i] - b[i]).abs() <= tol)
    }

    #[test]
    fn fit_matches_the_cli_camera() {
        let b = Aabb {
            lo: [-100.0, -50.0, -20.0],
            hi: [300.0, 80.0, 60.0],
        };
        let o = Orbit::fit(&b, 1.6);
        let c = o.camera(1600, 1000, Cutaway::none());
        let cli = Camera::fit(&b, scale(DEFAULT_FROM, -1.0), 1600, 1000);
        assert!(close(c.eye, cli.eye, 1e-6 * o.radius), "{:?} {:?}", c.eye, cli.eye);
        assert!(close(c.target, cli.target, 1e-9));
    }

    #[test]
    fn orbit_about_keeps_the_pivot_in_place_on_screen() {
        let b = Aabb {
            lo: [-1.0; 3],
            hi: [1.0; 3],
        };
        let mut o = Orbit::fit(&b, 1.0);
        let pivot = [0.3, -0.2, 0.1];
        let before = o.eye();
        let d0 = (0..3).map(|i| (before[i] - pivot[i]).powi(2)).sum::<f64>();
        o.orbit_about(pivot, 40.0, -15.0);
        let after = o.eye();
        let d1 = (0..3).map(|i| (after[i] - pivot[i]).powi(2)).sum::<f64>();
        assert!((d0 - d1).abs() < 1e-9 * d0, "the eye stays as far from the pivot");
        let f = o.forward();
        assert!(
            ((f[0] * f[0] + f[1] * f[1] + f[2] * f[2]) - 1.0).abs() < 1e-12,
            "forward stays unit"
        );
    }

    #[test]
    fn towards_never_reaches_the_point() {
        let b = Aabb {
            lo: [-1.0; 3],
            hi: [1.0; 3],
        };
        let mut o = Orbit::fit(&b, 1.0);
        let p = o.state.target;
        let fw = o.forward();
        for _ in 0..3 {
            o.towards(p, 500.0);
        }
        assert!(close(o.state.target, p, 1e-9));
        for _ in 0..100 {
            o.towards(p, 1000.0);
        }
        let eye = o.eye();
        let depth = (0..3).map(|i| (p[i] - eye[i]) * fw[i]).sum::<f64>();
        assert!(o.state.distance >= 1e-3);
        assert!(depth >= 0.0, "eye passed p: depth = {depth}");
    }

    #[test]
    fn pan_at_moves_camera_proportionally_to_grabbed_depth() {
        let b = Aabb {
            lo: [-1000.0; 3],
            hi: [1000.0; 3],
        };
        let mut o = Orbit::fit(&b, 1.0);
        let t0 = o.state.target;
        // Target is far away (~3500 mm), but grabbed surface is only 50 mm in front of the eye.
        o.pan_at(100.0, 0.0, 1000.0, 50.0);
        let moved = (0..3)
            .map(|i| (o.state.target[i] - t0[i]).powi(2))
            .sum::<f64>()
            .sqrt();
        let expected = 100.0 * 2.0 * 50.0 * (0.5 * o.state.fov_deg).to_radians().tan() / 1000.0;
        assert!((moved - expected).abs() < 1e-9, "moved={moved} expected={expected}");
    }
}
