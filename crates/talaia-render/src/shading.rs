//! Physically based shading of realistic images, after llevant's `shading` (its decision
//! 0007: direct shading only). Cook-Torrance (GGX) specular and Lambert diffuse under a
//! studio rig (a key and a fill light that move with the camera, a sky-to-ground
//! gradient around it), each material's roughness and metalness from its look
//! ([`crate::looks`]), lit in linear light, tone-mapped (ACES) and encoded as sRGB. Clear
//! materials (water) are a glossy surface over a coloured depth.
//!
//! It uses only each pixel's hit (the normal and the direction to the eye), so it costs
//! nothing next to tracing. The formulas and constants are llevant's, in `f32` as its GPU
//! shader runs them, so the two programs' images can be compared.

use talaia::{Camera, Vec3};

use crate::colours::Rgb;
use crate::looks::{Appearance, linear_to_srgb};

type V3 = [f32; 3];

fn f3(v: Vec3) -> V3 {
    v.map(|x| x as f32)
}
fn dot3(a: V3, b: V3) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}
fn norm3(a: V3) -> V3 {
    let l = dot3(a, a).sqrt();
    if l > 0.0 { a.map(|x| x / l) } else { a }
}
fn mix3(a: V3, b: V3, t: f32) -> V3 {
    [0, 1, 2].map(|i| a[i] + (b[i] - a[i]) * t)
}
fn mul3(a: V3, s: f32) -> V3 {
    a.map(|x| x * s)
}
fn add3(a: V3, b: V3) -> V3 {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}

const PI: f32 = std::f32::consts::PI;
/// Irradiance of the key and fill lights.
const KEY: f32 = 2.6;
const FILL: f32 = 0.7;
/// Linear radiance of the sky and the ground of the environment.
const SKY: V3 = [0.40, 0.43, 0.48];
const GROUND: V3 = [0.22, 0.21, 0.20];

/// The studio rig of a camera: unit directions towards the key and fill lights, and the
/// environment's up, all fixed to the view.
#[derive(Clone, Copy, Debug)]
pub struct Rig {
    pub key: V3,
    pub fill: V3,
    pub up: V3,
}

impl Rig {
    pub fn new(camera: &Camera) -> Rig {
        let [f, r, u] = camera.basis().map(f3);
        Rig {
            key: norm3(add3(add3(mul3(r, -0.45), mul3(u, 0.65)), mul3(f, -0.6))),
            fill: norm3(add3(add3(mul3(r, 0.7), mul3(u, 0.05)), mul3(f, -0.7))),
            up: u,
        }
    }
}

/// Environment light seen along `d`, blurred more for rougher surfaces: a sky-to-ground
/// gradient whose horizon sharpens as `roughness` drops.
fn environment(d: V3, up: V3, roughness: f32) -> V3 {
    let w = 0.15 + 0.85 * roughness;
    let t = (0.5 + 0.5 * dot3(d, up) / w).clamp(0.0, 1.0);
    mix3(GROUND, SKY, t)
}

/// Split-sum scale and bias of the specular environment (Karis's analytic fit for
/// mobile).
fn env_brdf(f0: V3, roughness: f32, nov: f32) -> V3 {
    let c0 = [-1.0f32, -0.0275, -0.572, 0.022];
    let c1 = [1.0f32, 0.0425, 1.04, -0.04];
    let r = [0, 1, 2, 3].map(|i| roughness * c0[i] + c1[i]);
    let a004 = f32::min(r[0] * r[0], (-9.28 * nov).exp2()) * r[0] + r[1];
    let a = -1.04 * a004 + r[2];
    let b = 1.04 * a004 + r[3];
    f0.map(|x| x * a + b)
}

/// One light's diffuse and specular radiance towards `v`.
#[allow(clippy::too_many_arguments)]
fn direct(albedo: V3, rough: f32, metal: f32, f0: V3, n: V3, v: V3, l: V3, e: f32) -> V3 {
    let nol = dot3(n, l);
    if nol <= 0.0 {
        return [0.0; 3];
    }
    let nov = dot3(n, v).max(1e-4);
    let h = norm3(add3(v, l));
    let noh = dot3(n, h).max(0.0);
    let voh = dot3(v, h).max(0.0);
    let a = rough * rough;
    let a2 = a * a;
    let dd = noh * noh * (a2 - 1.0) + 1.0;
    let d = a2 / (PI * dd * dd);
    let k = (rough + 1.0) * (rough + 1.0) / 8.0;
    let g = (nol / (nol * (1.0 - k) + k)) * (nov / (nov * (1.0 - k) + k));
    let fw = (1.0 - voh).powi(5);
    let f = f0.map(|x| x + (1.0 - x) * fw);
    let spec = d * g / (4.0 * nol * nov);
    [0, 1, 2].map(|i| ((1.0 - f[i]) * (1.0 - metal) * albedo[i] / PI + f[i] * spec) * e * nol)
}

/// Linear radiance towards the eye of a surface with linear `albedo`, `roughness` and
/// `metalness`, normal `n` (facing the eye) and unit direction `v` towards the eye.
pub fn pbr(albedo: V3, roughness: f32, metalness: f32, n: V3, v: V3, rig: &Rig) -> V3 {
    let rough = roughness.clamp(0.04, 1.0);
    let metal = metalness.clamp(0.0, 1.0);
    let f0 = mix3([0.04; 3], albedo, metal);
    let mut c = add3(
        direct(albedo, rough, metal, f0, n, v, rig.key, KEY),
        direct(albedo, rough, metal, f0, n, v, rig.fill, FILL),
    );
    let nov = dot3(n, v).max(1e-4);
    let diffuse = environment(n, rig.up, 1.0);
    let r = add3(mul3(n, 2.0 * dot3(n, v)), mul3(v, -1.0));
    let spec_env = environment(r, rig.up, rough);
    let brdf = env_brdf(f0, rough, nov);
    for i in 0..3 {
        c[i] += (1.0 - metal) * albedo[i] * diffuse[i] + brdf[i] * spec_env[i];
    }
    c
}

/// Reflectance of water at normal incidence.
const WATER_F0: f32 = 0.02;

/// Linear radiance towards the eye of a clear surface (water): a glossy dielectric over a
/// depth that scatters `albedo` back.
pub fn clear(albedo: V3, roughness: f32, n: V3, v: V3, rig: &Rig) -> V3 {
    let rough = roughness.clamp(0.04, 1.0);
    let f0 = [WATER_F0; 3];
    // Glints: specular only (no albedo).
    let mut c = add3(
        direct([0.0; 3], rough, 0.0, f0, n, v, rig.key, KEY),
        direct([0.0; 3], rough, 0.0, f0, n, v, rig.fill, FILL),
    );
    let nov = dot3(n, v).max(1e-4);
    let r = add3(mul3(n, 2.0 * dot3(n, v)), mul3(v, -1.0));
    let spec_env = environment(r, rig.up, rough);
    let brdf = env_brdf(f0, rough, nov);
    // Light scattered back from the depth: the sky from above and the key.
    let sky = mix3(GROUND, SKY, 0.75);
    let body = [0, 1, 2].map(|i| albedo[i] * (sky[i] + 0.35 * KEY));
    for i in 0..3 {
        c[i] += (1.0 - brdf[i]) * body[i] + brdf[i] * spec_env[i];
    }
    c
}

/// Linear radiance towards the eye of a surface: [`pbr`], blended towards [`clear`] by
/// `clarity`.
pub fn surface(a: &Appearance, n: V3, v: V3, rig: &Rig) -> V3 {
    if a.clarity >= 1.0 {
        return clear(a.albedo, a.roughness, n, v, rig);
    }
    let c = pbr(a.albedo, a.roughness, a.metalness, n, v, rig);
    if a.clarity <= 0.0 {
        return c;
    }
    mix3(c, clear(a.albedo, a.roughness, n, v, rig), a.clarity)
}

/// ACES filmic tone curve (Narkowicz's fit).
fn aces(x: f32) -> f32 {
    ((x * (2.51 * x + 0.03)) / (x * (2.43 * x + 0.59) + 0.14)).clamp(0.0, 1.0)
}

/// Scale of radiance before the tone curve.
const EXPOSURE: f32 = 0.7;

/// A linear radiance as an 8-bit sRGB colour (exposed, tone-mapped).
pub fn to_srgb8(c: V3) -> Rgb {
    c.map(|x| (linear_to_srgb(aces(EXPOSURE * x)) * 255.0 + 0.5) as u8)
}

/// Background of realistic images (sRGB) straight above and below the view: dark, so
/// bright metals stand out against it.
const BACKGROUND_TOP: Rgb = [96, 100, 106];
const BACKGROUND_BOTTOM: Rgb = [34, 35, 38];

/// Background of realistic images: [`BACKGROUND_TOP`] fading to [`BACKGROUND_BOTTOM`]
/// with the height of the ray in the view.
pub fn background(dir: Vec3, up: V3) -> Rgb {
    let t = 0.5 + 0.5 * dot3(f3(dir), up);
    [0, 1, 2].map(|i| {
        let (a, b) = (
            f32::from(BACKGROUND_BOTTOM[i]),
            f32::from(BACKGROUND_TOP[i]),
        );
        (a + (b - a) * t + 0.5) as u8
    })
}

/// The colour of a hit seen along `dir`: a surface with look `a` and unit `normal`
/// (facing the ray; zero when the ray started inside, then lit face on).
pub fn shade_pbr(a: &Appearance, normal: Vec3, dir: Vec3, rig: &Rig) -> Rgb {
    let v = norm3(f3(dir).map(|x| -x));
    let n = if normal == [0.0; 3] { v } else { f3(normal) };
    to_srgb8(surface(a, n, v, rig))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::looks::Category;
    use talaia::Aabb;

    fn rig() -> Rig {
        let camera = Camera::fit(
            &Aabb {
                lo: [-1.0; 3],
                hi: [1.0; 3],
            },
            [0.0, 1.0, 0.0],
            10,
            10,
        );
        Rig::new(&camera)
    }

    #[test]
    fn lit_surfaces() {
        let rig = rig();
        let v = [0.0, -1.0, 0.0];
        let grey = pbr([0.5; 3], 0.9, 0.0, v, v, &rig);
        let lin = to_srgb8(grey);
        assert!(lin[0] > 90 && lin[0] < 230, "{lin:?}");
        // Metal, face on and grazing: finite and not negative.
        let side = norm3([1.0, -0.05, 0.0]);
        for n in [v, side] {
            let m = pbr([0.56; 3], 0.3, 1.0, n, v, &rig);
            assert!(m.iter().all(|x| x.is_finite() && *x >= 0.0), "{m:?}");
        }
    }

    #[test]
    fn water() {
        let rig = rig();
        let v = [0.0, -1.0, 0.0];
        let water = Category::Water.appearance();
        let deep = clear(water.albedo, water.roughness, v, v, &rig);
        // Water is blue-green.
        assert!(deep[2] > deep[1] && deep[1] > 5.0 * deep[0], "{deep:?}");
        let half = surface(
            &Appearance {
                roughness: 0.3,
                ..water
            },
            v,
            v,
            &rig,
        );
        assert!(half.iter().all(|x| x.is_finite()));
    }

    /// Copper looks warmer than steel; a ray that starts inside is lit face on.
    #[test]
    fn materials_tell_apart() {
        let rig = rig();
        let d = [0.0, 1.0, 0.0];
        let n = [0.0, -1.0, 0.0];
        let cu = shade_pbr(&Category::Copper.appearance(), n, d, &rig);
        let fe = shade_pbr(&Category::Steel.appearance(), n, d, &rig);
        assert!(cu[0] > cu[2] && fe[0] <= fe[2] + 8, "{cu:?} {fe:?}");
        assert_eq!(
            shade_pbr(&Category::Steel.appearance(), [0.0; 3], d, &rig),
            fe
        );
    }
}
