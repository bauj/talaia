//! Images of 3D views: each pixel's first hit ([`csgr::Geometry::render`]) coloured as
//! slices are and shaded flat, after llevant's `shade` (design.md, section 12, milestone
//! 5). Realistic looks come later.

use csgr::hit::{Hits, NO_HIT};
use csgr::vec3::dot;
use csgr::{Camera, Vec3};

use crate::colours::{self, BACKGROUND, Paint, Rgb};

/// `c` darkened by the angle between the ray direction `dir` and the surface normal:
/// from all of it face on to a quarter grazing; unshaded without a normal.
pub fn shade(c: Rgb, normal: Vec3, dir: Vec3) -> Rgb {
    let s = if normal == [0.0; 3] {
        1.0
    } else {
        0.25 + 0.75 * dot(normal, dir).abs()
    };
    c.map(|x| (f64::from(x) * s) as u8)
}

/// The RGB image (rows from the top) of `hits`, one per pixel of `camera` in row order:
/// misses [`BACKGROUND`], problems their stripes, everything shaded by its normal.
pub fn render_rgb(paint: &Paint<'_>, hits: &Hits, camera: &Camera) -> Vec<u8> {
    let n = camera.width * camera.height;
    assert_eq!(hits.len(), n, "one hit per pixel");
    let colours: Vec<Rgb> = hits.labels.iter().map(|l| paint.label_colour(l)).collect();
    let problems: Vec<bool> = hits.labels.iter().map(colours::is_problem).collect();
    let mut img = Vec::with_capacity(3 * n);
    for k in 0..n {
        let (i, j) = (k % camera.width, k / camera.width);
        let id = hits.ids[k];
        let c = if id == NO_HIT {
            BACKGROUND
        } else {
            let base = if problems[id as usize] {
                colours::problem(i as i64, j as i64)
            } else {
                colours[id as usize]
            };
            shade(base, hits.normal[k], camera.direction(i, j))
        };
        img.extend_from_slice(&c);
    }
    img
}

/// How many pixels show problems.
pub fn problem_pixels(hits: &Hits) -> usize {
    (0..hits.len())
        .filter(|&k| hits.label(k).is_some_and(colours::is_problem))
        .count()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn shading_darkens_by_the_angle() {
        let c = [200, 100, 64];
        assert_eq!(shade(c, [0.0; 3], [1.0, 0.0, 0.0]), c);
        assert_eq!(shade(c, [-1.0, 0.0, 0.0], [1.0, 0.0, 0.0]), c);
        assert_eq!(shade(c, [0.0, 1.0, 0.0], [1.0, 0.0, 0.0]), [50, 25, 16]);
    }
}
