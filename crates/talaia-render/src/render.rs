//! Images of 3D views: each pixel's first hit ([`talaia::Geometry::render`]) coloured as
//! slices are and shaded flat, after llevant's `shade`, or for realistic colours lit
//! physically ([`crate::shading`]) (design.md, section 12, milestone 5).

use talaia::hit::{Hits, NO_HIT};
use talaia::vec3::dot;
use talaia::{Camera, Vec3};

use crate::colours::{self, BACKGROUND, ColourBy, Paint, Rgb};
use crate::looks::Appearance;
use crate::shading::{self, Rig};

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
/// misses [`BACKGROUND`], problems their stripes, everything shaded by its normal: flat,
/// or for realistic colours lit by its material's look under the camera's rig (misses
/// then a sky-to-ground background).
pub fn render_rgb(paint: &Paint<'_>, hits: &Hits, camera: &Camera) -> Vec<u8> {
    let n = camera.width * camera.height;
    assert_eq!(hits.len(), n, "one hit per pixel");
    let colours: Vec<Rgb> = hits.labels.iter().map(|l| paint.label_colour(l)).collect();
    let problems: Vec<bool> = hits.labels.iter().map(colours::is_problem).collect();
    let realistic = paint.by == ColourBy::Realistic;
    let looks: Vec<Option<Appearance>> = if realistic {
        let g = paint.geometry;
        hits.labels
            .iter()
            .map(|l| g.material_of(l).map(|m| paint.look(m)))
            .collect()
    } else {
        Vec::new()
    };
    let rig = Rig::new(camera);
    let mut img = Vec::with_capacity(3 * n);
    for k in 0..n {
        let (i, j) = (k % camera.width, k / camera.width);
        let id = hits.ids[k];
        let dir = camera.direction(i, j);
        let c = if id == NO_HIT {
            if realistic {
                shading::background(dir, rig.up)
            } else {
                BACKGROUND
            }
        } else if problems[id as usize] {
            shade(colours::problem(i as i64, j as i64), hits.normal[k], dir)
        } else if let Some(Some(a)) = looks.get(id as usize) {
            shading::shade_pbr(a, hits.normal[k], dir, &rig)
        } else {
            shade(colours[id as usize], hits.normal[k], dir)
        };
        img.extend_from_slice(&c);
    }
    if !hits.ghosts.is_empty() {
        crate::ghost::overlay(paint, &hits.ghosts, camera, &mut img);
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
