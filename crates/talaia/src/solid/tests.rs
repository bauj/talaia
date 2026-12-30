//! Each solid's program against a direct test of its definition, on random points away
//! from its boundary.

use super::*;
use crate::expr::{self, Tri};
use crate::surface::Side;

/// xorshift64*, for reproducible points.
struct Rng(u64);

impl Rng {
    fn next(&mut self) -> f64 {
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        (self.0.wrapping_mul(0x2545_F491_4F6C_DD1D) >> 11) as f64 / (1u64 << 53) as f64
    }
}

fn in_phi(phi: Phi, p: Vec3) -> bool {
    if phi.is_full() {
        return true;
    }
    let a = p[1].atan2(p[0]);
    (a - phi.start).rem_euclid(TAU) <= phi.delta
}

/// Crossing-number test, for any simple polygon.
fn in_polygon(poly: &[[f64; 2]], q: [f64; 2]) -> bool {
    let n = poly.len();
    let mut inside = false;
    for i in 0..n {
        let (a, b) = (poly[i], poly[(i + 1) % n]);
        if (a[1] > q[1]) != (b[1] > q[1]) {
            let x = a[0] + (q[1] - a[1]) / (b[1] - a[1]) * (b[0] - a[0]);
            if q[0] < x {
                inside = !inside;
            }
        }
    }
    inside
}

/// Linear interpolation between planes, for the section holding z.
fn sections_at(planes: &[ZPlane], z: f64) -> Vec<(f64, f64)> {
    let mut out = Vec::new();
    for w in planes.windows(2) {
        let (a, b) = if w[0].z <= w[1].z {
            (w[0], w[1])
        } else {
            (w[1], w[0])
        };
        if a.z < b.z && a.z <= z && z <= b.z {
            let t = (z - a.z) / (b.z - a.z);
            out.push((
                a.rmin + (b.rmin - a.rmin) * t,
                a.rmax + (b.rmax - a.rmax) * t,
            ));
        }
    }
    out
}

/// The definition of each solid, written directly.
fn contains(s: &Solid, p: Vec3) -> bool {
    let [x, y, z] = p;
    let rho = x.hypot(y);
    match *s {
        Solid::Box { dx, dy, dz } => x.abs() <= dx && y.abs() <= dy && z.abs() <= dz,
        Solid::Tube {
            rmin,
            rmax,
            dz,
            phi,
        } => z.abs() <= dz && rmin <= rho && rho <= rmax && in_phi(phi, p),
        Solid::Cone {
            rmin1,
            rmax1,
            rmin2,
            rmax2,
            dz,
            phi,
        } => {
            let t = (z + dz) / (2.0 * dz);
            z.abs() <= dz
                && rmin1 + (rmin2 - rmin1) * t <= rho
                && rho <= rmax1 + (rmax2 - rmax1) * t
                && in_phi(phi, p)
        }
        Solid::CutTube {
            rmin,
            rmax,
            dz,
            phi,
            low,
            high,
        } => {
            dot(low, [x, y, z + dz]) <= 0.0
                && dot(high, [x, y, z - dz]) <= 0.0
                && rmin <= rho
                && rho <= rmax
                && in_phi(phi, p)
        }
        Solid::Sphere {
            rmin,
            rmax,
            phi,
            theta_start,
            theta_delta,
        } => {
            let r = norm(p);
            let th = (z / r).acos();
            rmin <= r
                && r <= rmax
                && th >= theta_start
                && th <= theta_start + theta_delta
                && in_phi(phi, p)
        }
        Solid::Torus {
            rmin,
            rmax,
            rtor,
            phi,
        } => {
            let d = (rho - rtor).hypot(z);
            rmin <= d && d <= rmax && in_phi(phi, p)
        }
        Solid::Eltube { dx, dy, dz } => (x / dx).powi(2) + (y / dy).powi(2) <= 1.0 && z.abs() <= dz,
        Solid::Ellipsoid {
            ax,
            by,
            cz,
            zlo,
            zhi,
        } => {
            (x / ax).powi(2) + (y / by).powi(2) + (z / cz).powi(2) <= 1.0
                && zlo.is_none_or(|c| z >= c)
                && zhi.is_none_or(|c| z <= c)
        }
        Solid::Arb8 { .. } | Solid::Trd { .. } | Solid::Para { .. } | Solid::Trap { .. } => {
            let (vertices, dz) = s.arb8_vertices().expect("arb8-like");
            let t = (z + dz) / (2.0 * dz);
            let poly: Vec<[f64; 2]> = (0..4)
                .map(|i| {
                    let (a, b) = (vertices[i], vertices[i + 4]);
                    [a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t]
                })
                .collect();
            z.abs() <= dz && in_polygon(&poly, [x, y])
        }
        Solid::Polycone { phi, ref planes } => {
            in_phi(phi, p)
                && sections_at(planes, z)
                    .iter()
                    .any(|&(a, b)| a <= rho && rho <= b)
        }
        Solid::Polyhedra {
            phi,
            sides,
            ref planes,
        } => {
            if !in_phi(phi, p) {
                return false;
            }
            let delta = if phi.is_full() { TAU } else { phi.delta };
            let step = delta / sides as f64;
            let a = (y.atan2(x) - phi.start).rem_euclid(TAU);
            let k = ((a / step).floor() as u32).min(sides - 1);
            let u = phi.start + (k as f64 + 0.5) * step;
            let d = x * u.cos() + y * u.sin();
            sections_at(planes, z)
                .iter()
                .any(|&(lo, hi)| lo <= d && d <= hi)
        }
        Solid::Xtru {
            ref polygon,
            ref sections,
        } => sections.windows(2).any(|w| {
            let (a, b) = (w[0], w[1]);
            if !(a.z < b.z && a.z <= z && z <= b.z) {
                return false;
            }
            let t = (z - a.z) / (b.z - a.z);
            let s = a.scale + (b.scale - a.scale) * t;
            let o = [
                a.offset[0] + (b.offset[0] - a.offset[0]) * t,
                a.offset[1] + (b.offset[1] - a.offset[1]) * t,
            ];
            in_polygon(polygon, [(x - o[0]) / s, (y - o[1]) / s])
        }),
        Solid::Hype {
            rmin,
            rmax,
            inst,
            outst,
            dz,
        } => {
            let r2 = rho * rho;
            z.abs() <= dz
                && r2 <= rmax * rmax + (outst.tan() * z).powi(2)
                && r2 >= rmin * rmin + (inst.tan() * z).powi(2)
        }
        Solid::Paraboloid { rlo, rhi, dz } => {
            let k1 = (rhi * rhi - rlo * rlo) / (2.0 * dz);
            let k2 = (rhi * rhi + rlo * rlo) / 2.0;
            z.abs() <= dz && rho * rho <= k1 * z + k2
        }
        Solid::Elcone { dx, dy, zmax, zcut } => {
            let zc = zcut.min(zmax);
            z.abs() <= zc && (x / dx).powi(2) + (y / dy).powi(2) <= (zmax - z).powi(2)
        }
        Solid::GenericPolycone { phi, ref points } => {
            in_polygon(points, [rho, z]) && in_phi(phi, p)
        }
        _ => unreachable!(),
    }
}

/// Lower `s` and compare it with [`contains`] at `n` random points of its box (a bit
/// widened), skipping points within `margin` of a boundary (where moving the point by
/// `margin` along an axis changes the direct answer).
fn check(name: &str, s: &Solid, n: usize) {
    let mut shapes = Vec::new();
    let e = lower(s, &mut shapes).unwrap_or_else(|e| panic!("{name}: {e}"));
    let mut code = Vec::new();
    expr::lower(&e, &mut code).unwrap();
    let b = bbox(s);
    let grow = [0, 1, 2].map(|i| 0.1 * (b.hi[i] - b.lo[i]));
    let mut rng = Rng(0x9E37_79B9_7F4A_7C15 ^ name.len() as u64);
    let margin = 1e-6;
    let (mut ins, mut outs) = (0, 0);
    for _ in 0..n {
        let p =
            [0, 1, 2].map(|i| b.lo[i] - grow[i] + rng.next() * (b.hi[i] - b.lo[i] + 2.0 * grow[i]));
        let want = contains(s, p);
        let near = (0..6).any(|k| {
            let mut q = p;
            q[k / 2] += if k % 2 == 0 { margin } else { -margin };
            contains(s, q) != want
        });
        if near {
            continue;
        }
        if want {
            ins += 1;
            assert!(b.contains(p), "{name}: box misses {p:?}");
        } else {
            outs += 1;
        }
        let got = expr::eval(&code, p, None, &mut |i, pos| match (
            shapes[i as usize].side(p, 1e-9),
            pos,
        ) {
            (Side::On, _) => Tri::Unknown,
            (Side::Pos, true) | (Side::Neg, false) => Tri::True,
            _ => Tri::False,
        });
        let want_t = if want { Tri::True } else { Tri::False };
        assert_eq!(got, want_t, "{name} at {p:?}");
    }
    assert!(
        ins > n / 50 && outs > n / 50,
        "{name}: {ins} in, {outs} out"
    );
}

fn phi(start_deg: f64, delta_deg: f64) -> Phi {
    Phi {
        start: start_deg.to_radians(),
        delta: delta_deg.to_radians(),
    }
}

const N: usize = 20_000;

#[test]
fn boxes_tubes_cones() {
    check(
        "box",
        &Solid::Box {
            dx: 1.0,
            dy: 2.0,
            dz: 3.0,
        },
        N,
    );
    for (i, ph) in [
        Phi::FULL,
        phi(30.0, 100.0),
        phi(-40.0, 250.0),
        phi(200.0, 180.0),
    ]
    .into_iter()
    .enumerate()
    {
        check(
            &format!("tube {i}"),
            &Solid::Tube {
                rmin: 1.0,
                rmax: 3.0,
                dz: 2.0,
                phi: ph,
            },
            N,
        );
        check(
            &format!("solid tube {i}"),
            &Solid::Tube {
                rmin: 0.0,
                rmax: 3.0,
                dz: 2.0,
                phi: ph,
            },
            N,
        );
        check(
            &format!("cone {i}"),
            &Solid::Cone {
                rmin1: 0.5,
                rmax1: 1.0,
                rmin2: 2.0,
                rmax2: 4.0,
                dz: 3.0,
                phi: ph,
            },
            N,
        );
    }
    // A cone narrowing upwards to a point, an inner cylinder, a nearly flat slope.
    let cones = [
        (0.0, 4.0, 0.0, 0.0),
        (1.0, 4.0, 1.0, 2.0),
        (0.0, 3.0, 0.0, 3.0 + 1e-9),
        (2.0, 3.0, 0.0, 3.0),
    ];
    for (i, (rmin1, rmax1, rmin2, rmax2)) in cones.into_iter().enumerate() {
        check(
            &format!("cone shape {i}"),
            &Solid::Cone {
                rmin1,
                rmax1,
                rmin2,
                rmax2,
                dz: 2.5,
                phi: Phi::FULL,
            },
            N,
        );
    }
}

#[test]
fn cut_tubes() {
    check(
        "cutTube",
        &Solid::CutTube {
            rmin: 0.5,
            rmax: 2.0,
            dz: 3.0,
            phi: phi(10.0, 300.0),
            low: [0.0, -0.7, -0.71],
            high: [0.7, 0.0, 0.71],
        },
        N,
    );
}

#[test]
fn spheres_and_tori() {
    let thetas: [(f64, f64); 6] = [
        (0.0, 180.0),
        (20.0, 50.0),
        (0.0, 90.0),
        (90.0, 90.0),
        (30.0, 100.0),
        (100.0, 60.0),
    ];
    for (i, (t0, dt)) in thetas.into_iter().enumerate() {
        check(
            &format!("sphere {i}"),
            &Solid::Sphere {
                rmin: if i % 2 == 0 { 0.0 } else { 1.0 },
                rmax: 3.0,
                phi: if i < 3 { Phi::FULL } else { phi(45.0, 200.0) },
                theta_start: t0.to_radians(),
                theta_delta: dt.to_radians(),
            },
            N,
        );
    }
    check("orb", &Solid::orb(2.0), N);
    check(
        "torus",
        &Solid::Torus {
            rmin: 0.5,
            rmax: 1.0,
            rtor: 4.0,
            phi: phi(-30.0, 120.0),
        },
        N,
    );
    check(
        "solid torus",
        &Solid::Torus {
            rmin: 0.0,
            rmax: 1.5,
            rtor: 2.0,
            phi: Phi::FULL,
        },
        N,
    );
}

#[test]
fn quadric_solids() {
    check(
        "eltube",
        &Solid::Eltube {
            dx: 1.0,
            dy: 3.0,
            dz: 2.0,
        },
        N,
    );
    check(
        "ellipsoid",
        &Solid::Ellipsoid {
            ax: 1.0,
            by: 2.0,
            cz: 3.0,
            zlo: Some(-1.0),
            zhi: Some(2.5),
        },
        N,
    );
    check(
        "ellipsoid uncut",
        &Solid::Ellipsoid {
            ax: 2.0,
            by: 2.0,
            cz: 1.0,
            zlo: None,
            zhi: None,
        },
        N,
    );
    check(
        "hype",
        &Solid::Hype {
            rmin: 1.0,
            rmax: 2.0,
            inst: 0.3,
            outst: 0.6,
            dz: 3.0,
        },
        N,
    );
    check(
        "hype no hole",
        &Solid::Hype {
            rmin: 0.0,
            rmax: 2.0,
            inst: 0.0,
            outst: 0.6,
            dz: 3.0,
        },
        N,
    );
    check(
        "hype cone hole",
        &Solid::Hype {
            rmin: 0.0,
            rmax: 2.0,
            inst: 0.4,
            outst: 0.6,
            dz: 3.0,
        },
        N,
    );
    check(
        "paraboloid",
        &Solid::Paraboloid {
            rlo: 1.0,
            rhi: 3.0,
            dz: 2.0,
        },
        N,
    );
    check(
        "paraboloid down",
        &Solid::Paraboloid {
            rlo: 3.0,
            rhi: 0.5,
            dz: 2.0,
        },
        N,
    );
    check(
        "elcone",
        &Solid::Elcone {
            dx: 0.5,
            dy: 0.25,
            zmax: 4.0,
            zcut: 3.0,
        },
        N,
    );
    check(
        "elcone to apex",
        &Solid::Elcone {
            dx: 0.5,
            dy: 0.25,
            zmax: 2.0,
            zcut: 3.0,
        },
        N,
    );
}

#[test]
fn trd_para_trap() {
    let trd = Solid::trd(1.0, 2.0, 3.0, 0.5, 2.0);
    check("trd", &trd, N);
    let para = Solid::para(1.0, 2.0, 3.0, 0.3, 0.4, 1.1);
    check("para", &para, N);
    // The para against G4Para's own test.
    let (ta, tc, ts) = (
        0.3f64.tan(),
        0.4f64.tan() * 1.1f64.cos(),
        0.4f64.tan() * 1.1f64.sin(),
    );
    let mut shapes = Vec::new();
    let mut code = Vec::new();
    expr::lower(&lower(&para, &mut shapes).unwrap(), &mut code).unwrap();
    let mut rng = Rng(7);
    for _ in 0..N {
        let p = [0, 1, 2].map(|_| rng.next() * 12.0 - 6.0);
        let yy = p[1] - p[2] * ts;
        let xx = p[0] - yy * ta - p[2] * tc;
        let want = p[2].abs() < 3.0 && yy.abs() < 2.0 && xx.abs() < 1.0;
        let edge = (p[2].abs() - 3.0).abs() < 1e-6
            || (yy.abs() - 2.0).abs() < 1e-6
            || (xx.abs() - 1.0).abs() < 1e-5;
        if edge {
            continue;
        }
        let got = expr::eval(&code, p, None, &mut |i, pos| {
            (shapes[i as usize].side(p, 1e-9) == if pos { Side::Pos } else { Side::Neg }).into()
        });
        assert_eq!(got, if want { Tri::True } else { Tri::False }, "{p:?}");
    }
    check(
        "trap",
        &Solid::trap(3.0, 0.2, 0.7, 1.0, 0.8, 1.2, 0.1, 2.0, 1.6, 2.4, 0.1),
        N,
    );
    // Planar: every face is a plane.
    let mut shapes = Vec::new();
    lower(
        &Solid::trap(3.0, 0.2, 0.7, 1.0, 0.8, 1.2, 0.1, 2.0, 1.6, 2.4, 0.1),
        &mut shapes,
    )
    .unwrap();
    assert!(shapes.iter().all(|s| matches!(s, Shape::Plane { .. })));
}

impl From<bool> for Tri {
    fn from(b: bool) -> Tri {
        if b { Tri::True } else { Tri::False }
    }
}

#[test]
fn arb8s() {
    // Twisted: the top face turned by 30°, so the sides are ruled quadrics.
    let sq = |a: f64, r: f64| -> [[f64; 2]; 4] {
        [45.0f64, 135.0, 225.0, 315.0].map(|d| {
            let t = (d + a).to_radians();
            [r * t.cos(), r * t.sin()]
        })
    };
    let (lo, hi) = (sq(0.0, 2.0), sq(30.0, 1.5));
    let twisted = Solid::Arb8 {
        vertices: [lo[0], lo[1], lo[2], lo[3], hi[0], hi[1], hi[2], hi[3]],
        dz: 2.0,
    };
    check("twisted arb8", &twisted, N);
    let mut shapes = Vec::new();
    lower(&twisted, &mut shapes).unwrap();
    assert!(shapes.iter().any(|s| matches!(s, Shape::Quadric(_))));
    // Clockwise, as ROOT writes them, and degenerate: a wedge (two vertices equal at
    // both ends) and a pyramid (the top a point).
    let cw = Solid::Arb8 {
        vertices: [
            [-1.0, -1.0],
            [-1.0, 1.0],
            [1.0, 1.0],
            [1.0, -1.0],
            [-2.0, -1.0],
            [-2.0, 2.0],
            [0.5, 2.0],
            [0.5, -1.0],
        ],
        dz: 1.0,
    };
    check("clockwise arb8", &cw, N);
    let wedge = Solid::Arb8 {
        vertices: [
            [0.0, 0.0],
            [2.0, 0.0],
            [2.0, 0.0],
            [0.0, 2.0],
            [0.0, 0.0],
            [3.0, 0.0],
            [3.0, 0.0],
            [0.0, 1.0],
        ],
        dz: 1.0,
    };
    check("wedge arb8", &wedge, N);
    let pyramid = Solid::Arb8 {
        vertices: [
            [-1.0, -1.0],
            [1.0, -1.0],
            [1.0, 1.0],
            [-1.0, 1.0],
            [0.2, 0.1],
            [0.2, 0.1],
            [0.2, 0.1],
            [0.2, 0.1],
        ],
        dz: 1.0,
    };
    check("pyramid arb8", &pyramid, N);
    // A section that is convex at both ends but not at mid height is refused.
    let bow = Solid::Arb8 {
        vertices: [
            [-1.0, -1.0],
            [1.0, -1.0],
            [1.0, 1.0],
            [-1.0, 1.0],
            [1.0, 1.0],
            [-1.0, 1.0],
            [-1.0, -1.0],
            [1.0, -1.0],
        ],
        dz: 1.0,
    };
    assert!(lower(&bow, &mut Vec::new()).is_err());
}

fn zp(z: f64, rmin: f64, rmax: f64) -> ZPlane {
    ZPlane { z, rmin, rmax }
}

#[test]
fn polycones_and_polyhedra() {
    let planes = vec![
        zp(-3.0, 0.0, 1.0),
        zp(-1.0, 0.5, 2.0),
        zp(-1.0, 0.5, 3.0),
        zp(1.0, 1.0, 3.0),
        zp(3.0, 0.0, 1.5),
    ];
    let mut down = planes.clone();
    down.reverse();
    for (i, ph) in [Phi::FULL, phi(20.0, 90.0), phi(-60.0, 270.0)]
        .into_iter()
        .enumerate()
    {
        check(
            &format!("polycone {i}"),
            &Solid::Polycone {
                phi: ph,
                planes: planes.clone(),
            },
            N,
        );
        check(
            &format!("polycone down {i}"),
            &Solid::Polycone {
                phi: ph,
                planes: down.clone(),
            },
            N,
        );
        for sides in [1, 3, 6] {
            let delta = if ph.is_full() { TAU } else { ph.delta };
            if delta / sides as f64 >= PI {
                continue;
            }
            check(
                &format!("polyhedra {i} {sides}"),
                &Solid::Polyhedra {
                    phi: ph,
                    sides,
                    planes: planes.clone(),
                },
                N,
            );
        }
    }
    assert!(
        lower(
            &Solid::Polycone {
                phi: Phi::FULL,
                planes: vec![zp(0.0, 0.0, 1.0), zp(2.0, 0.0, 1.0), zp(1.0, 0.0, 1.0)]
            },
            &mut Vec::new()
        )
        .is_err()
    );
}

#[test]
fn generic_polycones() {
    // A C opening outwards (two rings in its middle slabs), touching the axis at the
    // bottom, with a flat step, a slanted inner wall and a point on the axis at the top.
    let c = vec![
        [0.0, -3.0],
        [3.0, -3.0],
        [3.0, -2.0],
        [1.5, -1.0],
        [1.0, 1.0],
        [2.5, 1.5],
        [2.5, 2.0],
        [3.0, 2.0],
        [2.0, 3.0],
        [0.5, 2.5],
        [0.0, 4.0],
    ];
    // A ring away from the axis whose radii cross back and forth: a zigzag inner wall.
    let ring = vec![
        [1.0, -2.0],
        [4.0, -2.0],
        [3.0, 0.0],
        [4.0, 2.0],
        [1.0, 2.0],
        [2.0, 1.0],
        [1.0, 0.0],
        [2.0, -1.0],
    ];
    // Two lobes at the same z joined by a thin neck: up to two rings per slab.
    let lobes = vec![
        [1.0, 0.0],
        [5.0, 0.0],
        [5.0, 3.0],
        [4.0, 3.0],
        [4.0, 1.0],
        [3.0, 1.0],
        [3.0, 3.0],
        [2.0, 3.0],
        [2.0, 1.0],
        [1.5, 1.0],
        [1.5, 3.0],
        [1.0, 3.0],
    ];
    for (name, pts) in [("c", c), ("ring", ring), ("lobes", lobes)] {
        let mut rev = pts.clone();
        rev.reverse();
        for (i, ph) in [Phi::FULL, phi(20.0, 90.0), phi(-60.0, 270.0)]
            .into_iter()
            .enumerate()
        {
            for (dir, points) in [("", &pts), (" reversed", &rev)] {
                check(
                    &format!("genericPolycone {name}{dir} {i}"),
                    &Solid::GenericPolycone {
                        phi: ph,
                        points: points.clone(),
                    },
                    N,
                );
            }
        }
    }
    let bad = |points: Vec<[f64; 2]>| {
        lower(
            &Solid::GenericPolycone {
                phi: Phi::FULL,
                points,
            },
            &mut Vec::new(),
        )
        .is_err()
    };
    assert!(bad(vec![[0.0, 0.0], [1.0, 0.0]]));
    assert!(bad(vec![[-1.0, 0.0], [1.0, 0.0], [1.0, 1.0]]));
    assert!(bad(vec![[0.0, 0.0], [1.0, 0.0], [2.0, 0.0]]));
    assert!(bad(vec![[0.0, 0.0], [1.0, 1.0], [1.0, 0.0], [0.0, 1.0]]));
}

#[test]
fn xtrus() {
    let sect = |z: f64, ox: f64, oy: f64, s: f64| XSection {
        z,
        offset: [ox, oy],
        scale: s,
    };
    // Convex, clockwise; then an L and a star (non-convex), with a step.
    let square = vec![[-1.0, -1.0], [-1.0, 1.0], [1.0, 1.0], [1.0, -1.0]];
    let ell = vec![
        [0.0, 0.0],
        [3.0, 0.0],
        [3.0, 1.0],
        [1.0, 1.0],
        [1.0, 3.0],
        [0.0, 3.0],
    ];
    let star: Vec<[f64; 2]> = (0..10)
        .map(|k| {
            let a = k as f64 * TAU / 10.0;
            let r = if k % 2 == 0 { 3.0 } else { 1.2 };
            [r * a.cos(), r * a.sin()]
        })
        .collect();
    let sections = vec![
        sect(-2.0, 0.0, 0.0, 1.0),
        sect(0.0, 0.5, -0.3, 1.5),
        sect(0.0, 0.5, -0.3, 0.8),
        sect(2.0, -0.4, 0.2, 1.2),
    ];
    for (name, poly) in [("square", square), ("ell", ell), ("star", star)] {
        check(
            &format!("xtru {name}"),
            &Solid::Xtru {
                polygon: poly,
                sections: sections.clone(),
            },
            N,
        );
    }
    // Self-crossing polygons are decomposed by the 2D even-odd rule (matching ROOT).
    let bowtie = vec![[0.0, 0.0], [1.0, 1.0], [1.0, 0.0], [0.0, 1.0]];
    let kink = vec![
        [0.0, 0.0],
        [4.0, 0.0],
        [4.1, 0.1],
        [3.9, 0.1],
        [4.0, 0.0],
        [4.0, 4.0],
        [0.0, 4.0],
    ];
    for (name, poly) in [("bowtie", bowtie), ("kink", kink)] {
        check(
            &format!("xtru {name}"),
            &Solid::Xtru {
                polygon: poly,
                sections: sections.clone(),
            },
            N,
        );
    }
}

/// Sector boxes hold every point of their sector and are no larger than needed: ranges
/// wrapping past 2π (ATLAS's 359.8° slices), ending exactly on an axis, hair-thin.
#[test]
fn sector_boxes_are_tight_and_hold_their_sectors() {
    let mut rng = Rng(0x5DEECE66D);
    for (start, delta) in [
        (359.82421875, 0.3515625),
        (357.1875, 5.625),
        (0.0, 90.0),
        (90.0, 180.0),
        (-45.0, 10.0),
        (170.0, 20.0),
        (12.0, 1e-4),
        (30.0, 300.0),
    ] {
        let p = phi(start, delta);
        let (rin, rout) = (150.0, 197.0);
        let [x0, x1, y0, y1] = sector(rin, rout, p);
        let (mut lo, mut hi) = ([f64::INFINITY; 2], [f64::NEG_INFINITY; 2]);
        for _ in 0..20_000 {
            let r = rin + rng.next() * (rout - rin);
            let a = p.start + rng.next() * p.delta;
            let q = [r * a.cos(), r * a.sin()];
            assert!(
                q[0] >= x0 && q[0] <= x1 && q[1] >= y0 && q[1] <= y1,
                "{start}+{delta}: {q:?} outside {x0} {x1} {y0} {y1}"
            );
            for i in 0..2 {
                lo[i] = lo[i].min(q[i]);
                hi[i] = hi[i].max(q[i]);
            }
        }
        // Tight: within 2 % of the extent sampled (plus a hair for thin sectors).
        let slack = |a: f64, b: f64| (a - b).abs() <= 0.02 * rout;
        assert!(
            slack(x0, lo[0]) && slack(x1, hi[0]) && slack(y0, lo[1]) && slack(y1, hi[1]),
            "{start}+{delta}: box {x0} {x1} {y0} {y1}, points {lo:?} {hi:?}"
        );
    }
}
