//! The fast path against brute force on random scenes (llevant's contract: exactly the
//! labels of the reference), and the same results for any thread count.

use super::*;
use crate::geometry::{Builder, Placement, Volume, VolumeKind};
use crate::reference;
use crate::solid::{BoolOp, Phi, Solid};
use crate::transform::rotation;

struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        // xorshift64*
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        self.0.wrapping_mul(0x2545f4914f6cdd1d)
    }
    fn f(&mut self, lo: f64, hi: f64) -> f64 {
        lo + (hi - lo) * (self.next() >> 11) as f64 / (1u64 << 53) as f64
    }
    fn below(&mut self, n: usize) -> usize {
        (self.next() % n as u64) as usize
    }
    fn chance(&mut self, p: f64) -> bool {
        self.f(0.0, 1.0) < p
    }
}

fn primitive(r: &mut Rng, lo: f64, hi: f64) -> Solid {
    let s = r.f(lo, hi);
    let phi = if r.chance(0.3) {
        Phi {
            start: r.f(0.0, 6.0),
            delta: r.f(0.5, 5.0),
        }
    } else {
        Phi::FULL
    };
    match r.below(4) {
        0 => Solid::Box {
            dx: s * r.f(0.3, 1.0),
            dy: s * r.f(0.3, 1.0),
            dz: s * r.f(0.3, 1.0),
        },
        1 => {
            let rmax = s * r.f(0.4, 1.0);
            Solid::Tube {
                rmin: if r.chance(0.4) {
                    rmax * r.f(0.2, 0.8)
                } else {
                    0.0
                },
                rmax,
                dz: s * r.f(0.3, 1.0),
                phi,
            }
        }
        2 => Solid::Sphere {
            rmin: 0.0,
            rmax: s * r.f(0.4, 1.0),
            phi,
            theta_start: 0.0,
            theta_delta: std::f64::consts::PI,
        },
        _ => Solid::Cone {
            rmin1: 0.0,
            rmax1: s * r.f(0.2, 1.0),
            rmin2: 0.0,
            rmax2: s * r.f(0.2, 1.0),
            dz: s * r.f(0.3, 1.0),
            phi,
        },
    }
}

/// Mother → daughter, the daughter centred at `c` in its mother, rotated, maybe mirrored.
fn transform(r: &mut Rng, reach: f64) -> Affine {
    let c = [0, 1, 2].map(|_| r.f(-reach, reach));
    let axis = [0, 1, 2].map(|_| r.f(-1.0, 1.0));
    let mut lin = if r.chance(0.3) {
        [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]
    } else {
        rotation(axis, r.f(0.0, 360.0))
    };
    if r.chance(0.15) {
        // A mirror: negate one row, which keeps the rows orthonormal.
        let k = r.below(3);
        lin[k] = lin[k].map(|x| -x);
    }
    let disp = [0, 1, 2].map(|i| -(lin[i][0] * c[0] + lin[i][1] * c[1] + lin[i][2] * c[2]));
    Affine::new(lin, disp).unwrap()
}

/// A random scene: leaves, nested envelopes, assemblies, MANY placements, overlaps,
/// an unsupported solid, volumes sharing placements, in a world box of half size 20.
fn scene(seed: u64) -> Geometry {
    let mut r = Rng(seed.wrapping_mul(0x9e3779b97f4a7c15) | 1);
    let mut b = Builder::new();
    b.add_material("m");
    let mut solids = Vec::new();
    for i in 0..10 {
        let s = primitive(&mut r, 0.5, 3.0);
        solids.push(b.add_solid(format!("s{i}"), &s));
    }
    // A boolean and an unsupported solid.
    let (a, c) = (solids[0], solids[1]);
    let ta = Affine::IDENTITY;
    let tb = transform(&mut r, 1.0);
    let op = [BoolOp::Union, BoolOp::Subtraction, BoolOp::Intersection][r.below(3)];
    solids.push(b.add_solid(
        "bool",
        &Solid::Boolean {
            op,
            a,
            b: c,
            ta,
            tb,
        },
    ));
    solids.push(b.add_solid(
        "unsupported",
        &Solid::Unsupported {
            what: "a test solid".into(),
            bbox: Aabb {
                lo: [-0.7; 3],
                hi: [0.7; 3],
            },
        },
    ));
    let mut volumes: Vec<u32> = Vec::new();
    let placed = |r: &mut Rng, b: &mut Builder, volumes: &[u32], n: usize, reach: f64| {
        let pl: Vec<Placement> = (0..n)
            .map(|k| Placement {
                name: format!("p{k}"),
                copy_number: k as i64,
                volume: volumes[r.below(volumes.len())],
                transform: transform(r, reach),
                many: r.chance(0.2),
            })
            .collect();
        b.add_placements(pl)
    };
    for (i, &s) in solids.iter().enumerate() {
        volumes.push(b.add_volume(Volume {
            name: format!("leaf{i}"),
            kind: VolumeKind::Solid {
                solid: s,
                material: 0,
            },
            placements: 0..0,
        }));
    }
    // Envelopes and assemblies, each over earlier volumes: no cycles.
    for i in 0..12 {
        let n = 1 + r.below(5);
        let range = placed(&mut r, &mut b, &volumes, n, 3.0);
        let assembly = r.chance(0.25);
        let kind = if assembly {
            VolumeKind::Assembly
        } else {
            let big = b.add_solid(format!("env{i}"), &primitive(&mut r, 3.0, 5.0));
            VolumeKind::Solid {
                solid: big,
                material: 0,
            }
        };
        volumes.push(b.add_volume(Volume {
            name: format!("v{i}"),
            kind: kind.clone(),
            placements: range.clone(),
        }));
        // A volume sharing these placements, as a division cell does.
        if !assembly && r.chance(0.3) {
            let other = b.add_solid(format!("cell{i}"), &primitive(&mut r, 3.0, 5.0));
            volumes.push(b.add_volume(Volume {
                name: format!("c{i}"),
                kind: VolumeKind::Solid {
                    solid: other,
                    material: 0,
                },
                placements: range,
            }));
        }
    }
    let n = 6 + r.below(10);
    let range = placed(&mut r, &mut b, &volumes, n, 12.0);
    let world_kind = if r.chance(0.15) {
        VolumeKind::Assembly
    } else {
        let w = b.add_solid(
            "world",
            &Solid::Box {
                dx: 20.0,
                dy: 20.0,
                dz: 20.0,
            },
        );
        VolumeKind::Solid {
            solid: w,
            material: 0,
        }
    };
    let world = b.add_volume(Volume {
        name: "world".into(),
        kind: world_kind,
        placements: range,
    });
    b.build(world).unwrap()
}

/// Points of the world: uniform, inside random placed solids, and on box faces.
fn points(g: &Geometry, seed: u64, n: usize) -> Vec<Vec3> {
    let mut r = Rng(seed.wrapping_mul(0xd1b54a32d192ed03) | 1);
    (0..n)
        .map(|_| {
            if r.chance(0.3) {
                return [0, 1, 2].map(|_| r.f(-22.0, 22.0));
            }
            // Walk down from the world.
            let mut v = g.world;
            let mut t = Affine::IDENTITY;
            loop {
                let pls = g.placements_of(v);
                if pls.is_empty()
                    || (r.chance(0.3) && g.volumes[v as usize].kind != VolumeKind::Assembly)
                {
                    break;
                }
                let pl = &pls[r.below(pls.len())];
                t = pl.transform.compose(&t);
                v = pl.volume;
            }
            let VolumeKind::Solid { solid, .. } = g.volumes[v as usize].kind else {
                return [0.0; 3];
            };
            let bb = g.solids[solid as usize].bbox;
            if !bb.is_finite() {
                return [0.0; 3];
            }
            let mut q = [0, 1, 2].map(|i| r.f(bb.lo[i], bb.hi[i]));
            if r.chance(0.25) {
                // On the solid's surface: bisect between a point inside and one outside.
                let q2 = [0, 1, 2].map(|i| r.f(bb.lo[i], bb.hi[i]));
                let inside = |p| g.contains(solid, p) == Contains::Inside;
                if inside(q) != inside(q2) {
                    let (mut a, mut b) = (q, q2);
                    for _ in 0..60 {
                        let m = [0, 1, 2].map(|i| 0.5 * (a[i] + b[i]));
                        if inside(m) == inside(a) {
                            a = m;
                        } else {
                            b = m;
                        }
                    }
                    q = a;
                }
            }
            t.inverse().apply(q)
        })
        .collect()
}

#[test]
fn fast_locate_is_brute_force() {
    let mut tally = HashMap::new();
    for seed in 0..60 {
        let g = scene(seed);
        let pts = points(&g, seed, 3000);
        let loc = g.locate(&pts);
        for (i, &p) in pts.iter().enumerate() {
            let want = reference::locate(&g, p);
            assert_eq!(loc.label(i), &want, "seed {seed}, point {i} {p:?}");
            assert_eq!(g.locate_point(p), want);
            *tally.entry(want.status).or_insert(0usize) += 1;
        }
    }
    // Every status but too-deep is exercised.
    for s in [
        Status::Inside,
        Status::Overlap,
        Status::OnSurface,
        Status::Outside,
        Status::Unsupported,
    ] {
        assert!(tally.get(&s).copied().unwrap_or(0) > 20, "{s:?}: {tally:?}");
    }
}

#[test]
fn many_placements_through_the_fast_path() {
    // The MANY scene of the reference's tests: first defined on a tie, deepest wins.
    let mut found = 0;
    for seed in 0..60 {
        let g = scene(seed);
        let pts = points(&g, seed + 1000, 2000);
        let loc = g.locate(&pts);
        for (i, &p) in pts.iter().enumerate() {
            let l = loc.label(i);
            let many = l.path.iter().any(|&pl| g.placements[pl as usize].many);
            found += usize::from(many && l.status == Status::Inside);
            assert_eq!(l, &reference::locate(&g, p));
        }
    }
    assert!(found > 100, "{found} points in MANY placements");
}

#[test]
fn results_do_not_depend_on_thread_count() {
    let g = scene(7);
    let pts = points(&g, 7, 20_000);
    let run = |n| {
        rayon::ThreadPoolBuilder::new()
            .num_threads(n)
            .build()
            .unwrap()
            .install(|| g.locate(&pts))
    };
    let one = run(1);
    assert!(one.labels.len() > 10);
    assert_eq!(one, run(4));
    assert_eq!(one, run(7));
}

#[test]
fn shared_placements_share_a_level() {
    let g = scene(3);
    let shared = g
        .volumes
        .iter()
        .enumerate()
        .filter(|(_, v)| v.name.starts_with('c'))
        .count();
    let solid_volumes = g
        .volumes
        .iter()
        .enumerate()
        .filter(|&(i, v)| v.kind != VolumeKind::Assembly || i as u32 == g.world)
        .count();
    assert!(g.search().levels().len() <= solid_volumes - shared);
}

#[test]
fn labels_round_trip_through_their_keys() {
    let l = Label {
        status: Status::Overlap,
        path: vec![3, 9],
        involved: vec![vec![1], vec![4, 5, 6]],
    };
    let mut k = Vec::new();
    encode(&l, &mut k);
    assert_eq!(decode(&k), l);
}
