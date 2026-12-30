// The G-buffer of the 3D view (ported from llevant `shaders/resolve.wgsl`): per pixel
// of the full image, the hit of the full-resolution trace where its 8×8 block is
// refined, else the hit of the nearest pixel of the low-resolution trace, with
// tangent-plane depth interpolation (`on_plane`) and 8-direction give-up fill.

struct Cam {
    eye: vec4<f32>,
    fwd: vec4<f32>,
    right: vec4<f32>,
    up: vec4<f32>,
}

struct Resolve {
    // Full image width, height; low image width, height.
    size: vec4<u32>,
    // x: blocks per row of the mask; y: whether there are ghost records;
    // z: flags (bit 0 = low word 1 is entry index, bit 1 = full word 1 is entry index,
    //           bit 2 = full/mask active).
    blocks: vec4<u32>,
    // The camera traced.
    cam: Cam,
}

@group(0) @binding(0) var<uniform> R: Resolve;
@group(0) @binding(1) var<storage, read> low: array<u32>;
@group(0) @binding(2) var<storage, read> full: array<u32>;
@group(0) @binding(3) var<storage, read> mask: array<u32>;
@group(0) @binding(4) var<storage, read_write> gbuf: array<u32>;
@group(0) @binding(5) var<storage, read> entry_vol: array<u32>;

const G_WORDS: u32 = 8u;
const GHOST_WORDS: u32 = 4u;
const NONE: u32 = 0xffffffffu;
const ST_MISS: u32 = 3u;
const ST_STEPS: u32 = 4u;
const FLAG_LOW_ENTRY: u32 = 1u;
const FLAG_FULL_ENTRY: u32 = 2u;
const FLAG_HAS_FULL: u32 = 4u;

fn image_xy(p: vec2<u32>, size: vec2<u32>) -> vec2<f32> {
    let aspect = f32(size.x) / f32(size.y);
    let x = (2.0 * (f32(p.x) + 0.5) / f32(size.x) - 1.0) * aspect;
    let y = 1.0 - 2.0 * (f32(p.y) + 0.5) / f32(size.y);
    return vec2<f32>(x, y);
}

fn ray_dir(xy: vec2<f32>) -> vec3<f32> {
    let c = R.cam;
    if c.right.w > 0.0 {
        return c.fwd.xyz;
    }
    let v = xy * c.fwd.w;
    return normalize(c.fwd.xyz + v.x * c.right.xyz + v.y * c.up.xyz);
}

fn ray_origin(xy: vec2<f32>) -> vec3<f32> {
    let c = R.cam;
    if c.right.w > 0.0 {
        let v = xy * c.right.w;
        return c.eye.xyz + v.x * c.right.xyz + v.y * c.up.xyz;
    }
    return c.eye.xyz;
}

// Distance along full pixel `p`'s ray to the tangent plane of low pixel `l`'s hit,
// clamped to 5 times the gap between the low hit and `p`'s ray.
fn on_plane(p: vec2<u32>, l: vec2<u32>, t: f32, n: vec3<f32>) -> f32 {
    let lxy = image_xy(l, R.size.zw);
    let hit = ray_origin(lxy) + t * ray_dir(lxy);
    let fxy = image_xy(p, R.size.xy);
    let o = ray_origin(fxy);
    let d = ray_dir(fxy);
    let reach = 5.0 * length(o + t * d - hit);
    let dn = dot(d, n);
    var s = t;
    if abs(dn) > 1e-6 {
        s = dot(hit - o, n) / dn;
    }
    return max(clamp(s, t - reach, t + reach), 0.0);
}

@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let w = R.size.x;
    let h = R.size.y;
    if gid.x >= w || gid.y >= h {
        return;
    }
    let px = gid.y * w + gid.x;
    let out = G_WORDS * px;
    let ghosts = R.blocks.y != 0u;
    let flags = R.blocks.z;
    let gout = G_WORDS * w * h + GHOST_WORDS * px;
    if (flags & FLAG_HAS_FULL) != 0u && mask[(gid.y / 8u) * R.blocks.x + gid.x / 8u] != 0u {
        for (var k = 0u; k < G_WORDS; k++) {
            gbuf[out + k] = full[out + k];
        }
        if (flags & FLAG_FULL_ENTRY) != 0u {
            let e = full[out + 1u];
            gbuf[out + 1u] = select(NONE, entry_vol[e], e != NONE);
        }
        gbuf[out + 3u] = full[out + 3u] & 0xffu;
        if ghosts {
            for (var k = 0u; k < GHOST_WORDS; k++) {
                gbuf[gout + k] = full[gout + k];
            }
        }
        return;
    }
    var lx = min((gid.x * R.size.z) / w, R.size.z - 1u);
    var ly = min((gid.y * R.size.w) / h, R.size.w - 1u);
    if (low[G_WORDS * (ly * R.size.z + lx) + 3u] & 0xffu) == ST_STEPS {
        let offsets = array<vec2<i32>, 8>(
            vec2<i32>(1, 0), vec2<i32>(-1, 0), vec2<i32>(0, 1), vec2<i32>(0, -1),
            vec2<i32>(1, 1), vec2<i32>(-1, 1), vec2<i32>(1, -1), vec2<i32>(-1, -1),
        );
        let reach = array<i32, 8>(1, 2, 3, 4, 6, 8, 12, 16);
        var found = false;
        for (var r = 0u; r < 8u && !found; r++) {
            for (var k = 0u; k < 8u; k++) {
                let q = vec2<i32>(i32(lx), i32(ly)) + reach[r] * offsets[k];
                if q.x < 0 || q.y < 0 || q.x >= i32(R.size.z) || q.y >= i32(R.size.w) {
                    continue;
                }
                let qp = u32(q.y) * R.size.z + u32(q.x);
                if (low[G_WORDS * qp + 3u] & 0xffu) != ST_STEPS {
                    lx = u32(q.x);
                    ly = u32(q.y);
                    found = true;
                    break;
                }
            }
        }
    }
    let lp = ly * R.size.z + lx;
    let at = G_WORDS * lp;
    for (var k = 0u; k < G_WORDS; k++) {
        gbuf[out + k] = low[at + k];
    }
    if (flags & FLAG_LOW_ENTRY) != 0u {
        let e = low[at + 1u];
        gbuf[out + 1u] = select(NONE, entry_vol[e], e != NONE);
    }
    gbuf[out + 3u] = low[at + 3u] & 0xffu;
    let n = vec3<f32>(
        bitcast<f32>(low[at + 4u]),
        bitcast<f32>(low[at + 5u]),
        bitcast<f32>(low[at + 6u]),
    );
    let t = bitcast<f32>(low[at]);
    if (low[at + 3u] & 0xffu) != ST_MISS && any(n != vec3<f32>(0.0)) && t >= 0.0 && t < 1e30 {
        gbuf[out] = bitcast<u32>(on_plane(gid.xy, vec2<u32>(lx, ly), t, n));
    }
    if ghosts {
        let gat = G_WORDS * R.size.z * R.size.w + GHOST_WORDS * lp;
        for (var k = 0u; k < GHOST_WORDS; k++) {
            gbuf[gout + k] = low[gat + k];
        }
    }
}
