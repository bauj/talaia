// Base colours (ported from llevant `shaders/colour.wgsl` with talaia's tuned PBR
// sky/background constants from `talaia-render/src/shading.rs`):
// params[0].x > 0.5: realistic PBR shading;
// params[0].y > 0.5: ColourBy::Depth (viridis ramp over hit_path_len / params[0].z).

const PI: f32 = 3.14159265;
const KEY: f32 = 2.6;
const FILL: f32 = 0.7;
const EXPOSURE: f32 = 0.7;
const SKY: vec3<f32> = vec3<f32>(0.40, 0.43, 0.48);
const GROUND: vec3<f32> = vec3<f32>(0.22, 0.21, 0.20);
const WATER_F0: f32 = 0.02;
const BG_TOP: vec3<f32> = vec3<f32>(96.0 / 255.0, 100.0 / 255.0, 106.0 / 255.0);
const BG_BOTTOM: vec3<f32> = vec3<f32>(34.0 / 255.0, 35.0 / 255.0, 38.0 / 255.0);

fn srgb_to_linear(c: vec3<f32>) -> vec3<f32> {
    return select(pow((c + 0.055) / 1.055, vec3<f32>(2.4)), c / 12.92, c <= vec3<f32>(0.04045));
}

fn linear_to_srgb(x: vec3<f32>) -> vec3<f32> {
    let c = clamp(x, vec3<f32>(0.0), vec3<f32>(1.0));
    return select(1.055 * pow(c, vec3<f32>(1.0 / 2.4)) - 0.055, 12.92 * c, c <= vec3<f32>(0.0031308));
}

fn aces(x: vec3<f32>) -> vec3<f32> {
    return clamp((x * (2.51 * x + 0.03)) / (x * (2.43 * x + 0.59) + 0.14), vec3<f32>(0.0), vec3<f32>(1.0));
}

fn environment(d: vec3<f32>, up: vec3<f32>, roughness: f32) -> vec3<f32> {
    let w = 0.15 + 0.85 * roughness;
    let t = clamp(0.5 + 0.5 * dot(d, up) / w, 0.0, 1.0);
    return mix(GROUND, SKY, t);
}

fn env_brdf(f0: vec3<f32>, roughness: f32, nov: f32) -> vec3<f32> {
    let c0 = vec4<f32>(-1.0, -0.0275, -0.572, 0.022);
    let c1 = vec4<f32>(1.0, 0.0425, 1.04, -0.04);
    let r = roughness * c0 + c1;
    let a004 = min(r.x * r.x, exp2(-9.28 * nov)) * r.x + r.y;
    let a = -1.04 * a004 + r.z;
    let b = 1.04 * a004 + r.w;
    return f0 * a + b;
}

fn direct(albedo: vec3<f32>, rough: f32, metal: f32, f0: vec3<f32>, n: vec3<f32>, v: vec3<f32>, l: vec3<f32>, e: f32) -> vec3<f32> {
    let nol = dot(n, l);
    if nol <= 0.0 {
        return vec3<f32>(0.0);
    }
    let nov = max(dot(n, v), 1e-4);
    let h = normalize(v + l);
    let noh = max(dot(n, h), 0.0);
    let voh = max(dot(v, h), 0.0);
    let a = rough * rough;
    let a2 = a * a;
    let dd = noh * noh * (a2 - 1.0) + 1.0;
    let d = a2 / (PI * dd * dd);
    let k = (rough + 1.0) * (rough + 1.0) / 8.0;
    let g = (nol / (nol * (1.0 - k) + k)) * (nov / (nov * (1.0 - k) + k));
    let x = 1.0 - voh;
    let fw = x * x * x * x * x;
    let f = f0 + (vec3<f32>(1.0) - f0) * fw;
    let spec = d * g / (4.0 * nol * nov);
    return ((vec3<f32>(1.0) - f) * (1.0 - metal) * albedo / PI + f * spec) * e * nol;
}

fn key_light() -> vec3<f32> {
    return normalize(-0.45 * F.right.xyz + 0.65 * F.up.xyz - 0.6 * F.fwd.xyz);
}

fn fill_light() -> vec3<f32> {
    return normalize(0.7 * F.right.xyz + 0.05 * F.up.xyz - 0.7 * F.fwd.xyz);
}

fn pbr(albedo: vec3<f32>, roughness: f32, metalness: f32, n: vec3<f32>, v: vec3<f32>) -> vec3<f32> {
    let u = F.up.xyz;
    let key = key_light();
    let fill = fill_light();
    let rough = clamp(roughness, 0.04, 1.0);
    let metal = clamp(metalness, 0.0, 1.0);
    let f0 = mix(vec3<f32>(0.04), albedo, metal);
    var c = direct(albedo, rough, metal, f0, n, v, key, KEY) + direct(albedo, rough, metal, f0, n, v, fill, FILL);
    let nov = max(dot(n, v), 1e-4);
    let diffuse = environment(n, u, 1.0);
    let refl = n * (2.0 * dot(n, v)) - v;
    let spec_env = environment(refl, u, rough);
    let brdf = env_brdf(f0, rough, nov);
    c += (1.0 - metal) * albedo * diffuse + brdf * spec_env;
    return c;
}

fn clear(albedo: vec3<f32>, roughness: f32, n: vec3<f32>, v: vec3<f32>) -> vec3<f32> {
    let u = F.up.xyz;
    let rough = clamp(roughness, 0.04, 1.0);
    let f0 = vec3<f32>(WATER_F0);
    let zero = vec3<f32>(0.0);
    var c = direct(zero, rough, 0.0, f0, n, v, key_light(), KEY) + direct(zero, rough, 0.0, f0, n, v, fill_light(), FILL);
    let nov = max(dot(n, v), 1e-4);
    let refl = n * (2.0 * dot(n, v)) - v;
    let spec_env = environment(refl, u, rough);
    let brdf = env_brdf(f0, rough, nov);
    let sky = mix(GROUND, SKY, 0.75);
    let body = albedo * (sky + 0.35 * KEY);
    c += (vec3<f32>(1.0) - brdf) * body + brdf * spec_env;
    return c;
}

fn surface(albedo: vec3<f32>, m: vec3<f32>, n: vec3<f32>, v: vec3<f32>) -> vec3<f32> {
    var c: vec3<f32>;
    if m.z >= 1.0 {
        c = clear(albedo, m.x, n, v);
    } else {
        c = pbr(albedo, m.x, m.y, n, v);
        if m.z > 0.0 {
            c = mix(c, clear(albedo, m.x, n, v), m.z);
        }
    }
    return linear_to_srgb(aces(EXPOSURE * c));
}

fn depth_ramp(x_in: f32) -> vec3<f32> {
    let stops = array<vec3<f32>, 9>(
        vec3<f32>(68.0, 1.0, 84.0) / 255.0,
        vec3<f32>(71.0, 44.0, 122.0) / 255.0,
        vec3<f32>(59.0, 81.0, 139.0) / 255.0,
        vec3<f32>(44.0, 113.0, 142.0) / 255.0,
        vec3<f32>(33.0, 144.0, 141.0) / 255.0,
        vec3<f32>(39.0, 173.0, 129.0) / 255.0,
        vec3<f32>(92.0, 200.0, 99.0) / 255.0,
        vec3<f32>(170.0, 220.0, 50.0) / 255.0,
        vec3<f32>(253.0, 231.0, 37.0) / 255.0,
    );
    let x = clamp(x_in, 0.0, 1.0) * 8.0;
    let k = min(u32(floor(x)), 7u);
    let f = x - f32(k);
    return mix(stops[k], stops[k + 1u], f);
}

fn effect(p: vec2<i32>) -> vec4<f32> {
    let pbr_on = F.params[0].x > 0.5;
    let depth_on = F.params[0].y > 0.5;
    let status = hit_status(p);
    let d = ray_dir(p);
    if status == ST_MISS {
        if pbr_on {
            let t = clamp(0.5 + 0.5 * dot(d, F.up.xyz), 0.0, 1.0);
            return vec4<f32>(mix(BG_BOTTOM, BG_TOP, t), 1.0);
        }
        return F.background;
    }
    var base = vec4<f32>(1.0, 0.0, 1.0, 1.0);
    let vol = hit_volume(p);
    let n = hit_normal(p);
    if status == ST_INSIDE && vol != NONE {
        if depth_on {
            let max_d = max(F.params[0].z, 1.0);
            base = vec4<f32>(depth_ramp(f32(hit_path_len(p)) / max_d), 1.0);
        } else {
            base = volume_colour(vol);
        }
        if pbr_on {
            let m = volume_material(vol);
            let v = -d;
            let nn = select(n, v, all(n == vec3<f32>(0.0)));
            return vec4<f32>(surface(srgb_to_linear(base.rgb), m, nn, v), 1.0);
        }
    } else if status == ST_STEPS {
        base = vec4<f32>(0.6, 0.6, 0.6, 1.0);
    } else {
        base = vec4<f32>(problem_stripe(p), 1.0);
    }
    var s = 1.0;
    if any(n != vec3<f32>(0.0)) {
        s = 0.25 + 0.75 * abs(dot(n, d));
    }
    return vec4<f32>(base.rgb * s, 1.0);
}
