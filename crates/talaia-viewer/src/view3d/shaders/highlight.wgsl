// The selection and the volume under the pointer, over the finished image (ported from
// llevant `shaders/highlight.wgsl`): selected volumes tinted and outlined, the hovered
// volume outlined. Neither needs tracing again.
// params[0]: selection colour (rgb) and tint (w);
// params[1]: hover colour (rgb) and whether the selection is outlined at all (w).

fn selected_at(p: vec2<i32>) -> bool {
    if !in_image(p) || hit_status(p) != ST_INSIDE {
        return false;
    }
    return is_selected(hit_volume(p));
}

fn hovered_group(p: vec2<i32>) -> u32 {
    if !in_image(p) || hit_status(p) != ST_INSIDE {
        return NONE;
    }
    let v = hit_volume(p);
    if v != NONE && (v == F.hovered.x || v == F.hovered.y || v == F.hovered.z || v == F.hovered.w) {
        return v;
    }
    return NONE;
}

fn border_sel(p: vec2<i32>, inside: bool, r: i32) -> bool {
    for (var k = 1; k <= r; k++) {
        let qs = array<vec2<i32>, 4>(
            p + vec2<i32>(k, 0),
            p - vec2<i32>(k, 0),
            p + vec2<i32>(0, k),
            p - vec2<i32>(0, k),
        );
        for (var i = 0; i < 4; i++) {
            let q = qs[i];
            if !in_image(q) {
                continue;
            }
            if selected_at(q) != inside {
                return true;
            }
        }
    }
    return false;
}

fn border_hov(p: vec2<i32>, here: u32, r: i32) -> bool {
    for (var k = 1; k <= r; k++) {
        let qs = array<vec2<i32>, 4>(
            p + vec2<i32>(k, 0),
            p - vec2<i32>(k, 0),
            p + vec2<i32>(0, k),
            p - vec2<i32>(0, k),
        );
        for (var i = 0; i < 4; i++) {
            let q = qs[i];
            if !in_image(q) {
                continue;
            }
            let other = hovered_group(q);
            if other != here && (here != NONE || other != NONE) {
                return true;
            }
        }
    }
    return false;
}

fn effect(p: vec2<i32>) -> vec4<f32> {
    var c = source(p);
    let sel = selected_at(p);
    let sel_rgb = F.params[0].rgb;
    if sel {
        c = vec4<f32>(mix(c.rgb, sel_rgb, F.params[0].w), c.a);
    }
    if F.params[1].w > 0.5 && border_sel(p, sel, 2) {
        return vec4<f32>(sel_rgb, 1.0);
    }
    let hov = hovered_group(p);
    if F.hovered.x != NONE && border_hov(p, hov, 1) {
        return vec4<f32>(mix(c.rgb, F.params[1].rgb, 0.85), 1.0);
    }
    return c;
}
