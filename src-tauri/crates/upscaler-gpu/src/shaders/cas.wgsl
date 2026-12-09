// Stage 4: AMD FidelityFX Contrast Adaptive Sharpening (CAS).
// Adaptively boosts local contrast with headroom protection, preserving alpha strictly.

struct CasParams {
    width: u32,
    height: u32,
    amount: f32,
    _pad: f32,
}

@group(0) @binding(0) var src_tex: texture_2d<f32>;
@group(0) @binding(1) var dst_tex: texture_storage_2d<rgba16float, write>;
@group(0) @binding(2) var<uniform> params: CasParams;

fn load_rgb(x: i32, y: i32, w: i32, h: i32) -> vec3<f32> {
    return vec3<f32>(fp3(textureLoad(src_tex, vec2<i32>(clamp(x, 0, w - 1), clamp(y, 0, h - 1)), 0).rgb));
}

@compute @workgroup_size(16, 16, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    if gid.x >= params.width || gid.y >= params.height {
        return;
    }

    let w = i32(params.width);
    let h = i32(params.height);
    let px = i32(gid.x);
    let py = i32(gid.y);

    let center4 = textureLoad(src_tex, vec2<i32>(px, py), 0);
    let a = load_rgb(px - 1, py - 1, w, h);
    let b = load_rgb(px, py - 1, w, h);
    let c = load_rgb(px + 1, py - 1, w, h);
    let d = load_rgb(px - 1, py, w, h);
    let e = center4.rgb;
    let f = load_rgb(px + 1, py, w, h);
    let g = load_rgb(px - 1, py + 1, w, h);
    let hh = load_rgb(px, py + 1, w, h);
    let i = load_rgb(px + 1, py + 1, w, h);

    // Soft min and max (average of cross + 3x3 box)
    var mn = min(min(min(d, e), min(f, b)), hh);
    let mn2 = min(mn, min(min(a, c), min(g, i)));
    mn = mn + mn2;

    var mx = max(max(max(d, e), max(f, b)), hh);
    let mx2 = max(mx, max(max(a, c), max(g, i)));
    mx = mx + mx2;

    // Smooth adaptive amplification
    let rcp_m = vec3<f32>(1.0) / max(mx, vec3<f32>(1e-5));
    var amp = clamp(min(mn, vec3<f32>(2.0) - mx) * rcp_m, vec3<f32>(0.0), vec3<f32>(1.0));
    amp = sqrt(amp);

    let peak = -1.0 / mix(8.0, 5.0, clamp(params.amount, 0.0, 1.0));
    let w_rgb = amp * peak;
    let rcp_w = vec3<f32>(1.0) / max(vec3<f32>(1.0) + 4.0 * w_rgb, vec3<f32>(1e-5));

    let out_rgb = clamp((w_rgb * (b + d + f + hh) + e) * rcp_w, vec3<f32>(0.0), vec3<f32>(1.0));
    textureStore(dst_tex, vec2<i32>(px, py), vec4<f32>(out_rgb, center4.a));
}
