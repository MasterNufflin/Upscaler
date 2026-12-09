// Stage 4 (Pass 3): Unsharp Mask combine with threshold gating (avoids amplifying flat-area grain).

struct UsmParams {
    width: u32,
    height: u32,
    radius_px: i32,
    _pad0: u32,
    sigma: f32,
    amount: f32,
    threshold: f32,
    _pad1: f32,
}

@group(0) @binding(0) var orig_tex: texture_2d<f32>;
@group(0) @binding(1) var blur_tex: texture_2d<f32>;
@group(0) @binding(2) var dst_tex: texture_storage_2d<rgba16float, write>;
@group(0) @binding(3) var<uniform> params: UsmParams;

@compute @workgroup_size(16, 16, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    if gid.x >= params.width || gid.y >= params.height {
        return;
    }
    let pos = vec2<i32>(i32(gid.x), i32(gid.y));
    let orig = textureLoad(orig_tex, pos, 0);
    let blur = textureLoad(blur_tex, pos, 0);

    let diff = orig.rgb - blur.rgb;
    let abs_diff = abs(diff);
    let thr = max(params.threshold, 0.0);
    // Soft-thresholded high-pass signal: strictly 0 when |diff| <= threshold, smooth linear above.
    let excess = max(abs_diff - vec3<f32>(thr), vec3<f32>(0.0));
    let gated = sign(diff) * excess;

    let out_rgb = clamp(orig.rgb + params.amount * gated, vec3<f32>(0.0), vec3<f32>(1.0));
    textureStore(dst_tex, pos, vec4<f32>(out_rgb, orig.a));
}
