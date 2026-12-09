// Stage 1: Edge-preserving Bilateral Filter (spatial + range Gaussian).
// Prepended with fp/fp3/fp4 header (f16 when SHADER_F16 supported, f32 fallback).

struct BilateralParams {
    width: u32,
    height: u32,
    radius: i32,
    preserve_alpha: u32,
    spatial_sigma: f32,
    range_sigma: f32,
    strength: f32,
    _pad: f32,
}

@group(0) @binding(0) var src_tex: texture_2d<f32>;
@group(0) @binding(1) var dst_tex: texture_storage_2d<rgba16float, write>;
@group(0) @binding(2) var<uniform> params: BilateralParams;

@compute @workgroup_size(16, 16, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    if gid.x >= params.width || gid.y >= params.height {
        return;
    }
    let pos = vec2<i32>(i32(gid.x), i32(gid.y));
    let max_x = i32(params.width) - 1;
    let max_y = i32(params.height) - 1;

    let center4 = textureLoad(src_tex, pos, 0);
    let center = fp3(center4.rgb);

    let sigma_s = max(params.spatial_sigma, 0.25);
    let sigma_r = max(params.range_sigma, 0.005);
    let inv_2s2 = 0.5 / (sigma_s * sigma_s);
    let inv_2r2 = 0.5 / (sigma_r * sigma_r);
    let rad = clamp(params.radius, 1, 6);

    var sum_rgb = vec3<f32>(0.0);
    var sum_w = 0.0;

    for (var dy: i32 = -rad; dy <= rad; dy = dy + 1) {
        let sy = clamp(pos.y + dy, 0, max_y);
        let dy2 = f32(dy * dy);
        for (var dx: i32 = -rad; dx <= rad; dx = dx + 1) {
            let sx = clamp(pos.x + dx, 0, max_x);
            let sample_rgb = fp3(textureLoad(src_tex, vec2<i32>(sx, sy), 0).rgb);
            let diff = sample_rgb - center;
            let range_d2 = f32(dot(diff, diff)) * (1.0 / 3.0);
            let spatial_d2 = f32(dx * dx) + dy2;
            let w = exp(-(spatial_d2 * inv_2s2 + range_d2 * inv_2r2));
            sum_rgb = sum_rgb + vec3<f32>(sample_rgb) * w;
            sum_w = sum_w + w;
        }
    }

    let filtered = sum_rgb / max(sum_w, 1e-6);
    let out_rgb = mix(center4.rgb, filtered, clamp(params.strength, 0.0, 1.0));
    textureStore(dst_tex, pos, vec4<f32>(out_rgb, center4.a));
}
