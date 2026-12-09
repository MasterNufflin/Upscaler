// Stage 4 (Pass 1 & 2): Separable Gaussian blur for Unsharp Mask.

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

@group(0) @binding(0) var src_tex: texture_2d<f32>;
@group(0) @binding(1) var dst_tex: texture_storage_2d<rgba16float, write>;
@group(0) @binding(2) var<uniform> params: UsmParams;

fn blur_1d(gid: vec3<u32>, horizontal: bool) {
    if gid.x >= params.width || gid.y >= params.height {
        return;
    }

    let max_i = select(i32(params.height) - 1, i32(params.width) - 1, horizontal);
    let base_i = select(i32(gid.y), i32(gid.x), horizontal);
    let rad = clamp(params.radius_px, 1, 12);
    let sigma = max(params.sigma, 0.25);
    let inv_2s2 = 0.5 / (sigma * sigma);

    var sum_rgb = vec3<f32>(0.0);
    var sum_w = 0.0;
    let center_a = textureLoad(src_tex, vec2<i32>(i32(gid.x), i32(gid.y)), 0).a;

    for (var d: i32 = -rad; d <= rad; d = d + 1) {
        let ci = clamp(base_i + d, 0, max_i);
        let coord = select(vec2<i32>(i32(gid.x), ci), vec2<i32>(ci, i32(gid.y)), horizontal);
        let w = exp(-f32(d * d) * inv_2s2);
        let s = vec3<f32>(fp3(textureLoad(src_tex, coord, 0).rgb));
        sum_rgb = sum_rgb + s * w;
        sum_w = sum_w + w;
    }

    textureStore(
        dst_tex,
        vec2<i32>(i32(gid.x), i32(gid.y)),
        vec4<f32>(sum_rgb / max(sum_w, 1e-6), center_a),
    );
}

@compute @workgroup_size(16, 16, 1)
fn blur_h(@builtin(global_invocation_id) gid: vec3<u32>) {
    blur_1d(gid, true);
}

@compute @workgroup_size(16, 16, 1)
fn blur_v(@builtin(global_invocation_id) gid: vec3<u32>) {
    blur_1d(gid, false);
}
