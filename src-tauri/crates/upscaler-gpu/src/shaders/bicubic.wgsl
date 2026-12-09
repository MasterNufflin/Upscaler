// Stage 2: Separable 2-pass Bicubic resampling (Mitchell-Netravali / Catmull-Rom).
// Supports arbitrary upscaling and alias-free downscaling.

struct ResampleParams {
    src_width: u32,
    src_height: u32,
    dst_width: u32,
    dst_height: u32,
    axis: u32,
    anti_ringing: u32,
    param0: f32, // Mitchell B (e.g. 1/3 for Mitchell-Netravali, 0.0 for Catmull-Rom)
    param1: f32, // Mitchell C (e.g. 1/3 for Mitchell-Netravali, 0.5 for Catmull-Rom)
}

@group(0) @binding(0) var src_tex: texture_2d<f32>;
@group(0) @binding(1) var dst_tex: texture_storage_2d<rgba16float, write>;
@group(0) @binding(2) var<uniform> params: ResampleParams;

fn mitchell_weight(x_in: f32, b: f32, c: f32) -> f32 {
    let x = abs(x_in);
    if x < 1.0 {
        return ((12.0 - 9.0 * b - 6.0 * c) * x * x * x
            + (-18.0 + 12.0 * b + 6.0 * c) * x * x
            + (6.0 - 2.0 * b))
            * (1.0 / 6.0);
    }
    if x < 2.0 {
        return ((-b - 6.0 * c) * x * x * x
            + (6.0 * b + 30.0 * c) * x * x
            + (-12.0 * b - 48.0 * c) * x
            + (8.0 * b + 24.0 * c))
            * (1.0 / 6.0);
    }
    return 0.0;
}

@compute @workgroup_size(16, 16, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    if gid.x >= params.dst_width || gid.y >= params.dst_height {
        return;
    }

    let is_h = params.axis == 0u;
    let src_len = select(params.src_height, params.src_width, is_h);
    let dst_len = select(params.dst_height, params.dst_width, is_h);
    let dst_coord = select(gid.y, gid.x, is_h);
    let max_i = i32(src_len) - 1;

    let scale = f32(src_len) / f32(dst_len);
    let filter_scale = max(scale, 1.0);
    let support = 2.0 * filter_scale;
    let center = (f32(dst_coord) + 0.5) * scale - 0.5;

    let start_i = i32(floor(center - support));
    let end_i = i32(ceil(center + support));

    var sum_c = vec4<f32>(0.0);
    var sum_w = 0.0;

    for (var i: i32 = start_i; i <= end_i; i = i + 1) {
        let w = mitchell_weight((f32(i) - center) / filter_scale, params.param0, params.param1);
        if abs(w) < 1e-6 {
            continue;
        }
        let ci = clamp(i, 0, max_i);
        let coord = select(vec2<i32>(i32(gid.x), ci), vec2<i32>(ci, i32(gid.y)), is_h);
        let s = vec4<f32>(fp4(textureLoad(src_tex, coord, 0)));
        sum_c = sum_c + s * w;
        sum_w = sum_w + w;
    }

    var out_c = sum_c / max(sum_w, 1e-6);

    if params.anti_ringing != 0u && scale <= 1.0 {
        let i0 = clamp(i32(floor(center)), 0, max_i);
        let i1 = clamp(i0 + 1, 0, max_i);
        let c0 = textureLoad(src_tex, select(vec2<i32>(i32(gid.x), i0), vec2<i32>(i0, i32(gid.y)), is_h), 0);
        let c1 = textureLoad(src_tex, select(vec2<i32>(i32(gid.x), i1), vec2<i32>(i1, i32(gid.y)), is_h), 0);
        let lo = min(c0, c1);
        let hi = max(c0, c1);
        out_c = clamp(out_c, lo, hi);
    }

    out_c = clamp(out_c, vec4<f32>(0.0), vec4<f32>(1.0));
    textureStore(dst_tex, vec2<i32>(i32(gid.x), i32(gid.y)), out_c);
}
