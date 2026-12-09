// Alpha-safe edge-color dilation step (unbleed) to prevent dark halos around transparent edges.
// Propagates RGB from valid (alpha > 0) pixels outward into transparent regions.

struct DimParams {
    src_width: u32,
    src_height: u32,
    dst_width: u32,
    dst_height: u32,
}

@group(0) @binding(0) var src_tex: texture_2d<f32>;
@group(0) @binding(1) var dst_tex: texture_storage_2d<rgba16float, write>;
@group(0) @binding(2) var<uniform> params: DimParams;

@compute @workgroup_size(16, 16, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    if gid.x >= params.src_width || gid.y >= params.src_height {
        return;
    }
    let pos = vec2<i32>(i32(gid.x), i32(gid.y));
    let center = textureLoad(src_tex, pos, 0);

    // Already holds valid opaque/semi-transparent color.
    if center.a > 0.004 {
        textureStore(dst_tex, pos, center);
        return;
    }

    let max_x = i32(params.src_width) - 1;
    let max_y = i32(params.src_height) - 1;
    var sum_rgb = vec3<f32>(0.0);
    var sum_w = 0.0;
    var max_a = 0.0;

    for (var dy: i32 = -1; dy <= 1; dy = dy + 1) {
        for (var dx: i32 = -1; dx <= 1; dx = dx + 1) {
            if dx == 0 && dy == 0 {
                continue;
            }
            let nx = clamp(pos.x + dx, 0, max_x);
            let ny = clamp(pos.y + dy, 0, max_y);
            let s = textureLoad(src_tex, vec2<i32>(nx, ny), 0);
            if s.a > 0.004 {
                let spatial = select(1.0, 0.70710678, dx != 0 && dy != 0);
                let w = spatial * s.a;
                sum_rgb = sum_rgb + s.rgb * w;
                sum_w = sum_w + w;
                max_a = max(max_a, s.a);
            }
        }
    }

    if sum_w > 0.0 {
        textureStore(dst_tex, pos, vec4<f32>(sum_rgb / sum_w, max_a));
    } else {
        textureStore(dst_tex, pos, center);
    }
}
