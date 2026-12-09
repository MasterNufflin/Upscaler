// Stage 2: Exact Nearest-Neighbor upscaling (ideal for pixel art / retro sprites).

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
    if gid.x >= params.dst_width || gid.y >= params.dst_height {
        return;
    }
    let sx = clamp(
        i32(floor((f32(gid.x) + 0.5) * f32(params.src_width) / f32(params.dst_width))),
        0,
        i32(params.src_width) - 1,
    );
    let sy = clamp(
        i32(floor((f32(gid.y) + 0.5) * f32(params.src_height) / f32(params.dst_height))),
        0,
        i32(params.src_height) - 1,
    );
    let px = textureLoad(src_tex, vec2<i32>(sx, sy), 0);
    textureStore(dst_tex, vec2<i32>(i32(gid.x), i32(gid.y)), px);
}
