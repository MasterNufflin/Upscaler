// Recombines edge-dilated (unbled) RGB with the original unmodified alpha channel.

struct DimParams {
    src_width: u32,
    src_height: u32,
    dst_width: u32,
    dst_height: u32,
}

@group(0) @binding(0) var dilated_tex: texture_2d<f32>;
@group(0) @binding(1) var orig_tex: texture_2d<f32>;
@group(0) @binding(2) var out_tex: texture_storage_2d<rgba16float, write>;
@group(0) @binding(3) var<uniform> params: DimParams;

@compute @workgroup_size(16, 16, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    if gid.x >= params.src_width || gid.y >= params.src_height {
        return;
    }
    let pos = vec2<i32>(i32(gid.x), i32(gid.y));
    let rgb = textureLoad(dilated_tex, pos, 0).rgb;
    let alpha = textureLoad(orig_tex, pos, 0).a;
    textureStore(out_tex, pos, vec4<f32>(rgb, alpha));
}
