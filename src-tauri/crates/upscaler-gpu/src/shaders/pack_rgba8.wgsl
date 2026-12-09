// Packs an RGBA16F/RGBA8 texture into a tightly-packed RGBA8 u32 storage buffer (no row padding).

struct PackParams {
    width: u32,
    height: u32,
    force_opaque_alpha: u32,
    _pad: u32,
}

@group(0) @binding(0) var src_tex: texture_2d<f32>;
@group(0) @binding(1) var<storage, read_write> dst_buf: array<u32>;
@group(0) @binding(2) var<uniform> params: PackParams;

@compute @workgroup_size(16, 16, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    if gid.x >= params.width || gid.y >= params.height {
        return;
    }
    let c = textureLoad(src_tex, vec2<i32>(i32(gid.x), i32(gid.y)), 0);
    let clamped = clamp(c, vec4<f32>(0.0), vec4<f32>(1.0));
    let r = u32(round(clamped.r * 255.0));
    let g = u32(round(clamped.g * 255.0));
    let b = u32(round(clamped.b * 255.0));
    let a = select(u32(round(clamped.a * 255.0)), 255u, params.force_opaque_alpha != 0u);
    let packed = r | (g << 8u) | (b << 16u) | (a << 24u);
    dst_buf[gid.y * params.width + gid.x] = packed;
}
