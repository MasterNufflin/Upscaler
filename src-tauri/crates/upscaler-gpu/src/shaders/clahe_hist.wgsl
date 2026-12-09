// Stage 3 (Pass 1/3): CIE LAB CLAHE — accumulate per-tile 256-bin histograms on L* channel only.

struct ClaheParams {
    width: u32,
    height: u32,
    tiles_x: u32,
    tiles_y: u32,
    clip_limit: f32,
    strength: f32,
    _pad0: f32,
    _pad1: f32,
}

@group(0) @binding(0) var src_tex: texture_2d<f32>;
@group(0) @binding(1) var<storage, read_write> hist: array<atomic<u32>>;
@group(0) @binding(2) var<uniform> params: ClaheParams;

fn srgb_to_linear_ch(c: f32) -> f32 {
    let v = clamp(c, 0.0, 1.0);
    if v <= 0.04045 {
        return v / 12.92;
    }
    return pow((v + 0.055) / 1.055, 2.4);
}

fn lab_f(t: f32) -> f32 {
    if t > 0.00885645168 {
        return pow(t, 1.0 / 3.0);
    }
    return 7.787037037 * t + (16.0 / 116.0);
}

fn srgb_to_lab_l(rgb: vec3<f32>) -> f32 {
    let r = srgb_to_linear_ch(rgb.r);
    let g = srgb_to_linear_ch(rgb.g);
    let b = srgb_to_linear_ch(rgb.b);
    let y = 0.2126729 * r + 0.7151522 * g + 0.0721750 * b;
    let fy = lab_f(max(y, 0.0));
    return clamp(116.0 * fy - 16.0, 0.0, 100.0);
}

@compute @workgroup_size(16, 16, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    if gid.x >= params.width || gid.y >= params.height {
        return;
    }
    let px = textureLoad(src_tex, vec2<i32>(i32(gid.x), i32(gid.y)), 0);
    let l_star = srgb_to_lab_l(px.rgb);
    let bin = clamp(u32(round(l_star * 2.55)), 0u, 255u);

    let tx = min(u32(f32(gid.x) * f32(params.tiles_x) / f32(params.width)), params.tiles_x - 1u);
    let ty = min(u32(f32(gid.y) * f32(params.tiles_y) / f32(params.height)), params.tiles_y - 1u);
    let tile_idx = ty * params.tiles_x + tx;

    atomicAdd(&hist[tile_idx * 256u + bin], 1u);
}
