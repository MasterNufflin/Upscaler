// Stage 3 (Pass 3/3): CIE LAB CLAHE — bilinearly interpolate tile CDFs on L* channel,
// preserve chroma (a*, b*) and alpha strictly, and convert back to sRGB.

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
@group(0) @binding(1) var<storage, read> cdf: array<f32>;
@group(0) @binding(2) var dst_tex: texture_storage_2d<rgba16float, write>;
@group(0) @binding(3) var<uniform> params: ClaheParams;

fn srgb_to_linear_ch(c: f32) -> f32 {
    let v = clamp(c, 0.0, 1.0);
    if v <= 0.04045 {
        return v / 12.92;
    }
    return pow((v + 0.055) / 1.055, 2.4);
}

fn linear_to_srgb_ch(c: f32) -> f32 {
    let v = clamp(c, 0.0, 1.0);
    if v <= 0.0031308 {
        return 12.92 * v;
    }
    return 1.055 * pow(v, 1.0 / 2.4) - 0.055;
}

fn lab_f(t: f32) -> f32 {
    if t > 0.00885645168 {
        return pow(t, 1.0 / 3.0);
    }
    return 7.787037037 * t + (16.0 / 116.0);
}

fn lab_finv(t: f32) -> f32 {
    if t > 0.2068965517 {
        return t * t * t;
    }
    return (t - (16.0 / 116.0)) / 7.787037037;
}

fn srgb_to_lab(rgb: vec3<f32>) -> vec3<f32> {
    let r = srgb_to_linear_ch(rgb.r);
    let g = srgb_to_linear_ch(rgb.g);
    let b = srgb_to_linear_ch(rgb.b);

    let x = 0.4124564 * r + 0.3575761 * g + 0.1804375 * b;
    let y = 0.2126729 * r + 0.7151522 * g + 0.0721750 * b;
    let z = 0.0193339 * r + 0.1191920 * g + 0.9503041 * b;

    let fx = lab_f(max(x / 0.95047, 0.0));
    let fy = lab_f(max(y, 0.0));
    let fz = lab_f(max(z / 1.08883, 0.0));

    let l_star = clamp(116.0 * fy - 16.0, 0.0, 100.0);
    let a_star = 500.0 * (fx - fy);
    let b_star = 200.0 * (fy - fz);
    return vec3<f32>(l_star, a_star, b_star);
}

fn lab_to_srgb(lab: vec3<f32>) -> vec3<f32> {
    let fy = (lab.x + 16.0) / 116.0;
    let fx = lab.y / 500.0 + fy;
    let fz = fy - lab.z / 200.0;

    let x = 0.95047 * lab_finv(fx);
    let y = 1.00000 * lab_finv(fy);
    let z = 1.08883 * lab_finv(fz);

    let r = 3.2404542 * x - 1.5371385 * y - 0.4985314 * z;
    let g = -0.9692660 * x + 1.8760108 * y + 0.0415560 * z;
    let b = 0.0556434 * x - 0.2040259 * y + 1.0572252 * z;

    return vec3<f32>(
        linear_to_srgb_ch(r),
        linear_to_srgb_ch(g),
        linear_to_srgb_ch(b),
    );
}

fn sample_tile_cdf(tx: u32, ty: u32, bin_f: f32) -> f32 {
    let base = (ty * params.tiles_x + tx) * 256u;
    let b0 = clamp(u32(floor(bin_f)), 0u, 255u);
    let b1 = min(b0 + 1u, 255u);
    let frac = clamp(bin_f - f32(b0), 0.0, 1.0);
    return mix(cdf[base + b0], cdf[base + b1], frac);
}

@compute @workgroup_size(16, 16, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    if gid.x >= params.width || gid.y >= params.height {
        return;
    }

    let pos = vec2<i32>(i32(gid.x), i32(gid.y));
    let px = textureLoad(src_tex, pos, 0);
    let lab = srgb_to_lab(px.rgb);

    let tile_w = f32(params.width) / f32(params.tiles_x);
    let tile_h = f32(params.height) / f32(params.tiles_y);

    let gx = (f32(gid.x) + 0.5) / tile_w - 0.5;
    let gy = (f32(gid.y) + 0.5) / tile_h - 0.5;

    let max_tx = i32(params.tiles_x) - 1;
    let max_ty = i32(params.tiles_y) - 1;
    let tx0 = clamp(i32(floor(gx)), 0, max_tx);
    let tx1 = clamp(tx0 + 1, 0, max_tx);
    let ty0 = clamp(i32(floor(gy)), 0, max_ty);
    let ty1 = clamp(ty0 + 1, 0, max_ty);

    let fx = clamp(gx - f32(tx0), 0.0, 1.0);
    let fy = clamp(gy - f32(ty0), 0.0, 1.0);

    let bin_f = clamp(lab.x * 2.55, 0.0, 255.0);
    let c00 = sample_tile_cdf(u32(tx0), u32(ty0), bin_f);
    let c10 = sample_tile_cdf(u32(tx1), u32(ty0), bin_f);
    let c01 = sample_tile_cdf(u32(tx0), u32(ty1), bin_f);
    let c11 = sample_tile_cdf(u32(tx1), u32(ty1), bin_f);

    let l_eq = mix(mix(c00, c10, fx), mix(c01, c11, fx), fy) * 100.0;
    let l_new = clamp(mix(lab.x, l_eq, clamp(params.strength, 0.0, 1.0)), 0.0, 100.0);

    let out_rgb = lab_to_srgb(vec3<f32>(l_new, lab.y, lab.z));
    textureStore(dst_tex, pos, vec4<f32>(out_rgb, px.a));
}
