// Stage 2: AMD FidelityFX Super Resolution 1.0 — EASU (Edge Adaptive Spatial Upsampling).
// 12-tap cross pattern computing local gradient direction & anisotropy to orient an
// elliptical Lanczos2 approximation strictly along the object edge, with 2x2 deringing.

struct Fsr1Params {
    src_width: u32,
    src_height: u32,
    dst_width: u32,
    dst_height: u32,
    sharpness: f32,
    _pad0: f32,
    _pad1: f32,
    _pad2: f32,
}

@group(0) @binding(0) var src_tex: texture_2d<f32>;
@group(0) @binding(1) var dst_tex: texture_storage_2d<rgba16float, write>;
@group(0) @binding(2) var<uniform> params: Fsr1Params;

fn load_px(x: i32, y: i32, w: i32, h: i32) -> vec4<f32> {
    return textureLoad(src_tex, vec2<i32>(clamp(x, 0, w - 1), clamp(y, 0, h - 1)), 0);
}

fn fsr_luma(c: vec4<f32>) -> f32 {
    return 0.5 * c.g + 0.25 * (c.r + c.b);
}

fn easu_set(
    dir: ptr<function, vec2<f32>>,
    len: ptr<function, f32>,
    w: f32,
    l_a: f32,
    l_b: f32,
    l_c: f32,
    l_d: f32,
    l_e: f32,
) {
    // Horizontal gradient (d - b) around center c
    let dc = l_d - l_c;
    let cb = l_c - l_b;
    let len_x = max(abs(dc), abs(cb));
    let inv_len_x = select(0.0, 1.0 / len_x, len_x > 1e-5);
    let dir_x = l_d - l_b;
    (*dir).x = (*dir).x + dir_x * w;
    let lx = clamp(abs(dir_x) * inv_len_x, 0.0, 1.0);
    let lx2 = lx * lx;

    // Vertical gradient (e - a) around center c
    let ec = l_e - l_c;
    let ca = l_c - l_a;
    let len_y = max(abs(ec), abs(ca));
    let inv_len_y = select(0.0, 1.0 / len_y, len_y > 1e-5);
    let dir_y = l_e - l_a;
    (*dir).y = (*dir).y + dir_y * w;
    let ly = clamp(abs(dir_y) * inv_len_y, 0.0, 1.0);
    let ly2 = ly * ly;

    *len = *len + (lx2 + ly2) * w;
}

fn easu_tap(
    a_c: ptr<function, vec4<f32>>,
    a_w: ptr<function, f32>,
    off: vec2<f32>,
    dir: vec2<f32>,
    len2: vec2<f32>,
    lob: f32,
    clp: f32,
    c: vec4<f32>,
) {
    // Rotate offset into edge-aligned basis and scale into ellipse
    let vx = off.x * dir.x + off.y * dir.y;
    let vy = off.x * (-dir.y) + off.y * dir.x;
    let ex = vx * len2.x;
    let ey = vy * len2.y;
    let d2 = min(ex * ex + ey * ey, clp);

    // Rational Lanczos2 approximation: (25/16 * ((2/5)*d2 - 1)^2 - 9/16) * (lob*d2 - 1)^2
    var wb = (2.0 / 5.0) * d2 - 1.0;
    var wa = lob * d2 - 1.0;
    wb = wb * wb;
    wa = wa * wa;
    wb = (25.0 / 16.0) * wb - (25.0 / 16.0 - 1.0);
    let w = wb * wa;

    *a_c = *a_c + c * w;
    *a_w = *a_w + w;
}

@compute @workgroup_size(16, 16, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    if gid.x >= params.dst_width || gid.y >= params.dst_height {
        return;
    }

    let sw = i32(params.src_width);
    let sh = i32(params.src_height);

    let pp = (vec2<f32>(f32(gid.x), f32(gid.y)) + vec2<f32>(0.5))
        * (vec2<f32>(f32(params.src_width), f32(params.src_height))
            / vec2<f32>(f32(params.dst_width), f32(params.dst_height)))
        - vec2<f32>(0.5);

    let fp_coord = floor(pp);
    let f = pp - fp_coord;
    let ix = i32(fp_coord.x);
    let iy = i32(fp_coord.y);

    // 12-tap EASU cross layout:
    //       b c
    //     e f g h
    //     i j k l
    //       n o
    let cb = load_px(ix, iy - 1, sw, sh);
    let cc = load_px(ix + 1, iy - 1, sw, sh);
    let ce = load_px(ix - 1, iy, sw, sh);
    let cf = load_px(ix, iy, sw, sh);
    let cg = load_px(ix + 1, iy, sw, sh);
    let ch = load_px(ix + 2, iy, sw, sh);
    let ci = load_px(ix - 1, iy + 1, sw, sh);
    let cj = load_px(ix, iy + 1, sw, sh);
    let ck = load_px(ix + 1, iy + 1, sw, sh);
    let cl = load_px(ix + 2, iy + 1, sw, sh);
    let cn = load_px(ix, iy + 2, sw, sh);
    let co = load_px(ix + 1, iy + 2, sw, sh);

    let lb = fsr_luma(cb);
    let lc = fsr_luma(cc);
    let le = fsr_luma(ce);
    let lf = fsr_luma(cf);
    let lg = fsr_luma(cg);
    let lh = fsr_luma(ch);
    let li = fsr_luma(ci);
    let lj = fsr_luma(cj);
    let lk = fsr_luma(ck);
    let ll = fsr_luma(cl);
    let ln = fsr_luma(cn);
    let lo = fsr_luma(co);

    var dir = vec2<f32>(0.0);
    var len = 0.0;
    easu_set(&dir, &len, (1.0 - f.x) * (1.0 - f.y), lb, le, lf, lg, lj);
    easu_set(&dir, &len, f.x * (1.0 - f.y), lc, lf, lg, lh, lk);
    easu_set(&dir, &len, (1.0 - f.x) * f.y, lf, li, lj, lk, ln);
    easu_set(&dir, &len, f.x * f.y, lg, lj, lk, ll, lo);

    let dir_r = dot(dir, dir);
    if dir_r < 1e-6 {
        dir = vec2<f32>(1.0, 0.0);
    } else {
        dir = dir * inverseSqrt(dir_r);
    }

    len = len * 0.5;
    len = len * len;

    let stretch = 1.0 / max(abs(dir.x), abs(dir.y));
    let len2 = vec2<f32>(1.0 + (stretch - 1.0) * len, 1.0 - 0.5 * len);

    // Negative lobe depth modulated subtly by fsr_sharpness (within safe deringed bounds)
    let sharp = clamp(params.sharpness, 0.0, 1.0);
    let min_lob = mix(0.24, 0.19, sharp);
    let lob = 0.5 + (min_lob - 0.5) * len;
    let clp = 1.0 / lob;

    var acc_c = vec4<f32>(0.0);
    var acc_w = 0.0;

    easu_tap(&acc_c, &acc_w, vec2<f32>(0.0, -1.0) - f, dir, len2, lob, clp, cb);
    easu_tap(&acc_c, &acc_w, vec2<f32>(1.0, -1.0) - f, dir, len2, lob, clp, cc);
    easu_tap(&acc_c, &acc_w, vec2<f32>(-1.0, 0.0) - f, dir, len2, lob, clp, ce);
    easu_tap(&acc_c, &acc_w, vec2<f32>(0.0, 0.0) - f, dir, len2, lob, clp, cf);
    easu_tap(&acc_c, &acc_w, vec2<f32>(1.0, 0.0) - f, dir, len2, lob, clp, cg);
    easu_tap(&acc_c, &acc_w, vec2<f32>(2.0, 0.0) - f, dir, len2, lob, clp, ch);
    easu_tap(&acc_c, &acc_w, vec2<f32>(-1.0, 1.0) - f, dir, len2, lob, clp, ci);
    easu_tap(&acc_c, &acc_w, vec2<f32>(0.0, 1.0) - f, dir, len2, lob, clp, cj);
    easu_tap(&acc_c, &acc_w, vec2<f32>(1.0, 1.0) - f, dir, len2, lob, clp, ck);
    easu_tap(&acc_c, &acc_w, vec2<f32>(2.0, 1.0) - f, dir, len2, lob, clp, cl);
    easu_tap(&acc_c, &acc_w, vec2<f32>(0.0, 2.0) - f, dir, len2, lob, clp, cn);
    easu_tap(&acc_c, &acc_w, vec2<f32>(1.0, 2.0) - f, dir, len2, lob, clp, co);

    let min4 = min(min(cf, cg), min(cj, ck));
    let max4 = max(max(cf, cg), max(cj, ck));
    let out_c = clamp(clamp(acc_c / max(acc_w, 1e-6), min4, max4), vec4<f32>(0.0), vec4<f32>(1.0));
    textureStore(dst_tex, vec2<i32>(i32(gid.x), i32(gid.y)), out_c);
}
