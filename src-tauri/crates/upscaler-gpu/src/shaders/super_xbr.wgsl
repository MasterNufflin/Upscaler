// Stage 2: Hyllian Super-xBR 2x edge-directed diagonal interpolation.
// Pass 1 computes original pixels (2x, 2y) and diagonal centers (2x+1, 2y+1).
// Pass 2 computes edge midpoints (2x+1, 2y) and (2x, 2y+1) using a 45-degree rotated 4x4 diamond.

struct SuperXbrParams {
    src_width: u32,
    src_height: u32,
    dst_width: u32,
    dst_height: u32,
    edge_strength: f32,
    _pad0: f32,
    _pad1: f32,
    _pad2: f32,
}

@group(0) @binding(0) var src_tex: texture_2d<f32>;
@group(0) @binding(1) var dst_tex: texture_storage_2d<rgba16float, write>;
@group(0) @binding(2) var<uniform> params: SuperXbrParams;

fn luma(c: vec4<f32>) -> f32 {
    return dot(c.rgb, vec3<f32>(0.2126, 0.7152, 0.0722));
}

fn load_clamped(x: i32, y: i32, w: i32, h: i32) -> vec4<f32> {
    return textureLoad(src_tex, vec2<i32>(clamp(x, 0, w - 1), clamp(y, 0, h - 1)), 0);
}

// Evaluates edge-directed cubic interpolation over a 4x4 grid `p[row * 4 + col]`.
fn xbr_interp_4x4(p: array<vec4<f32>, 16>, wgt: f32) -> vec4<f32> {
    var y: array<f32, 16>;
    for (var i: u32 = 0u; i < 16u; i = i + 1u) {
        y[i] = luma(p[i]);
    }

    // Cost along '\' diagonal (p00 -> p11 -> p22 -> p33)
    let cost_bs =
        4.0 * abs(y[5] - y[10])
        + 2.0 * (abs(y[1] - y[6]) + abs(y[4] - y[9]) + abs(y[6] - y[11]) + abs(y[9] - y[14]))
        + 1.0 * (abs(y[0] - y[5]) + abs(y[10] - y[15]) + abs(y[2] - y[7]) + abs(y[8] - y[13]));

    // Cost along '/' diagonal (p03 -> p12 -> p21 -> p30)
    let cost_sl =
        4.0 * abs(y[6] - y[9])
        + 2.0 * (abs(y[2] - y[5]) + abs(y[7] - y[10]) + abs(y[5] - y[8]) + abs(y[10] - y[13]))
        + 1.0 * (abs(y[3] - y[6]) + abs(y[9] - y[12]) + abs(y[1] - y[4]) + abs(y[11] - y[14]));

    // t = 0 => follow '\' (p11, p22); t = 1 => follow '/' (p12, p21)
    let denom = cost_bs + cost_sl + 0.015;
    let raw_t = 0.5 + 0.5 * params.edge_strength * (cost_bs - cost_sl) / denom;
    let t = clamp(raw_t, 0.0, 1.0);

    let w = wgt;
    let c_bs = -w * p[0] + (0.5 + w) * p[5] + (0.5 + w) * p[10] - w * p[15];
    let c_sl = -w * p[3] + (0.5 + w) * p[6] + (0.5 + w) * p[9] - w * p[12];
    let res = mix(c_bs, c_sl, t);

    // Anti-ringing clamp to inner 2x2 neighborhood.
    let lo = min(min(p[5], p[6]), min(p[9], p[10]));
    let hi = max(max(p[5], p[6]), max(p[9], p[10]));
    return clamp(clamp(res, lo, hi), vec4<f32>(0.0), vec4<f32>(1.0));
}

@compute @workgroup_size(16, 16, 1)
fn pass1(@builtin(global_invocation_id) gid: vec3<u32>) {
    if gid.x >= params.dst_width || gid.y >= params.dst_height {
        return;
    }
    let sw = i32(params.src_width);
    let sh = i32(params.src_height);
    let sx = i32(gid.x >> 1u);
    let sy = i32(gid.y >> 1u);
    let odd_x = (gid.x & 1u) != 0u;
    let odd_y = (gid.y & 1u) != 0u;

    if !odd_x && !odd_y {
        let orig = load_clamped(sx, sy, sw, sh);
        textureStore(dst_tex, vec2<i32>(i32(gid.x), i32(gid.y)), orig);
        return;
    }

    if odd_x && odd_y {
        var grid: array<vec4<f32>, 16>;
        for (var r: i32 = 0; r < 4; r = r + 1) {
            for (var c: i32 = 0; c < 4; c = c + 1) {
                grid[u32(r * 4 + c)] = load_clamped(sx + c - 1, sy + r - 1, sw, sh);
            }
        }
        let out_c = xbr_interp_4x4(grid, 0.129633);
        textureStore(dst_tex, vec2<i32>(i32(gid.x), i32(gid.y)), out_c);
        return;
    }

    // Midpoints are filled by pass2; initialize cleanly with nearest source pixel.
    let fallback = load_clamped(sx, sy, sw, sh);
    textureStore(dst_tex, vec2<i32>(i32(gid.x), i32(gid.y)), fallback);
}

@compute @workgroup_size(16, 16, 1)
fn pass2(@builtin(global_invocation_id) gid: vec3<u32>) {
    if gid.x >= params.dst_width || gid.y >= params.dst_height {
        return;
    }
    let dw = i32(params.dst_width);
    let dh = i32(params.dst_height);
    let px = i32(gid.x);
    let py = i32(gid.y);
    let odd_x = (gid.x & 1u) != 0u;
    let odd_y = (gid.y & 1u) != 0u;

    // Even-even and odd-odd pixels were already resolved in pass1.
    if odd_x == odd_y {
        let keep = load_clamped(px, py, dw, dh);
        textureStore(dst_tex, vec2<i32>(px, py), keep);
        return;
    }

    // Sample the 45-degree rotated 4x4 diamond where all 16 taps land on known pass1 pixels.
    var diamond: array<vec4<f32>, 16>;
    for (var r: i32 = 0; r < 4; r = r + 1) {
        for (var c: i32 = 0; c < 4; c = c + 1) {
            let dx = c - r;
            let dy = r + c - 3;
            diamond[u32(r * 4 + c)] = load_clamped(px + dx, py + dy, dw, dh);
        }
    }
    let out_c = xbr_interp_4x4(diamond, 0.175068);
    textureStore(dst_tex, vec2<i32>(px, py), out_c);
}
