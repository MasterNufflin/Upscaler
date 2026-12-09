// Stage 1: GPU Patch-based Fast Non-Local Means (NLM) with workgroup shared memory.
// Uses a 5x5 patch across a 17x17 search window (stride 1 inner 9x9 + stride 2 outer ring)
// to effectively remove both color noise and 8x8 JPEG block artifacts while preserving edges.

struct NlmParams {
    width: u32,
    height: u32,
    preserve_alpha: u32,
    _pad0: u32,
    h_param: f32,
    strength: f32,
    _pad1: f32,
    _pad2: f32,
}

@group(0) @binding(0) var src_tex: texture_2d<f32>;
@group(0) @binding(1) var dst_tex: texture_storage_2d<rgba16float, write>;
@group(0) @binding(2) var<uniform> params: NlmParams;

// Workgroup 8x8 + apron of 10 (search radius 8 + patch radius 2) => 28x28 = 784 pixels.
// In FP16 mode: 784 * 8 bytes = 6,272 bytes; in FP32 fallback: 12,544 bytes (< 16 KB limit).
const WG_SIZE: i32 = 8;
const APRON: i32 = 10;
const TILE_DIM: i32 = 28;
const TILE_LEN: u32 = 784u;

var<workgroup> tile: array<fp4, 784>;

fn patch_dist_5x5(cx: i32, cy: i32, nx: i32, ny: i32) -> f32 {
    var acc: fp = fp(0.0);
    for (var py: i32 = -2; py <= 2; py = py + 1) {
        let row_c = (cy + py) * TILE_DIM + cx;
        let row_n = (ny + py) * TILE_DIM + nx;
        for (var px: i32 = -2; px <= 2; px = px + 1) {
            let d = tile[row_c + px].xyz - tile[row_n + px].xyz;
            acc = acc + dot(d, d);
        }
    }
    return f32(acc) * (1.0 / 75.0);
}

@compute @workgroup_size(8, 8, 1)
fn main(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(workgroup_id) wgid: vec3<u32>,
) {
    let max_x = i32(params.width) - 1;
    let max_y = i32(params.height) - 1;
    let origin_x = i32(wgid.x) * WG_SIZE - APRON;
    let origin_y = i32(wgid.y) * WG_SIZE - APRON;

    // Cooperative load of 28x28 tile into workgroup shared memory.
    let local_idx = lid.y * 8u + lid.x;
    var idx = local_idx;
    loop {
        if idx >= TILE_LEN {
            break;
        }
        let ty = i32(idx) / TILE_DIM;
        let tx = i32(idx) - ty * TILE_DIM;
        let sx = clamp(origin_x + tx, 0, max_x);
        let sy = clamp(origin_y + ty, 0, max_y);
        tile[idx] = fp4(textureLoad(src_tex, vec2<i32>(sx, sy), 0));
        idx = idx + 64u;
    }

    workgroupBarrier();

    if gid.x >= params.width || gid.y >= params.height {
        return;
    }

    let cx = i32(lid.x) + APRON;
    let cy = i32(lid.y) + APRON;
    let center4 = vec4<f32>(tile[cy * TILE_DIM + cx]);

    let h = max(params.h_param, 0.008);
    let inv_h2 = 1.0 / (h * h);

    var sum_rgb = vec3<f32>(0.0);
    var sum_w = 0.0;
    var max_w = 0.0;

    // Inner 9x9 dense search window (stride 1)
    for (var dy: i32 = -4; dy <= 4; dy = dy + 1) {
        for (var dx: i32 = -4; dx <= 4; dx = dx + 1) {
            if dx == 0 && dy == 0 {
                continue;
            }
            let d2 = patch_dist_5x5(cx, cy, cx + dx, cy + dy);
            let w = exp(-d2 * inv_h2);
            let sample_rgb = vec3<f32>(tile[(cy + dy) * TILE_DIM + (cx + dx)].xyz);
            sum_rgb = sum_rgb + sample_rgb * w;
            sum_w = sum_w + w;
            max_w = max(max_w, w);
        }
    }

    // Outer 17x17 sparse ring (stride 2) to span 8x8 JPEG macroblock boundaries
    for (var dy: i32 = -8; dy <= 8; dy = dy + 2) {
        for (var dx: i32 = -8; dx <= 8; dx = dx + 2) {
            if abs(dx) <= 4 && abs(dy) <= 4 {
                continue;
            }
            let d2 = patch_dist_5x5(cx, cy, cx + dx, cy + dy);
            let w = exp(-d2 * inv_h2);
            let sample_rgb = vec3<f32>(tile[(cy + dy) * TILE_DIM + (cx + dx)].xyz);
            sum_rgb = sum_rgb + sample_rgb * w;
            sum_w = sum_w + w;
            max_w = max(max_w, w);
        }
    }

    // Center pixel gets max neighbor weight (clamped below at 0.05 to keep unique fine details)
    let w_center = max(max_w, 0.05);
    sum_rgb = sum_rgb + center4.rgb * w_center;
    sum_w = sum_w + w_center;

    let denoised = sum_rgb / max(sum_w, 1e-6);
    let out_rgb = mix(center4.rgb, denoised, clamp(params.strength, 0.0, 1.0));
    textureStore(dst_tex, vec2<i32>(i32(gid.x), i32(gid.y)), vec4<f32>(out_rgb, center4.a));
}
