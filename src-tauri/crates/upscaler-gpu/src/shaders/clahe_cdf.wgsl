// Stage 3 (Pass 2/3): CIE LAB CLAHE — clip-limit redistribution & normalized CDF per tile.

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

@group(0) @binding(0) var<storage, read> hist: array<u32>;
@group(0) @binding(1) var<storage, read_write> cdf: array<f32>;
@group(0) @binding(2) var<uniform> params: ClaheParams;

@compute @workgroup_size(1, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    if gid.x >= params.tiles_x || gid.y >= params.tiles_y {
        return;
    }

    let tile_idx = gid.y * params.tiles_x + gid.x;
    let base = tile_idx * 256u;

    var h: array<u32, 256>;
    var total: u32 = 0u;
    for (var b: u32 = 0u; b < 256u; b = b + 1u) {
        let count = hist[base + b];
        h[b] = count;
        total = total + count;
    }

    if total == 0u {
        for (var b: u32 = 0u; b < 256u; b = b + 1u) {
            cdf[base + b] = f32(b) / 255.0;
        }
        return;
    }

    let limit = max(u32(ceil(max(params.clip_limit, 0.5) * f32(total) / 256.0)), 1u);

    // Zuiderveld clip-and-redistribute (3 passes ensure excess is smoothly spread).
    for (var iter: u32 = 0u; iter < 3u; iter = iter + 1u) {
        var excess: u32 = 0u;
        for (var b: u32 = 0u; b < 256u; b = b + 1u) {
            if h[b] > limit {
                excess = excess + (h[b] - limit);
                h[b] = limit;
            }
        }
        if excess == 0u {
            break;
        }
        let avg_add = excess / 256u;
        let rem = excess - avg_add * 256u;
        for (var b: u32 = 0u; b < 256u; b = b + 1u) {
            h[b] = h[b] + avg_add;
        }
        if rem > 0u {
            let step = max(256u / rem, 1u);
            var placed: u32 = 0u;
            var pos: u32 = 0u;
            loop {
                if placed >= rem {
                    break;
                }
                h[pos % 256u] = h[pos % 256u] + 1u;
                placed = placed + 1u;
                pos = pos + step;
            }
        }
    }

    // Recompute exact total after redistribution and normalize CDF to [0, 1].
    var norm_total: u32 = 0u;
    for (var b: u32 = 0u; b < 256u; b = b + 1u) {
        norm_total = norm_total + h[b];
    }
    let inv_total = 1.0 / max(f32(norm_total), 1.0);
    var cum: u32 = 0u;
    for (var b: u32 = 0u; b < 256u; b = b + 1u) {
        cum = cum + h[b];
        cdf[base + b] = clamp(f32(cum) * inv_total, 0.0, 1.0);
    }
}
