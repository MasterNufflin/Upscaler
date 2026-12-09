//! NCHW FP16/FP32 tensor packing/unpacking and CPU Lanczos4 supersampling fallback.

use std::f32::consts::PI;

use half::f16;
use rayon::prelude::*;
use upscaler_core::{ImageFrame, Result, UpscalerError};

/// Supported ONNX neural network tensor precision.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TensorDtype {
    Float16,
    Float32,
}

/// Pack an RGBA8 `ImageFrame` into planar NCHW `[1, 3, H, W]` `f32` normalized to `[0.0, 1.0]`.
pub fn pack_rgba_to_nchw_f32(frame: &ImageFrame) -> Vec<f32> {
    let w = frame.width as usize;
    let h = frame.height as usize;
    let plane = w * h;
    let mut out = vec![0.0f32; 3 * plane];
    let (r_plane, gb) = out.split_at_mut(plane);
    let (g_plane, b_plane) = gb.split_at_mut(plane);

    const INV_255: f32 = 1.0 / 255.0;
    let pixels = frame.data.as_chunks::<4>().0;
    if plane >= 65_536 {
        r_plane
            .par_iter_mut()
            .zip(g_plane.par_iter_mut())
            .zip(b_plane.par_iter_mut())
            .zip(pixels.par_iter())
            .for_each(|(((r, g), b), px)| {
                *r = (px[0] as f32) * INV_255;
                *g = (px[1] as f32) * INV_255;
                *b = (px[2] as f32) * INV_255;
            });
    } else {
        for (idx, px) in pixels.iter().enumerate() {
            r_plane[idx] = (px[0] as f32) * INV_255;
            g_plane[idx] = (px[1] as f32) * INV_255;
            b_plane[idx] = (px[2] as f32) * INV_255;
        }
    }

    out
}

/// Unpack planar NCHW `[1, 3, H, W]` `f32` values in `[0.0, 1.0]` back into an opaque RGBA8 `ImageFrame`.
pub fn unpack_nchw_f32_to_rgba(data: &[f32], width: u32, height: u32) -> Result<ImageFrame> {
    let plane = (width as usize)
        .checked_mul(height as usize)
        .ok_or_else(|| UpscalerError::Inference("Output tensor dimensions overflow".into()))?;
    let expected = plane
        .checked_mul(3)
        .ok_or_else(|| UpscalerError::Inference("Output tensor element count overflow".into()))?;
    if data.len() != expected {
        return Err(UpscalerError::Inference(format!(
            "NCHW f32 tensor length mismatch: expected {expected} (1x3x{height}x{width}), got {}",
            data.len()
        )));
    }

    let r_plane = &data[0..plane];
    let g_plane = &data[plane..2 * plane];
    let b_plane = &data[2 * plane..3 * plane];

    let mut rgba = vec![0u8; plane * 4];
    if plane >= 65_536 {
        rgba.par_chunks_exact_mut(4)
            .enumerate()
            .for_each(|(idx, dst)| {
                dst[0] = float_to_u8(r_plane[idx]);
                dst[1] = float_to_u8(g_plane[idx]);
                dst[2] = float_to_u8(b_plane[idx]);
                dst[3] = 255;
            });
    } else {
        for idx in 0..plane {
            let base = idx * 4;
            rgba[base] = float_to_u8(r_plane[idx]);
            rgba[base + 1] = float_to_u8(g_plane[idx]);
            rgba[base + 2] = float_to_u8(b_plane[idx]);
            rgba[base + 3] = 255;
        }
    }

    let mut frame = ImageFrame::new_rgba8(width, height, rgba)?;
    frame.has_alpha = false;
    Ok(frame)
}

/// Pack an RGBA8 `ImageFrame` into planar NCHW `[1, 3, H, W]` `half::f16` normalized to `[0.0, 1.0]`.
pub fn pack_rgba_to_nchw_f16(frame: &ImageFrame) -> Vec<f16> {
    // Lookup table of all 256 u8 -> normalized f16 values eliminates per-pixel float->f16 conversion!
    static U8_TO_F16_LUT: std::sync::OnceLock<[f16; 256]> = std::sync::OnceLock::new();
    let lut = U8_TO_F16_LUT.get_or_init(|| {
        let mut table = [f16::ZERO; 256];
        for (i, slot) in table.iter_mut().enumerate() {
            *slot = f16::from_f32((i as f32) / 255.0);
        }
        table
    });

    let w = frame.width as usize;
    let h = frame.height as usize;
    let plane = w * h;
    let mut out = vec![f16::ZERO; 3 * plane];
    let (r_plane, gb) = out.split_at_mut(plane);
    let (g_plane, b_plane) = gb.split_at_mut(plane);

    let pixels = frame.data.as_chunks::<4>().0;
    for (idx, px) in pixels.iter().enumerate() {
        r_plane[idx] = lut[px[0] as usize];
        g_plane[idx] = lut[px[1] as usize];
        b_plane[idx] = lut[px[2] as usize];
    }

    out
}

/// Unpack planar NCHW `[1, 3, H, W]` `half::f16` values in `[0.0, 1.0]` back into an opaque RGBA8 `ImageFrame`.
pub fn unpack_nchw_f16_to_rgba(data: &[f16], width: u32, height: u32) -> Result<ImageFrame> {
    let plane = (width as usize)
        .checked_mul(height as usize)
        .ok_or_else(|| UpscalerError::Inference("Output tensor dimensions overflow".into()))?;
    let expected = plane
        .checked_mul(3)
        .ok_or_else(|| UpscalerError::Inference("Output tensor element count overflow".into()))?;
    if data.len() != expected {
        return Err(UpscalerError::Inference(format!(
            "NCHW f16 tensor length mismatch: expected {expected} (1x3x{height}x{width}), got {}",
            data.len()
        )));
    }

    let r_plane = &data[0..plane];
    let g_plane = &data[plane..2 * plane];
    let b_plane = &data[2 * plane..3 * plane];

    let mut rgba = vec![0u8; plane * 4];
    if plane >= 65_536 {
        rgba.par_chunks_exact_mut(4)
            .enumerate()
            .for_each(|(idx, dst)| {
                dst[0] = float_to_u8(r_plane[idx].to_f32());
                dst[1] = float_to_u8(g_plane[idx].to_f32());
                dst[2] = float_to_u8(b_plane[idx].to_f32());
                dst[3] = 255;
            });
    } else {
        for idx in 0..plane {
            let base = idx * 4;
            rgba[base] = float_to_u8(r_plane[idx].to_f32());
            rgba[base + 1] = float_to_u8(g_plane[idx].to_f32());
            rgba[base + 2] = float_to_u8(b_plane[idx].to_f32());
            rgba[base + 3] = 255;
        }
    }

    let mut frame = ImageFrame::new_rgba8(width, height, rgba)?;
    frame.has_alpha = false;
    Ok(frame)
}

#[inline]
fn float_to_u8(v: f32) -> u8 {
    if !v.is_finite() {
        return 0;
    }
    (v.clamp(0.0, 1.0) * 255.0).round() as u8
}

#[inline]
fn lanczos_weight(x: f32, a: f32) -> f32 {
    let ax = x.abs();
    if ax < 1e-6 {
        1.0
    } else if ax >= a {
        0.0
    } else {
        let px = PI * ax;
        let px_a = px / a;
        (px.sin() / px) * (px_a.sin() / px_a)
    }
}

/// Precomputed 1D Lanczos4 filter tap list for one output coordinate.
struct FilterRow {
    start: usize,
    weights: Vec<f32>,
}

fn build_lanczos4_plan(src_len: usize, dst_len: usize) -> Vec<FilterRow> {
    const A: f32 = 4.0;
    let ratio = src_len as f32 / dst_len as f32;
    let filter_scale = ratio.max(1.0);
    let support = A * filter_scale;

    (0..dst_len)
        .map(|dst_i| {
            let center = (dst_i as f32 + 0.5) * ratio - 0.5;
            let left = (center - support).floor().max(0.0) as usize;
            let right = ((center + support).ceil() as isize)
                .clamp(0, (src_len as isize) - 1) as usize;

            let mut weights = Vec::with_capacity(right - left + 1);
            let mut sum = 0.0f32;
            for src_i in left..=right {
                let d = (src_i as f32 - center) / filter_scale;
                let w = lanczos_weight(d, A);
                weights.push(w);
                sum += w;
            }
            if sum.abs() > 1e-8 {
                let inv = 1.0 / sum;
                for w in &mut weights {
                    *w *= inv;
                }
            } else if !weights.is_empty() {
                weights[0] = 1.0;
            }
            FilterRow {
                start: left,
                weights,
            }
        })
        .collect()
}

/// High-quality separable CPU Lanczos4 resampler with local anti-ringing clamp.
/// Used for supersampling 4x ONNX outputs to 2x / 3x / Custom `W x H` when no GPU engine is attached.
pub fn downscale_lanczos4_cpu(
    frame: &ImageFrame,
    target_w: u32,
    target_h: u32,
) -> Result<ImageFrame> {
    if target_w == 0 || target_h == 0 {
        return Err(UpscalerError::InvalidConfig(
            "Target dimensions must be non-zero".into(),
        ));
    }
    if frame.width == target_w && frame.height == target_h {
        return Ok(frame.clone());
    }

    let sw = frame.width as usize;
    let sh = frame.height as usize;
    let dw = target_w as usize;
    let dh = target_h as usize;

    let h_plan = build_lanczos4_plan(sw, dw);
    let v_plan = build_lanczos4_plan(sh, dh);

    // Horizontal pass into f32 intermediate buffer (dw x sh x 4)
    let mut horiz = vec![0.0f32; dw * sh * 4];
    horiz
        .par_chunks_mut(dw * 4)
        .enumerate()
        .for_each(|(y, dst_row)| {
            let src_row_off = y * sw * 4;
            for (x, plan) in h_plan.iter().enumerate() {
                let mut acc = [0.0f32; 4];
                let mut min_v = [255.0f32; 4];
                let mut max_v = [0.0f32; 4];
                for (k, &w) in plan.weights.iter().enumerate() {
                    let s_off = src_row_off + (plan.start + k) * 4;
                    for c in 0..4 {
                        let v = frame.data[s_off + c] as f32;
                        acc[c] += v * w;
                        if w > 0.0 {
                            min_v[c] = min_v[c].min(v);
                            max_v[c] = max_v[c].max(v);
                        }
                    }
                }
                let d_off = x * 4;
                for c in 0..4 {
                    dst_row[d_off + c] = acc[c].clamp(min_v[c], max_v[c]);
                }
            }
        });

    // Vertical pass into RGBA8 output buffer (dw x dh x 4)
    let mut out = vec![0u8; dw * dh * 4];
    out.par_chunks_mut(dw * 4)
        .enumerate()
        .for_each(|(y, dst_row)| {
            let plan = &v_plan[y];
            for x in 0..dw {
                let mut acc = [0.0f32; 4];
                let mut min_v = [255.0f32; 4];
                let mut max_v = [0.0f32; 4];
                for (k, &w) in plan.weights.iter().enumerate() {
                    let s_off = ((plan.start + k) * dw + x) * 4;
                    for c in 0..4 {
                        let v = horiz[s_off + c];
                        acc[c] += v * w;
                        if w > 0.0 {
                            min_v[c] = min_v[c].min(v);
                            max_v[c] = max_v[c].max(v);
                        }
                    }
                }
                let d_off = x * 4;
                for c in 0..4 {
                    dst_row[d_off + c] = acc[c]
                        .clamp(min_v[c], max_v[c])
                        .round()
                        .clamp(0.0, 255.0) as u8;
                }
            }
        });

    let mut result = ImageFrame::new_rgba8(target_w, target_h, out)?
        .with_color_metadata(frame.icc_profile.clone(), frame.color_space);
    result.has_alpha = frame.has_alpha;
    result.exif_orientation = 1;
    Ok(result)
}
