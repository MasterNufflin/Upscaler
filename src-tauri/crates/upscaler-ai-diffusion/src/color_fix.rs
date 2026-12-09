//! Pure-Rust color correction for Level 3 diffusion restoration:
//! - **CIE LAB Color Match** (D65 sRGB <-> CIE L*a*b* Reinhard statistical color transfer)
//! - **Wavelet Color Fix** (multi-scale Gaussian / À Trous pyramid taking low-frequency color
//!   from the reference image and high-frequency detail from the restored image)
//! - **Restoration Fidelity Blending** between base reference and restored output.

use rayon::prelude::*;
use upscaler_core::{ColorFixMode, ImageFrame, Result, UpscalerError};

/// Default number of Gaussian / À Trous pyramid levels for Wavelet Color Fix.
pub const DEFAULT_WAVELET_LEVELS: usize = 5;

#[inline]
pub fn srgb_to_linear(c: f32) -> f32 {
    let c = c.clamp(0.0, 1.0);
    if c <= 0.04045 {
        c / 12.92
    } else {
        ((c + 0.055) / 1.055).powf(2.4)
    }
}

#[inline]
pub fn linear_to_srgb(c: f32) -> f32 {
    let c = c.clamp(0.0, 1.0);
    if c <= 0.003_130_8 {
        c * 12.92
    } else {
        1.055 * c.powf(1.0 / 2.4) - 0.055
    }
}

#[inline]
fn lab_f(t: f32) -> f32 {
    const EPSILON: f32 = 216.0 / 24389.0; // 0.008856
    const KAPPA: f32 = 24389.0 / 27.0; // 903.3
    if t > EPSILON {
        t.cbrt()
    } else {
        (KAPPA * t + 16.0) / 116.0
    }
}

#[inline]
fn lab_f_inv(t: f32) -> f32 {
    const DELTA: f32 = 6.0 / 29.0;
    if t > DELTA {
        t * t * t
    } else {
        3.0 * DELTA * DELTA * (t - 4.0 / 29.0)
    }
}

/// Convert sRGB `[0.0, 1.0]` to CIE L*a*b* (D65 illuminant).
/// Returns `[L*, a*, b*]` where `L* in [0, 100]`, `a*, b* roughly in [-128, 128]`.
#[inline]
pub fn srgb_to_lab(r: f32, g: f32, b: f32) -> [f32; 3] {
    let rl = srgb_to_linear(r);
    let gl = srgb_to_linear(g);
    let bl = srgb_to_linear(b);

    // sRGB (D65) -> CIE XYZ
    let x = (0.4124564 * rl + 0.3575761 * gl + 0.1804375 * bl) / 0.95047;
    let y = 0.2126729 * rl + 0.7151522 * gl + 0.0721750 * bl;
    let z = (0.0193339 * rl + 0.119_192 * gl + 0.9503041 * bl) / 1.08883;

    let fx = lab_f(x);
    let fy = lab_f(y);
    let fz = lab_f(z);

    let l = 116.0 * fy - 16.0;
    let a = 500.0 * (fx - fy);
    let b_star = 200.0 * (fy - fz);
    [l, a, b_star]
}

/// Convert CIE L*a*b* (D65) back to clamped sRGB `[0.0, 1.0]`.
#[inline]
pub fn lab_to_srgb(l: f32, a: f32, b_star: f32) -> [f32; 3] {
    let fy = (l + 16.0) / 116.0;
    let fx = fy + a / 500.0;
    let fz = fy - b_star / 200.0;

    let x = lab_f_inv(fx) * 0.95047;
    let y = lab_f_inv(fy);
    let z = lab_f_inv(fz) * 1.08883;

    let rl = 3.2404542 * x - 1.5371385 * y - 0.4985314 * z;
    let gl = -0.969_266 * x + 1.8760108 * y + 0.0415560 * z;
    let bl = 0.0556434 * x - 0.2040259 * y + 1.0572252 * z;

    [linear_to_srgb(rl), linear_to_srgb(gl), linear_to_srgb(bl)]
}

fn validate_same_dimensions(restored: &ImageFrame, reference: &ImageFrame) -> Result<()> {
    if restored.width != reference.width || restored.height != reference.height {
        return Err(UpscalerError::InvalidConfig(format!(
            "Color fix dimension mismatch: restored is {}x{}, reference is {}x{}",
            restored.width, restored.height, reference.width, reference.height
        )));
    }
    Ok(())
}

/// **CIE LAB Color Match** (Reinhard color transfer in D65 CIE L*a*b*).
///
/// Aligns the mean and standard deviation of `(L*, a*, b*)` of `restored` to match `reference`,
/// eliminating diffusion white-balance drift and tile-to-tile tone mismatches while keeping
/// sharp restored textures intact.
pub fn apply_lab_color_match(restored: &ImageFrame, reference: &ImageFrame) -> Result<ImageFrame> {
    validate_same_dimensions(restored, reference)?;
    let n = restored.pixel_count();
    if n == 0 {
        return Ok(restored.clone());
    }

    const INV_255: f32 = 1.0 / 255.0;

    // Convert both frames to CIE LAB in parallel
    let res_lab: Vec<[f32; 3]> = restored
        .data
        .par_chunks_exact(4)
        .map(|px| srgb_to_lab(px[0] as f32 * INV_255, px[1] as f32 * INV_255, px[2] as f32 * INV_255))
        .collect();

    let ref_lab: Vec<[f32; 3]> = reference
        .data
        .par_chunks_exact(4)
        .map(|px| srgb_to_lab(px[0] as f32 * INV_255, px[1] as f32 * INV_255, px[2] as f32 * INV_255))
        .collect();

    let (res_mean, res_std) = compute_lab_stats(&res_lab);
    let (ref_mean, ref_std) = compute_lab_stats(&ref_lab);

    // Compute per-channel scale ratios clamped to avoid exploding flat/uniform patches.
    let mut scale = [1.0f32; 3];
    for c in 0..3 {
        scale[c] = if res_std[c] > 1e-4 {
            (ref_std[c] / res_std[c]).clamp(0.25, 4.0)
        } else {
            1.0
        };
    }

    let mut out = vec![0u8; n * 4];
    out.par_chunks_exact_mut(4)
        .enumerate()
        .for_each(|(i, dst)| {
            let lab = res_lab[i];
            let l = ((lab[0] - res_mean[0]) * scale[0] + ref_mean[0]).clamp(0.0, 100.0);
            let a = ((lab[1] - res_mean[1]) * scale[1] + ref_mean[1]).clamp(-128.0, 127.0);
            let b = ((lab[2] - res_mean[2]) * scale[2] + ref_mean[2]).clamp(-128.0, 127.0);

            let [r, g, b_rgb] = lab_to_srgb(l, a, b);
            dst[0] = (r * 255.0).round().clamp(0.0, 255.0) as u8;
            dst[1] = (g * 255.0).round().clamp(0.0, 255.0) as u8;
            dst[2] = (b_rgb * 255.0).round().clamp(0.0, 255.0) as u8;
            dst[3] = restored.data[i * 4 + 3];
        });

    let mut frame = ImageFrame::new_rgba8(restored.width, restored.height, out)?
        .with_color_metadata(restored.icc_profile.clone(), restored.color_space);
    frame.has_alpha = restored.has_alpha;
    frame.exif_orientation = 1;
    Ok(frame)
}

fn compute_lab_stats(lab: &[[f32; 3]]) -> ([f32; 3], [f32; 3]) {
    let n = lab.len().max(1) as f64;
    let mut sum = [0.0f64; 3];
    for px in lab {
        sum[0] += px[0] as f64;
        sum[1] += px[1] as f64;
        sum[2] += px[2] as f64;
    }
    let mean = [
        (sum[0] / n) as f32,
        (sum[1] / n) as f32,
        (sum[2] / n) as f32,
    ];

    let mut var = [0.0f64; 3];
    for px in lab {
        let d0 = (px[0] - mean[0]) as f64;
        let d1 = (px[1] - mean[1]) as f64;
        let d2 = (px[2] - mean[2]) as f64;
        var[0] += d0 * d0;
        var[1] += d1 * d1;
        var[2] += d2 * d2;
    }
    let std = [
        (var[0] / n).sqrt() as f32,
        (var[1] / n).sqrt() as f32,
        (var[2] / n).sqrt() as f32,
    ];
    (mean, std)
}

#[inline]
fn reflect(coord: isize, len: usize) -> usize {
    if len <= 1 {
        return 0;
    }
    let period = (len as isize) * 2;
    let mut m = coord.rem_euclid(period);
    if m >= len as isize {
        m = period - 1 - m;
    }
    m as usize
}

/// One separable 2D À Trous Gaussian blur step (`[1, 4, 6, 4, 1] / 16`) with dilation `step`.
fn atrous_gaussian_blur_rgb(src: &[f32], width: usize, height: usize, step: isize) -> Vec<f32> {
    const K: [f32; 5] = [1.0 / 16.0, 4.0 / 16.0, 6.0 / 16.0, 4.0 / 16.0, 1.0 / 16.0];
    let offsets = [-2 * step, -step, 0, step, 2 * step];

    // Horizontal pass
    let mut tmp = vec![0.0f32; width * height * 3];
    tmp.par_chunks_mut(width * 3)
        .enumerate()
        .for_each(|(y, dst_row)| {
            let src_row = &src[y * width * 3..(y + 1) * width * 3];
            for x in 0..width {
                let mut acc = [0.0f32; 3];
                for (&dx, &w) in offsets.iter().zip(K.iter()) {
                    let sx = reflect(x as isize + dx, width) * 3;
                    acc[0] += src_row[sx] * w;
                    acc[1] += src_row[sx + 1] * w;
                    acc[2] += src_row[sx + 2] * w;
                }
                let d = x * 3;
                dst_row[d] = acc[0];
                dst_row[d + 1] = acc[1];
                dst_row[d + 2] = acc[2];
            }
        });

    // Vertical pass
    let mut out = vec![0.0f32; width * height * 3];
    out.par_chunks_mut(width * 3)
        .enumerate()
        .for_each(|(y, dst_row)| {
            let row_indices = [
                reflect(y as isize + offsets[0], height) * width * 3,
                reflect(y as isize + offsets[1], height) * width * 3,
                reflect(y as isize + offsets[2], height) * width * 3,
                reflect(y as isize + offsets[3], height) * width * 3,
                reflect(y as isize + offsets[4], height) * width * 3,
            ];
            for x in 0..width {
                let col = x * 3;
                let mut acc = [0.0f32; 3];
                for (r_idx, &w) in row_indices.iter().zip(K.iter()) {
                    let s = r_idx + col;
                    acc[0] += tmp[s] * w;
                    acc[1] += tmp[s + 1] * w;
                    acc[2] += tmp[s + 2] * w;
                }
                dst_row[col] = acc[0];
                dst_row[col + 1] = acc[1];
                dst_row[col + 2] = acc[2];
            }
        });

    out
}

/// Multi-scale À Trous wavelet decomposition returning `(high_freq, low_freq)` in RGB f32 `[0, 255]`.
fn wavelet_decompose_rgb(rgb: &[f32], width: usize, height: usize, levels: usize) -> (Vec<f32>, Vec<f32>) {
    let len = rgb.len();
    let mut high = vec![0.0f32; len];
    let mut low = rgb.to_vec();

    for level in 0..levels {
        let step = 1isize << level;
        let blurred = atrous_gaussian_blur_rgb(&low, width, height, step);
        for i in 0..len {
            high[i] += low[i] - blurred[i];
        }
        low = blurred;
    }

    (high, low)
}

/// **Wavelet Color Fix** (multi-scale À Trous Gaussian pyramid decomposition).
///
/// Extracts high-frequency detail (`restored_high`) from `restored` and low-frequency color
/// (`reference_low`) from `reference`, then reconstructs `restored_high + reference_low`.
/// Preserves sharp edges and micro-texture synthesized by diffusion while anchoring local
/// color and white balance strictly to the original reference image.
pub fn apply_wavelet_color_fix(
    restored: &ImageFrame,
    reference: &ImageFrame,
    levels: usize,
) -> Result<ImageFrame> {
    validate_same_dimensions(restored, reference)?;
    let w = restored.width as usize;
    let h = restored.height as usize;
    let n = w * h;
    if n == 0 {
        return Ok(restored.clone());
    }

    let levels = levels.clamp(1, 7);

    let mut res_rgb = Vec::with_capacity(n * 3);
    for px in restored.data.as_chunks::<4>().0 {
        res_rgb.push(px[0] as f32);
        res_rgb.push(px[1] as f32);
        res_rgb.push(px[2] as f32);
    }

    let mut ref_rgb = Vec::with_capacity(n * 3);
    for px in reference.data.as_chunks::<4>().0 {
        ref_rgb.push(px[0] as f32);
        ref_rgb.push(px[1] as f32);
        ref_rgb.push(px[2] as f32);
    }

    let (res_high, _res_low) = wavelet_decompose_rgb(&res_rgb, w, h, levels);
    let (_ref_high, ref_low) = wavelet_decompose_rgb(&ref_rgb, w, h, levels);

    let mut out = vec![0u8; n * 4];
    for i in 0..n {
        let s = i * 3;
        let d = i * 4;
        out[d] = (res_high[s] + ref_low[s]).round().clamp(0.0, 255.0) as u8;
        out[d + 1] = (res_high[s + 1] + ref_low[s + 1]).round().clamp(0.0, 255.0) as u8;
        out[d + 2] = (res_high[s + 2] + ref_low[s + 2]).round().clamp(0.0, 255.0) as u8;
        out[d + 3] = restored.data[d + 3];
    }

    let mut frame = ImageFrame::new_rgba8(restored.width, restored.height, out)?
        .with_color_metadata(restored.icc_profile.clone(), restored.color_space);
    frame.has_alpha = restored.has_alpha;
    frame.exif_orientation = 1;
    Ok(frame)
}

/// Dispatch color correction according to `ColorFixMode`.
pub fn apply_color_fix(
    restored: &ImageFrame,
    reference: &ImageFrame,
    mode: ColorFixMode,
) -> Result<ImageFrame> {
    match mode {
        ColorFixMode::Off => Ok(restored.clone()),
        ColorFixMode::Lab => apply_lab_color_match(restored, reference),
        ColorFixMode::Wavelet => apply_wavelet_color_fix(restored, reference, DEFAULT_WAVELET_LEVELS),
    }
}

/// Linearly blend `original` and `restored` according to `restoration_fidelity` (`0.0..=1.0`).
/// - `0.0` returns `original`
/// - `1.0` returns `restored`
pub fn blend_frames(
    original: &ImageFrame,
    restored: &ImageFrame,
    restoration_fidelity: f32,
) -> Result<ImageFrame> {
    validate_same_dimensions(restored, original)?;
    let t = restoration_fidelity.clamp(0.0, 1.0);
    if t >= 0.999 {
        return Ok(restored.clone());
    }
    if t <= 0.001 {
        return Ok(original.clone());
    }
    let inv_t = 1.0 - t;
    let n = restored.pixel_count();
    let mut out = vec![0u8; n * 4];
    for i in 0..n {
        let off = i * 4;
        for c in 0..3 {
            let v = original.data[off + c] as f32 * inv_t + restored.data[off + c] as f32 * t;
            out[off + c] = v.round().clamp(0.0, 255.0) as u8;
        }
        out[off + 3] = restored.data[off + 3];
    }

    let mut frame = ImageFrame::new_rgba8(restored.width, restored.height, out)?
        .with_color_metadata(restored.icc_profile.clone(), restored.color_space);
    frame.has_alpha = restored.has_alpha;
    frame.exif_orientation = 1;
    Ok(frame)
}
