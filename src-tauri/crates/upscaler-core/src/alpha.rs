use image::imageops::FilterType;
use image::GrayImage;

use crate::error::{Result, UpscalerError};
use crate::frame::ImageFrame;

/// Result of splitting an `ImageFrame` into an edge-dilated opaque RGB frame
/// and a separate alpha plane (`None` if the source had no transparent pixels).
#[derive(Debug, Clone)]
pub struct SplitAlpha {
    /// Opaque RGBA8 frame (`alpha == 255` everywhere) where formerly transparent regions
    /// have been filled via edge-color dilation (`premultiplied alpha unbleed`).
    pub rgb_frame: ImageFrame,
    /// Original 8-bit alpha channel (`width * height` bytes), or `None` if fully opaque.
    pub alpha_plane: Option<Vec<u8>>,
}

impl SplitAlpha {
    /// Converts the extracted alpha plane into an opaque grayscale RGBA8 `ImageFrame`
    /// (`R = G = B = A`, `A = 255`) suitable for GPU/math upscaling.
    pub fn alpha_as_frame(&self) -> Result<Option<ImageFrame>> {
        let Some(ref alpha) = self.alpha_plane else {
            return Ok(None);
        };
        alpha_plane_to_frame(alpha, self.rgb_frame.width, self.rgb_frame.height).map(Some)
    }
}

/// Split an `ImageFrame` into an unbled opaque RGB frame + optional alpha channel.
///
/// Transparent pixels (`alpha == 0`) frequently store `(0, 0, 0)` RGB. Feeding them directly
/// into neural networks or Lanczos/Bicubic filters bleeds black into object edges.
/// This function runs a fast O(W*H) multi-source BFS wavefront dilation from all visible pixels
/// (`alpha > 0`) outward into transparent regions so every transparent pixel inherits the
/// nearest opaque edge color.
pub fn split_rgb_alpha(frame: &ImageFrame) -> Result<SplitAlpha> {
    let w = frame.width as usize;
    let h = frame.height as usize;
    let pixel_count = w * h;

    // Fast path: check whether any pixel is actually transparent.
    let has_transparency = frame.data.chunks_exact(4).any(|px| px[3] < 255);
    if !has_transparency {
        let mut rgb = frame.clone();
        rgb.has_alpha = false;
        return Ok(SplitAlpha {
            rgb_frame: rgb,
            alpha_plane: None,
        });
    }

    let mut alpha_plane = Vec::with_capacity(pixel_count);
    let mut rgb_data = frame.data.clone();
    let mut filled = vec![false; pixel_count];
    let mut frontier: Vec<usize> = Vec::new();
    let mut has_any_visible = false;

    for idx in 0..pixel_count {
        let a = frame.data[idx * 4 + 3];
        alpha_plane.push(a);
        if a > 0 {
            filled[idx] = true;
            has_any_visible = true;
            rgb_data[idx * 4 + 3] = 255;
        } else {
            rgb_data[idx * 4 + 3] = 255;
        }
    }

    if !has_any_visible {
        // Completely transparent image: nothing to dilate from.
        let mut rgb_frame = ImageFrame::new_rgba8(frame.width, frame.height, rgb_data)?
            .with_color_metadata(frame.icc_profile.clone(), frame.color_space);
        rgb_frame.has_alpha = false;
        rgb_frame.exif_orientation = frame.exif_orientation;
        return Ok(SplitAlpha {
            rgb_frame,
            alpha_plane: Some(alpha_plane),
        });
    }

    // Seed the initial frontier with all unfilled pixels adjacent to at least one filled pixel.
    let mut queued = vec![false; pixel_count];
    const OFFSETS: [(isize, isize, u32); 8] = [
        (-1, 0, 2),
        (1, 0, 2),
        (0, -1, 2),
        (0, 1, 2),
        (-1, -1, 1),
        (1, -1, 1),
        (-1, 1, 1),
        (1, 1, 1),
    ];

    for y in 0..h {
        for x in 0..w {
            let idx = y * w + x;
            if filled[idx] {
                continue;
            }
            for &(dx, dy, _) in &OFFSETS {
                let nx = x as isize + dx;
                let ny = y as isize + dy;
                if nx >= 0 && nx < w as isize && ny >= 0 && ny < h as isize {
                    let nidx = (ny as usize) * w + (nx as usize);
                    if filled[nidx] {
                        queued[idx] = true;
                        frontier.push(idx);
                        break;
                    }
                }
            }
        }
    }

    // Wavefront BFS: each wave averages RGB of already-filled 8-neighbors (weighted: cardinal=2, diag=1)
    // so colors propagate smoothly outward without directional bias.
    let mut next_frontier: Vec<usize> = Vec::new();
    let mut wave_colors: Vec<(usize, [u8; 3])> = Vec::new();

    while !frontier.is_empty() {
        wave_colors.clear();
        next_frontier.clear();

        for &idx in &frontier {
            let x = (idx % w) as isize;
            let y = (idx / w) as isize;
            let mut r_sum = 0u32;
            let mut g_sum = 0u32;
            let mut b_sum = 0u32;
            let mut w_sum = 0u32;

            for &(dx, dy, weight) in &OFFSETS {
                let nx = x + dx;
                let ny = y + dy;
                if nx >= 0 && nx < w as isize && ny >= 0 && ny < h as isize {
                    let nidx = (ny as usize) * w + (nx as usize);
                    if filled[nidx] {
                        let base = nidx * 4;
                        r_sum += rgb_data[base] as u32 * weight;
                        g_sum += rgb_data[base + 1] as u32 * weight;
                        b_sum += rgb_data[base + 2] as u32 * weight;
                        w_sum += weight;
                    }
                }
            }

            if w_sum > 0 {
                let r = ((r_sum + w_sum / 2) / w_sum).min(255) as u8;
                let g = ((g_sum + w_sum / 2) / w_sum).min(255) as u8;
                let b = ((b_sum + w_sum / 2) / w_sum).min(255) as u8;
                wave_colors.push((idx, [r, g, b]));
            }
        }

        // Commit entire wave simultaneously so neighbor averages stay isotropic.
        for &(idx, [r, g, b]) in &wave_colors {
            let base = idx * 4;
            rgb_data[base] = r;
            rgb_data[base + 1] = g;
            rgb_data[base + 2] = b;
            rgb_data[base + 3] = 255;
            filled[idx] = true;
        }

        // Enqueue unfilled neighbors of newly filled pixels.
        for &(idx, _) in &wave_colors {
            let x = (idx % w) as isize;
            let y = (idx / w) as isize;
            for &(dx, dy, _) in &OFFSETS {
                let nx = x + dx;
                let ny = y + dy;
                if nx >= 0 && nx < w as isize && ny >= 0 && ny < h as isize {
                    let nidx = (ny as usize) * w + (nx as usize);
                    if !filled[nidx] && !queued[nidx] {
                        queued[nidx] = true;
                        next_frontier.push(nidx);
                    }
                }
            }
        }

        std::mem::swap(&mut frontier, &mut next_frontier);
    }

    let mut rgb_frame = ImageFrame::new_rgba8(frame.width, frame.height, rgb_data)?
        .with_color_metadata(frame.icc_profile.clone(), frame.color_space);
    rgb_frame.has_alpha = false;
    rgb_frame.exif_orientation = frame.exif_orientation;

    Ok(SplitAlpha {
        rgb_frame,
        alpha_plane: Some(alpha_plane),
    })
}

/// Convert a single-channel alpha plane into an opaque grayscale RGBA8 `ImageFrame`.
pub fn alpha_plane_to_frame(alpha_plane: &[u8], width: u32, height: u32) -> Result<ImageFrame> {
    let expected = (width as usize)
        .checked_mul(height as usize)
        .ok_or_else(|| UpscalerError::InvalidConfig("Alpha dimensions overflow".into()))?;
    if alpha_plane.len() != expected {
        return Err(UpscalerError::InvalidConfig(format!(
            "Alpha plane length mismatch: expected {expected}, got {}",
            alpha_plane.len()
        )));
    }
    let mut rgba = Vec::with_capacity(expected * 4);
    for &a in alpha_plane {
        rgba.extend_from_slice(&[a, a, a, 255]);
    }
    let mut frame = ImageFrame::new_rgba8(width, height, rgba)?;
    frame.has_alpha = false;
    Ok(frame)
}

/// Extract the red channel of a grayscale RGBA8 alpha frame back into a single-channel alpha plane.
pub fn frame_to_alpha_plane(alpha_frame: &ImageFrame) -> Vec<u8> {
    alpha_frame
        .data
        .chunks_exact(4)
        .map(|px| px[0])
        .collect()
}

/// Upscale a single-channel alpha plane to `(dst_w, dst_h)` using high-quality Lanczos3 filtering.
pub fn upscale_alpha_plane(
    alpha_plane: &[u8],
    src_w: u32,
    src_h: u32,
    dst_w: u32,
    dst_h: u32,
) -> Result<Vec<u8>> {
    let expected = (src_w as usize)
        .checked_mul(src_h as usize)
        .ok_or_else(|| UpscalerError::InvalidConfig("Alpha dimensions overflow".into()))?;
    if alpha_plane.len() != expected {
        return Err(UpscalerError::InvalidConfig(format!(
            "Alpha plane length mismatch: expected {expected}, got {}",
            alpha_plane.len()
        )));
    }
    if src_w == dst_w && src_h == dst_h {
        return Ok(alpha_plane.to_vec());
    }
    let gray = GrayImage::from_raw(src_w, src_h, alpha_plane.to_vec())
        .ok_or_else(|| UpscalerError::InvalidConfig("Failed to construct GrayImage for alpha".into()))?;
    let resized = image::imageops::resize(&gray, dst_w.max(1), dst_h.max(1), FilterType::Lanczos3);
    Ok(resized.into_raw())
}

/// Recombine an upscaled RGB `ImageFrame` with a separately upscaled 8-bit alpha plane.
pub fn merge_rgb_alpha(rgb_frame: &ImageFrame, alpha_plane: &[u8]) -> Result<ImageFrame> {
    let expected = rgb_frame.pixel_count();
    if alpha_plane.len() != expected {
        return Err(UpscalerError::InvalidConfig(format!(
            "Alpha plane size {} does not match RGB frame pixel count {} ({}x{})",
            alpha_plane.len(),
            expected,
            rgb_frame.width,
            rgb_frame.height
        )));
    }

    let mut data = rgb_frame.data.clone();
    let mut has_alpha = false;
    for (px, &a) in data.chunks_exact_mut(4).zip(alpha_plane.iter()) {
        px[3] = a;
        if a < 255 {
            has_alpha = true;
        }
    }

    let mut out = ImageFrame::new_rgba8(rgb_frame.width, rgb_frame.height, data)?
        .with_color_metadata(rgb_frame.icc_profile.clone(), rgb_frame.color_space);
    out.has_alpha = has_alpha;
    out.exif_orientation = rgb_frame.exif_orientation;
    Ok(out)
}

/// Recombine an upscaled RGB `ImageFrame` with an upscaled grayscale RGBA8 alpha frame.
pub fn merge_rgb_alpha_frame(rgb_frame: &ImageFrame, alpha_frame: &ImageFrame) -> Result<ImageFrame> {
    if rgb_frame.width != alpha_frame.width || rgb_frame.height != alpha_frame.height {
        return Err(UpscalerError::InvalidConfig(format!(
            "RGB frame ({}x{}) and alpha frame ({}x{}) dimensions do not match",
            rgb_frame.width, rgb_frame.height, alpha_frame.width, alpha_frame.height
        )));
    }
    let alpha_plane = frame_to_alpha_plane(alpha_frame);
    merge_rgb_alpha(rgb_frame, &alpha_plane)
}
