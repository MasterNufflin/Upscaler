use std::f32::consts::PI;

use crate::error::{Result, UpscalerError};
use crate::frame::{ColorSpace, ImageFrame};

/// Specification for a single tile in a `TileGrid`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TileSpec {
    pub index: usize,
    pub col: usize,
    pub row: usize,
    pub total_cols: usize,
    pub total_rows: usize,
    /// Top-left X coordinate in the source image.
    pub src_x: u32,
    /// Top-left Y coordinate in the source image.
    pub src_y: u32,
    /// Extracted tile width (always `tile_size`, mirror-padded when extending past image edge).
    pub src_width: u32,
    /// Extracted tile height (always `tile_size`, mirror-padded when extending past image edge).
    pub src_height: u32,
    /// Valid (unpadded) width within the source image.
    pub valid_src_width: u32,
    /// Valid (unpadded) height within the source image.
    pub valid_src_height: u32,
    /// Top-left X coordinate in the upscaled output image.
    pub dst_x: u32,
    /// Top-left Y coordinate in the upscaled output image.
    pub dst_y: u32,
    /// Upscaled tile width (`src_width * scale_factor`).
    pub dst_width: u32,
    /// Upscaled tile height (`src_height * scale_factor`).
    pub dst_height: u32,
    /// Upscaled overlap width in output pixels (`overlap * scale_factor`).
    pub dst_overlap: u32,
}

/// Zero-seam tile grid descriptor supporting configurable tile sizes (256/512/1024),
/// overlap (e.g. 32/128), scale factor, and mirror-padding at image borders.
#[derive(Debug, Clone)]
pub struct TileGrid {
    pub img_width: u32,
    pub img_height: u32,
    pub tile_size: u32,
    pub overlap: u32,
    pub scale_factor: u32,
    pub out_width: u32,
    pub out_height: u32,
    pub cols: usize,
    pub rows: usize,
    tiles: Vec<TileSpec>,
}

impl TileGrid {
    /// Construct a new `TileGrid`.
    ///
    /// - `tile_size`: e.g. `256`, `512`, or `1024` (must be >= 8).
    /// - `overlap`: overlap in source pixels between adjacent tiles (e.g. `32` or `128`).
    ///   Must satisfy `overlap * 2 <= tile_size`.
    /// - `scale_factor`: integer scale factor (`1`, `2`, `3`, `4`, ...).
    pub fn new(
        img_width: u32,
        img_height: u32,
        tile_size: u32,
        overlap: u32,
        scale_factor: u32,
    ) -> Result<Self> {
        if img_width == 0 || img_height == 0 {
            return Err(UpscalerError::InvalidConfig(
                "Image dimensions must be non-zero for tiling".into(),
            ));
        }
        if tile_size < 8 {
            return Err(UpscalerError::InvalidConfig(format!(
                "tile_size must be >= 8, got {tile_size}"
            )));
        }
        if scale_factor == 0 {
            return Err(UpscalerError::InvalidConfig(
                "scale_factor must be >= 1".into(),
            ));
        }
        if overlap.saturating_mul(2) > tile_size {
            return Err(UpscalerError::InvalidConfig(format!(
                "overlap ({overlap}) must be <= tile_size / 2 ({})",
                tile_size / 2
            )));
        }

        let stride = tile_size - overlap;
        let x_origins = axis_origins(img_width, tile_size, stride);
        let y_origins = axis_origins(img_height, tile_size, stride);

        let cols = x_origins.len();
        let rows = y_origins.len();
        let out_width = img_width
            .checked_mul(scale_factor)
            .ok_or_else(|| UpscalerError::InvalidConfig("Output width overflow".into()))?;
        let out_height = img_height
            .checked_mul(scale_factor)
            .ok_or_else(|| UpscalerError::InvalidConfig("Output height overflow".into()))?;

        let dst_width = tile_size
            .checked_mul(scale_factor)
            .ok_or_else(|| UpscalerError::InvalidConfig("Tile output width overflow".into()))?;
        let dst_height = dst_width;
        let dst_overlap = overlap.saturating_mul(scale_factor);

        let mut tiles = Vec::with_capacity(cols * rows);
        let mut index = 0usize;
        for (row, &src_y) in y_origins.iter().enumerate() {
            for (col, &src_x) in x_origins.iter().enumerate() {
                let valid_src_width = tile_size.min(img_width.saturating_sub(src_x));
                let valid_src_height = tile_size.min(img_height.saturating_sub(src_y));
                tiles.push(TileSpec {
                    index,
                    col,
                    row,
                    total_cols: cols,
                    total_rows: rows,
                    src_x,
                    src_y,
                    src_width: tile_size,
                    src_height: tile_size,
                    valid_src_width,
                    valid_src_height,
                    dst_x: src_x * scale_factor,
                    dst_y: src_y * scale_factor,
                    dst_width,
                    dst_height,
                    dst_overlap,
                });
                index += 1;
            }
        }

        Ok(Self {
            img_width,
            img_height,
            tile_size,
            overlap,
            scale_factor,
            out_width,
            out_height,
            cols,
            rows,
            tiles,
        })
    }

    /// Recommend a safe tile size given the available RAM budget in GB.
    pub fn recommended_tile_size(available_budget_gb: f32) -> u32 {
        if available_budget_gb < 5.0 {
            256
        } else {
            512
        }
    }

    pub fn tiles(&self) -> &[TileSpec] {
        &self.tiles
    }

    pub fn len(&self) -> usize {
        self.tiles.len()
    }

    pub fn is_empty(&self) -> bool {
        self.tiles.is_empty()
    }
}

fn axis_origins(dim: u32, tile_size: u32, stride: u32) -> Vec<u32> {
    if dim <= tile_size {
        return vec![0];
    }
    let mut origins = Vec::new();
    let mut pos = 0u32;
    loop {
        origins.push(pos);
        if pos + tile_size >= dim {
            break;
        }
        pos = pos.saturating_add(stride);
    }
    origins
}

/// Mirror-reflect a signed coordinate into `[0, len)`.
/// Uses symmetric half-sample reflection (`...-2->1, -1->0, 0->0, ..., len-1->len-1, len->len-1, len+1->len-2...`).
#[inline]
pub fn reflect_index(coord: isize, len: usize) -> usize {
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

/// Extract a fixed-size tile (`tile.src_width x tile.src_height`) from `frame`,
/// applying mirror-padding whenever the tile extends past the image borders.
pub fn extract_tile_padded(frame: &ImageFrame, tile: &TileSpec) -> Result<ImageFrame> {
    let tw = tile.src_width as usize;
    let th = tile.src_height as usize;
    let fw = frame.width as usize;
    let fh = frame.height as usize;

    if fw == 0 || fh == 0 {
        return Err(UpscalerError::InvalidConfig(
            "Cannot extract tile from empty image".into(),
        ));
    }

    let mut out = vec![0u8; tw * th * 4];
    let src_stride = fw * 4;
    let dst_stride = tw * 4;
    let base_x = tile.src_x as isize;
    let base_y = tile.src_y as isize;

    // Fast path when the entire tile lies strictly inside the frame.
    if (tile.src_x as usize) + tw <= fw && (tile.src_y as usize) + th <= fh {
        for y in 0..th {
            let src_off = ((tile.src_y as usize) + y) * src_stride + (tile.src_x as usize) * 4;
            let dst_off = y * dst_stride;
            out[dst_off..dst_off + dst_stride]
                .copy_from_slice(&frame.data[src_off..src_off + dst_stride]);
        }
    } else {
        // Mirror-padded extraction
        let x_map: Vec<usize> = (0..tw)
            .map(|x| reflect_index(base_x + x as isize, fw) * 4)
            .collect();
        for y in 0..th {
            let sy = reflect_index(base_y + y as isize, fh);
            let row_base = sy * src_stride;
            let dst_row = y * dst_stride;
            for (x, &sx_byte) in x_map.iter().enumerate() {
                let src_off = row_base + sx_byte;
                let dst_off = dst_row + x * 4;
                out[dst_off..dst_off + 4].copy_from_slice(&frame.data[src_off..src_off + 4]);
            }
        }
    }

    let mut tile_frame = ImageFrame::new_rgba8(tile.src_width, tile.src_height, out)?
        .with_color_metadata(frame.icc_profile.clone(), frame.color_space);
    tile_frame.exif_orientation = 1;
    Ok(tile_frame)
}

/// Compute a 1D Raised-Cosine (Hann) feathering weight vector of length `len`.
///
/// For any two adjacent tiles overlapping by `overlap` pixels:
/// - Left tile's right ramp uses `0.5 * (1 + cos(pi * t))`
/// - Right tile's left ramp uses `0.5 * (1 - cos(pi * t))`
/// where `t = (k + 0.5) / overlap` for `k in 0..overlap`.
/// Their sum is identically `1.0` at every overlapping sample!
/// Outer image boundaries (`!fade_start` / `!fade_end`) remain `1.0`.
pub fn hann_weights_1d(len: usize, overlap: usize, fade_start: bool, fade_end: bool) -> Vec<f32> {
    let mut weights = vec![1.0f32; len];
    if overlap == 0 || len == 0 {
        return weights;
    }
    let ov = overlap.min(len);

    if fade_start {
        for (k, w) in weights.iter_mut().take(ov).enumerate() {
            let t = (k as f32 + 0.5) / (ov as f32);
            *w *= 0.5 * (1.0 - (PI * t).cos());
        }
    }

    if fade_end {
        let start = len - ov;
        for k in 0..ov {
            let t = (k as f32 + 0.5) / (ov as f32);
            weights[start + k] *= 0.5 * (1.0 + (PI * t).cos());
        }
    }

    weights
}

/// Compute the exact 2D separable Hann / Raised-Cosine feathering mask for a `TileSpec`.
/// Returns a row-major `dst_width * dst_height` weight buffer.
pub fn hann_mask_2d(tile: &TileSpec) -> Vec<f32> {
    let w = tile.dst_width as usize;
    let h = tile.dst_height as usize;
    let ov = tile.dst_overlap as usize;

    let wx = hann_weights_1d(w, ov, tile.col > 0, tile.col + 1 < tile.total_cols);
    let wy = hann_weights_1d(h, ov, tile.row > 0, tile.row + 1 < tile.total_rows);

    let mut mask = vec![0.0f32; w * h];
    for (y, &vy) in wy.iter().enumerate() {
        let row_off = y * w;
        for (x, &vx) in wx.iter().enumerate() {
            mask[row_off + x] = vx * vy;
        }
    }
    mask
}

/// Accumulates upscaled tiles using exact 2D Hann / Raised-Cosine feathering masks
/// to reconstruct a zero-seam full-resolution `ImageFrame`.
pub struct TileAccumulator {
    out_width: u32,
    out_height: u32,
    /// Accumulated weighted RGBA values (`out_width * out_height * 4`).
    accum: Vec<f32>,
    /// Accumulated weight sum per pixel (`out_width * out_height`).
    weight_sum: Vec<f32>,
    icc_profile: Option<Vec<u8>>,
    color_space: ColorSpace,
}

impl TileAccumulator {
    pub fn new(
        out_width: u32,
        out_height: u32,
        icc_profile: Option<Vec<u8>>,
        color_space: ColorSpace,
    ) -> Result<Self> {
        let pixels = (out_width as usize)
            .checked_mul(out_height as usize)
            .ok_or_else(|| UpscalerError::InvalidConfig("Output dimensions overflow".into()))?;
        let channels = pixels
            .checked_mul(4)
            .ok_or_else(|| UpscalerError::InvalidConfig("Output channel buffer overflow".into()))?;

        Ok(Self {
            out_width,
            out_height,
            accum: vec![0.0f32; channels],
            weight_sum: vec![0.0f32; pixels],
            icc_profile,
            color_space,
        })
    }

    pub fn from_grid(
        grid: &TileGrid,
        icc_profile: Option<Vec<u8>>,
        color_space: ColorSpace,
    ) -> Result<Self> {
        Self::new(grid.out_width, grid.out_height, icc_profile, color_space)
    }

    /// Blend an upscaled tile into the output buffer using its exact 2D Hann feathering mask.
    pub fn add_tile(&mut self, tile: &TileSpec, upscaled_tile: &ImageFrame) -> Result<()> {
        if upscaled_tile.width != tile.dst_width || upscaled_tile.height != tile.dst_height {
            return Err(UpscalerError::InvalidConfig(format!(
                "Upscaled tile dimensions ({}x{}) do not match expected ({}x{})",
                upscaled_tile.width, upscaled_tile.height, tile.dst_width, tile.dst_height
            )));
        }

        let tw = tile.dst_width as usize;
        let th = tile.dst_height as usize;
        let ov = tile.dst_overlap as usize;
        let wx = hann_weights_1d(tw, ov, tile.col > 0, tile.col + 1 < tile.total_cols);
        let wy = hann_weights_1d(th, ov, tile.row > 0, tile.row + 1 < tile.total_rows);

        let dst_x = tile.dst_x as usize;
        let dst_y = tile.dst_y as usize;
        let out_w = self.out_width as usize;
        let out_h = self.out_height as usize;

        // Clip to the valid output frame bounds (strips right/bottom mirror padding).
        let copy_w = tw.min(out_w.saturating_sub(dst_x));
        let copy_h = th.min(out_h.saturating_sub(dst_y));

        for y in 0..copy_h {
            let wy_val = wy[y];
            let src_row = y * tw * 4;
            let dst_row_px = (dst_y + y) * out_w + dst_x;

            for x in 0..copy_w {
                let w = wx[x] * wy_val;
                if w <= 0.0 {
                    continue;
                }
                let src_off = src_row + x * 4;
                let px_idx = dst_row_px + x;
                let dst_off = px_idx * 4;

                self.accum[dst_off] += (upscaled_tile.data[src_off] as f32) * w;
                self.accum[dst_off + 1] += (upscaled_tile.data[src_off + 1] as f32) * w;
                self.accum[dst_off + 2] += (upscaled_tile.data[src_off + 2] as f32) * w;
                self.accum[dst_off + 3] += (upscaled_tile.data[src_off + 3] as f32) * w;
                self.weight_sum[px_idx] += w;
            }
        }

        Ok(())
    }

    /// Expose accumulated weight sums (for verification/diagnostics; every pixel sums to 1.0).
    pub fn weight_sums(&self) -> &[f32] {
        &self.weight_sum
    }

    /// Finalize accumulated tiles into a tightly packed RGBA8 `ImageFrame`.
    pub fn finalize(self) -> Result<ImageFrame> {
        let pixels = (self.out_width as usize) * (self.out_height as usize);
        let mut out = vec![0u8; pixels * 4];

        for i in 0..pixels {
            let w = self.weight_sum[i];
            let off = i * 4;
            if w > 1e-6 {
                let inv_w = 1.0 / w;
                out[off] = (self.accum[off] * inv_w).round().clamp(0.0, 255.0) as u8;
                out[off + 1] = (self.accum[off + 1] * inv_w).round().clamp(0.0, 255.0) as u8;
                out[off + 2] = (self.accum[off + 2] * inv_w).round().clamp(0.0, 255.0) as u8;
                out[off + 3] = (self.accum[off + 3] * inv_w).round().clamp(0.0, 255.0) as u8;
            }
        }

        let mut frame = ImageFrame::new_rgba8(self.out_width, self.out_height, out)?
            .with_color_metadata(self.icc_profile, self.color_space);
        frame.exif_orientation = 1;
        Ok(frame)
    }
}
