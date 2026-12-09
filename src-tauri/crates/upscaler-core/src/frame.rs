use crate::error::{Result, UpscalerError};
use serde::{Deserialize, Serialize};

/// Magic bytes for the zero-overhead `preview://` binary IPC frame format.
pub const PREVIEW_MAGIC: [u8; 4] = *b"UPSP";
/// Header size in bytes:
/// magic(4) + width(4) + height(4) + format(4) + flags(4) + roi(16) = 36 bytes.
pub const PREVIEW_HEADER_SIZE: usize = 36;

pub const PREVIEW_FLAG_HAS_ALPHA: u32 = 1 << 0;
pub const PREVIEW_FLAG_IS_ROI: u32 = 1 << 1;
pub const PREVIEW_FLAG_DISPLAY_P3: u32 = 1 << 2;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "camelCase")]
pub enum ColorSpace {
    #[default]
    Srgb,
    DisplayP3,
    Unknown,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "camelCase")]
pub struct RoiRect {
    pub x: u32,
    pub y: u32,
    pub width: u32,
    pub height: u32,
}

impl RoiRect {
    pub fn clamp_to(&self, max_w: u32, max_h: u32) -> Self {
        let x = self.x.min(max_w.saturating_sub(1));
        let y = self.y.min(max_h.saturating_sub(1));
        let width = self.width.min(max_w.saturating_sub(x)).max(1);
        let height = self.height.min(max_h.saturating_sub(y)).max(1);
        Self {
            x,
            y,
            width,
            height,
        }
    }
}

/// Canonical in-memory image representation shared across all crates.
/// Pixel storage is tightly packed RGBA8 (`width * height * 4` bytes).
#[derive(Debug, Clone)]
pub struct ImageFrame {
    pub width: u32,
    pub height: u32,
    pub data: Vec<u8>,
    pub icc_profile: Option<Vec<u8>>,
    pub color_space: ColorSpace,
    pub has_alpha: bool,
    pub exif_orientation: u8,
}

impl ImageFrame {
    pub fn new_rgba8(width: u32, height: u32, data: Vec<u8>) -> Result<Self> {
        let expected = (width as usize)
            .checked_mul(height as usize)
            .and_then(|p| p.checked_mul(4))
            .ok_or_else(|| UpscalerError::InvalidConfig("Image dimensions overflow".into()))?;
        if data.len() != expected {
            return Err(UpscalerError::InvalidConfig(format!(
                "RGBA8 buffer length mismatch: expected {expected}, got {}",
                data.len()
            )));
        }
        let has_alpha = data.chunks_exact(4).any(|px| px[3] < 255);
        Ok(Self {
            width,
            height,
            data,
            icc_profile: None,
            color_space: ColorSpace::Srgb,
            has_alpha,
            exif_orientation: 1,
        })
    }

    pub fn with_color_metadata(
        mut self,
        icc_profile: Option<Vec<u8>>,
        color_space: ColorSpace,
    ) -> Self {
        self.icc_profile = icc_profile;
        self.color_space = color_space;
        self
    }

    #[inline]
    pub fn pixel_count(&self) -> usize {
        (self.width as usize) * (self.height as usize)
    }

    #[inline]
    pub fn byte_len(&self) -> usize {
        self.data.len()
    }

    /// Crop a sub-region (ROI) preserving color metadata.
    pub fn crop_roi(&self, roi: RoiRect) -> Result<Self> {
        let clamped = roi.clamp_to(self.width, self.height);
        let row_bytes = (clamped.width as usize) * 4;
        let src_stride = (self.width as usize) * 4;
        let mut out = vec![0u8; row_bytes * (clamped.height as usize)];
        for y in 0..clamped.height as usize {
            let src_off = ((clamped.y as usize) + y) * src_stride + (clamped.x as usize) * 4;
            let dst_off = y * row_bytes;
            out[dst_off..dst_off + row_bytes]
                .copy_from_slice(&self.data[src_off..src_off + row_bytes]);
        }
        let mut frame = Self::new_rgba8(clamped.width, clamped.height, out)?;
        frame.icc_profile = self.icc_profile.clone();
        frame.color_space = self.color_space;
        Ok(frame)
    }

    /// Encode this frame into the zero-overhead `preview://` binary payload.
    /// Layout: 36-byte little-endian header + raw RGBA8 pixel buffer.
    pub fn encode_binary_preview(&self, roi: Option<RoiRect>) -> Vec<u8> {
        let mut buf = Vec::with_capacity(PREVIEW_HEADER_SIZE + self.data.len());
        buf.extend_from_slice(&PREVIEW_MAGIC);
        buf.extend_from_slice(&self.width.to_le_bytes());
        buf.extend_from_slice(&self.height.to_le_bytes());
        buf.extend_from_slice(&0u32.to_le_bytes()); // format 0 = RGBA8

        let mut flags = 0u32;
        if self.has_alpha {
            flags |= PREVIEW_FLAG_HAS_ALPHA;
        }
        if roi.is_some() {
            flags |= PREVIEW_FLAG_IS_ROI;
        }
        if self.color_space == ColorSpace::DisplayP3 {
            flags |= PREVIEW_FLAG_DISPLAY_P3;
        }
        buf.extend_from_slice(&flags.to_le_bytes());

        let r = roi.unwrap_or(RoiRect {
            x: 0,
            y: 0,
            width: self.width,
            height: self.height,
        });
        buf.extend_from_slice(&r.x.to_le_bytes());
        buf.extend_from_slice(&r.y.to_le_bytes());
        buf.extend_from_slice(&r.width.to_le_bytes());
        buf.extend_from_slice(&r.height.to_le_bytes());
        buf.extend_from_slice(&self.data);
        buf
    }

    /// Decode a binary `preview://` payload back into `(ImageFrame, Option<RoiRect>)`.
    pub fn decode_binary_preview(bytes: &[u8]) -> Result<(Self, Option<RoiRect>)> {
        if bytes.len() < PREVIEW_HEADER_SIZE {
            return Err(UpscalerError::Decode(
                "Binary preview payload shorter than header".into(),
            ));
        }
        if bytes[0..4] != PREVIEW_MAGIC {
            return Err(UpscalerError::Decode(
                "Invalid binary preview magic header".into(),
            ));
        }
        let read_u32 = |off: usize| -> u32 {
            u32::from_le_bytes([bytes[off], bytes[off + 1], bytes[off + 2], bytes[off + 3]])
        };
        let width = read_u32(4);
        let height = read_u32(8);
        let _format = read_u32(12);
        let flags = read_u32(16);
        let roi_x = read_u32(20);
        let roi_y = read_u32(24);
        let roi_w = read_u32(28);
        let roi_h = read_u32(32);

        let mut frame = Self::new_rgba8(width, height, bytes[PREVIEW_HEADER_SIZE..].to_vec())?;
        frame.has_alpha = (flags & PREVIEW_FLAG_HAS_ALPHA) != 0;
        if (flags & PREVIEW_FLAG_DISPLAY_P3) != 0 {
            frame.color_space = ColorSpace::DisplayP3;
        }
        let roi = if (flags & PREVIEW_FLAG_IS_ROI) != 0 {
            Some(RoiRect {
                x: roi_x,
                y: roi_y,
                width: roi_w,
                height: roi_h,
            })
        } else {
            None
        };
        Ok((frame, roi))
    }
}
