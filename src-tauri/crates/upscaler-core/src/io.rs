use std::io::Cursor;
use std::path::Path;

use image::imageops::FilterType;
use image::metadata::Orientation;
use image::{DynamicImage, ImageDecoder, ImageReader};

use crate::error::{Result, UpscalerError};
use crate::frame::{ColorSpace, ImageFrame};

/// Lightweight image metadata probed from file headers.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ImageMetadata {
    /// Upright width after EXIF orientation is accounted for.
    pub width: u32,
    /// Upright height after EXIF orientation is accounted for.
    pub height: u32,
    pub has_alpha: bool,
    pub color_space: ColorSpace,
    /// Original EXIF orientation tag (1..=8).
    pub exif_orientation: u8,
    pub format: String,
}

/// Returns true if the file path has a supported image extension.
pub fn is_supported_image_path(path: &Path) -> bool {
    let ext = match path.extension().and_then(|e| e.to_str()) {
        Some(e) => e.to_ascii_lowercase(),
        None => return false,
    };
    match ext.as_str() {
        "jpg" | "jpeg" | "png" | "webp" | "bmp" | "tif" | "tiff" => true,
        #[cfg(target_os = "macos")]
        "heic" | "heif" => true,
        _ => false,
    }
}

/// Returns true if the path has a `.heic` or `.heif` extension.
pub fn is_heic_path(path: &Path) -> bool {
    path.extension()
        .and_then(|e| e.to_str())
        .map(|e| {
            let low = e.to_ascii_lowercase();
            low == "heic" || low == "heif"
        })
        .unwrap_or(false)
}

/// Detect `ColorSpace` (Display P3 vs sRGB vs Unknown) from raw ICC profile bytes.
pub fn detect_color_space(icc_profile: Option<&[u8]>) -> ColorSpace {
    let Some(icc) = icc_profile else {
        return ColorSpace::Srgb;
    };
    if icc.is_empty() {
        return ColorSpace::Srgb;
    }

    // Collect searchable ASCII text from raw bytes (covers ASCII `desc` / `cprt` tags)
    // and also UTF-16BE ASCII characters (covers ICC v4 `mluc` description tags such as Apple Display P3).
    let ascii_lower = extract_searchable_icc_text(icc);

    if ascii_lower.contains("display p3")
        || ascii_lower.contains("p3 d65")
        || ascii_lower.contains("p3-d65")
        || ascii_lower.contains("dci-p3")
        || ascii_lower.contains("dcip3")
        || ascii_lower.contains("apple p3")
    {
        return ColorSpace::DisplayP3;
    }

    if ascii_lower.contains("srgb")
        || ascii_lower.contains("iec61966")
        || ascii_lower.contains("iec 61966")
    {
        return ColorSpace::Srgb;
    }

    // Fallback: inspect ICC `rXYZ` red primary X value (s15Fixed16Number at tag offset + 8).
    // Display P3 D50-adapted rXYZ.X is ~0.5151 (33758), sRGB rXYZ.X is ~0.4361 (28578).
    if let Some(red_x) = parse_icc_red_primary_x(icc) {
        if (red_x - 0.5151).abs() < 0.025 {
            return ColorSpace::DisplayP3;
        }
        if (red_x - 0.4361).abs() < 0.025 {
            return ColorSpace::Srgb;
        }
    }

    ColorSpace::Unknown
}

fn extract_searchable_icc_text(icc: &[u8]) -> String {
    let mut out = String::with_capacity(icc.len().min(4096));
    // Direct printable ASCII scan
    for &b in icc {
        if (0x20..=0x7E).contains(&b) {
            out.push((b as char).to_ascii_lowercase());
        } else {
            out.push(' ');
        }
    }
    out.push(' ');
    // UTF-16BE printable ASCII scan (common in ICC v4 `mluc` tags, e.g. \0D\0i\0s\0p\0l\0a\0y\0 \0P\03)
    let mut i = 0;
    while i + 1 < icc.len() {
        if icc[i] == 0 && (0x20..=0x7E).contains(&icc[i + 1]) {
            out.push((icc[i + 1] as char).to_ascii_lowercase());
            i += 2;
        } else {
            i += 1;
        }
    }
    out
}

fn parse_icc_red_primary_x(icc: &[u8]) -> Option<f32> {
    // ICC header is 128 bytes, followed by u32 tag_count and 12-byte tag table entries.
    if icc.len() < 132 {
        return None;
    }
    let tag_count = u32::from_be_bytes([icc[128], icc[129], icc[130], icc[131]]) as usize;
    let table_end = 132usize.checked_add(tag_count.checked_mul(12)?)?;
    if table_end > icc.len() {
        return None;
    }
    for i in 0..tag_count {
        let off = 132 + i * 12;
        if &icc[off..off + 4] == b"rXYZ" {
            let tag_offset =
                u32::from_be_bytes([icc[off + 4], icc[off + 5], icc[off + 6], icc[off + 7]])
                    as usize;
            let tag_size =
                u32::from_be_bytes([icc[off + 8], icc[off + 9], icc[off + 10], icc[off + 11]])
                    as usize;
            if tag_size >= 12 && tag_offset.checked_add(12)? <= icc.len() {
                // XYZType: bytes 0..4 = "XYZ ", 4..8 = reserved, 8..12 = X as s15Fixed16Number
                let x_fixed = i32::from_be_bytes([
                    icc[tag_offset + 8],
                    icc[tag_offset + 9],
                    icc[tag_offset + 10],
                    icc[tag_offset + 11],
                ]);
                return Some(x_fixed as f32 / 65536.0);
            }
        }
    }
    None
}

/// Apply an EXIF orientation transform (1..=8) to an `ImageFrame`, returning an upright frame
/// with `exif_orientation = 1`.
pub fn apply_exif_orientation(frame: &ImageFrame, exif_orientation: u8) -> Result<ImageFrame> {
    let orientation = Orientation::from_exif(exif_orientation).unwrap_or(Orientation::NoTransforms);
    if orientation == Orientation::NoTransforms {
        let mut cloned = frame.clone();
        cloned.exif_orientation = 1;
        return Ok(cloned);
    }

    let rgba = image::RgbaImage::from_raw(frame.width, frame.height, frame.data.clone())
        .ok_or_else(|| UpscalerError::Decode("Failed to construct RgbaImage for rotation".into()))?;
    let mut dyn_img = DynamicImage::ImageRgba8(rgba);
    dyn_img.apply_orientation(orientation);
    let rotated = dyn_img.to_rgba8();
    let (w, h) = rotated.dimensions();
    let mut out = ImageFrame::new_rgba8(w, h, rotated.into_raw())?;
    out.icc_profile = frame.icc_profile.clone();
    out.color_space = frame.color_space;
    out.exif_orientation = 1;
    Ok(out)
}

/// Parse EXIF orientation (1..=8) from raw TIFF/EXIF bytes (e.g. an EXIF chunk starting with
/// `Exif\0\0` or directly with `II*\0` / `MM\0*`). Returns `1` if absent or unreadable.
pub fn parse_exif_orientation(exif_bytes: &[u8]) -> u8 {
    let trimmed = if exif_bytes.starts_with(b"Exif\0\0") {
        &exif_bytes[6..]
    } else {
        exif_bytes
    };
    Orientation::from_exif_chunk(trimmed)
        .map(|o| o.to_exif())
        .unwrap_or(1)
}

/// Decode an image file (JPEG, PNG, WebP, BMP, TIFF, and `.heic`/`.heif` on macOS) into a
/// canonical upright RGBA8 `ImageFrame` with preserved ICC profile and detected color space.
pub fn decode_image(path: &Path) -> Result<ImageFrame> {
    if !path.exists() {
        return Err(UpscalerError::Io(std::io::Error::new(
            std::io::ErrorKind::NotFound,
            format!("Image file not found: {}", path.display()),
        )));
    }

    if is_heic_path(path) {
        return decode_heic(path);
    }

    let bytes = std::fs::read(path)?;
    decode_image_from_bytes(&bytes)
}

/// Decode an image from in-memory bytes (JPEG, PNG, WebP, BMP, TIFF) into an upright RGBA8 `ImageFrame`.
pub fn decode_image_from_bytes(bytes: &[u8]) -> Result<ImageFrame> {
    let reader = ImageReader::new(Cursor::new(bytes))
        .with_guessed_format()
        .map_err(|e| UpscalerError::Decode(format!("Failed to detect image format: {e}")))?;

    let mut decoder = reader
        .into_decoder()
        .map_err(|e| UpscalerError::Decode(format!("Failed to initialize decoder: {e}")))?;

    // Extract ICC profile from PNG/JPEG/WebP/TIFF chunks via decoder
    let icc_profile = decoder
        .icc_profile()
        .ok()
        .flatten()
        .filter(|p| !p.is_empty())
        .or_else(|| extract_icc_fallback(bytes));

    let orientation = decoder.orientation().unwrap_or(Orientation::NoTransforms);

    let mut dyn_img = DynamicImage::from_decoder(decoder)
        .map_err(|e| UpscalerError::Decode(format!("Failed to decode image pixels: {e}")))?;

    if orientation != Orientation::NoTransforms {
        dyn_img.apply_orientation(orientation);
    }

    let rgba = dyn_img.to_rgba8();
    let (width, height) = rgba.dimensions();
    let color_space = detect_color_space(icc_profile.as_deref());

    let mut frame = ImageFrame::new_rgba8(width, height, rgba.into_raw())?
        .with_color_metadata(icc_profile, color_space);
    frame.exif_orientation = 1;
    Ok(frame)
}

/// Fallback ICC profile extraction directly from JPEG APP2 (`ICC_PROFILE\0`) or WebP `ICCP` chunks
/// in case a decoder does not surface them.
fn extract_icc_fallback(bytes: &[u8]) -> Option<Vec<u8>> {
    if bytes.starts_with(&[0xFF, 0xD8]) {
        return extract_jpeg_icc(bytes);
    }
    if bytes.len() >= 12 && &bytes[0..4] == b"RIFF" && &bytes[8..12] == b"WEBP" {
        return extract_webp_icc(bytes);
    }
    None
}

fn extract_jpeg_icc(bytes: &[u8]) -> Option<Vec<u8>> {
    const MAGIC: &[u8] = b"ICC_PROFILE\0";
    let mut chunks: Vec<(u8, &[u8])> = Vec::new();
    let mut total_count: Option<u8> = None;
    let mut i = 2usize;

    while i + 4 <= bytes.len() {
        if bytes[i] != 0xFF {
            break;
        }
        while i < bytes.len() && bytes[i] == 0xFF {
            i += 1;
        }
        if i >= bytes.len() {
            break;
        }
        let marker = bytes[i];
        i += 1;

        // Start of Scan or End of Image -> stop metadata scan
        if marker == 0xDA || marker == 0xD9 {
            break;
        }
        // Standalone markers without length
        if marker == 0x01 || (0xD0..=0xD7).contains(&marker) {
            continue;
        }
        if i + 2 > bytes.len() {
            break;
        }
        let seg_len = u16::from_be_bytes([bytes[i], bytes[i + 1]]) as usize;
        if seg_len < 2 || i + seg_len > bytes.len() {
            break;
        }
        let payload = &bytes[i + 2..i + seg_len];
        if marker == 0xE2 && payload.len() > MAGIC.len() + 2 && payload.starts_with(MAGIC) {
            let seq = payload[MAGIC.len()];
            let count = payload[MAGIC.len() + 1];
            if seq >= 1 && count >= 1 {
                total_count = Some(count);
                chunks.push((seq, &payload[MAGIC.len() + 2..]));
            }
        }
        i += seg_len;
    }

    let expected = total_count? as usize;
    if chunks.is_empty() || chunks.len() < expected {
        return None;
    }
    chunks.sort_by_key(|(seq, _)| *seq);
    let mut out = Vec::new();
    for (_, data) in chunks {
        out.extend_from_slice(data);
    }
    if out.is_empty() {
        None
    } else {
        Some(out)
    }
}

fn extract_webp_icc(bytes: &[u8]) -> Option<Vec<u8>> {
    let mut i = 12usize;
    while i + 8 <= bytes.len() {
        let fourcc = &bytes[i..i + 4];
        let chunk_size =
            u32::from_le_bytes([bytes[i + 4], bytes[i + 5], bytes[i + 6], bytes[i + 7]]) as usize;
        let data_start = i + 8;
        let data_end = data_start.checked_add(chunk_size)?;
        if data_end > bytes.len() {
            break;
        }
        if fourcc == b"ICCP" && chunk_size > 0 {
            return Some(bytes[data_start..data_end].to_vec());
        }
        // Chunks are padded to even byte length
        i = data_end + (chunk_size & 1);
    }
    None
}

/// Probe image dimensions and metadata without full pixel decoding when possible.
pub fn probe_image_metadata(path: &Path) -> Result<ImageMetadata> {
    if !path.exists() {
        return Err(UpscalerError::Io(std::io::Error::new(
            std::io::ErrorKind::NotFound,
            format!("Image file not found: {}", path.display()),
        )));
    }

    if is_heic_path(path) {
        return probe_heic_metadata(path);
    }

    let bytes = std::fs::read(path)?;
    let reader = ImageReader::new(Cursor::new(&bytes))
        .with_guessed_format()
        .map_err(|e| UpscalerError::Decode(format!("Failed to detect image format: {e}")))?;

    let format_name = reader
        .format()
        .map(|f| format!("{f:?}").to_ascii_lowercase())
        .unwrap_or_else(|| "unknown".to_string());

    let mut decoder = reader
        .into_decoder()
        .map_err(|e| UpscalerError::Decode(format!("Failed to read image header: {e}")))?;

    let (raw_w, raw_h) = decoder.dimensions();
    let has_alpha = decoder.color_type().has_alpha();
    let icc = decoder
        .icc_profile()
        .ok()
        .flatten()
        .filter(|p| !p.is_empty())
        .or_else(|| extract_icc_fallback(&bytes));
    let orientation = decoder.orientation().unwrap_or(Orientation::NoTransforms);
    let exif_orientation = orientation.to_exif();

    let (width, height) = match exif_orientation {
        5 | 6 | 7 | 8 => (raw_h, raw_w),
        _ => (raw_w, raw_h),
    };

    Ok(ImageMetadata {
        width,
        height,
        has_alpha,
        color_space: detect_color_space(icc.as_deref()),
        exif_orientation,
        format: format_name,
    })
}

/// Fast thumbnail generation helper for the sidebar queue.
/// Preserves aspect ratio so `max(width, height) <= max_dim`.
pub fn generate_thumbnail(frame: &ImageFrame, max_dim: u32) -> Result<ImageFrame> {
    let max_dim = max_dim.max(1);
    if frame.width <= max_dim && frame.height <= max_dim {
        return Ok(frame.clone());
    }

    let (thumb_w, thumb_h) = if frame.width >= frame.height {
        let ratio = frame.height as f64 / frame.width as f64;
        (max_dim, ((max_dim as f64) * ratio).round().max(1.0) as u32)
    } else {
        let ratio = frame.width as f64 / frame.height as f64;
        (((max_dim as f64) * ratio).round().max(1.0) as u32, max_dim)
    };

    let src = image::RgbaImage::from_raw(frame.width, frame.height, frame.data.clone())
        .ok_or_else(|| UpscalerError::Decode("Invalid RGBA8 buffer for thumbnail".into()))?;
    let resized = image::imageops::resize(&src, thumb_w, thumb_h, FilterType::Triangle);

    let mut out = ImageFrame::new_rgba8(thumb_w, thumb_h, resized.into_raw())?;
    out.icc_profile = frame.icc_profile.clone();
    out.color_space = frame.color_space;
    out.exif_orientation = 1;
    Ok(out)
}

/// Decode an image file and generate a thumbnail along with its metadata.
pub fn generate_thumbnail_from_path(
    path: &Path,
    max_dim: u32,
) -> Result<(ImageFrame, ImageMetadata)> {
    let frame = decode_image(path)?;
    let meta = ImageMetadata {
        width: frame.width,
        height: frame.height,
        has_alpha: frame.has_alpha,
        color_space: frame.color_space,
        exif_orientation: frame.exif_orientation,
        format: path
            .extension()
            .and_then(|e| e.to_str())
            .unwrap_or("unknown")
            .to_ascii_lowercase(),
    };
    let thumb = generate_thumbnail(&frame, max_dim)?;
    Ok((thumb, meta))
}

#[cfg(target_os = "macos")]
struct TempFileGuard(std::path::PathBuf);

#[cfg(target_os = "macos")]
impl Drop for TempFileGuard {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.0);
    }
}

/// Decode `.heic` / `.heif` on macOS via built-in `sips`, converting to a temporary PNG
/// (which preserves Display P3 ICC profile and applies orientation cleanly) and reading it back.
#[cfg(target_os = "macos")]
fn decode_heic(path: &Path) -> Result<ImageFrame> {
    let temp_png = std::env::temp_dir().join(format!("upscaler_heic_{}.png", uuid::Uuid::new_v4()));
    let _guard = TempFileGuard(temp_png.clone());

    let output = std::process::Command::new("sips")
        .args(["-s", "format", "png"])
        .arg(path)
        .arg("--out")
        .arg(&temp_png)
        .output()
        .map_err(|e| UpscalerError::Decode(format!("Failed to invoke macOS sips for HEIC: {e}")))?;

    if !output.status.success() {
        let stderr = String::from_utf8_lossy(&output.stderr);
        return Err(UpscalerError::Decode(format!(
            "macOS sips failed to decode HEIC '{}': {}",
            path.display(),
            stderr.trim()
        )));
    }

    let bytes = std::fs::read(&temp_png)?;
    decode_image_from_bytes(&bytes)
}

#[cfg(not(target_os = "macos"))]
fn decode_heic(path: &Path) -> Result<ImageFrame> {
    Err(UpscalerError::Decode(format!(
        "HEIC/HEIF decoding is only supported natively on macOS (file: {})",
        path.display()
    )))
}

#[cfg(target_os = "macos")]
fn probe_heic_metadata(path: &Path) -> Result<ImageMetadata> {
    let output = std::process::Command::new("sips")
        .args(["-g", "pixelWidth", "-g", "pixelHeight", "-g", "hasAlpha", "-g", "profile"])
        .arg(path)
        .output()
        .map_err(|e| UpscalerError::Decode(format!("Failed to invoke macOS sips: {e}")))?;

    if !output.status.success() {
        let frame = decode_heic(path)?;
        return Ok(ImageMetadata {
            width: frame.width,
            height: frame.height,
            has_alpha: frame.has_alpha,
            color_space: frame.color_space,
            exif_orientation: 1,
            format: "heic".into(),
        });
    }

    let stdout = String::from_utf8_lossy(&output.stdout);
    let mut width = 0u32;
    let mut height = 0u32;
    let mut has_alpha = false;
    let mut color_space = ColorSpace::Srgb;

    for line in stdout.lines() {
        let trimmed = line.trim();
        if let Some(val) = trimmed.strip_prefix("pixelWidth:") {
            width = val.trim().parse().unwrap_or(0);
        } else if let Some(val) = trimmed.strip_prefix("pixelHeight:") {
            height = val.trim().parse().unwrap_or(0);
        } else if let Some(val) = trimmed.strip_prefix("hasAlpha:") {
            has_alpha = val.trim().eq_ignore_ascii_case("yes");
        } else if let Some(val) = trimmed.strip_prefix("profile:") {
            let low = val.trim().to_ascii_lowercase();
            if low.contains("display p3") || low.contains("p3") {
                color_space = ColorSpace::DisplayP3;
            }
        }
    }

    if width == 0 || height == 0 {
        let frame = decode_heic(path)?;
        return Ok(ImageMetadata {
            width: frame.width,
            height: frame.height,
            has_alpha: frame.has_alpha,
            color_space: frame.color_space,
            exif_orientation: 1,
            format: "heic".into(),
        });
    }

    Ok(ImageMetadata {
        width,
        height,
        has_alpha,
        color_space,
        exif_orientation: 1,
        format: "heic".into(),
    })
}

#[cfg(not(target_os = "macos"))]
fn probe_heic_metadata(path: &Path) -> Result<ImageMetadata> {
    Err(UpscalerError::Decode(format!(
        "HEIC/HEIF probing is only supported natively on macOS (file: {})",
        path.display()
    )))
}
