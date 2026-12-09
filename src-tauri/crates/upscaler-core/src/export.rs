use std::collections::HashSet;
use std::fs::File;
use std::io::{BufWriter, Write};
use std::path::{Path, PathBuf};

use image::codecs::jpeg::JpegEncoder;
use image::codecs::png::{CompressionType, FilterType as PngFilterType, PngEncoder};
use image::codecs::webp::WebPEncoder;
use image::{ExtendedColorType, ImageEncoder};
use zip::write::SimpleFileOptions;
use zip::{CompressionMethod, ZipWriter};

use crate::config::{ExportConfig, ExportFormat};
use crate::error::{Result, UpscalerError};
use crate::frame::ImageFrame;

/// Canonical file extension for an `ExportFormat`.
pub fn export_extension(format: ExportFormat) -> &'static str {
    match format {
        ExportFormat::Png => "png",
        ExportFormat::Jpeg => "jpg",
        ExportFormat::Webp => "webp",
    }
}

/// Convert RGBA8 pixels to tightly packed RGB8.
/// If `composite_white` is true, semi-transparent pixels are blended onto a white background
/// (used for JPEG which has no alpha channel).
fn rgba8_to_rgb8(data: &[u8], composite_white: bool) -> Vec<u8> {
    let pixel_count = data.len() / 4;
    let mut rgb = Vec::with_capacity(pixel_count * 3);
    if composite_white {
        for px in data.chunks_exact(4) {
            let a = px[3] as u16;
            if a == 255 {
                rgb.push(px[0]);
                rgb.push(px[1]);
                rgb.push(px[2]);
            } else if a == 0 {
                rgb.push(255);
                rgb.push(255);
                rgb.push(255);
            } else {
                let inv_a = 255 - a;
                let r = ((px[0] as u16 * a + 255 * inv_a + 127) / 255) as u8;
                let g = ((px[1] as u16 * a + 255 * inv_a + 127) / 255) as u8;
                let b = ((px[2] as u16 * a + 255 * inv_a + 127) / 255) as u8;
                rgb.push(r);
                rgb.push(g);
                rgb.push(b);
            }
        }
    } else {
        for px in data.chunks_exact(4) {
            rgb.push(px[0]);
            rgb.push(px[1]);
            rgb.push(px[2]);
        }
    }
    rgb
}

/// Encode an `ImageFrame` into PNG, JPEG (configurable quality 1..=100), or WebP bytes,
/// embedding the preserved ICC profile whenever `config.preserve_icc` is true.
pub fn encode_frame_to_bytes(frame: &ImageFrame, config: &ExportConfig) -> Result<Vec<u8>> {
    let mut out = Vec::with_capacity(frame.byte_len() / 2);

    match config.format {
        ExportFormat::Png => {
            let mut encoder = PngEncoder::new_with_quality(
                &mut out,
                CompressionType::Fast,
                PngFilterType::Adaptive,
            );
            if config.preserve_icc {
                if let Some(ref icc) = frame.icc_profile {
                    if !icc.is_empty() {
                        if let Err(e) = encoder.set_icc_profile(icc.clone()) {
                            tracing::warn!("Failed to embed ICC profile into PNG: {e}");
                        }
                    }
                }
            }
            if frame.has_alpha {
                encoder
                    .write_image(
                        &frame.data,
                        frame.width,
                        frame.height,
                        ExtendedColorType::Rgba8,
                    )
                    .map_err(|e| UpscalerError::Encode(format!("PNG encode failed: {e}")))?;
            } else {
                let rgb = rgba8_to_rgb8(&frame.data, false);
                encoder
                    .write_image(&rgb, frame.width, frame.height, ExtendedColorType::Rgb8)
                    .map_err(|e| UpscalerError::Encode(format!("PNG encode failed: {e}")))?;
            }
        }
        ExportFormat::Jpeg => {
            let quality = config.jpeg_quality.clamp(1, 100);
            let mut encoder = JpegEncoder::new_with_quality(&mut out, quality);
            if config.preserve_icc {
                if let Some(ref icc) = frame.icc_profile {
                    if !icc.is_empty() {
                        if let Err(e) = encoder.set_icc_profile(icc.clone()) {
                            tracing::warn!("Failed to embed ICC profile into JPEG: {e}");
                        }
                    }
                }
            }
            let rgb = rgba8_to_rgb8(&frame.data, frame.has_alpha);
            encoder
                .write_image(&rgb, frame.width, frame.height, ExtendedColorType::Rgb8)
                .map_err(|e| UpscalerError::Encode(format!("JPEG encode failed: {e}")))?;
        }
        ExportFormat::Webp => {
            let mut encoder = WebPEncoder::new_lossless(&mut out);
            if config.preserve_icc {
                if let Some(ref icc) = frame.icc_profile {
                    if !icc.is_empty() {
                        if let Err(e) = encoder.set_icc_profile(icc.clone()) {
                            tracing::warn!("Failed to embed ICC profile into WebP: {e}");
                        }
                    }
                }
            }
            if frame.has_alpha {
                encoder
                    .write_image(
                        &frame.data,
                        frame.width,
                        frame.height,
                        ExtendedColorType::Rgba8,
                    )
                    .map_err(|e| UpscalerError::Encode(format!("WebP encode failed: {e}")))?;
            } else {
                let rgb = rgba8_to_rgb8(&frame.data, false);
                encoder
                    .write_image(&rgb, frame.width, frame.height, ExtendedColorType::Rgb8)
                    .map_err(|e| UpscalerError::Encode(format!("WebP encode failed: {e}")))?;
            }
        }
    }

    Ok(out)
}

/// Encode and write a single `ImageFrame` to disk, returning the number of bytes written.
pub fn export_frame_to_file(
    frame: &ImageFrame,
    output_path: &Path,
    config: &ExportConfig,
) -> Result<u64> {
    if let Some(parent) = output_path.parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent)?;
        }
    }
    let bytes = encode_frame_to_bytes(frame, config)?;
    let file = File::create(output_path)?;
    let mut writer = BufWriter::with_capacity(256 * 1024, file);
    writer.write_all(&bytes)?;
    writer.flush()?;
    Ok(bytes.len() as u64)
}

/// Summary returned when a `StreamingZipExporter` finishes writing the archive.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ZipExportSummary {
    pub path: PathBuf,
    pub entries_written: usize,
    pub total_bytes_written: u64,
}

/// Streaming ZIP archive exporter wrapping `zip::ZipWriter<BufWriter<File>>`.
///
/// Writes each completed image frame directly into the archive on disk without
/// accumulating frames in RAM (critical for 100+ photo batches on 16 GB unified memory).
pub struct StreamingZipExporter {
    path: PathBuf,
    writer: ZipWriter<BufWriter<File>>,
    compression: CompressionMethod,
    used_names: HashSet<String>,
    entries_written: usize,
    total_bytes_written: u64,
}

impl StreamingZipExporter {
    /// Create a new streaming ZIP archive on disk.
    /// Uses `CompressionMethod::Stored` by default since PNG/JPEG/WebP are already compressed,
    /// avoiding redundant CPU heat on passive-cooled laptops.
    pub fn create(zip_path: &Path) -> Result<Self> {
        Self::create_with_compression(zip_path, CompressionMethod::Stored)
    }

    /// Create a new streaming ZIP archive with an explicit `CompressionMethod`.
    pub fn create_with_compression(
        zip_path: &Path,
        compression: CompressionMethod,
    ) -> Result<Self> {
        if let Some(parent) = zip_path.parent() {
            if !parent.as_os_str().is_empty() {
                std::fs::create_dir_all(parent)?;
            }
        }
        let file = File::create(zip_path)?;
        let buf = BufWriter::with_capacity(512 * 1024, file);
        let writer = ZipWriter::new(buf);
        Ok(Self {
            path: zip_path.to_path_buf(),
            writer,
            compression,
            used_names: HashSet::new(),
            entries_written: 0,
            total_bytes_written: 0,
        })
    }

    /// Deduplicate an archive entry name so colliding basenames never overwrite each other.
    fn unique_entry_name(&mut self, desired: &str) -> String {
        let sanitized = desired
            .trim_start_matches(['/', '\\'])
            .replace('\\', "/");
        let base = if sanitized.is_empty() {
            "image.png".to_string()
        } else {
            sanitized
        };

        if self.used_names.insert(base.clone()) {
            return base;
        }

        let (stem, ext) = match base.rsplit_once('.') {
            Some((s, e)) => (s.to_string(), format!(".{e}")),
            None => (base, String::new()),
        };

        let mut counter = 2usize;
        loop {
            let candidate = format!("{stem}_{counter}{ext}");
            if self.used_names.insert(candidate.clone()) {
                return candidate;
            }
            counter += 1;
        }
    }

    /// Encode a single `ImageFrame` and stream it directly into the ZIP archive on disk.
    pub fn write_frame(
        &mut self,
        entry_name: &str,
        frame: &ImageFrame,
        config: &ExportConfig,
    ) -> Result<u64> {
        let encoded = encode_frame_to_bytes(frame, config)?;
        self.write_encoded_entry(entry_name, &encoded)
    }

    /// Stream pre-encoded image bytes directly into the ZIP archive on disk.
    pub fn write_encoded_entry(&mut self, entry_name: &str, encoded_bytes: &[u8]) -> Result<u64> {
        let unique = self.unique_entry_name(entry_name);
        let options = SimpleFileOptions::default().compression_method(self.compression);
        self.writer
            .start_file(&unique, options)
            .map_err(|e| UpscalerError::Encode(format!("ZIP start_file failed for {unique}: {e}")))?;
        self.writer.write_all(encoded_bytes)?;
        self.entries_written += 1;
        let len = encoded_bytes.len() as u64;
        self.total_bytes_written += len;
        Ok(len)
    }

    pub fn entries_written(&self) -> usize {
        self.entries_written
    }

    pub fn total_bytes_written(&self) -> u64 {
        self.total_bytes_written
    }

    /// Finalize the ZIP central directory and flush all buffered bytes to disk.
    pub fn finish(self) -> Result<ZipExportSummary> {
        let mut buf_writer = self
            .writer
            .finish()
            .map_err(|e| UpscalerError::Encode(format!("ZIP finish failed: {e}")))?;
        buf_writer.flush()?;
        Ok(ZipExportSummary {
            path: self.path,
            entries_written: self.entries_written,
            total_bytes_written: self.total_bytes_written,
        })
    }
}
