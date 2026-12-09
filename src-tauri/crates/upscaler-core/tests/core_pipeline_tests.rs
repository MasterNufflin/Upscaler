use std::fs::File;
use std::io::Read;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::Arc;

use parking_lot::Mutex;
use upscaler_core::*;

fn make_temp_dir(label: &str) -> std::path::PathBuf {
    let dir = std::env::temp_dir().join(format!("upscaler_core_test_{label}_{}", uuid::Uuid::new_v4()));
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

/// Build a minimal valid ICC profile header + `desc` ASCII tag containing `description`.
fn make_synthetic_icc(description: &str) -> Vec<u8> {
    let desc_bytes = description.as_bytes();
    let tag_data_len = 12 + desc_bytes.len() + 1;
    let total_len = 128 + 4 + 12 + tag_data_len;
    let mut icc = vec![0u8; total_len];

    // Profile size
    icc[0..4].copy_from_slice(&(total_len as u32).to_be_bytes());
    // Profile signature 'acsp' at offset 36
    icc[36..40].copy_from_slice(b"acsp");
    // Tag count = 1 at offset 128
    icc[128..132].copy_from_slice(&1u32.to_be_bytes());
    // Tag 0: 'desc', offset = 144, size = tag_data_len
    icc[132..136].copy_from_slice(b"desc");
    icc[136..140].copy_from_slice(&144u32.to_be_bytes());
    icc[140..144].copy_from_slice(&(tag_data_len as u32).to_be_bytes());
    // Tag data: 'desc', reserved(4), count(4), ASCII string + NUL
    icc[144..148].copy_from_slice(b"desc");
    icc[152..156].copy_from_slice(&((desc_bytes.len() + 1) as u32).to_be_bytes());
    icc[156..156 + desc_bytes.len()].copy_from_slice(desc_bytes);
    icc
}

fn make_gradient_frame(width: u32, height: u32) -> ImageFrame {
    let mut data = Vec::with_capacity((width * height * 4) as usize);
    for y in 0..height {
        for x in 0..width {
            let r = ((x as f32 / (width.saturating_sub(1).max(1) as f32)) * 255.0).round() as u8;
            let g = ((y as f32 / (height.saturating_sub(1).max(1) as f32)) * 255.0).round() as u8;
            let b = (((x + y) as f32 / ((width + height).saturating_sub(2).max(1) as f32)) * 255.0)
                .round() as u8;
            data.extend_from_slice(&[r, g, b, 255]);
        }
    }
    ImageFrame::new_rgba8(width, height, data).unwrap()
}

// ---------------------------------------------------------------------------
// 1. Alpha Unbleed & Roundtrip Tests
// ---------------------------------------------------------------------------

#[test]
fn test_alpha_unbleed_eliminates_black_halos_and_roundtrips() {
    // 16x16 image: transparent black background [0,0,0,0], bright orange 6x6 square in center [240, 120, 40, 255].
    let w = 16u32;
    let h = 16u32;
    let mut data = vec![0u8; (w * h * 4) as usize];
    for y in 5..11 {
        for x in 5..11 {
            let off = ((y * w + x) * 4) as usize;
            data[off] = 240;
            data[off + 1] = 120;
            data[off + 2] = 40;
            data[off + 3] = 255;
        }
    }
    // Add one semi-transparent edge pixel
    let semi_off = ((5 * w + 4) * 4) as usize;
    data[semi_off] = 240;
    data[semi_off + 1] = 120;
    data[semi_off + 2] = 40;
    data[semi_off + 3] = 128;

    let icc = make_synthetic_icc("Display P3");
    let frame = ImageFrame::new_rgba8(w, h, data)
        .unwrap()
        .with_color_metadata(Some(icc.clone()), ColorSpace::DisplayP3);
    assert!(frame.has_alpha);

    let split = split_rgb_alpha(&frame).unwrap();
    assert!(!split.rgb_frame.has_alpha);
    let alpha = split.alpha_plane.as_ref().expect("alpha plane must exist");
    assert_eq!(alpha.len(), (w * h) as usize);

    // Every single pixel in the dilated rgb_frame must now carry the orange edge color (no black halo!).
    for px in split.rgb_frame.data.chunks_exact(4) {
        assert_eq!(px[0], 240, "R channel should be dilated to 240");
        assert_eq!(px[1], 120, "G channel should be dilated to 120");
        assert_eq!(px[2], 40, "B channel should be dilated to 40");
        assert_eq!(px[3], 255, "Dilated RGB frame must be fully opaque");
    }

    // Recombine at 1x -> exact alpha roundtrip and metadata preservation.
    let merged = merge_rgb_alpha(&split.rgb_frame, alpha).unwrap();
    assert!(merged.has_alpha);
    assert_eq!(merged.color_space, ColorSpace::DisplayP3);
    assert_eq!(merged.icc_profile.as_deref(), Some(icc.as_slice()));
    for idx in 0..(w * h) as usize {
        assert_eq!(merged.data[idx * 4 + 3], frame.data[idx * 4 + 3]);
    }

    // Upscale alpha 2x and merge with 2x RGB frame
    let up_alpha = upscale_alpha_plane(alpha, w, h, w * 2, h * 2).unwrap();
    assert_eq!(up_alpha.len(), (w * 2 * h * 2) as usize);
    let rgb_2x = ImageFrame::new_rgba8(
        w * 2,
        h * 2,
        vec![240, 120, 40, 255].repeat((w * 2 * h * 2) as usize),
    )
    .unwrap();
    let merged_2x = merge_rgb_alpha(&rgb_2x, &up_alpha).unwrap();
    assert!(merged_2x.has_alpha);
    assert_eq!(merged_2x.width, w * 2);
    assert_eq!(merged_2x.height, h * 2);
}

#[test]
fn test_alpha_opaque_fast_path() {
    let frame = make_gradient_frame(32, 24);
    assert!(!frame.has_alpha);
    let split = split_rgb_alpha(&frame).unwrap();
    assert!(split.alpha_plane.is_none());
    assert_eq!(split.rgb_frame.data, frame.data);
}

// ---------------------------------------------------------------------------
// 2. Zero-Seam 2D Hann / Raised-Cosine Tiling Tests
// ---------------------------------------------------------------------------

#[test]
fn test_hann_tiling_zero_seam_reconstruction_1x_and_2x() {
    // Non-multiple dimensions force multiple tiles + overlap + right/bottom mirror padding.
    let w = 173u32;
    let h = 139u32;
    let src = make_gradient_frame(w, h);

    // 1x reconstruction test: tile_size = 64, overlap = 16
    let grid = TileGrid::new(w, h, 64, 16, 1).unwrap();
    assert!(grid.cols >= 3 && grid.rows >= 3);

    let mut accum = TileAccumulator::from_grid(&grid, None, ColorSpace::Srgb).unwrap();
    for tile in grid.tiles() {
        let extracted = extract_tile_padded(&src, tile).unwrap();
        assert_eq!(extracted.width, 64);
        assert_eq!(extracted.height, 64);
        accum.add_tile(tile, &extracted).unwrap();
    }

    // Verify exact partition of unity: every output pixel's weight sum == 1.0 within float eps.
    for (idx, &ws) in accum.weight_sums().iter().enumerate() {
        assert!(
            (ws - 1.0).abs() < 1e-5,
            "Weight sum at pixel {idx} was {ws}, expected 1.0"
        );
    }

    let reconstructed = accum.finalize().unwrap();
    assert_eq!(reconstructed.width, w);
    assert_eq!(reconstructed.height, h);

    let mut max_err = 0u8;
    for (&a, &b) in src.data.iter().zip(reconstructed.data.iter()) {
        let diff = a.abs_diff(b);
        if diff > max_err {
            max_err = diff;
        }
    }
    assert!(
        max_err <= 1,
        "Expected zero-seam reconstruction with max error <= 1, got {max_err}"
    );

    // 4x upscaled smooth gradient test with standard 256/32 tile parameters on 300x260 image.
    let src4 = make_gradient_frame(300, 260);
    let grid4 = TileGrid::new(300, 260, 256, 32, 4).unwrap();
    assert_eq!(grid4.out_width, 1200);
    assert_eq!(grid4.out_height, 1040);
    assert_eq!(grid4.cols, 2);
    assert_eq!(grid4.rows, 2);

    // Exact ground-truth 4x nearest/bilinear-free gradient tile generator
    let mut accum4 = TileAccumulator::from_grid(&grid4, None, ColorSpace::DisplayP3).unwrap();
    for tile in grid4.tiles() {
        let extracted = extract_tile_padded(&src4, tile).unwrap();
        // Simple 4x pixel replication upscaler (deterministic, no edge artifacts on smooth gradient)
        let mut up_data = vec![0u8; (tile.dst_width * tile.dst_height * 4) as usize];
        for y in 0..tile.dst_height {
            let sy = y / 4;
            for x in 0..tile.dst_width {
                let sx = x / 4;
                let src_off = ((sy * tile.src_width + sx) * 4) as usize;
                let dst_off = ((y * tile.dst_width + x) * 4) as usize;
                up_data[dst_off..dst_off + 4]
                    .copy_from_slice(&extracted.data[src_off..src_off + 4]);
            }
        }
        let up_tile = ImageFrame::new_rgba8(tile.dst_width, tile.dst_height, up_data).unwrap();
        accum4.add_tile(tile, &up_tile).unwrap();
    }

    for &ws in accum4.weight_sums() {
        assert!((ws - 1.0).abs() < 1e-5);
    }

    let out4 = accum4.finalize().unwrap();
    assert_eq!(out4.color_space, ColorSpace::DisplayP3);
    assert_eq!(out4.width, 1200);
    assert_eq!(out4.height, 1040);

    // Verify zero error vs exact 4x replicated source across every tile seam & 4-way corner!
    let mut max_err_4x = 0u8;
    for y in 0..1040u32 {
        let sy = y / 4;
        for x in 0..1200u32 {
            let sx = x / 4;
            let src_off = ((sy * 300 + sx) * 4) as usize;
            let dst_off = ((y * 1200 + x) * 4) as usize;
            for c in 0..4 {
                let diff = src4.data[src_off + c].abs_diff(out4.data[dst_off + c]);
                if diff > max_err_4x {
                    max_err_4x = diff;
                }
            }
        }
    }
    assert!(
        max_err_4x <= 1,
        "4x Hann tiling max error should be <= 1, got {max_err_4x}"
    );
}

#[test]
fn test_mirror_padding_reflection() {
    assert_eq!(reflect_index(-2, 4), 1);
    assert_eq!(reflect_index(-1, 4), 0);
    assert_eq!(reflect_index(0, 4), 0);
    assert_eq!(reflect_index(3, 4), 3);
    assert_eq!(reflect_index(4, 4), 3);
    assert_eq!(reflect_index(5, 4), 2);
    assert_eq!(reflect_index(0, 1), 0);
    assert_eq!(reflect_index(-5, 1), 0);
    assert_eq!(reflect_index(5, 1), 0);
}

// ---------------------------------------------------------------------------
// 3. IO: Decode, EXIF Orientation, ICC Profile, Thumbnails, HEIC (macOS)
// ---------------------------------------------------------------------------

#[test]
fn test_icc_display_p3_vs_srgb_detection_and_roundtrip() {
    let p3_icc = make_synthetic_icc("Apple Display P3");
    let srgb_icc = make_synthetic_icc("sRGB IEC61966-2.1");

    assert_eq!(detect_color_space(Some(&p3_icc)), ColorSpace::DisplayP3);
    assert_eq!(detect_color_space(Some(&srgb_icc)), ColorSpace::Srgb);
    assert_eq!(detect_color_space(None), ColorSpace::Srgb);

    // PNG roundtrip with embedded Display P3 ICC profile
    let frame = make_gradient_frame(40, 30)
        .with_color_metadata(Some(p3_icc.clone()), ColorSpace::DisplayP3);
    let png_bytes = encode_frame_to_bytes(
        &frame,
        &ExportConfig {
            format: ExportFormat::Png,
            preserve_icc: true,
            ..Default::default()
        },
    )
    .unwrap();
    let decoded = decode_image_from_bytes(&png_bytes).unwrap();
    assert_eq!(decoded.width, 40);
    assert_eq!(decoded.height, 30);
    assert_eq!(decoded.color_space, ColorSpace::DisplayP3);
    assert_eq!(decoded.icc_profile.as_deref(), Some(p3_icc.as_slice()));
    assert_eq!(decoded.data, frame.data);

    // JPEG roundtrip with ICC preserved
    let jpg_bytes = encode_frame_to_bytes(
        &frame,
        &ExportConfig {
            format: ExportFormat::Jpeg,
            jpeg_quality: 95,
            preserve_icc: true,
            ..Default::default()
        },
    )
    .unwrap();
    let decoded_jpg = decode_image_from_bytes(&jpg_bytes).unwrap();
    assert_eq!(decoded_jpg.width, 40);
    assert_eq!(decoded_jpg.height, 30);
    assert_eq!(decoded_jpg.color_space, ColorSpace::DisplayP3);
    assert_eq!(decoded_jpg.icc_profile.as_deref(), Some(p3_icc.as_slice()));

    // WebP lossless roundtrip with ICC preserved
    let webp_bytes = encode_frame_to_bytes(
        &frame,
        &ExportConfig {
            format: ExportFormat::Webp,
            preserve_icc: true,
            ..Default::default()
        },
    )
    .unwrap();
    let decoded_webp = decode_image_from_bytes(&webp_bytes).unwrap();
    assert_eq!(decoded_webp.width, 40);
    assert_eq!(decoded_webp.height, 30);
    assert_eq!(decoded_webp.color_space, ColorSpace::DisplayP3);
    assert_eq!(decoded_webp.data, frame.data);
}

#[test]
fn test_exif_orientations_1_through_8_and_thumbnail() {
    // 3x2 asymmetric frame with unique RGB per pixel
    let pixels = vec![
        10, 0, 0, 255,   20, 0, 0, 255,   30, 0, 0, 255,
        40, 0, 0, 255,   50, 0, 0, 255,   60, 0, 0, 255,
    ];
    let frame = ImageFrame::new_rgba8(3, 2, pixels).unwrap();

    for orient in 1u8..=8 {
        let rotated = apply_exif_orientation(&frame, orient).unwrap();
        assert_eq!(rotated.exif_orientation, 1);
        match orient {
            1 | 2 | 3 | 4 => assert_eq!((rotated.width, rotated.height), (3, 2)),
            5 | 6 | 7 | 8 => assert_eq!((rotated.width, rotated.height), (2, 3)),
            _ => unreachable!(),
        }
    }

    // Rotate 90 CW (orientation 6): top-left of output should be bottom-left of input (40)
    let rot90 = apply_exif_orientation(&frame, 6).unwrap();
    assert_eq!(rot90.data[0], 40);
    // Rotate 180 (orientation 3): top-left of output should be bottom-right of input (60)
    let rot180 = apply_exif_orientation(&frame, 3).unwrap();
    assert_eq!(rot180.data[0], 60);

    // Thumbnail test
    let big = make_gradient_frame(200, 100);
    let thumb = generate_thumbnail(&big, 64).unwrap();
    assert_eq!(thumb.width, 64);
    assert_eq!(thumb.height, 32);
}

#[cfg(target_os = "macos")]
#[test]
fn test_macos_heic_decode_via_sips() {
    let dir = make_temp_dir("heic");
    let png_path = dir.join("sample.png");
    let heic_path = dir.join("sample.heic");

    let frame = make_gradient_frame(64, 48);
    export_frame_to_file(&frame, &png_path, &ExportConfig::default()).unwrap();

    let status = std::process::Command::new("sips")
        .args(["-s", "format", "heic"])
        .arg(&png_path)
        .arg("--out")
        .arg(&heic_path)
        .status()
        .expect("sips should be available on macOS");
    assert!(status.success(), "sips conversion to HEIC failed");

    let meta = probe_image_metadata(&heic_path).unwrap();
    assert_eq!(meta.width, 64);
    assert_eq!(meta.height, 48);
    assert_eq!(meta.format, "heic");

    let decoded = decode_image(&heic_path).unwrap();
    assert_eq!(decoded.width, 64);
    assert_eq!(decoded.height, 48);

    let _ = std::fs::remove_dir_all(&dir);
}

// ---------------------------------------------------------------------------
// 4. Streaming ZIP Export Roundtrip Tests
// ---------------------------------------------------------------------------

#[test]
fn test_streaming_zip_export_roundtrip() {
    let dir = make_temp_dir("zip");
    let zip_path = dir.join("batch_export.zip");

    let f1 = make_gradient_frame(32, 24);
    let f2 = make_gradient_frame(48, 36);

    let mut exporter = StreamingZipExporter::create(&zip_path).unwrap();
    exporter
        .write_frame("photo.png", &f1, &ExportConfig::default())
        .unwrap();
    // Duplicate filename tests automatic deduplication -> photo_2.png
    exporter
        .write_frame("photo.png", &f2, &ExportConfig::default())
        .unwrap();
    exporter
        .write_frame(
            "compressed.jpg",
            &f1,
            &ExportConfig {
                format: ExportFormat::Jpeg,
                jpeg_quality: 90,
                ..Default::default()
            },
        )
        .unwrap();

    let summary = exporter.finish().unwrap();
    assert_eq!(summary.entries_written, 3);
    assert!(summary.total_bytes_written > 0);

    // Read back with zip::ZipArchive and verify all 3 entries decode cleanly!
    let file = File::open(&zip_path).unwrap();
    let mut archive = zip::ZipArchive::new(file).unwrap();
    assert_eq!(archive.len(), 3);

    let mut names = Vec::new();
    for i in 0..archive.len() {
        let mut entry = archive.by_index(i).unwrap();
        names.push(entry.name().to_string());
        let mut buf = Vec::new();
        entry.read_to_end(&mut buf).unwrap();
        let decoded = decode_image_from_bytes(&buf).unwrap();
        if entry.name() == "photo_2.png" {
            assert_eq!((decoded.width, decoded.height), (48, 36));
        } else {
            assert_eq!((decoded.width, decoded.height), (32, 24));
        }
    }
    assert!(names.contains(&"photo.png".to_string()));
    assert!(names.contains(&"photo_2.png".to_string()));
    assert!(names.contains(&"compressed.jpg".to_string()));

    let _ = std::fs::remove_dir_all(&dir);
}

// ---------------------------------------------------------------------------
// 5. 3-Stage Async Bounded-Channel Batch Pipeline Tests
// ---------------------------------------------------------------------------

struct Mock2xUpscaler {
    calls: AtomicUsize,
}

impl UpscaleEngine for Mock2xUpscaler {
    fn name(&self) -> &str {
        "Mock2x"
    }

    fn process(
        &self,
        frame: &ImageFrame,
        config: &PipelineConfig,
        progress_cb: Option<ProgressCallback<'_>>,
    ) -> Result<ImageFrame> {
        self.calls.fetch_add(1, Ordering::Relaxed);
        if let Some(cb) = progress_cb {
            cb(0.5, "Halfway");
        }
        let (dst_w, dst_h) = config.scale.target_dimensions(frame.width, frame.height);
        let src = image::RgbaImage::from_raw(frame.width, frame.height, frame.data.clone()).unwrap();
        let resized =
            image::imageops::resize(&src, dst_w, dst_h, image::imageops::FilterType::Nearest);
        let mut out = ImageFrame::new_rgba8(dst_w, dst_h, resized.into_raw())?;
        out.icc_profile = frame.icc_profile.clone();
        out.color_space = frame.color_space;
        if let Some(cb) = progress_cb {
            cb(1.0, "Done");
        }
        Ok(out)
    }
}

#[tokio::test]
async fn test_three_stage_batch_pipeline_zip_and_folder_and_eco_mode() {
    // Verify Eco-mode thread cap formula for MacBook Air M4 (10 cores -> 5 threads) and small CPUs.
    assert_eq!(encode_thread_count_for_cores(10, true), 5);
    assert_eq!(encode_thread_count_for_cores(8, true), 4);
    assert_eq!(encode_thread_count_for_cores(2, true), 2);
    assert_eq!(encode_thread_count_for_cores(10, false), 10);

    let dir = make_temp_dir("batch");
    let in_dir = dir.join("in");
    let out_dir = dir.join("out");
    let zip_path = dir.join("out_batch.zip");
    std::fs::create_dir_all(&in_dir).unwrap();

    // Write 5 synthetic source images (including one with transparency!)
    let mut items = Vec::new();
    for i in 0..5u32 {
        let mut frame = make_gradient_frame(32 + i * 4, 24 + i * 4);
        if i == 2 {
            // Make top-left corner transparent
            frame.data[3] = 0;
            frame.has_alpha = true;
        }
        let p = in_dir.join(format!("img_{i}.png"));
        export_frame_to_file(&frame, &p, &ExportConfig::default()).unwrap();
        items.push(BatchInputItem::new(format!("item-{i}"), p));
    }

    let engine = Arc::new(Mock2xUpscaler {
        calls: AtomicUsize::new(0),
    });
    let pipeline = BatchPipeline::new(engine.clone());

    let mut cfg = PipelineConfig::default();
    cfg.scale = ScaleMode::Factor { factor: 2.0 };
    cfg.eco_mode = true;

    let export_cfg = ExportConfig {
        format: ExportFormat::Png,
        preserve_icc: true,
        eco_mode: true,
        ..Default::default()
    };

    let events = Arc::new(Mutex::new(Vec::<ProgressEvent>::new()));
    let events_sink = events.clone();
    let sink: BatchProgressSink = Arc::new(move |ev| {
        events_sink.lock().push(ev);
    });

    // Run targeting Folder
    let cancel = Arc::new(AtomicBool::new(false));
    let summary = pipeline
        .run(
            "job-folder".into(),
            items.clone(),
            cfg.clone(),
            export_cfg.clone(),
            BatchOutputTarget::Folder(out_dir.clone()),
            cancel.clone(),
            Some(sink.clone()),
        )
        .await
        .unwrap();

    assert!(!summary.cancelled);
    assert_eq!(summary.completed.len(), 5);
    assert!(summary.failed.is_empty());
    assert_eq!(engine.calls.load(Ordering::Relaxed), 5);
    assert!(summary.total_bytes_written > 0);

    // Verify upscaled files on disk have exact 2x dimensions and preserved alpha on img_2
    let decoded_2 = decode_image(&out_dir.join("img_2_upscaled.png")).unwrap();
    assert_eq!((decoded_2.width, decoded_2.height), (80, 64));
    assert!(decoded_2.has_alpha);

    // Verify progress events were emitted including Completed stage
    let evs = events.lock();
    let completed_events = evs
        .iter()
        .filter(|e| e.stage == ProgressStage::Completed)
        .count();
    assert_eq!(completed_events, 5);
    drop(evs);

    // Run targeting Streaming ZIP
    let zip_summary = pipeline
        .run(
            "job-zip".into(),
            items.clone(),
            cfg.clone(),
            export_cfg.clone(),
            BatchOutputTarget::Zip(zip_path.clone()),
            Arc::new(AtomicBool::new(false)),
            None,
        )
        .await
        .unwrap();
    assert_eq!(zip_summary.completed.len(), 5);
    assert!(zip_summary.failed.is_empty());

    let zfile = File::open(&zip_path).unwrap();
    let archive = zip::ZipArchive::new(zfile).unwrap();
    assert_eq!(archive.len(), 5);

    // Test cancellation
    let pre_cancelled = Arc::new(AtomicBool::new(true));
    let cancel_summary = pipeline
        .run(
            "job-cancel".into(),
            items,
            cfg,
            export_cfg,
            BatchOutputTarget::Folder(dir.join("out_cancel")),
            pre_cancelled,
            None,
        )
        .await
        .unwrap();
    assert!(cancel_summary.cancelled);
    assert!(cancel_summary.completed.is_empty());

    let _ = std::fs::remove_dir_all(&dir);
}
