use std::collections::HashMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;

use tauri::http::{header, Method, StatusCode};
use upscaler_app_lib::{
    handle_preview_protocol_request, AiRawCacheKey, AppState,
};
use upscaler_core::{
    built_in_presets, decode_image, decode_image_from_bytes, export_frame_to_file,
    BatchOutputTarget, BatchProgressSink, ClaheConfig, ExportConfig, ExportFormat, ImageFrame,
    MathAlgorithm, MathConfig, PipelineConfig, ProcessingTier, ProgressStage, RoiRect, ScaleMode,
    SharpenConfig, SharpenMode,
};
use upscaler_models::ModelRegistry;

/// RAII temporary directory guard that cleans up after each integration test.
struct TempDirGuard(PathBuf);

impl TempDirGuard {
    fn new(prefix: &str) -> Self {
        let dir = std::env::temp_dir().join(format!("{prefix}_{}", uuid::Uuid::new_v4()));
        fs::create_dir_all(&dir).expect("create temp test dir");
        Self(dir)
    }

    fn path(&self) -> &Path {
        &self.0
    }
}

impl Drop for TempDirGuard {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

/// Generate a rich synthetic RGBA8 test frame (gradient + high-frequency edge pattern + optional alpha).
fn make_synthetic_frame(width: u32, height: u32, with_alpha: bool, seed: u8) -> ImageFrame {
    let mut data = Vec::with_capacity((width as usize) * (height as usize) * 4);
    for y in 0..height {
        for x in 0..width {
            let nx = (x * 255) / width.max(1);
            let ny = (y * 255) / height.max(1);
            let checker = if ((x / 4) + (y / 4)) % 2 == 0 { 24 } else { 0 };
            let r = ((nx + u32::from(seed) * 17 + checker) % 256) as u8;
            let g = ((ny + u32::from(seed) * 31 + checker) % 256) as u8;
            let b = (((nx ^ ny) + u32::from(seed) * 7) % 256) as u8;
            let a = if with_alpha && x < width / 4 && y < height / 4 {
                0u8
            } else if with_alpha && x < width / 2 && y < height / 2 {
                128u8
            } else {
                255u8
            };
            data.extend_from_slice(&[r, g, b, a]);
        }
    }
    ImageFrame::new_rgba8(width, height, data).expect("valid RGBA8 synthetic frame")
}

/// Percent-encode `:` just like `encodeURIComponent` in `src/lib/ipc.ts`.
fn encode_preview_uri_path(key: &str) -> String {
    format!("/{}", key.replace(':', "%3A"))
}

/// Minimal pure-Rust ZIP reader for stored (uncompressed) entries produced by `StreamingZipExporter`.
/// Parses local file headers (`PK\x03\x04`) and verifies every entry's raw bytes cleanly without
/// requiring `zip` as a direct dependency of `upscaler-app`.
fn read_stored_zip_entries(zip_path: &Path) -> HashMap<String, Vec<u8>> {
    let bytes = fs::read(zip_path).expect("read ZIP file");
    assert!(bytes.len() >= 22, "ZIP file too small");

    // Locate End of Central Directory record (PK\x05\x06) to read exact entry list via Central Directory.
    let mut eocd_pos = None;
    for i in (0..=bytes.len().saturating_sub(22)).rev() {
        if &bytes[i..i + 4] == b"PK\x05\x06" {
            eocd_pos = Some(i);
            break;
        }
    }
    let eocd = eocd_pos.expect("ZIP EOCD signature not found");
    let total_entries = u16::from_le_bytes([bytes[eocd + 10], bytes[eocd + 11]]) as usize;
    let cd_offset = u32::from_le_bytes([
        bytes[eocd + 16],
        bytes[eocd + 17],
        bytes[eocd + 18],
        bytes[eocd + 19],
    ]) as usize;

    let mut entries = HashMap::with_capacity(total_entries);
    let mut pos = cd_offset;
    for _ in 0..total_entries {
        assert_eq!(&bytes[pos..pos + 4], b"PK\x01\x02", "expected CD header");
        let compression = u16::from_le_bytes([bytes[pos + 10], bytes[pos + 11]]);
        assert_eq!(compression, 0, "expected Stored (0) compression in streaming ZIP");
        let comp_size = u32::from_le_bytes([
            bytes[pos + 20],
            bytes[pos + 21],
            bytes[pos + 22],
            bytes[pos + 23],
        ]) as usize;
        let name_len = u16::from_le_bytes([bytes[pos + 28], bytes[pos + 29]]) as usize;
        let extra_len = u16::from_le_bytes([bytes[pos + 30], bytes[pos + 31]]) as usize;
        let comment_len = u16::from_le_bytes([bytes[pos + 32], bytes[pos + 33]]) as usize;
        let local_off = u32::from_le_bytes([
            bytes[pos + 42],
            bytes[pos + 43],
            bytes[pos + 44],
            bytes[pos + 45],
        ]) as usize;

        let name = String::from_utf8(bytes[pos + 46..pos + 46 + name_len].to_vec())
            .expect("UTF-8 ZIP entry name");

        assert_eq!(
            &bytes[local_off..local_off + 4],
            b"PK\x03\x04",
            "expected local file header"
        );
        let l_name_len = u16::from_le_bytes([bytes[local_off + 26], bytes[local_off + 27]]) as usize;
        let l_extra_len =
            u16::from_le_bytes([bytes[local_off + 28], bytes[local_off + 29]]) as usize;
        let data_start = local_off + 30 + l_name_len + l_extra_len;
        let data_end = data_start + comp_size;
        entries.insert(name, bytes[data_start..data_end].to_vec());

        pos += 46 + name_len + extra_len + comment_len;
    }

    entries
}

/// Create an isolated `AppState` backed by a temporary models directory so tests never touch user dirs.
fn make_test_state(models_dir: &Path) -> AppState {
    AppState::with_registry(ModelRegistry::with_dirs(models_dir, None))
}

#[tokio::test]
async fn e2e_gpu_presets_arbitrary_size_roi_preview_and_exports() {
    let tmp = TempDirGuard::new("upscaler_e2e_full");
    let input_dir = tmp.path().join("inputs");
    let nested_dir = input_dir.join("nested");
    let out_dir = tmp.path().join("exports");
    let models_dir = tmp.path().join("models");
    fs::create_dir_all(&nested_dir).unwrap();
    fs::create_dir_all(&out_dir).unwrap();

    // Generate real PNG (with alpha) and JPEG files + an unsupported .txt file to verify filtering
    let png_path = input_dir.join("alpha_logo.png");
    let jpg_path = nested_dir.join("photo_sample.jpg");
    let ignored_txt = nested_dir.join("readme.txt");
    fs::write(&ignored_txt, b"not an image").unwrap();

    let png_frame = make_synthetic_frame(64, 48, true, 1);
    let jpg_frame = make_synthetic_frame(80, 60, false, 2);
    export_frame_to_file(
        &png_frame,
        &png_path,
        &ExportConfig {
            format: ExportFormat::Png,
            ..Default::default()
        },
    )
    .expect("write test PNG");
    export_frame_to_file(
        &jpg_frame,
        &jpg_path,
        &ExportConfig {
            format: ExportFormat::Jpeg,
            jpeg_quality: 92,
            ..Default::default()
        },
    )
    .expect("write test JPEG");

    let state = make_test_state(&models_dir);

    // 1. Hardware info must reflect real wgpu adapter & lifecycle RAM budget
    let hw = state.hardware_info();
    assert!(!hw.gpu_name.is_empty());
    assert!(!hw.gpu_backend.is_empty());
    assert!(hw.total_ram_gb >= 1.0);
    assert!(hw.safe_memory_budget_gb >= 2.0);
    assert!(hw.cpu_cores >= 1);

    // 2. Recursive folder ingest skips .txt, probes metadata, caches :thumb and :orig
    let base_cfg = PipelineConfig::default();
    let added = state
        .add_files_sync(vec![input_dir.to_string_lossy().into_owned()], &base_cfg)
        .expect("add_files_sync");
    assert_eq!(added.len(), 2, "should ingest PNG + nested JPEG only");

    let png_item = added
        .iter()
        .find(|i| i.filename == "alpha_logo.png")
        .expect("PNG item");
    let jpg_item = added
        .iter()
        .find(|i| i.filename == "photo_sample.jpg")
        .expect("JPEG item");
    assert_eq!((png_item.src_width, png_item.src_height), (64, 48));
    assert_eq!((png_item.dst_width, png_item.dst_height), (128, 96));
    assert_eq!((jpg_item.src_width, jpg_item.src_height), (80, 60));

    // Verify `preview://` protocol serves PNG thumbnail + CORS + no-store + percent-decoded key
    let thumb_resp = handle_preview_protocol_request(
        &state.preview_cache,
        &Method::GET,
        &encode_preview_uri_path(&format!("{}:thumb", png_item.id)),
    );
    assert_eq!(thumb_resp.status(), StatusCode::OK);
    assert_eq!(
        thumb_resp.headers().get(header::CONTENT_TYPE).unwrap(),
        "image/png"
    );
    assert_eq!(
        thumb_resp
            .headers()
            .get(header::ACCESS_CONTROL_ALLOW_ORIGIN)
            .unwrap(),
        "*"
    );
    assert_eq!(
        thumb_resp.headers().get(header::CACHE_CONTROL).unwrap(),
        "no-store"
    );
    let decoded_thumb = decode_image_from_bytes(thumb_resp.body()).expect("valid PNG thumbnail");
    assert_eq!((decoded_thumb.width, decoded_thumb.height), (64, 48));

    // Verify OPTIONS preflight succeeds
    let opt_resp = handle_preview_protocol_request(
        &state.preview_cache,
        &Method::OPTIONS,
        &encode_preview_uri_path(&format!("{}:orig", png_item.id)),
    );
    assert_eq!(opt_resp.status(), StatusCode::NO_CONTENT);

    // 3. Run Level 1 GPU pipeline across ALL 4 built-in presets & verify UPSP binary roundtrip
    let presets = built_in_presets();
    assert_eq!(presets.len(), 4);
    for preset in &presets {
        let preview = state
            .render_preview_sync(&png_item.id, &preset.config, None)
            .unwrap_or_else(|e| panic!("preset '{}' failed: {e}", preset.id));
        let (exp_w, exp_h) = preset.config.scale.target_dimensions(64, 48);
        assert_eq!((preview.width, preview.height), (exp_w, exp_h));
        assert!(!preview.is_roi);
        assert_eq!(preview.orig_key, format!("{}:orig", png_item.id));
        assert!(preview.out_key.starts_with(&format!("{}:out:", png_item.id)));

        // Fetch via preview:// protocol with percent-encoded path & decode UPSP
        let orig_resp = handle_preview_protocol_request(
            &state.preview_cache,
            &Method::GET,
            &encode_preview_uri_path(&preview.orig_key),
        );
        assert_eq!(orig_resp.status(), StatusCode::OK);
        assert_eq!(
            orig_resp.headers().get(header::CONTENT_TYPE).unwrap(),
            "application/octet-stream"
        );
        let (orig_frame, orig_roi) =
            ImageFrame::decode_binary_preview(orig_resp.body()).expect("decode orig UPSP");
        assert_eq!((orig_frame.width, orig_frame.height), (64, 48));
        assert!(orig_frame.has_alpha);
        assert!(orig_roi.is_none());

        let out_resp = handle_preview_protocol_request(
            &state.preview_cache,
            &Method::GET,
            &encode_preview_uri_path(&preview.out_key),
        );
        assert_eq!(out_resp.status(), StatusCode::OK);
        let (out_frame, out_roi) =
            ImageFrame::decode_binary_preview(out_resp.body()).expect("decode out UPSP");
        assert_eq!((out_frame.width, out_frame.height), (exp_w, exp_h));
        assert!(out_frame.has_alpha);
        assert!(out_roi.is_none());
    }

    // 4. Arbitrary W×H upscale (non-integer dimensions)
    let custom_cfg = PipelineConfig {
        tier: ProcessingTier::Math,
        scale: ScaleMode::Custom {
            width: 173,
            height: 119,
            lock_aspect: false,
        },
        math: MathConfig {
            algorithm: MathAlgorithm::Fsr1,
            anti_ringing: true,
            fsr_sharpness: 0.6,
        },
        clahe: ClaheConfig {
            enabled: true,
            clip_limit: 1.5,
            grid_size: 8,
            strength: 0.4,
        },
        sharpen: SharpenConfig {
            mode: SharpenMode::UnsharpMask,
            amount: 0.5,
            radius: 1.2,
            threshold: 0.03,
        },
        ..Default::default()
    };
    let custom_preview = state
        .render_preview_sync(&jpg_item.id, &custom_cfg, None)
        .expect("arbitrary WxH preview");
    assert_eq!((custom_preview.width, custom_preview.height), (173, 119));

    // 5. ROI preview roundtrip (Factor 3x on a 24x20 crop -> 72x60)
    let roi = RoiRect {
        x: 10,
        y: 8,
        width: 24,
        height: 20,
    };
    let roi_cfg = PipelineConfig {
        tier: ProcessingTier::Math,
        scale: ScaleMode::Factor { factor: 3.0 },
        ..Default::default()
    };
    let roi_preview = state
        .render_preview_sync(&jpg_item.id, &roi_cfg, Some(roi))
        .expect("ROI preview");
    assert!(roi_preview.is_roi);
    assert_eq!((roi_preview.width, roi_preview.height), (72, 60));
    assert!(roi_preview.out_key.starts_with(&format!("{}:roi:", jpg_item.id)));

    let roi_out_resp = handle_preview_protocol_request(
        &state.preview_cache,
        &Method::GET,
        &encode_preview_uri_path(&roi_preview.out_key),
    );
    assert_eq!(roi_out_resp.status(), StatusCode::OK);
    let (roi_out_frame, decoded_roi) =
        ImageFrame::decode_binary_preview(roi_out_resp.body()).expect("decode ROI UPSP");
    assert_eq!((roi_out_frame.width, roi_out_frame.height), (72, 60));
    assert_eq!(decoded_roi, Some(roi));

    // 6. Export single to PNG, JPEG, and WebP & verify decoded dimensions
    let single_png = out_dir.join("out_custom.png");
    let single_jpg = out_dir.join("out_custom.jpg");
    let single_webp = out_dir.join("out_custom.webp");

    let ms_png = state
        .export_single_sync(
            &png_item.id,
            &single_png,
            &custom_cfg,
            &ExportConfig {
                format: ExportFormat::Png,
                ..Default::default()
            },
        )
        .expect("export single PNG");
    assert!(ms_png >= 1);
    let dec_png = decode_image(&single_png).expect("decode exported PNG");
    assert_eq!((dec_png.width, dec_png.height), (173, 119));
    assert!(dec_png.has_alpha);

    let ms_jpg = state
        .export_single_sync(
            &jpg_item.id,
            &single_jpg,
            &custom_cfg,
            &ExportConfig {
                format: ExportFormat::Jpeg,
                jpeg_quality: 90,
                ..Default::default()
            },
        )
        .expect("export single JPEG");
    assert!(ms_jpg >= 1);
    let dec_jpg = decode_image(&single_jpg).expect("decode exported JPEG");
    assert_eq!((dec_jpg.width, dec_jpg.height), (173, 119));

    let ms_webp = state
        .export_single_sync(
            &png_item.id,
            &single_webp,
            &custom_cfg,
            &ExportConfig {
                format: ExportFormat::Webp,
                webp_quality: 90,
                ..Default::default()
            },
        )
        .expect("export single WebP");
    assert!(ms_webp >= 1);
    let dec_webp = decode_image(&single_webp).expect("decode exported WebP");
    assert_eq!((dec_webp.width, dec_webp.height), (173, 119));

    // 7. Streaming ZIP export of both items & decode verification
    let zip_path = out_dir.join("e2e_bundle.zip");
    let zip_summary = state
        .run_batch_export(
            vec![png_item.id.clone(), jpg_item.id.clone()],
            BatchOutputTarget::Zip(zip_path.clone()),
            custom_cfg.clone(),
            ExportConfig {
                format: ExportFormat::Png,
                ..Default::default()
            },
            None,
        )
        .await
        .expect("ZIP batch export");
    assert_eq!(zip_summary.completed.len(), 2);
    assert!(zip_summary.failed.is_empty());

    let zip_entries = read_stored_zip_entries(&zip_path);
    assert_eq!(zip_entries.len(), 2);
    for (name, bytes) in &zip_entries {
        let decoded = decode_image_from_bytes(bytes)
            .unwrap_or_else(|e| panic!("failed to decode ZIP entry {name}: {e}"));
        assert_eq!((decoded.width, decoded.height), (173, 119));
    }

    // 8. Queue removal & clear purge preview cache cleanly
    state.remove_queue_item(&png_item.id);
    let removed_resp = handle_preview_protocol_request(
        &state.preview_cache,
        &Method::GET,
        &encode_preview_uri_path(&format!("{}:orig", png_item.id)),
    );
    assert_eq!(removed_resp.status(), StatusCode::NOT_FOUND);
    assert_eq!(state.queue.read().len(), 1);

    state.clear_queue();
    assert!(state.queue.read().is_empty());
    assert!(state.preview_cache.read().is_empty());
}

#[test]
fn ai_raw_cache_post_process_fast_path() {
    let tmp = TempDirGuard::new("upscaler_ai_cache");
    let models_dir = tmp.path().join("models");
    let src_path = tmp.path().join("input.png");

    let src_frame = make_synthetic_frame(64, 48, false, 9);
    export_frame_to_file(&src_frame, &src_path, &ExportConfig::default()).unwrap();

    let state = make_test_state(&models_dir);
    let cfg_off = PipelineConfig {
        tier: ProcessingTier::AiOnnx,
        scale: ScaleMode::Factor { factor: 2.0 },
        clahe: ClaheConfig {
            enabled: false,
            ..Default::default()
        },
        sharpen: SharpenConfig {
            mode: SharpenMode::Off,
            amount: 0.0,
            ..Default::default()
        },
        ..Default::default()
    };

    let items = state
        .add_files_sync(vec![src_path.to_string_lossy().into_owned()], &cfg_off)
        .unwrap();
    let item_id = items[0].id.clone();

    // Seed raw pre-postprocess AI output (128x96) in `ai_raw_cache`
    let raw_ai_frame = Arc::new(make_synthetic_frame(128, 96, false, 42));
    let cache_key = AiRawCacheKey::build(&item_id, &cfg_off, None);
    state.insert_ai_raw_frame(cache_key, Arc::clone(&raw_ai_frame));

    // Render 1: post-process off -> must hit raw cache without invoking ONNX inference
    let prev_off = state
        .render_preview_sync(&item_id, &cfg_off, None)
        .expect("cached AI preview with post-process off");
    assert_eq!((prev_off.width, prev_off.height), (128, 96));

    // Render 2: toggle CLAHE + CAS -> SAME AiRawCacheKey, runs ONLY GpuMathEngine::apply_post_process!
    let mut cfg_post = cfg_off.clone();
    cfg_post.clahe = ClaheConfig {
        enabled: true,
        clip_limit: 2.0,
        grid_size: 8,
        strength: 0.75,
    };
    cfg_post.sharpen = SharpenConfig {
        mode: SharpenMode::Cas,
        amount: 0.85,
        radius: 1.0,
        threshold: 0.02,
    };

    let prev_post = state
        .render_preview_sync(&item_id, &cfg_post, None)
        .expect("cached AI preview with CLAHE + CAS");
    assert_eq!((prev_post.width, prev_post.height), (128, 96));

    let resp_post = handle_preview_protocol_request(
        &state.preview_cache,
        &Method::GET,
        &encode_preview_uri_path(&prev_post.out_key),
    );
    let (post_frame, _) = ImageFrame::decode_binary_preview(resp_post.body()).unwrap();
    assert_ne!(
        post_frame.data, raw_ai_frame.data,
        "CLAHE + CAS GPU post-processing must modify cached raw AI pixels"
    );
}

#[tokio::test]
async fn batch_stress_12_mixed_frames_normal_and_eco_mode() {
    let tmp = TempDirGuard::new("upscaler_batch_stress_12");
    let input_dir = tmp.path().join("batch_inputs");
    let sub_a = input_dir.join("group_a");
    let sub_b = input_dir.join("group_b");
    let models_dir = tmp.path().join("models");
    fs::create_dir_all(&sub_a).unwrap();
    fs::create_dir_all(&sub_b).unwrap();

    // 12 synthetic frames of mixed resolutions and mixed formats (PNG opaque, PNG alpha, JPEG, WebP)
    let specs: [(u32, u32, ExportFormat, bool, bool); 12] = [
        (48, 36, ExportFormat::Png, false, false),
        (64, 48, ExportFormat::Png, true, false),
        (72, 54, ExportFormat::Jpeg, false, false),
        (80, 60, ExportFormat::Webp, false, false),
        (56, 44, ExportFormat::Png, true, true),
        (96, 64, ExportFormat::Jpeg, false, true),
        (60, 80, ExportFormat::Webp, true, true),
        (100, 75, ExportFormat::Png, false, true),
        (44, 52, ExportFormat::Jpeg, false, false),
        (88, 66, ExportFormat::Png, true, true),
        (112, 84, ExportFormat::Webp, false, false),
        (128, 96, ExportFormat::Jpeg, false, true),
    ];

    let mut expected_dims_by_stem: HashMap<String, (u32, u32)> = HashMap::new();
    for (idx, &(w, h, fmt, alpha, in_sub_b)) in specs.iter().enumerate() {
        let ext = match fmt {
            ExportFormat::Png => "png",
            ExportFormat::Jpeg => "jpg",
            ExportFormat::Webp => "webp",
        };
        let stem = format!("frame_{idx:02}");
        let dir = if in_sub_b { &sub_b } else { &sub_a };
        let path = dir.join(format!("{stem}.{ext}"));
        let frame = make_synthetic_frame(w, h, alpha, idx as u8 + 1);
        export_frame_to_file(
            &frame,
            &path,
            &ExportConfig {
                format: fmt,
                jpeg_quality: 90,
                webp_quality: 90,
                preserve_icc: false,
                eco_mode: false,
            },
        )
        .expect("write stress input frame");
        expected_dims_by_stem.insert(stem, (w * 2, h * 2));
    }

    let state = make_test_state(&models_dir);
    let base_pipeline = PipelineConfig {
        tier: ProcessingTier::Math,
        scale: ScaleMode::Factor { factor: 2.0 },
        math: MathConfig {
            algorithm: MathAlgorithm::Lanczos4,
            anti_ringing: true,
            fsr_sharpness: 0.5,
        },
        clahe: ClaheConfig {
            enabled: true,
            clip_limit: 1.5,
            grid_size: 8,
            strength: 0.35,
        },
        sharpen: SharpenConfig {
            mode: SharpenMode::Cas,
            amount: 0.4,
            radius: 1.0,
            threshold: 0.04,
        },
        ..Default::default()
    };

    let added = state
        .add_files_sync(vec![input_dir.to_string_lossy().into_owned()], &base_pipeline)
        .expect("recursive add 12 frames");
    assert_eq!(added.len(), 12);
    let item_ids: Vec<String> = added.iter().map(|i| i.id.clone()).collect();

    for eco_mode in [false, true] {
        let mode_label = if eco_mode { "eco" } else { "normal" };
        let mut cfg = base_pipeline.clone();
        cfg.eco_mode = eco_mode;

        let export_cfg = ExportConfig {
            format: ExportFormat::Png,
            jpeg_quality: 92,
            webp_quality: 90,
            preserve_icc: true,
            eco_mode,
        };

        // --- A. Folder batch export ---
        let folder_out = tmp.path().join(format!("out_folder_{mode_label}"));
        let completed_events = Arc::new(AtomicUsize::new(0));
        let completed_events_cb = Arc::clone(&completed_events);
        let sink: BatchProgressSink = Arc::new(move |ev| {
            if ev.stage == ProgressStage::Completed {
                completed_events_cb.fetch_add(1, Ordering::Relaxed);
            }
        });

        let folder_summary = state
            .run_batch_export(
                item_ids.clone(),
                BatchOutputTarget::Folder(folder_out.clone()),
                cfg.clone(),
                export_cfg.clone(),
                Some(sink),
            )
            .await
            .unwrap_or_else(|e| panic!("folder batch ({mode_label}) failed: {e}"));

        assert!(!folder_summary.cancelled);
        assert!(
            folder_summary.failed.is_empty(),
            "folder batch ({mode_label}) had failures: {:?}",
            folder_summary.failed
        );
        assert_eq!(folder_summary.completed.len(), 12);
        assert_eq!(completed_events.load(Ordering::Relaxed), 12);

        for res in &folder_summary.completed {
            let out_file = folder_out.join(&res.output_name);
            let decoded = decode_image(&out_file)
                .unwrap_or_else(|e| panic!("decode folder output {}: {e}", out_file.display()));
            let stem = res
                .output_name
                .strip_suffix("_upscaled.png")
                .expect("expected _upscaled.png suffix");
            let &(exp_w, exp_h) = expected_dims_by_stem
                .get(stem)
                .unwrap_or_else(|| panic!("unexpected stem {stem}"));
            assert_eq!((decoded.width, decoded.height), (exp_w, exp_h));
            assert_eq!((res.width, res.height), (exp_w, exp_h));
        }

        // --- B. Streaming ZIP batch export ---
        let zip_out = tmp.path().join(format!("out_batch_{mode_label}.zip"));
        let zip_summary = state
            .run_batch_export(
                item_ids.clone(),
                BatchOutputTarget::Zip(zip_out.clone()),
                cfg,
                export_cfg,
                None,
            )
            .await
            .unwrap_or_else(|e| panic!("ZIP batch ({mode_label}) failed: {e}"));

        assert!(!zip_summary.cancelled);
        assert!(
            zip_summary.failed.is_empty(),
            "ZIP batch ({mode_label}) had failures: {:?}",
            zip_summary.failed
        );
        assert_eq!(zip_summary.completed.len(), 12);

        let entries = read_stored_zip_entries(&zip_out);
        assert_eq!(entries.len(), 12);
        for (entry_name, entry_bytes) in &entries {
            let decoded = decode_image_from_bytes(entry_bytes)
                .unwrap_or_else(|e| panic!("decode ZIP entry {entry_name}: {e}"));
            let stem = entry_name
                .strip_suffix("_upscaled.png")
                .expect("expected _upscaled.png suffix");
            let &(exp_w, exp_h) = expected_dims_by_stem
                .get(stem)
                .unwrap_or_else(|| panic!("unexpected ZIP stem {stem}"));
            assert_eq!((decoded.width, decoded.height), (exp_w, exp_h));
        }
    }
}
