use std::sync::Arc;

use upscaler_ai_onnx::{
    compute_frame_hash, downscale_lanczos4_cpu, get_or_init_ort_env, pack_rgba_to_nchw_f16,
    pack_rgba_to_nchw_f32, platform_ep_candidates, resolve_model_file, unpack_nchw_f16_to_rgba,
    unpack_nchw_f32_to_rgba, AiStageCache, OnnxSessionHandle, OnnxUpscaleEngine, StageCacheKey,
    TensorDtype,
};
use upscaler_core::{
    AiOnnxConfig, ClaheConfig, ImageFrame, ModelLifecycle, PipelineConfig, ProcessingTier,
    RoiRect, ScaleMode, SharpenConfig, SharpenMode, UpscaleEngine,
};

// -----------------------------------------------------------------------------
// Minimal spec-compliant ONNX protobuf builder for real `ort` runtime tests
// -----------------------------------------------------------------------------

fn pb_varint(out: &mut Vec<u8>, mut v: u64) {
    loop {
        let mut byte = (v & 0x7f) as u8;
        v >>= 7;
        if v != 0 {
            byte |= 0x80;
        }
        out.push(byte);
        if v == 0 {
            break;
        }
    }
}

fn pb_tag(out: &mut Vec<u8>, field: u32, wire_type: u8) {
    pb_varint(out, ((field as u64) << 3) | (wire_type as u64));
}

fn pb_int64(out: &mut Vec<u8>, field: u32, val: i64) {
    pb_tag(out, field, 0);
    pb_varint(out, val as u64);
}

fn pb_bytes(out: &mut Vec<u8>, field: u32, data: &[u8]) {
    pb_tag(out, field, 2);
    pb_varint(out, data.len() as u64);
    out.extend_from_slice(data);
}

fn pb_str(out: &mut Vec<u8>, field: u32, s: &str) {
    pb_bytes(out, field, s.as_bytes());
}

fn build_dim_value(val: i64) -> Vec<u8> {
    let mut b = Vec::new();
    pb_int64(&mut b, 1, val);
    b
}

fn build_dim_param(name: &str) -> Vec<u8> {
    let mut b = Vec::new();
    pb_str(&mut b, 2, name);
    b
}

fn build_value_info_nchw(name: &str, elem_type: i64, h_dim: Option<i64>, w_dim: Option<i64>) -> Vec<u8> {
    let mut shape = Vec::new();
    pb_bytes(&mut shape, 1, &build_dim_value(1));
    pb_bytes(&mut shape, 1, &build_dim_value(3));
    match h_dim {
        Some(h) => pb_bytes(&mut shape, 1, &build_dim_value(h)),
        None => pb_bytes(&mut shape, 1, &build_dim_param("H")),
    }
    match w_dim {
        Some(w) => pb_bytes(&mut shape, 1, &build_dim_value(w)),
        None => pb_bytes(&mut shape, 1, &build_dim_param("W")),
    }

    let mut tensor_type = Vec::new();
    pb_int64(&mut tensor_type, 1, elem_type); // 1 = FLOAT, 10 = FLOAT16
    pb_bytes(&mut tensor_type, 2, &shape);

    let mut type_proto = Vec::new();
    pb_bytes(&mut type_proto, 1, &tensor_type);

    let mut vi = Vec::new();
    pb_str(&mut vi, 1, name);
    pb_bytes(&mut vi, 2, &type_proto);
    vi
}

/// Build a real, valid ONNX opset-13 model performing spatial `Resize` (mode="nearest")
/// by `scale`x on NCHW `[1, 3, H, W]` tensors of either `FLOAT` (1) or `FLOAT16` (10).
fn build_resize_onnx_model(scale: u32, fp16: bool) -> Vec<u8> {
    let elem_type = if fp16 { 10i64 } else { 1i64 };

    // Initializer: `scales` = float32[4] { 1.0, 1.0, scale, scale }
    let mut scales_raw = Vec::with_capacity(16);
    for v in [1.0f32, 1.0f32, scale as f32, scale as f32] {
        scales_raw.extend_from_slice(&v.to_le_bytes());
    }
    let mut scales_tensor = Vec::new();
    pb_int64(&mut scales_tensor, 1, 4); // dims = [4]
    pb_int64(&mut scales_tensor, 2, 1); // data_type = FLOAT (Resize scales is always float32)
    pb_str(&mut scales_tensor, 8, "scales");
    pb_bytes(&mut scales_tensor, 9, &scales_raw);

    // Attribute: mode = "nearest"
    let mut mode_attr = Vec::new();
    pb_str(&mut mode_attr, 1, "mode");
    pb_bytes(&mut mode_attr, 4, b"nearest");
    pb_int64(&mut mode_attr, 20, 3); // AttributeType::STRING = 3

    // Node: Resize(input, "", scales) -> output
    let mut node = Vec::new();
    pb_str(&mut node, 1, "input");
    pb_str(&mut node, 1, ""); // optional roi
    pb_str(&mut node, 1, "scales");
    pb_str(&mut node, 2, "output");
    pb_str(&mut node, 4, "Resize");
    pb_bytes(&mut node, 5, &mode_attr);

    let input_vi = build_value_info_nchw("input", elem_type, None, None);
    let output_vi = build_value_info_nchw("output", elem_type, None, None);

    let mut graph = Vec::new();
    pb_bytes(&mut graph, 1, &node);
    pb_str(&mut graph, 2, "test_resize_graph");
    pb_bytes(&mut graph, 5, &scales_tensor);
    pb_bytes(&mut graph, 11, &input_vi);
    pb_bytes(&mut graph, 12, &output_vi);

    let mut opset = Vec::new();
    pb_str(&mut opset, 1, "");
    pb_int64(&mut opset, 2, 13);

    let mut model = Vec::new();
    pb_int64(&mut model, 1, 7); // ir_version = 7
    pb_bytes(&mut model, 7, &graph);
    pb_bytes(&mut model, 8, &opset);
    model
}

fn make_gradient_frame(width: u32, height: u32, with_alpha: bool) -> ImageFrame {
    let mut data = Vec::with_capacity((width * height * 4) as usize);
    for y in 0..height {
        for x in 0..width {
            let r = ((x * 255) / width.max(1)) as u8;
            let g = ((y * 255) / height.max(1)) as u8;
            let b = (((x + y) * 127) / (width + height).max(1)) as u8;
            let a = if with_alpha && x < width / 4 { 0 } else { 255 };
            if a == 0 {
                // Deliberately store black RGB under transparent pixels to verify unbleed!
                data.extend_from_slice(&[0, 0, 0, 0]);
            } else {
                data.extend_from_slice(&[r, g, b, a]);
            }
        }
    }
    ImageFrame::new_rgba8(width, height, data).expect("valid frame")
}

#[test]
fn test_nchw_f32_and_f16_pack_unpack_roundtrip() {
    let frame = make_gradient_frame(23, 17, false);

    // FP32 exact roundtrip
    let nchw_f32 = pack_rgba_to_nchw_f32(&frame);
    assert_eq!(nchw_f32.len(), 3 * 23 * 17);
    let restored_f32 = unpack_nchw_f32_to_rgba(&nchw_f32, 23, 17).unwrap();
    assert_eq!(restored_f32.data, frame.data);

    // FP16 roundtrip (f16 has 10 mantissa bits -> max error <= 1 LSB out of 255)
    let nchw_f16 = pack_rgba_to_nchw_f16(&frame);
    assert_eq!(nchw_f16.len(), 3 * 23 * 17);
    let restored_f16 = unpack_nchw_f16_to_rgba(&nchw_f16, 23, 17).unwrap();
    assert_eq!(restored_f16.width, frame.width);
    assert_eq!(restored_f16.height, frame.height);
    for (orig, rec) in frame
        .data
        .as_chunks::<4>()
        .0
        .iter()
        .zip(restored_f16.data.as_chunks::<4>().0.iter())
    {
        for c in 0..3 {
            let diff = (orig[c] as i32 - rec[c] as i32).abs();
            assert!(
                diff <= 1,
                "FP16 roundtrip error too large at channel {c}: orig={} rec={}",
                orig[c],
                rec[c]
            );
        }
        assert_eq!(rec[3], 255);
    }
}

#[test]
fn test_stage_cache_hit_miss_and_lifecycle_unload() {
    let cache = AiStageCache::new(4 * 1024 * 1024);
    let frame = make_gradient_frame(32, 32, false);
    let key = StageCacheKey {
        frame_hash: compute_frame_hash(&frame),
        model_id: "4x-ultrasharp-fp16".into(),
        target_width: 128,
        target_height: 128,
        roi: None,
    };

    assert!(cache.get(&key).is_none());
    assert_eq!(cache.misses(), 1);
    assert_eq!(cache.hits(), 0);

    let out_frame = make_gradient_frame(128, 128, false);
    cache.insert(key.clone(), out_frame.clone());
    assert_eq!(cache.len(), 1);
    assert_eq!(cache.memory_bytes(), out_frame.byte_len() as u64);

    let hit = cache.get(&key).expect("expected cache hit");
    assert_eq!(hit.width, 128);
    assert_eq!(hit.height, 128);
    assert_eq!(cache.hits(), 1);

    cache.clear();
    assert!(cache.is_empty());
    assert_eq!(cache.memory_bytes(), 0);
}

#[test]
fn test_real_ort_session_execution_fp32_and_fp16() {
    // Verify global ort environment & EP candidates initialize cleanly on macOS arm64 / Windows x64
    let _env = get_or_init_ort_env().expect("ort::init() should succeed");
    let eps = platform_ep_candidates("4x-ultrasharp-fp16", false);
    assert!(!eps.is_empty());

    // 1. Real 4x FP32 ONNX graph execution
    let onnx_f32 = build_resize_onnx_model(4, false);
    let mut sess_f32 = OnnxSessionHandle::load_from_memory("test-4x-fp32", &onnx_f32, false)
        .expect("FP32 ONNX session should load on real ort runtime");
    assert_eq!(sess_f32.io_info.input_dtype, TensorDtype::Float32);
    assert_eq!(sess_f32.io_info.output_dtype, TensorDtype::Float32);
    assert_eq!(sess_f32.io_info.scale_factor, 4);

    let input = make_gradient_frame(16, 12, false);
    let (out_f32, observed_scale) = sess_f32.infer_tile(&input).expect("FP32 inference should run");
    assert_eq!(observed_scale, 4);
    assert_eq!((out_f32.width, out_f32.height), (64, 48));
    // Verify nearest 4x upsample pixel fidelity at sample locations
    assert_eq!(&out_f32.data[0..3], &input.data[0..3]);

    // 2. Real 4x FP16 ONNX graph execution (auto-detects Float16!)
    let onnx_f16 = build_resize_onnx_model(4, true);
    let mut sess_f16 = OnnxSessionHandle::load_from_memory("test-4x-fp16", &onnx_f16, true)
        .expect("FP16 ONNX session should load on real ort runtime");
    assert_eq!(sess_f16.io_info.input_dtype, TensorDtype::Float16);
    assert_eq!(sess_f16.io_info.output_dtype, TensorDtype::Float16);
    let (out_f16, scale_f16) = sess_f16.infer_tile(&input).expect("FP16 inference should run");
    assert_eq!(scale_f16, 4);
    assert_eq!((out_f16.width, out_f16.height), (64, 48));
}

#[test]
fn test_engine_tiling_alpha_supersampling_cache_roi_and_unload() {
    let onnx_4x = build_resize_onnx_model(4, true);
    let engine = OnnxUpscaleEngine::new().with_memory_budget_gb(8.5);
    let _ep = engine
        .load_session_from_bytes("4x-ultrasharp-fp16", &onnx_4x, false)
        .expect("load in-memory 4x FP16 model");

    assert!(engine.active_memory_bytes() > 0);

    // Input 48x36 with transparent left band (stored with black RGB behind alpha=0)
    let input = make_gradient_frame(48, 36, true);

    // Force multi-tile execution (tile_size=32, overlap=8) so TileGrid + Hann blending runs across 4 tiles!
    let mut cfg = PipelineConfig {
        tier: ProcessingTier::AiOnnx,
        scale: ScaleMode::Factor { factor: 4.0 },
        ai_onnx: AiOnnxConfig {
            model_id: "4x-ultrasharp-fp16".into(),
            tile_size: 32,
            tile_overlap: 8,
            use_fp16: true,
        },
        ..Default::default()
    };

    // Full 4x run (cache miss)
    let out_4x = engine.process(&input, &cfg, None).expect("4x tiled inference");
    assert_eq!((out_4x.width, out_4x.height), (192, 144));
    assert!(out_4x.has_alpha, "alpha channel must be preserved");
    assert_eq!(engine.stage_cache().misses(), 1);
    assert_eq!(engine.stage_cache().hits(), 0);

    // Verify alpha unbleed prevented black halo across the visible/transparent transition boundary
    // (x = 48..52 in 4x output, right next to alpha=0 region where source stored black RGB)
    let edge_px_off = ((72 * 192 + 49) * 4) as usize;
    assert!(
        out_4x.data[edge_px_off + 3] >= 200,
        "expected high alpha just inside visible edge, got {}",
        out_4x.data[edge_px_off + 3]
    );
    assert!(
        out_4x.data[edge_px_off] > 40 && out_4x.data[edge_px_off + 1] > 80,
        "expected unbled non-black edge color, got {:?}",
        &out_4x.data[edge_px_off..edge_px_off + 4]
    );
    let interior_px_off = ((72 * 192 + 64) * 4) as usize;
    assert_eq!(out_4x.data[interior_px_off + 3], 255);

    // Tweaking CLAHE / CAS post-processing must hit stage cache without re-running neural network!
    cfg.clahe = ClaheConfig {
        enabled: true,
        clip_limit: 1.8,
        grid_size: 8,
        strength: 0.6,
    };
    cfg.sharpen = SharpenConfig {
        mode: SharpenMode::Cas,
        amount: 0.55,
        radius: 1.0,
        threshold: 0.04,
    };
    let out_cached = engine.process(&input, &cfg, None).expect("cached post-process run");
    assert_eq!((out_cached.width, out_cached.height), (192, 144));
    assert_eq!(engine.stage_cache().hits(), 1);

    // Supersampling: 4x -> 2x, 3x, and arbitrary Custom WxH exact dimensions
    for (scale_mode, expected_dims) in [
        (ScaleMode::Factor { factor: 2.0 }, (96, 72)),
        (ScaleMode::Factor { factor: 3.0 }, (144, 108)),
        (
            ScaleMode::Custom {
                width: 133,
                height: 97,
                lock_aspect: false,
            },
            (133, 97),
        ),
    ] {
        cfg.scale = scale_mode;
        let out = engine
            .process(&input, &cfg, None)
            .expect("supersampled inference");
        assert_eq!((out.width, out.height), expected_dims);
    }

    // Fast ROI preview test
    cfg.scale = ScaleMode::Factor { factor: 2.0 };
    let roi = RoiRect {
        x: 10,
        y: 8,
        width: 20,
        height: 16,
    };
    let roi_out = engine
        .process_roi(&input, roi, &cfg, None)
        .expect("ROI preview inference");
    assert_eq!((roi_out.width, roi_out.height), (40, 32));

    // Second identical ROI call must hit the stage cache
    let hits_before = engine.stage_cache().hits();
    let _roi_out_cached = engine
        .process_roi(&input, roi, &cfg, None)
        .expect("ROI preview cached");
    assert_eq!(engine.stage_cache().hits(), hits_before + 1);

    // ModelLifecycle::unload() drops ort::Session and clears AiStageCache
    assert!(engine.active_memory_bytes() > 0);
    engine.unload();
    assert_eq!(engine.active_memory_bytes(), 0);
    assert!(engine.stage_cache().is_empty());
    assert!(engine.active_ep().is_none());
}

#[test]
fn test_supersampling_lanczos4_cpu_and_optional_gpu() {
    let src = make_gradient_frame(128, 96, false);
    let down_2x = downscale_lanczos4_cpu(&src, 64, 48).unwrap();
    assert_eq!((down_2x.width, down_2x.height), (64, 48));

    let down_custom = downscale_lanczos4_cpu(&src, 100, 75).unwrap();
    assert_eq!((down_custom.width, down_custom.height), (100, 75));

    // If a real wgpu device is available (e.g. Apple Silicon Metal), also verify GPU supersampling path
    if let Ok(gpu) = upscaler_gpu::GpuMathEngine::new() {
        let onnx_4x = build_resize_onnx_model(4, false);
        let engine = OnnxUpscaleEngine::new().with_gpu_engine(Arc::new(gpu));
        engine
            .load_session_from_bytes("4x-ultrasharp-fp16", &onnx_4x, false)
            .unwrap();

        let small = make_gradient_frame(32, 24, false);
        let cfg = PipelineConfig {
            tier: ProcessingTier::AiOnnx,
            scale: ScaleMode::Factor { factor: 3.0 },
            ai_onnx: AiOnnxConfig {
                model_id: "4x-ultrasharp-fp16".into(),
                tile_size: 32,
                tile_overlap: 0,
                use_fp16: false,
            },
            clahe: ClaheConfig {
                enabled: true,
                clip_limit: 1.5,
                grid_size: 4,
                strength: 0.4,
            },
            sharpen: SharpenConfig {
                mode: SharpenMode::Cas,
                amount: 0.4,
                radius: 1.0,
                threshold: 0.04,
            },
            ..Default::default()
        };

        let out = engine.process(&small, &cfg, None).unwrap();
        assert_eq!((out.width, out.height), (96, 72));
        engine.unload();
        assert_eq!(engine.active_memory_bytes(), 0);
    }
}

#[test]
fn test_model_resolution_missing_returns_actionable_error() {
    let err = resolve_model_file(
        "nonexistent-model-xyz",
        Some(std::path::Path::new("/tmp/upscaler_empty_test_dir_xyz")),
        None,
    )
    .expect_err("missing model should return ModelNotFound");
    let msg = err.to_string();
    assert!(msg.contains("Model Manager"), "error should mention Model Manager: {msg}");
}

#[test]
fn test_real_installed_models_if_present() {
    let home = std::env::var("HOME").unwrap_or_default();
    let models_dir = std::path::PathBuf::from(&home)
        .join("Library/Application Support/Upscaler/models");
    if !models_dir.is_dir() {
        return;
    }

    for model_id in ["4x-ultrasharp-fp16", "realesrgan-x4plus-fp16", "swinir-m-x4-fp16"] {
        if resolve_model_file(model_id, Some(&models_dir), None).is_err() {
            continue;
        }
        let engine = OnnxUpscaleEngine::new().with_models_dir(&models_dir);
        let src = make_gradient_frame(256, 256, false);
        let cfg = PipelineConfig {
            tier: ProcessingTier::AiOnnx,
            scale: ScaleMode::Factor { factor: 4.0 },
            ai_onnx: AiOnnxConfig {
                model_id: model_id.into(),
                tile_size: 256,
                tile_overlap: 16,
                use_fp16: true,
            },
            ..Default::default()
        };
        let t0 = std::time::Instant::now();
        let out = engine
            .process(&src, &cfg, None)
            .unwrap_or_else(|e| panic!("Model {model_id} failed: {e}"));
        let first_ms = t0.elapsed().as_secs_f64() * 1000.0;
        // Run a second tile with different pixels (busting stage cache) to measure pure inference speed!
        let src2 = make_gradient_frame(256, 256, true);
        let t1 = std::time::Instant::now();
        let _out2 = engine
            .process(&src2, &cfg, None)
            .unwrap_or_else(|e| panic!("Model {model_id} 2nd run failed: {e}"));
        let second_ms = t1.elapsed().as_secs_f64() * 1000.0;
        println!(
            "Real model '{}' 256x256->{}x{} on {:?}: 1st(load+compile+run)={:.1} ms, 2nd(pure inference)={:.1} ms",
            model_id,
            out.width,
            out.height,
            engine.active_ep(),
            first_ms,
            second_ms
        );
        assert_eq!((out.width, out.height), (1024, 1024));
        engine.unload();
    }
}
