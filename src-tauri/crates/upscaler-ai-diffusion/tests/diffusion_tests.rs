use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;

use parking_lot::Mutex;
use upscaler_ai_diffusion::{
    apply_lab_color_match, apply_wavelet_color_fix, blend_frames, build_diffusion_tile_grid,
    build_sd_cli_args, lab_to_srgb, materialize_worker_script, read_ipc_frame, resolve_gguf_model,
    resolve_sd_binary, srgb_to_lab, write_ipc_frame, DiffusionEngine, IpcEndpoint,
    SdTileInvocation, WorkerMessage, WorkerRequest, DEFAULT_WAVELET_LEVELS, DEFAULT_Z_IMAGE_PROMPT,
    SEEDVR2_ESTIMATED_RAM_BYTES,
};
use upscaler_core::{
    ColorFixMode, DiffusionConfig, DiffusionMode, ImageFrame, ModelLifecycle, PipelineConfig,
    ProcessingTier, ScaleMode, UpscaleEngine,
};
use uuid::Uuid;

fn make_solid_frame(w: u32, h: u32, rgba: [u8; 4]) -> ImageFrame {
    let mut data = Vec::with_capacity((w * h * 4) as usize);
    for _ in 0..(w * h) {
        data.extend_from_slice(&rgba);
    }
    ImageFrame::new_rgba8(w, h, data).unwrap()
}

fn mean_rgb(frame: &ImageFrame) -> [f32; 3] {
    let n = frame.pixel_count() as f64;
    let mut sum = [0.0f64; 3];
    for px in frame.data.as_chunks::<4>().0 {
        sum[0] += px[0] as f64;
        sum[1] += px[1] as f64;
        sum[2] += px[2] as f64;
    }
    [
        (sum[0] / n) as f32,
        (sum[1] / n) as f32,
        (sum[2] / n) as f32,
    ]
}

/// Measure horizontal high-frequency edge contrast across the vertical midline (`x = w/2`).
fn edge_contrast_midline(frame: &ImageFrame) -> f32 {
    let w = frame.width as usize;
    let h = frame.height as usize;
    let mid = w / 2;
    let mut total = 0.0f32;
    for y in 0..h {
        let left = (y * w + mid - 1) * 4;
        let right = (y * w + mid) * 4;
        let diff = (frame.data[right] as f32 - frame.data[left] as f32).abs()
            + (frame.data[right + 1] as f32 - frame.data[left + 1] as f32).abs()
            + (frame.data[right + 2] as f32 - frame.data[left + 2] as f32).abs();
        total += diff / 3.0;
    }
    total / h as f32
}

#[test]
fn test_srgb_lab_roundtrip_accuracy() {
    let samples = [
        [0.0f32, 0.0, 0.0],
        [1.0, 1.0, 1.0],
        [0.8, 0.25, 0.15],
        [0.15, 0.65, 0.85],
        [0.5, 0.5, 0.5],
        [0.95, 0.85, 0.2],
    ];
    for [r, g, b] in samples {
        let [l, a, b_star] = srgb_to_lab(r, g, b);
        let [rr, rg, rb] = lab_to_srgb(l, a, b_star);
        assert!((r - rr).abs() < 1e-3, "R mismatch: {r} vs {rr}");
        assert!((g - rg).abs() < 1e-3, "G mismatch: {g} vs {rg}");
        assert!((b - rb).abs() < 1e-3, "B mismatch: {b} vs {rb}");
    }
}

#[test]
fn test_lab_color_match_transfers_tone_and_preserves_edges() {
    let (w, h) = (64, 64);

    // Reference: cool blue-ish image with gentle gradient
    let mut ref_data = Vec::with_capacity((w * h * 4) as usize);
    for y in 0..h {
        for x in 0..w {
            let r = (70 + (x * 40 / w)) as u8;
            let g = (110 + (y * 30 / h)) as u8;
            let b = (175 + ((x + y) * 20 / (w + h))) as u8;
            ref_data.extend_from_slice(&[r, g, b, 255]);
        }
    }
    let reference = ImageFrame::new_rgba8(w, h, ref_data).unwrap();

    // Restored: warm orange color shift + sharp high-frequency vertical edge in the middle
    let mut res_data = Vec::with_capacity((w * h * 4) as usize);
    for _y in 0..h {
        for x in 0..w {
            let step: i32 = if x < w / 2 { -25 } else { 25 };
            let r = (180 + step).clamp(0, 255) as u8;
            let g = (135 + step).clamp(0, 255) as u8;
            let b = (75 + step).clamp(0, 255) as u8;
            res_data.extend_from_slice(&[r, g, b, 255]);
        }
    }
    let restored = ImageFrame::new_rgba8(w, h, res_data).unwrap();

    let matched = apply_lab_color_match(&restored, &reference).unwrap();
    let ref_mean = mean_rgb(&reference);
    let res_mean = mean_rgb(&restored);
    let out_mean = mean_rgb(&matched);

    // Output mean color should move dramatically closer to reference than restored was
    let dist_before = ((res_mean[0] - ref_mean[0]).powi(2)
        + (res_mean[1] - ref_mean[1]).powi(2)
        + (res_mean[2] - ref_mean[2]).powi(2))
    .sqrt();
    let dist_after = ((out_mean[0] - ref_mean[0]).powi(2)
        + (out_mean[1] - ref_mean[1]).powi(2)
        + (out_mean[2] - ref_mean[2]).powi(2))
    .sqrt();
    assert!(
        dist_after < dist_before * 0.2,
        "LAB color match did not align mean color: before={dist_before:.1}, after={dist_after:.1}"
    );

    // Sharp vertical edge from restored must remain clearly present
    let edge = edge_contrast_midline(&matched);
    assert!(edge > 15.0, "LAB color match erased edge detail: edge={edge:.2}");
}

#[test]
fn test_wavelet_color_fix_low_freq_color_and_high_freq_edges() {
    let (w, h) = (64, 64);

    // Reference: pure flat teal color (low-frequency target color, zero high-frequency edges)
    let reference = make_solid_frame(w, h, [60, 160, 170, 255]);

    // Restored: strong warm red-yellow cast + crisp high-frequency checkerboard & midline edge
    let mut res_data = Vec::with_capacity((w * h * 4) as usize);
    for y in 0..h {
        for x in 0..w {
            let hf: i32 = if ((x / 2) + (y / 2)) % 2 == 0 { 30 } else { -30 };
            let edge: i32 = if x < w / 2 { -20 } else { 20 };
            let r = (195 + hf + edge).clamp(0, 255) as u8;
            let g = (110 + hf + edge).clamp(0, 255) as u8;
            let b = (70 + hf + edge).clamp(0, 255) as u8;
            res_data.extend_from_slice(&[r, g, b, 255]);
        }
    }
    let restored = ImageFrame::new_rgba8(w, h, res_data).unwrap();

    let fixed = apply_wavelet_color_fix(&restored, &reference, DEFAULT_WAVELET_LEVELS).unwrap();

    // 1. Low-frequency mean color must closely match the flat teal reference `[60, 160, 170]`!
    let out_mean = mean_rgb(&fixed);
    assert!(
        (out_mean[0] - 60.0).abs() < 4.0
            && (out_mean[1] - 160.0).abs() < 4.0
            && (out_mean[2] - 170.0).abs() < 4.0,
        "Wavelet color fix should transfer low-freq reference color [60,160,170], got {out_mean:?}"
    );

    // 2. High-frequency edge detail from restored must be preserved!
    let restored_edge = edge_contrast_midline(&restored);
    let fixed_edge = edge_contrast_midline(&fixed);
    assert!(
        fixed_edge > restored_edge * 0.70,
        "Wavelet color fix should preserve high-freq edges: restored={restored_edge:.1}, fixed={fixed_edge:.1}"
    );
}

#[test]
fn test_blend_frames_restoration_fidelity() {
    let orig = make_solid_frame(16, 16, [40, 80, 120, 255]);
    let rest = make_solid_frame(16, 16, [200, 160, 220, 255]);

    let b0 = blend_frames(&orig, &rest, 0.0).unwrap();
    assert_eq!(&b0.data[0..4], &[40, 80, 120, 255]);

    let b1 = blend_frames(&orig, &rest, 1.0).unwrap();
    assert_eq!(&b1.data[0..4], &[200, 160, 220, 255]);

    let b_half = blend_frames(&orig, &rest, 0.5).unwrap();
    assert_eq!(&b_half.data[0..4], &[120, 120, 170, 255]);
}

#[test]
fn test_z_image_turbo_cli_args_and_tile_grid_orchestration() {
    // 1. Verify CLI argument construction, clamping, tiled VAE, and default prompt fallback
    let inv = SdTileInvocation {
        model_path: PathBuf::from("/models/z-image-turbo-2k-q4_k_m.gguf"),
        vae_path: Some(PathBuf::from("/models/ae.safetensors")),
        llm_path: Some(PathBuf::from("/models/Qwen3-4B-Instruct-2507-Q4_K_M.gguf")),
        init_image: PathBuf::from("/tmp/tile_in.png"),
        output_image: PathBuf::from("/tmp/tile_out.png"),
        width: 1024,
        height: 1024,
        denoise: 0.90, // should clamp down to 0.35
        steps: 2,      // should clamp up to 4
        prompt: "   ".into(),
        tiled_vae: true,
        eco_mode: true,
        seed: 42,
    };

    let args = build_sd_cli_args(&inv);
    assert!(args.windows(2).any(|w| w == ["-M", "img_gen"]));
    assert!(args
        .windows(2)
        .any(|w| w == ["--diffusion-model", "/models/z-image-turbo-2k-q4_k_m.gguf"]));
    assert!(args.windows(2).any(|w| w == ["--vae", "/models/ae.safetensors"]));
    assert!(args
        .windows(2)
        .any(|w| w == ["--llm", "/models/Qwen3-4B-Instruct-2507-Q4_K_M.gguf"]));
    assert!(args.windows(2).any(|w| w == ["--strength", "0.35"]));
    assert!(args.windows(2).any(|w| w == ["--steps", "4"]));
    assert!(args.windows(2).any(|w| w == ["-W", "1024"]));
    assert!(args.windows(2).any(|w| w == ["-H", "1024"]));
    assert!(args.windows(2).any(|w| w == ["-p", DEFAULT_Z_IMAGE_PROMPT]));
    assert!(args.iter().any(|a| a == "--vae-tiling"));

    // Lower clamp check + tiled_vae=false
    let inv_low = SdTileInvocation {
        denoise: 0.01, // should clamp up to 0.15
        steps: 30,     // should clamp down to 8
        prompt: "crisp architectural details".into(),
        tiled_vae: false,
        ..inv
    };
    let args_low = build_sd_cli_args(&inv_low);
    assert!(args_low.windows(2).any(|w| w == ["--strength", "0.15"]));
    assert!(args_low.windows(2).any(|w| w == ["--steps", "8"]));
    assert!(args_low
        .windows(2)
        .any(|w| w == ["-p", "crisp architectural details"]));
    assert!(!args_low.iter().any(|a| a == "--vae-tiling"));

    // 2. Tile grid for 2560x1440 with default 1024x1024 / 128px overlap
    let cfg = DiffusionConfig::default();
    let grid = build_diffusion_tile_grid(2560, 1440, &cfg).unwrap();
    assert_eq!(grid.tile_size, 1024);
    assert_eq!(grid.overlap, 128);
    assert_eq!(grid.cols, 3);
    assert_eq!(grid.rows, 2);
    assert_eq!(grid.len(), 6);

    // 3. Missing sd binary & missing GGUF model return clear Model Manager errors
    let empty_dir = std::env::temp_dir().join(format!("upscaler-empty-{}", Uuid::new_v4()));
    let bin_err = resolve_sd_binary(None, Some(&empty_dir));
    // Only assert if user machine doesn't happen to have `sd` on global PATH
    if let Err(e) = bin_err {
        assert!(e.to_string().contains("Model Manager"));
    }
    let model_err = resolve_gguf_model("z-image-turbo-2k-gguf", Some(&empty_dir))
        .expect_err("missing GGUF must error");
    assert!(model_err.to_string().contains("Model Manager"));
}

#[cfg(unix)]
#[test]
fn test_z_image_turbo_end_to_end_tiled_orchestration_with_mock_sd_cli() {
    use std::os::unix::fs::PermissionsExt;

    let tmp = std::env::temp_dir().join(format!("upscaler-mock-sd-{}", Uuid::new_v4()));
    std::fs::create_dir_all(&tmp).unwrap();

    // Create dummy GGUF + companion VAE & LLM + executable mock `sd-cli` shell script
    let fake_gguf = tmp.join("z-image-turbo-2k-q4_k_m.gguf");
    std::fs::write(&fake_gguf, b"GGUF_MOCK").unwrap();
    std::fs::write(tmp.join("ae.safetensors"), b"VAE_MOCK").unwrap();
    std::fs::write(tmp.join("Qwen3-4B-Instruct-2507-Q4_K_M.gguf"), b"LLM_MOCK").unwrap();

    let mock_sd = tmp.join("sd-cli");
    let script = r#"#!/bin/sh
IN=""
OUT=""
while [ $# -gt 0 ]; do
  case "$1" in
    -i) IN="$2"; shift 2 ;;
    -o) OUT="$2"; shift 2 ;;
    *) shift ;;
  esac
done
cp "$IN" "$OUT"
"#;
    std::fs::write(&mock_sd, script).unwrap();
    let mut perms = std::fs::metadata(&mock_sd).unwrap().permissions();
    perms.set_mode(0o755);
    std::fs::set_permissions(&mock_sd, perms).unwrap();

    let engine = DiffusionEngine::new()
        .with_models_dir(&tmp)
        .with_sd_binary(&mock_sd);

    let input = make_solid_frame(160, 120, [90, 140, 200, 180]); // semi-transparent frame
    let cfg = PipelineConfig {
        tier: ProcessingTier::Diffusion,
        scale: ScaleMode::Factor { factor: 2.0 }, // 320x240 -> 2x1 tiles when tile_size=256, overlap=64
        diffusion: DiffusionConfig {
            mode: DiffusionMode::ZImageTurbo,
            model_id: "z-image-turbo-2k-gguf".into(),
            denoise: 0.25,
            steps: 4,
            tile_size: 256,
            tile_overlap: 64,
            prompt: "detailed texture".into(),
            color_fix: ColorFixMode::Lab,
            tiled_vae: true,
            ..Default::default()
        },
        ..Default::default()
    };

    let progress_events = Arc::new(Mutex::new(Vec::<(f32, String)>::new()));
    let pe_clone = Arc::clone(&progress_events);
    let cb = move |p: f32, msg: &str| {
        pe_clone.lock().push((p, msg.to_string()));
    };

    let out = engine.process(&input, &cfg, Some(&cb)).unwrap();
    assert_eq!((out.width, out.height), (320, 240));
    assert!(out.has_alpha, "alpha channel should be preserved");
    assert!((out.data[3] as i32 - 180).abs() <= 2);
    assert!(
        progress_events.lock().len() >= 4,
        "expected progress callbacks across tiles"
    );

    let _ = std::fs::remove_dir_all(&tmp);
}

#[cfg(unix)]
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn test_seedvr2_live_unix_socket_ipc_roundtrip_and_unload() {
    let IpcEndpoint::UnixSocket(sock_path) = IpcEndpoint::generate_unique();
    let _ = std::fs::remove_file(&sock_path);

    let listener = tokio::net::UnixListener::bind(&sock_path).expect("bind test unix socket");
    let shutdown_received = Arc::new(AtomicBool::new(false));
    let shutdown_flag = Arc::clone(&shutdown_received);

    // Spawn live in-process mock SeedVR2 server speaking the exact binary protocol
    let server_task = tokio::spawn(async move {
        loop {
            let Ok((mut stream, _)) = listener.accept().await else {
                break;
            };
            let (req, payload): (WorkerRequest, Vec<u8>) = read_ipc_frame(&mut stream)
                .await
                .expect("server read request");

            match req {
                WorkerRequest::Ping => {
                    write_ipc_frame(
                        &mut stream,
                        &WorkerMessage::Pong {
                            device: "mps".into(),
                            pid: std::process::id(),
                        },
                        &[],
                    )
                    .await
                    .unwrap();
                }
                WorkerRequest::Restore {
                    width,
                    height,
                    target_width,
                    target_height,
                    steps,
                    ..
                } => {
                    assert_eq!(payload.len(), (width * height * 4) as usize);

                    // Stream progress events step-by-step
                    for step in 1..=steps {
                        write_ipc_frame(
                            &mut stream,
                            &WorkerMessage::Progress {
                                stage: "sampling".into(),
                                step,
                                total_steps: steps,
                                progress: step as f32 / steps as f32,
                            },
                            &[],
                        )
                        .await
                        .unwrap();
                    }

                    // Produce a restored frame at target resolution (shifted warmer + high-freq pattern)
                    let mut out_rgba = vec![0u8; (target_width * target_height * 4) as usize];
                    for y in 0..target_height {
                        for x in 0..target_width {
                            let off = ((y * target_width + x) * 4) as usize;
                            let detail: i32 = if (x + y) % 2 == 0 { 10 } else { -10 };
                            out_rgba[off] = (180 + detail).clamp(0, 255) as u8;
                            out_rgba[off + 1] = (110 + detail).clamp(0, 255) as u8;
                            out_rgba[off + 2] = (70 + detail).clamp(0, 255) as u8;
                            out_rgba[off + 3] = 255;
                        }
                    }

                    write_ipc_frame(
                        &mut stream,
                        &WorkerMessage::Result {
                            width: target_width,
                            height: target_height,
                        },
                        &out_rgba,
                    )
                    .await
                    .unwrap();
                }
                WorkerRequest::Shutdown => {
                    shutdown_flag.store(true, Ordering::SeqCst);
                    write_ipc_frame(
                        &mut stream,
                        &WorkerMessage::Ack {
                            status: "shutting_down".into(),
                        },
                        &[],
                    )
                    .await
                    .unwrap();
                    break;
                }
            }
        }
    });

    // Build DiffusionEngine pointed at our live Unix socket server
    let engine = DiffusionEngine::new()
        .with_seedvr2_endpoint(IpcEndpoint::UnixSocket(sock_path.clone()));

    let input = make_solid_frame(24, 16, [55, 145, 195, 200]); // cool blue with alpha=200
    let cfg = PipelineConfig {
        tier: ProcessingTier::Diffusion,
        scale: ScaleMode::Factor { factor: 2.0 },
        diffusion: DiffusionConfig {
            mode: DiffusionMode::SeedVr2,
            model_id: "seedvr2-3b-fp8".into(),
            restoration_fidelity: 0.8,
            steps: 4,
            color_fix: ColorFixMode::Wavelet,
            tiled_vae: true,
            ..Default::default()
        },
        ..Default::default()
    };

    let progress_log = Arc::new(Mutex::new(Vec::<(f32, String)>::new()));
    let pl_clone = Arc::clone(&progress_log);
    let cb = move |p: f32, msg: &str| {
        pl_clone.lock().push((p, msg.to_string()));
    };

    let out = engine
        .process(&input, &cfg, Some(&cb))
        .expect("SeedVR2 live IPC restore should succeed");

    // 1. Exact target dimensions & preserved alpha channel
    assert_eq!((out.width, out.height), (48, 32));
    assert!(out.has_alpha);
    assert!((out.data[3] as i32 - 200).abs() <= 2);

    // 2. Wavelet Color Fix pulled the warm mock output back toward cool blue [55, 145, 195]!
    let mean = mean_rgb(&out);
    assert!(
        (mean[0] - 55.0).abs() < 8.0
            && (mean[1] - 145.0).abs() < 8.0
            && (mean[2] - 195.0).abs() < 8.0,
        "Expected Wavelet color fix + fidelity blend to anchor tone near [55,145,195], got {mean:?}"
    );

    // 3. Streaming progress events arrived for all 4 sampling steps
    {
        let logs = progress_log.lock();
        let step_events: Vec<_> = logs
            .iter()
            .filter(|(_, m)| m.contains("SeedVR2 sampling"))
            .collect();
        assert_eq!(
            step_events.len(),
            4,
            "expected 4 streamed sampling steps, got {step_events:?}"
        );
    }

    // 4. Active memory tracked & ModelLifecycle::unload() sends Shutdown + resets RAM to 0
    assert_eq!(engine.active_memory_bytes(), SEEDVR2_ESTIMATED_RAM_BYTES);
    engine.unload();
    assert_eq!(engine.active_memory_bytes(), 0);

    server_task.await.expect("mock server task should exit cleanly");
    assert!(
        shutdown_received.load(Ordering::SeqCst),
        "unload() must send Shutdown command over IPC"
    );

    let _ = std::fs::remove_file(&sock_path);
}

#[test]
fn test_materialize_seedvr2_worker_script() {
    let tmp = std::env::temp_dir().join(format!("upscaler-worker-script-{}", Uuid::new_v4()));
    let path = materialize_worker_script(&tmp).expect("materialize worker script");
    assert!(path.is_file());
    let contents = std::fs::read_to_string(&path).unwrap();
    assert!(contents.contains("class SeedVR2Pipeline"));
    assert!(contents.contains("AF_UNIX"));
    assert!(contents.contains("serve_windows_named_pipe"));
    let _ = std::fs::remove_dir_all(&tmp);
}
