use std::sync::OnceLock;
use std::time::Instant;
use upscaler_core::{
    built_in_presets, ClaheConfig, ColorSpace, DenoiseMode, ImageFrame, MathAlgorithm, MathConfig,
    PipelineConfig, PostProcessEngine, PreDenoiseConfig, PreDenoiseEngine, ProcessingTier,
    ScaleMode, SharpenConfig, SharpenMode, UpscaleEngine,
};
use upscaler_gpu::GpuMathEngine;

fn shared_engine() -> &'static GpuMathEngine {
    static ENGINE: OnceLock<GpuMathEngine> = OnceLock::new();
    ENGINE.get_or_init(|| GpuMathEngine::new().expect("Failed to initialize GpuMathEngine"))
}

/// Deterministic pseudo-random helper (xorshift32) for reproducible synthetic noise tests.
fn xorshift32(state: &mut u32) -> f32 {
    let mut x = *state;
    x ^= x << 13;
    x ^= x >> 17;
    x ^= x << 5;
    *state = x;
    (x as f32) / (u32::MAX as f32)
}

/// CPU sRGB -> CIE LAB helper for verifying CLAHE luminance boost & chroma invariance.
fn srgb_u8_to_lab(r: u8, g: u8, b: u8) -> (f32, f32, f32) {
    let lin = |u: u8| -> f32 {
        let c = (u as f32) / 255.0;
        if c <= 0.04045 {
            c / 12.92
        } else {
            ((c + 0.055) / 1.055).powf(2.4)
        }
    };
    let rl = lin(r);
    let gl = lin(g);
    let bl = lin(b);
    let x = 0.4124564 * rl + 0.3575761 * gl + 0.1804375 * bl;
    let y = 0.2126729 * rl + 0.7151522 * gl + 0.0721750 * bl;
    let z = 0.0193339 * rl + 0.1191920 * gl + 0.9503041 * bl;

    let f = |t: f32| -> f32 {
        if t > 0.00885645168 {
            t.cbrt()
        } else {
            7.787037037 * t + 16.0 / 116.0
        }
    };
    let fx = f((x / 0.95047).max(0.0));
    let fy = f(y.max(0.0));
    let fz = f((z / 1.08883).max(0.0));
    (116.0 * fy - 16.0, 500.0 * (fx - fy), 200.0 * (fy - fz))
}

fn make_gradient_frame(w: u32, h: u32) -> ImageFrame {
    let mut data = vec![0u8; (w * h * 4) as usize];
    for y in 0..h {
        for x in 0..w {
            let idx = ((y * w + x) * 4) as usize;
            data[idx] = ((x * 255) / w.max(1)) as u8;
            data[idx + 1] = ((y * 255) / h.max(1)) as u8;
            data[idx + 2] = (((x + y) * 127) / (w + h).max(1)) as u8;
            data[idx + 3] = 255;
        }
    }
    ImageFrame::new_rgba8(w, h, data).unwrap()
}

#[test]
fn test_adapter_info_exposed() {
    let engine = shared_engine();
    let info = engine.adapter_info();
    assert!(!info.name.is_empty(), "GPU adapter name should not be empty");
    assert!(
        !info.backend.is_empty(),
        "GPU backend name should not be empty"
    );
    println!(
        "Active GPU adapter: {} | Backend: {} | SHADER_F16: {}",
        info.name, info.backend, info.supports_f16
    );
}

#[test]
fn test_all_six_algorithms_exact_dimensions() {
    let engine = shared_engine();
    let src = make_gradient_frame(64, 48).with_color_metadata(Some(vec![1, 2, 3]), ColorSpace::DisplayP3);

    let algorithms = [
        MathAlgorithm::Nearest,
        MathAlgorithm::Bicubic,
        MathAlgorithm::Lanczos4,
        MathAlgorithm::IterativeLanczos,
        MathAlgorithm::SuperXbr,
        MathAlgorithm::Fsr1,
    ];

    let scales = [
        (ScaleMode::Factor { factor: 2.0 }, (128, 96)),
        (ScaleMode::Factor { factor: 3.0 }, (192, 144)),
        (ScaleMode::Factor { factor: 4.0 }, (256, 192)),
        (
            ScaleMode::Custom {
                width: 173,
                height: 119,
                lock_aspect: false,
            },
            (173, 119),
        ),
        (
            ScaleMode::Custom {
                width: 100,
                height: 999,
                lock_aspect: true,
            },
            (100, 75),
        ),
    ];

    for &algo in &algorithms {
        for (scale, (exp_w, exp_h)) in &scales {
            let cfg = PipelineConfig {
                tier: ProcessingTier::Math,
                scale: scale.clone(),
                pre_denoise: PreDenoiseConfig {
                    mode: DenoiseMode::Off,
                    ..Default::default()
                },
                math: MathConfig {
                    algorithm: algo,
                    anti_ringing: true,
                    fsr_sharpness: 0.5,
                },
                clahe: ClaheConfig {
                    enabled: false,
                    ..Default::default()
                },
                sharpen: SharpenConfig {
                    mode: SharpenMode::Off,
                    ..Default::default()
                },
                ..Default::default()
            };

            let out = engine
                .process(&src, &cfg, None)
                .unwrap_or_else(|e| panic!("Algo {algo:?} failed for scale {scale:?}: {e}"));

            assert_eq!(
                (out.width, out.height),
                (*exp_w, *exp_h),
                "Dimension mismatch for {algo:?} with {scale:?}"
            );
            assert_eq!(out.data.len(), (*exp_w * *exp_h * 4) as usize);
            assert_eq!(out.color_space, ColorSpace::DisplayP3);
            assert_eq!(out.icc_profile.as_deref(), Some(&[1u8, 2, 3][..]));
            // Verify non-blank gradient output
            let min_r = out.data.chunks_exact(4).map(|p| p[0]).min().unwrap();
            let max_r = out.data.chunks_exact(4).map(|p| p[0]).max().unwrap();
            assert!(
                max_r - min_r > 180,
                "Expected full gradient dynamic range for {algo:?}, got {min_r}..{max_r}"
            );
        }
    }
}

#[test]
fn test_denoise_reduces_noise_and_preserves_step_edge() {
    let engine = shared_engine();
    let w = 96u32;
    let h = 96u32;

    // Clean ground truth: sharp vertical step edge (left = 40, right = 215)
    let mut clean = vec![0u8; (w * h * 4) as usize];
    let mut noisy = vec![0u8; (w * h * 4) as usize];
    let mut rng = 0x1234_5678u32;

    for y in 0..h {
        for x in 0..w {
            let base: i32 = if x < w / 2 { 40 } else { 215 };
            let idx = ((y * w + x) * 4) as usize;
            for c in 0..3 {
                clean[idx + c] = base as u8;
                // Deterministic uniform noise in [-28, +28]
                let n = ((xorshift32(&mut rng) - 0.5) * 56.0).round() as i32;
                noisy[idx + c] = (base + n).clamp(0, 255) as u8;
            }
            clean[idx + 3] = 255;
            noisy[idx + 3] = 255;
        }
    }

    let noisy_frame = ImageFrame::new_rgba8(w, h, noisy.clone()).unwrap();

    // Helper: compute MSE on interior flat areas (away from edge & border)
    let flat_mse = |buf: &[u8]| -> f64 {
        let mut sum = 0.0f64;
        let mut cnt = 0usize;
        for y in 12..(h - 12) {
            for x in 12..(w - 12) {
                if (x as i32 - (w / 2) as i32).abs() < 6 {
                    continue;
                }
                let idx = ((y * w + x) * 4) as usize;
                for c in 0..3 {
                    let d = buf[idx + c] as f64 - clean[idx + c] as f64;
                    sum += d * d;
                    cnt += 1;
                }
            }
        }
        sum / (cnt as f64)
    };

    // Helper: compute average immediate step jump across x = w/2 - 1 -> x = w/2
    let edge_contrast = |buf: &[u8]| -> f64 {
        let mut sum = 0.0f64;
        let mut cnt = 0usize;
        for y in 12..(h - 12) {
            let left_idx = ((y * w + (w / 2 - 1)) * 4) as usize;
            let right_idx = ((y * w + (w / 2)) * 4) as usize;
            sum += (buf[right_idx] as f64 - buf[left_idx] as f64).abs();
            cnt += 1;
        }
        sum / (cnt as f64)
    };

    let mse_before = flat_mse(&noisy);

    for (name, cfg) in [
        (
            "Bilateral",
            PreDenoiseConfig {
                mode: DenoiseMode::Bilateral,
                strength: 0.9,
                spatial_sigma: 2.5,
                range_sigma: 0.14,
            },
        ),
        (
            "NonLocalMeans",
            PreDenoiseConfig {
                mode: DenoiseMode::NonLocalMeans,
                strength: 0.9,
                spatial_sigma: 2.0,
                range_sigma: 0.14,
            },
        ),
    ] {
        let denoised = engine.apply_pre_denoise(&noisy_frame, &cfg).unwrap();
        let mse_after = flat_mse(&denoised.data);
        let contrast = edge_contrast(&denoised.data);
        println!("{name}: flat MSE {mse_before:.1} -> {mse_after:.1}, edge jump = {contrast:.1}");

        assert!(
            mse_after < mse_before * 0.40,
            "{name} should substantially reduce flat-area noise (before {mse_before:.1}, after {mse_after:.1})"
        );
        assert!(
            contrast > 140.0,
            "{name} should preserve sharp step edge contrast (expected > 140, got {contrast:.1})"
        );
    }
}

#[test]
fn test_clahe_enhances_luminance_while_preserving_chroma() {
    let engine = shared_engine();
    let w = 128u32;
    let h = 128u32;

    // Low-contrast colored image with mid-range luminance and warm orange/teal hues
    let mut data = vec![0u8; (w * h * 4) as usize];
    for y in 0..h {
        for x in 0..w {
            let idx = ((y * w + x) * 4) as usize;
            // Subtle sinusoidal luminance variation in [95, 145]
            let wave = (((x as f32) * 0.15).sin() * ((y as f32) * 0.15).cos()) * 20.0;
            let base = (120.0 + wave).clamp(90.0, 150.0);
            // Distinct non-zero chroma in left vs right halves (well inside sRGB gamut)
            let (r, g, b) = if x < w / 2 {
                (base + 18.0, base, base - 16.0)
            } else {
                (base - 14.0, base + 4.0, base + 16.0)
            };
            data[idx] = r.round().clamp(0.0, 255.0) as u8;
            data[idx + 1] = g.round().clamp(0.0, 255.0) as u8;
            data[idx + 2] = b.round().clamp(0.0, 255.0) as u8;
            data[idx + 3] = 255;
        }
    }
    let frame = ImageFrame::new_rgba8(w, h, data).unwrap();

    let clahe_cfg = ClaheConfig {
        enabled: true,
        clip_limit: 2.5,
        grid_size: 8,
        strength: 0.85,
    };
    let sharpen_off = SharpenConfig {
        mode: SharpenMode::Off,
        ..Default::default()
    };

    let out = engine
        .apply_post_process(&frame, &clahe_cfg, &sharpen_off)
        .unwrap();

    let mut l_in = Vec::new();
    let mut l_out = Vec::new();
    let mut chroma_err_sum = 0.0f64;
    let mut count = 0usize;

    for (p_in, p_out) in frame.data.chunks_exact(4).zip(out.data.chunks_exact(4)) {
        let (li, ai, bi) = srgb_u8_to_lab(p_in[0], p_in[1], p_in[2]);
        let (lo, ao, bo) = srgb_u8_to_lab(p_out[0], p_out[1], p_out[2]);
        l_in.push(li);
        l_out.push(lo);
        let da = (ao - ai) as f64;
        let db = (bo - bi) as f64;
        chroma_err_sum += (da * da + db * db).sqrt();
        count += 1;
    }

    let std_dev = |vals: &[f32]| -> f64 {
        let mean = vals.iter().map(|&v| v as f64).sum::<f64>() / vals.len() as f64;
        let var = vals
            .iter()
            .map(|&v| {
                let d = v as f64 - mean;
                d * d
            })
            .sum::<f64>()
            / vals.len() as f64;
        var.sqrt()
    };

    let std_before = std_dev(&l_in);
    let std_after = std_dev(&l_out);
    let mean_chroma_delta = chroma_err_sum / (count as f64);

    println!(
        "CLAHE: L* std_dev {std_before:.2} -> {std_after:.2}, mean chroma delta(a*,b*) = {mean_chroma_delta:.3}"
    );

    assert!(
        std_after > std_before * 1.35,
        "CLAHE should significantly boost L* contrast (before {std_before:.2}, after {std_after:.2})"
    );
    assert!(
        mean_chroma_delta < 1.5,
        "CLAHE must keep chroma (a*, b*) invariant (mean delta = {mean_chroma_delta:.3})"
    );
}

#[test]
fn test_cas_and_usm_sharpen_edges_without_overflow() {
    let engine = shared_engine();
    let w = 64u32;
    let h = 64u32;

    // Softened ramp edge in the center (values transitioning 60 -> 100 -> 150 -> 190)
    let mut data = vec![0u8; (w * h * 4) as usize];
    for y in 0..h {
        for x in 0..w {
            let v: u8 = if x < 30 {
                60
            } else if x == 30 {
                95
            } else if x == 31 {
                155
            } else {
                190
            };
            let idx = ((y * w + x) * 4) as usize;
            data[idx] = v;
            data[idx + 1] = v;
            data[idx + 2] = v;
            data[idx + 3] = 255;
        }
    }
    let frame = ImageFrame::new_rgba8(w, h, data).unwrap();
    let clahe_off = ClaheConfig {
        enabled: false,
        ..Default::default()
    };

    let edge_slope = |f: &ImageFrame| -> f64 {
        let row = (h / 2) as usize;
        let p0 = f.data[(row * w as usize + 30) * 4] as f64;
        let p1 = f.data[(row * w as usize + 31) * 4] as f64;
        (p1 - p0).abs()
    };
    let slope_before = edge_slope(&frame);

    // Test AMD CAS
    let cas_out = engine
        .apply_post_process(
            &frame,
            &clahe_off,
            &SharpenConfig {
                mode: SharpenMode::Cas,
                amount: 0.9,
                radius: 1.0,
                threshold: 0.0,
            },
        )
        .unwrap();
    let slope_cas = edge_slope(&cas_out);
    println!("CAS edge slope: {slope_before:.1} -> {slope_cas:.1}");
    assert!(
        slope_cas > slope_before + 5.0,
        "CAS should sharpen edge gradient (before {slope_before}, after {slope_cas})"
    );

    // Test Unsharp Mask
    let usm_out = engine
        .apply_post_process(
            &frame,
            &clahe_off,
            &SharpenConfig {
                mode: SharpenMode::UnsharpMask,
                amount: 1.2,
                radius: 1.5,
                threshold: 0.02,
            },
        )
        .unwrap();
    let slope_usm = edge_slope(&usm_out);
    println!("USM edge slope: {slope_before:.1} -> {slope_usm:.1}");
    assert!(
        slope_usm > slope_before + 5.0,
        "USM should sharpen edge gradient (before {slope_before}, after {slope_usm})"
    );

    // Test USM high threshold leaves low-amplitude flat noise completely untouched
    let mut flat_grain = vec![0u8; (w * h * 4) as usize];
    for y in 0..h {
        for x in 0..w {
            let v = if (x + y) % 2 == 0 { 126u8 } else { 130u8 };
            let idx = ((y * w + x) * 4) as usize;
            flat_grain[idx] = v;
            flat_grain[idx + 1] = v;
            flat_grain[idx + 2] = v;
            flat_grain[idx + 3] = 255;
        }
    }
    let grain_frame = ImageFrame::new_rgba8(w, h, flat_grain).unwrap();
    let grain_out = engine
        .apply_post_process(
            &grain_frame,
            &clahe_off,
            &SharpenConfig {
                mode: SharpenMode::UnsharpMask,
                amount: 1.5,
                radius: 1.2,
                threshold: 0.08, // > 4/255 = 0.0157
            },
        )
        .unwrap();
    assert_eq!(
        grain_frame.data, grain_out.data,
        "USM with threshold above noise amplitude should leave flat grain untouched"
    );
}

#[test]
fn test_alpha_safe_processing_no_dark_halos() {
    let engine = shared_engine();
    let w = 48u32;
    let h = 48u32;

    // Bright yellow opaque square (255, 220, 40, 255) surrounded by transparent black (0, 0, 0, 0)
    let mut data = vec![0u8; (w * h * 4) as usize];
    for y in 12..36 {
        for x in 12..36 {
            let idx = ((y * w + x) * 4) as usize;
            data[idx] = 255;
            data[idx + 1] = 220;
            data[idx + 2] = 40;
            data[idx + 3] = 255;
        }
    }
    let frame = ImageFrame::new_rgba8(w, h, data).unwrap();
    assert!(frame.has_alpha);

    for algo in [
        MathAlgorithm::Lanczos4,
        MathAlgorithm::Bicubic,
        MathAlgorithm::SuperXbr,
        MathAlgorithm::Fsr1,
        MathAlgorithm::IterativeLanczos,
    ] {
        let cfg = PipelineConfig {
            tier: ProcessingTier::Math,
            scale: ScaleMode::Factor { factor: 2.0 },
            math: MathConfig {
                algorithm: algo,
                anti_ringing: true,
                fsr_sharpness: 0.5,
            },
            sharpen: SharpenConfig {
                mode: SharpenMode::Cas,
                amount: 0.4,
                ..Default::default()
            },
            ..Default::default()
        };

        let out = engine.process(&frame, &cfg, None).unwrap();
        assert!(out.has_alpha, "Output should retain alpha channel for {algo:?}");
        assert_eq!((out.width, out.height), (96, 96));

        // Check every semi-transparent boundary pixel (alpha in 10..250):
        // With proper alpha unbleed, RGB should stay bright yellow (R > 220, G > 180), NOT darkened toward 0!
        let mut checked_boundary = 0usize;
        for px in out.data.chunks_exact(4) {
            if px[3] >= 10 && px[3] <= 250 {
                checked_boundary += 1;
                assert!(
                    px[0] >= 220 && px[1] >= 180,
                    "Dark halo detected for {algo:?} at semi-transparent pixel: rgba={px:?}"
                );
            }
        }
        assert!(
            checked_boundary > 0,
            "Expected semi-transparent boundary pixels to inspect for {algo:?}"
        );

        // Far corner must remain completely transparent (alpha == 0)
        assert_eq!(out.data[3], 0, "Transparent corner alpha should remain 0");
    }
}

#[test]
fn test_downscale_lanczos4_helper() {
    let engine = shared_engine();
    let src = make_gradient_frame(256, 192);
    let down_2x = engine.downscale_lanczos4(&src, 128, 96).unwrap();
    assert_eq!((down_2x.width, down_2x.height), (128, 96));

    let down_custom = engine.downscale_lanczos4(&src, 100, 77).unwrap();
    assert_eq!((down_custom.width, down_custom.height), (100, 77));
}

#[test]
fn test_all_four_built_in_presets_execute_cleanly() {
    let engine = shared_engine();
    let presets = built_in_presets();
    assert_eq!(presets.len(), 4);

    let src = make_gradient_frame(80, 60);
    for preset in &presets {
        let (exp_w, exp_h) = preset.config.scale.target_dimensions(src.width, src.height);
        let mut last_progress = 0.0f32;
        let cb = |p: f32, _msg: &str| {
            assert!(p >= 0.0 && p <= 1.0);
        };
        let out = engine
            .process(&src, &preset.config, Some(&cb))
            .unwrap_or_else(|e| panic!("Preset '{}' failed: {e}", preset.id));
        last_progress += 1.0;
        assert!(last_progress > 0.0);
        assert_eq!((out.width, out.height), (exp_w, exp_h));
        println!("Preset '{}' ({}) OK -> {}x{}", preset.id, preset.name, out.width, out.height);
    }
}

#[test]
fn test_gpu_render_timing_benchmark() {
    let engine = shared_engine();
    let info = engine.adapter_info();
    let src = make_gradient_frame(512, 512);

    // Full 4-stage pipeline: Bilateral -> FSR 1.0 2x (1024x1024) -> CLAHE -> CAS
    let cfg = PipelineConfig {
        tier: ProcessingTier::Math,
        scale: ScaleMode::Factor { factor: 2.0 },
        pre_denoise: PreDenoiseConfig {
            mode: DenoiseMode::Bilateral,
            strength: 0.4,
            spatial_sigma: 2.0,
            range_sigma: 0.12,
        },
        math: MathConfig {
            algorithm: MathAlgorithm::Fsr1,
            anti_ringing: true,
            fsr_sharpness: 0.5,
        },
        clahe: ClaheConfig {
            enabled: true,
            clip_limit: 1.5,
            grid_size: 8,
            strength: 0.45,
        },
        sharpen: SharpenConfig {
            mode: SharpenMode::Cas,
            amount: 0.5,
            radius: 1.0,
            threshold: 0.04,
        },
        ..Default::default()
    };

    // Warmup pass
    let _ = engine.process(&src, &cfg, None).unwrap();

    // Timed pass: 512x512 -> 1024x1024 full 4-stage pipeline
    let t0 = Instant::now();
    let out = engine.process(&src, &cfg, None).unwrap();
    let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;

    assert_eq!((out.width, out.height), (1024, 1024));
    println!(
        "[TIMING] Full 4-stage pipeline (Bilateral -> FSR1 2x -> CLAHE -> CAS) 512x512 -> 1024x1024 on {} ({}, f16={}): {:.2} ms",
        info.name, info.backend, info.supports_f16, elapsed_ms
    );

    // Also time 1024x1024 -> 2048x2048 Lanczos4 + CAS
    let src_1k = make_gradient_frame(1024, 1024);
    let cfg_2k = PipelineConfig {
        tier: ProcessingTier::Math,
        scale: ScaleMode::Factor { factor: 2.0 },
        pre_denoise: PreDenoiseConfig {
            mode: DenoiseMode::Off,
            ..Default::default()
        },
        math: MathConfig {
            algorithm: MathAlgorithm::Lanczos4,
            anti_ringing: true,
            fsr_sharpness: 0.5,
        },
        clahe: ClaheConfig {
            enabled: false,
            ..Default::default()
        },
        sharpen: SharpenConfig {
            mode: SharpenMode::Cas,
            amount: 0.45,
            ..Default::default()
        },
        ..Default::default()
    };
    let t1 = Instant::now();
    let out_2k = engine.process(&src_1k, &cfg_2k, None).unwrap();
    let elapsed_2k_ms = t1.elapsed().as_secs_f64() * 1000.0;
    assert_eq!((out_2k.width, out_2k.height), (2048, 2048));
    println!(
        "[TIMING] Lanczos4 + CAS 1024x1024 -> 2048x2048 on {} ({}, f16={}): {:.2} ms",
        info.name, info.backend, info.supports_f16, elapsed_2k_ms
    );

    // Verify fast real GPU execution (< 2000 ms even in unoptimized debug builds)
    assert!(
        elapsed_ms < 2000.0 && elapsed_2k_ms < 2000.0,
        "GPU execution unexpectedly slow: 1K={elapsed_ms:.2}ms, 2K={elapsed_2k_ms:.2}ms"
    );
}
