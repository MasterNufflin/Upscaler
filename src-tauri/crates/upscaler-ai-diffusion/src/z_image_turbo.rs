//! Level 3A: **Ultimate SD Upscale + Z-Image-Turbo (GGUF)** orchestrator over
//! `stable-diffusion.cpp` (`sd` / `sd-cli` binary) — zero ComfyUI, zero Python.
//!
//! Pipeline:
//! 1. Alpha-safe split (`split_rgb_alpha`).
//! 2. Base upscale to exact target resolution via GPU Lanczos4 (or CPU Lanczos4 fallback).
//! 3. Tile grid (`1024x1024`, overlap `128 px` via `upscaler_core::tiling::TileGrid`).
//! 4. Run each mirror-padded tile through `sd` / `sd-cli` (`--mode img2img`, `--strength 0.15..=0.35`,
//!    `--steps 4..=8`, `--vae-tiling` when enabled, `-p <prompt>`).
//! 5. Blend tiles seamlessly with 2D Hann / Raised-Cosine feathering (`TileAccumulator`).
//! 6. Apply `LAB / Wavelet Color Fix` against the base upscale and re-merge upscaled alpha.

use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::Arc;

use image::RgbaImage;
use upscaler_core::alpha::{merge_rgb_alpha, split_rgb_alpha, upscale_alpha_plane};
use upscaler_core::tiling::{extract_tile_padded, TileAccumulator, TileGrid};
use upscaler_core::{
    DiffusionConfig, ImageFrame, PipelineConfig, ProgressCallback, Result, UpscalerError,
};
use upscaler_gpu::GpuMathEngine;
use uuid::Uuid;

use crate::color_fix::apply_color_fix;

/// Default prompt used when the user leaves the Z-Image-Turbo prompt blank (PLAN.md Section 5.3).
pub const DEFAULT_Z_IMAGE_PROMPT: &str = "high resolution, sharp focus, intricate details";

/// Canonical GGUF filename for Z-Image-Turbo 2K (matches `upscaler-models` catalog).
pub const Z_IMAGE_TURBO_GGUF_FILENAME: &str = "z-image-turbo-2k-q4_k_m.gguf";

/// All parameters for a single `stable-diffusion.cpp` tile invocation.
#[derive(Debug, Clone)]
pub struct SdTileInvocation {
    pub model_path: PathBuf,
    pub vae_path: Option<PathBuf>,
    pub llm_path: Option<PathBuf>,
    pub init_image: PathBuf,
    pub output_image: PathBuf,
    pub width: u32,
    pub height: u32,
    pub denoise: f32,
    pub steps: u32,
    pub prompt: String,
    pub tiled_vae: bool,
    pub eco_mode: bool,
    pub seed: i64,
}

fn is_z_image_model(model_path: &Path) -> bool {
    let lower = model_path
        .file_name()
        .map(|s| s.to_string_lossy().to_ascii_lowercase())
        .unwrap_or_default();
    lower.contains("z-image") || lower.contains("z_image")
}

/// Build platform-appropriate CLI arguments for `stable-diffusion.cpp` (`sd` / `sd-cli`).
///
/// - Uses `-M img_gen` with `-i <init_image>` (the `stable-diffusion.cpp` img2img invocation).
/// - Uses `--diffusion-model` + `--vae` + `--llm` for Z-Image-Turbo standalone DiT models,
///   falling back to `-m` for monolithic checkpoints.
/// - Enforces recommended `img2img` denoise bounds (`0.15..=0.35`) and turbo steps (`4..=8`).
/// - Enables `--vae-tiling` when `opts.tiled_vae` is true (critical for 16 GB unified memory).
/// - On macOS: uses the native Metal backend built into `sd-cli`, caps CPU threads, and offloads
///   inactive weights in `eco_mode`.
/// - On Windows: supports CUDA/Vulkan `sd-cli` builds and passes `--offload-to-cpu` in `eco_mode`
///   to stay within 8-12 GB VRAM cards.
pub fn build_sd_cli_args(opts: &SdTileInvocation) -> Vec<String> {
    let strength = opts.denoise.clamp(0.15, 0.35);
    let steps = opts.steps.clamp(4, 8);
    let prompt = if opts.prompt.trim().is_empty() {
        DEFAULT_Z_IMAGE_PROMPT
    } else {
        opts.prompt.trim()
    };

    let use_standalone_dit = opts.llm_path.is_some() || is_z_image_model(&opts.model_path);
    let mut args: Vec<String> = vec![
        "-M".into(),
        "img_gen".into(),
        if use_standalone_dit {
            "--diffusion-model".into()
        } else {
            "-m".into()
        },
        opts.model_path.to_string_lossy().into_owned(),
    ];

    if let Some(ref vae) = opts.vae_path {
        args.push("--vae".into());
        args.push(vae.to_string_lossy().into_owned());
    }

    if let Some(ref llm) = opts.llm_path {
        args.push("--llm".into());
        args.push(llm.to_string_lossy().into_owned());
    }

    args.extend([
        "-i".into(),
        opts.init_image.to_string_lossy().into_owned(),
        "-o".into(),
        opts.output_image.to_string_lossy().into_owned(),
        "-W".into(),
        opts.width.to_string(),
        "-H".into(),
        opts.height.to_string(),
        "--strength".into(),
        format!("{strength:.2}"),
        "--steps".into(),
        steps.to_string(),
        "--cfg-scale".into(),
        "1.0".into(),
        "--seed".into(),
        opts.seed.to_string(),
        "-p".into(),
        prompt.to_string(),
    ]);

    if opts.tiled_vae {
        args.push("--vae-tiling".into());
    }

    #[cfg(target_os = "macos")]
    {
        // stable-diffusion.cpp on Apple Silicon uses Metal automatically; cap CPU threads
        // and offload inactive weights under passive cooling / 16 GB unified memory.
        if opts.eco_mode {
            let cores = std::thread::available_parallelism()
                .map(|n| n.get())
                .unwrap_or(8);
            let eco_threads = (cores / 2).clamp(2, 4);
            args.push("-t".into());
            args.push(eco_threads.to_string());
            args.push("--offload-to-cpu".into());
        }
    }

    #[cfg(target_os = "windows")]
    {
        // Keep peak VRAM under 8 GB on mid-range RTX/Radeon/Arc GPUs when Eco Mode is active.
        if opts.eco_mode {
            args.push("--offload-to-cpu".into());
        }
    }

    args
}

/// Compute a `TileGrid` tuned for Ultimate SD Upscale (default 1024×1024 with 128 px overlap).
///
/// For images >= `requested_tile_size`, preserves exact `requested_tile_size` (default 1024)
/// and `requested_overlap` (default 128). For smaller images / ROIs, rounds tile size down to
/// a clean multiple of 64 (min 256) so diffusion models get valid latent dimensions without
/// unnecessary compute.
pub fn build_diffusion_tile_grid(
    target_w: u32,
    target_h: u32,
    diffusion: &DiffusionConfig,
) -> Result<TileGrid> {
    let req_tile = if diffusion.tile_size == 0 {
        1024
    } else {
        diffusion.tile_size.clamp(256, 2048)
    };
    let req_overlap = if diffusion.tile_overlap == 0 {
        128
    } else {
        diffusion.tile_overlap
    };

    let max_dim = target_w.max(target_h);
    let tile_size = if max_dim >= req_tile {
        // Align to 64 for SD/DiT latent grids
        ((req_tile + 63) & !63).max(256)
    } else {
        ((max_dim + 63) & !63).clamp(256, req_tile)
    };

    let overlap = if target_w <= tile_size && target_h <= tile_size {
        0
    } else {
        req_overlap.min(tile_size / 2)
    };

    TileGrid::new(target_w, target_h, tile_size, overlap, 1)
}

/// Default platform models directory (`~/Library/Application Support/Upscaler/models` on macOS,
/// `%LOCALAPPDATA%\Upscaler\models` on Windows).
pub fn default_models_dir() -> PathBuf {
    #[cfg(target_os = "macos")]
    {
        if let Ok(home) = std::env::var("HOME") {
            return PathBuf::from(home)
                .join("Library")
                .join("Application Support")
                .join("Upscaler")
                .join("models");
        }
    }

    #[cfg(target_os = "windows")]
    {
        if let Ok(local_app_data) = std::env::var("LOCALAPPDATA") {
            return PathBuf::from(local_app_data).join("Upscaler").join("models");
        }
    }

    if let Ok(xdg) = std::env::var("XDG_DATA_HOME") {
        return PathBuf::from(xdg).join("Upscaler").join("models");
    }
    if let Ok(home) = std::env::var("HOME") {
        return PathBuf::from(home)
            .join(".local")
            .join("share")
            .join("Upscaler")
            .join("models");
    }
    PathBuf::from(".").join("models")
}

/// Resolve the `stable-diffusion.cpp` CLI binary (`sd` / `sd-cli`).
pub fn resolve_sd_binary(
    explicit_bin: Option<&Path>,
    models_dir: Option<&Path>,
) -> Result<PathBuf> {
    if let Some(bin) = explicit_bin {
        if bin.is_file() {
            return Ok(bin.to_path_buf());
        }
    }

    if let Ok(env_bin) = std::env::var("UPSCALER_SD_BIN") {
        let p = PathBuf::from(env_bin.trim());
        if p.is_file() {
            return Ok(p);
        }
    }

    #[cfg(target_os = "windows")]
    let names: &[&str] = &["sd-cuda.exe", "sd-vulkan.exe", "sd-cli.exe", "sd.exe"];
    #[cfg(not(target_os = "windows"))]
    let names: &[&str] = &["sd-cli", "sd"];

    let mdir = models_dir
        .map(Path::to_path_buf)
        .unwrap_or_else(default_models_dir);

    let mut dirs_to_check = vec![mdir.join("bin"), mdir.clone()];
    if let Ok(exe) = std::env::current_exe() {
        if let Some(parent) = exe.parent() {
            dirs_to_check.push(parent.to_path_buf());
            dirs_to_check.push(parent.join("bin"));
        }
    }

    for dir in &dirs_to_check {
        for name in names {
            let candidate = dir.join(name);
            if candidate.is_file() {
                return Ok(candidate);
            }
        }
    }

    // Check system PATH
    if let Ok(path_var) = std::env::var("PATH") {
        for entry in std::env::split_paths(&path_var) {
            for name in names {
                let candidate = entry.join(name);
                if candidate.is_file() {
                    return Ok(candidate);
                }
            }
        }
    }

    Err(UpscalerError::ModelNotFound(
        "stable-diffusion.cpp binary (`sd` / `sd-cli`) is not installed. \
         Open Model Manager and install the 'Ultimate Tile Diffusion (Z-Image-Turbo 2K GGUF)' module."
            .into(),
    ))
}

/// Resolve the Z-Image-Turbo GGUF model file path.
pub fn resolve_gguf_model(model_id: &str, models_dir: Option<&Path>) -> Result<PathBuf> {
    let direct = Path::new(model_id);
    if direct.is_file() {
        return Ok(direct.to_path_buf());
    }

    let filename = match model_id {
        "z-image-turbo-2k-gguf" | "" => Z_IMAGE_TURBO_GGUF_FILENAME.to_string(),
        other if other.ends_with(".gguf") => other.to_string(),
        other => format!("{other}.gguf"),
    };

    if let Ok(env_dir) = std::env::var("UPSCALER_MODELS_DIR") {
        let p = PathBuf::from(env_dir.trim()).join(&filename);
        if p.is_file() {
            return Ok(p);
        }
    }

    let mdir = models_dir
        .map(Path::to_path_buf)
        .unwrap_or_else(default_models_dir);
    let user_path = mdir.join(&filename);
    if user_path.is_file() {
        return Ok(user_path);
    }

    Err(UpscalerError::ModelNotFound(format!(
        "Z-Image-Turbo GGUF weights ('{filename}') are not downloaded yet. \
         Open Model Manager and download 'Ultimate Tile Diffusion (Z-Image-Turbo 2K GGUF)' (expected at '{}').",
        user_path.display()
    )))
}

/// Look for an optional companion VAE weights file alongside the GGUF model.
fn find_companion_vae(model_path: &Path) -> Option<PathBuf> {
    let dir = model_path.parent()?;
    for name in [
        "ae.safetensors",
        "ae.sft",
        "z-image-turbo-vae.safetensors",
        "vae.safetensors",
        "vae.gguf",
    ] {
        let p = dir.join(name);
        if p.is_file() {
            return Some(p);
        }
    }
    None
}

/// Look for the companion Qwen3-4B LLM text encoder required by Z-Image-Turbo.
fn find_companion_llm(model_path: &Path) -> Option<PathBuf> {
    let dir = model_path.parent()?;
    for name in [
        "Qwen3-4B-Instruct-2507-Q4_K_M.gguf",
        "qwen3-4b-instruct-2507-q4_k_m.gguf",
        "Qwen3-4B-Q4_K_M.gguf",
        "qwen_3_4b.safetensors",
        "qwen3-4b.gguf",
    ] {
        let p = dir.join(name);
        if p.is_file() {
            return Some(p);
        }
    }
    None
}

/// RAII temporary working directory that cleans up tile PNGs on drop.
struct TempWorkDir(PathBuf);

impl TempWorkDir {
    fn create() -> Result<Self> {
        let dir = std::env::temp_dir().join(format!("upscaler-zimage-{}", Uuid::new_v4()));
        std::fs::create_dir_all(&dir)?;
        Ok(Self(dir))
    }

    fn path(&self) -> &Path {
        &self.0
    }
}

impl Drop for TempWorkDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

/// Base-upscale an RGB frame to `(target_w, target_h)` using GPU Lanczos4 if available,
/// falling back to `image` Lanczos3 resampling when running headless / CPU-only.
pub fn base_upscale_rgb(
    frame: &ImageFrame,
    target_w: u32,
    target_h: u32,
    gpu: Option<&Arc<GpuMathEngine>>,
) -> Result<ImageFrame> {
    if frame.width == target_w && frame.height == target_h {
        return Ok(frame.clone());
    }
    if let Some(gpu_engine) = gpu {
        return gpu_engine.downscale_lanczos4(frame, target_w, target_h);
    }
    let img = RgbaImage::from_raw(frame.width, frame.height, frame.data.clone())
        .ok_or_else(|| UpscalerError::InvalidConfig("Invalid RGBA buffer for base upscale".into()))?;
    let resized = image::imageops::resize(
        &img,
        target_w.max(1),
        target_h.max(1),
        image::imageops::FilterType::Lanczos3,
    );
    let mut out = ImageFrame::new_rgba8(target_w, target_h, resized.into_raw())?
        .with_color_metadata(frame.icc_profile.clone(), frame.color_space);
    out.has_alpha = frame.has_alpha;
    out.exif_orientation = 1;
    Ok(out)
}

fn save_frame_png(frame: &ImageFrame, path: &Path) -> Result<()> {
    let img = RgbaImage::from_raw(frame.width, frame.height, frame.data.clone())
        .ok_or_else(|| UpscalerError::Encode("Invalid RGBA frame for tile PNG".into()))?;
    img.save(path)
        .map_err(|e| UpscalerError::Encode(format!("Failed to write tile PNG '{}': {e}", path.display())))
}

fn load_frame_png(path: &Path, expected_w: u32, expected_h: u32) -> Result<ImageFrame> {
    let dyn_img = image::open(path).map_err(|e| {
        UpscalerError::Decode(format!(
            "Failed to read sd.cpp output tile '{}': {e}",
            path.display()
        ))
    })?;
    let rgba = dyn_img.to_rgba8();
    let resized = if rgba.width() != expected_w || rgba.height() != expected_h {
        image::imageops::resize(
            &rgba,
            expected_w,
            expected_h,
            image::imageops::FilterType::Lanczos3,
        )
    } else {
        rgba
    };
    ImageFrame::new_rgba8(expected_w, expected_h, resized.into_raw())
}

/// Orchestrator for Ultimate SD Upscale + Z-Image-Turbo over `stable-diffusion.cpp`.
pub struct ZImageTurboRunner {
    models_dir: Option<PathBuf>,
    sd_binary: Option<PathBuf>,
    gpu_engine: Option<Arc<GpuMathEngine>>,
}

impl ZImageTurboRunner {
    pub fn new(
        models_dir: Option<PathBuf>,
        sd_binary: Option<PathBuf>,
        gpu_engine: Option<Arc<GpuMathEngine>>,
    ) -> Self {
        Self {
            models_dir,
            sd_binary,
            gpu_engine,
        }
    }

    /// Execute the full Ultimate SD Upscale + Z-Image-Turbo tiled diffusion pipeline.
    pub fn run(
        &self,
        frame: &ImageFrame,
        config: &PipelineConfig,
        progress_cb: Option<ProgressCallback<'_>>,
    ) -> Result<ImageFrame> {
        let sd_bin = resolve_sd_binary(self.sd_binary.as_deref(), self.models_dir.as_deref())?;
        let model_path =
            resolve_gguf_model(&config.diffusion.model_id, self.models_dir.as_deref())?;
        let vae_path = find_companion_vae(&model_path);
        let llm_path = find_companion_llm(&model_path);

        if is_z_image_model(&model_path) {
            if vae_path.is_none() {
                return Err(UpscalerError::ModelNotFound(
                    "Z-Image-Turbo companion VAE ('ae.safetensors') is not installed. \
                     Open Model Manager and install/update the 'Ultimate Tile Diffusion (Z-Image-Turbo 2K GGUF)' module."
                        .into(),
                ));
            }
            if llm_path.is_none() {
                return Err(UpscalerError::ModelNotFound(
                    "Z-Image-Turbo companion text encoder ('Qwen3-4B-Instruct-2507-Q4_K_M.gguf') is not installed. \
                     Open Model Manager and install/update the 'Ultimate Tile Diffusion (Z-Image-Turbo 2K GGUF)' module."
                        .into(),
                ));
            }
        }

        let (target_w, target_h) = config.scale.target_dimensions(frame.width, frame.height);

        if let Some(cb) = progress_cb {
            cb(0.03, "Splitting alpha and computing base upscale");
        }

        let split = split_rgb_alpha(frame)?;
        let base_rgb = base_upscale_rgb(
            &split.rgb_frame,
            target_w,
            target_h,
            self.gpu_engine.as_ref(),
        )?;

        let grid = build_diffusion_tile_grid(target_w, target_h, &config.diffusion)?;
        let total_tiles = grid.len().max(1);
        let work_dir = TempWorkDir::create()?;

        let mut accumulator =
            TileAccumulator::from_grid(&grid, frame.icc_profile.clone(), frame.color_space)?;

        for (idx, tile) in grid.tiles().iter().enumerate() {
            if let Some(cb) = progress_cb {
                let frac = 0.08 + 0.80 * (idx as f32 / total_tiles as f32);
                cb(
                    frac,
                    &format!(
                        "Z-Image-Turbo tile {}/{} ({}x{})",
                        idx + 1,
                        total_tiles,
                        tile.src_width,
                        tile.src_height
                    ),
                );
            }

            let tile_in = extract_tile_padded(&base_rgb, tile)?;
            let in_png = work_dir.path().join(format!("tile_{idx:04}_in.png"));
            let out_png = work_dir.path().join(format!("tile_{idx:04}_out.png"));
            save_frame_png(&tile_in, &in_png)?;

            let invocation = SdTileInvocation {
                model_path: model_path.clone(),
                vae_path: vae_path.clone(),
                llm_path: llm_path.clone(),
                init_image: in_png,
                output_image: out_png.clone(),
                width: tile.src_width,
                height: tile.src_height,
                denoise: config.diffusion.denoise,
                steps: config.diffusion.steps,
                prompt: config.diffusion.prompt.clone(),
                tiled_vae: config.diffusion.tiled_vae,
                eco_mode: config.eco_mode,
                seed: 42 + (idx as i64),
            };

            let args = build_sd_cli_args(&invocation);
            tracing::debug!("Invoking {:?} {:?}", sd_bin, args);

            let mut cmd = Command::new(&sd_bin);
            cmd.args(&args);
            #[cfg(target_os = "windows")]
            {
                use std::os::windows::process::CommandExt;
                const CREATE_NO_WINDOW: u32 = 0x0800_0000;
                cmd.creation_flags(CREATE_NO_WINDOW);
            }
            let output = cmd.output().map_err(|e| {
                UpscalerError::Diffusion(format!(
                    "Failed to launch stable-diffusion.cpp binary '{}': {e}",
                    sd_bin.display()
                ))
            })?;

            if !output.status.success() {
                let stderr = String::from_utf8_lossy(&output.stderr);
                let stdout = String::from_utf8_lossy(&output.stdout);
                return Err(UpscalerError::Diffusion(format!(
                    "stable-diffusion.cpp failed on tile {}/{} (exit {:?}): {} {}",
                    idx + 1,
                    total_tiles,
                    output.status.code(),
                    stderr.trim(),
                    stdout.trim()
                )));
            }

            let diffused_tile = load_frame_png(&out_png, tile.dst_width, tile.dst_height)?;
            accumulator.add_tile(tile, &diffused_tile)?;
        }

        if let Some(cb) = progress_cb {
            cb(0.92, "Blending tiles and applying color fix");
        }

        let blended = accumulator.finalize()?;
        let color_fixed = apply_color_fix(&blended, &base_rgb, config.diffusion.color_fix)?;

        let final_frame = if let Some(ref alpha) = split.alpha_plane {
            let up_alpha = upscale_alpha_plane(alpha, frame.width, frame.height, target_w, target_h)?;
            merge_rgb_alpha(&color_fixed, &up_alpha)?
        } else {
            color_fixed
        };

        if let Some(cb) = progress_cb {
            cb(1.0, "Z-Image-Turbo diffusion upscale complete");
        }
        Ok(final_frame)
    }
}
