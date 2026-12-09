//! Level 2 classical AI upscaling engine with zero-seam Hann tiling, alpha-safe
//! unbleed split/merge, supersampling to exact `2x / 3x / Custom WxH`, stage caching,
//! fast ROI preview, and `ModelLifecycle` memory management.

use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;

use parking_lot::Mutex;
use upscaler_core::alpha::{merge_rgb_alpha, split_rgb_alpha, upscale_alpha_plane};
use upscaler_core::tiling::{extract_tile_padded, TileAccumulator, TileGrid};
use upscaler_core::{
    DenoiseMode, ImageFrame, ModelLifecycle, PipelineConfig, PostProcessEngine, PreDenoiseEngine,
    ProgressCallback, Result, RoiRect, SharpenMode, UpscaleEngine, UpscalerError,
};
use upscaler_gpu::GpuMathEngine;

use crate::cache::{
    compute_frame_hash, AiStageCache, StageCacheKey, DEFAULT_STAGE_CACHE_LIMIT_BYTES,
};
use crate::session::{resolve_model_file, ExecutionProviderKind, OnnxSessionHandle};
use crate::tensor::downscale_lanczos4_cpu;

/// Default assumed safe RAM budget (GB) when not explicitly configured (MacBook Air M4 16 GB).
const DEFAULT_MEMORY_BUDGET_GB: f32 = 8.5;

/// Level 2 classical AI upscaler powered by ONNX Runtime (`ort`).
pub struct OnnxUpscaleEngine {
    models_dir: Option<PathBuf>,
    bundled_dir: Option<PathBuf>,
    gpu_engine: Option<Arc<GpuMathEngine>>,
    memory_budget_gb: f32,
    session: Mutex<Option<OnnxSessionHandle>>,
    stage_cache: AiStageCache,
}

impl OnnxUpscaleEngine {
    /// Zero-argument constructor (kept intact for workspace callers).
    pub fn new() -> Self {
        Self {
            models_dir: None,
            bundled_dir: None,
            gpu_engine: None,
            memory_budget_gb: DEFAULT_MEMORY_BUDGET_GB,
            session: Mutex::new(None),
            stage_cache: AiStageCache::new(DEFAULT_STAGE_CACHE_LIMIT_BYTES),
        }
    }

    /// Override the directory where user-downloaded ONNX models are stored.
    pub fn with_models_dir(mut self, dir: impl Into<PathBuf>) -> Self {
        self.models_dir = Some(dir.into());
        self
    }

    /// Override the directory containing bundled models (e.g. `resources/models`).
    pub fn with_bundled_dir(mut self, dir: impl Into<PathBuf>) -> Self {
        self.bundled_dir = Some(dir.into());
        self
    }

    /// Attach a `GpuMathEngine` for hardware-accelerated Lanczos4 supersampling,
    /// optional Pre-Denoise, and real-time cached `CLAHE / CAS` post-processing.
    pub fn with_gpu_engine(mut self, gpu: Arc<GpuMathEngine>) -> Self {
        self.gpu_engine = Some(gpu);
        self
    }

    /// Configure the safe memory budget in GB (used for automatic `256` vs `512` tile sizing).
    pub fn with_memory_budget_gb(mut self, budget_gb: f32) -> Self {
        self.memory_budget_gb = budget_gb.max(1.0);
        self
    }

    /// Configure the raw AI stage cache byte limit.
    pub fn with_stage_cache_limit_bytes(mut self, limit_bytes: u64) -> Self {
        self.stage_cache = AiStageCache::new(limit_bytes);
        self
    }

    /// Preload an ONNX model directly from in-memory protobuf bytes (useful for tests or embedded models).
    pub fn load_session_from_bytes(
        &self,
        model_id: &str,
        onnx_bytes: &[u8],
        eco_mode: bool,
    ) -> Result<ExecutionProviderKind> {
        let handle = OnnxSessionHandle::load_from_memory(model_id, onnx_bytes, eco_mode)?;
        let ep = handle.active_ep.clone();
        *self.session.lock() = Some(handle);
        Ok(ep)
    }

    /// Return the currently active Execution Provider, if a session is loaded.
    pub fn active_ep(&self) -> Option<ExecutionProviderKind> {
        self.session.lock().as_ref().map(|s| s.active_ep.clone())
    }

    /// Access the raw AI stage cache (for diagnostics / cache hit verification).
    pub fn stage_cache(&self) -> &AiStageCache {
        &self.stage_cache
    }

    /// Select the tile size from `config.ai_onnx.tile_size`.
    /// On macOS Apple Silicon, default to fixed `256` so CoreML compiles once, caches on disk,
    /// and keeps RRDBNet intermediate tensors inside M4 GPU/ANE cache (avoiding 512px stalls).
    pub fn select_tile_size(&self, requested: u32, fixed_input_hw: Option<(u32, u32)>) -> u32 {
        if let Some((fh, fw)) = fixed_input_hw {
            if fh == fw && fh >= 8 {
                return fh;
            }
        }
        if requested > 0 {
            requested.clamp(16, 1024)
        } else if cfg!(target_os = "macos") {
            256
        } else {
            TileGrid::recommended_tile_size(self.memory_budget_gb)
        }
    }

    /// Fast Region-of-Interest (ROI) preview processor (PLAN.md Section 6.1).
    ///
    /// Extracts the visible ROI with context padding (`tile_overlap`) to eliminate border
    /// artifacts, runs tiled ONNX inference on the padded crop, crops back to exact scaled ROI
    /// coordinates, caches the raw AI result, and applies optional real-time GPU post-processing.
    pub fn process_roi(
        &self,
        frame: &ImageFrame,
        roi: RoiRect,
        config: &PipelineConfig,
        progress_cb: Option<ProgressCallback<'_>>,
    ) -> Result<ImageFrame> {
        let clamped_roi = roi.clamp_to(frame.width, frame.height);
        let (full_target_w, full_target_h) = config
            .scale
            .target_dimensions(frame.width, frame.height);

        let scale_x = full_target_w as f64 / frame.width.max(1) as f64;
        let scale_y = full_target_h as f64 / frame.height.max(1) as f64;
        let roi_target_w = ((clamped_roi.width as f64) * scale_x).round().max(1.0) as u32;
        let roi_target_h = ((clamped_roi.height as f64) * scale_y).round().max(1.0) as u32;

        // Apply optional pre-denoise on the padded crop so pre-denoise changes naturally bust the cache.
        let pad = config.ai_onnx.tile_overlap.min(64);
        let pad_x0 = clamped_roi.x.saturating_sub(pad);
        let pad_y0 = clamped_roi.y.saturating_sub(pad);
        let pad_x1 = clamped_roi.x.saturating_add(clamped_roi.width).saturating_add(pad).min(frame.width);
        let pad_y1 = clamped_roi.y.saturating_add(clamped_roi.height).saturating_add(pad).min(frame.height);

        let padded_roi = RoiRect {
            x: pad_x0,
            y: pad_y0,
            width: (pad_x1 - pad_x0).max(1),
            height: (pad_y1 - pad_y0).max(1),
        };

        let mut cropped = frame.crop_roi(padded_roi)?;
        if let Some(ref gpu) = self.gpu_engine {
            if config.pre_denoise.mode != DenoiseMode::Off && config.pre_denoise.strength > 0.001 {
                cropped = gpu.apply_pre_denoise(&cropped, &config.pre_denoise)?;
            }
        }

        let cache_key = StageCacheKey {
            frame_hash: compute_frame_hash(&cropped),
            model_id: config.ai_onnx.model_id.clone(),
            target_width: roi_target_w,
            target_height: roi_target_h,
            roi: Some(clamped_roi),
        };

        let raw_roi = if let Some(cached) = self.stage_cache.get(&cache_key) {
            if let Some(cb) = progress_cb {
                cb(0.90, "AI ROI stage cache hit");
            }
            cached
        } else {
            let (upscaled_padded, observed_scale) =
                self.run_onnx_tiled(&cropped, config, progress_cb, None)?;

            // Strip context padding at native model scale before supersampling to exact ROI dimensions.
            let crop_x = (clamped_roi.x - pad_x0) * observed_scale;
            let crop_y = (clamped_roi.y - pad_y0) * observed_scale;
            let crop_w = clamped_roi.width * observed_scale;
            let crop_h = clamped_roi.height * observed_scale;
            let unpadded = upscaled_padded.crop_roi(RoiRect {
                x: crop_x,
                y: crop_y,
                width: crop_w,
                height: crop_h,
            })?;

            let resized = self.supersample_to_target(&unpadded, roi_target_w, roi_target_h)?;
            self.stage_cache.insert(cache_key, resized.clone());
            resized
        };

        let final_frame = self.apply_optional_post_process(&raw_roi, config)?;
        if let Some(cb) = progress_cb {
            cb(1.0, "ROI inference complete");
        }
        Ok(final_frame)
    }

    fn ensure_session_loaded(&self, config: &PipelineConfig) -> Result<()> {
        let model_id = config.ai_onnx.model_id.as_str();
        let mut guard = self.session.lock();
        if let Some(ref existing) = *guard {
            if existing.model_id == model_id {
                return Ok(());
            }
            tracing::info!(
                "Switching ONNX model from '{}' to '{}'",
                existing.model_id,
                model_id
            );
        }

        // Drop previous session before allocating the next one to respect the 16 GB RAM budget.
        *guard = None;

        let path = resolve_model_file(
            model_id,
            self.models_dir.as_deref(),
            self.bundled_dir.as_deref(),
        )?;
        let handle = OnnxSessionHandle::load_from_file(model_id, &path, config.eco_mode)?;
        *guard = Some(handle);
        Ok(())
    }

    /// Run alpha-safe, zero-seam Hann-tiled ONNX inference on `input` at the model's native scale.
    fn run_onnx_tiled(
        &self,
        input: &ImageFrame,
        config: &PipelineConfig,
        progress_cb: Option<ProgressCallback<'_>>,
        cancel_flag: Option<&AtomicBool>,
    ) -> Result<(ImageFrame, u32)> {
        if cancel_flag.is_some_and(|c| c.load(Ordering::Relaxed)) {
            return Err(UpscalerError::Cancelled);
        }
        if let Some(cb) = progress_cb {
            cb(0.02, "Загрузка модели и компиляция CoreML…");
        }

        self.ensure_session_loaded(config)?;

        if cancel_flag.is_some_and(|c| c.load(Ordering::Relaxed)) {
            return Err(UpscalerError::Cancelled);
        }

        let split = split_rgb_alpha(input)?;
        let rgb = &split.rgb_frame;

        let mut guard = self.session.lock();
        let session = guard.as_mut().ok_or_else(|| {
            UpscalerError::Inference("ONNX session unexpectedly unloaded".into())
        })?;

        let fixed_hw = session.io_info.fixed_input_hw;
        let expected_scale = session.io_info.scale_factor.max(1);

        let mut tile_size = self.select_tile_size(config.ai_onnx.tile_size, fixed_hw);
        // On non-macOS dynamic models, shrink tile_size to avoid over-padding tiny images.
        // On macOS keep fixed `256` when `tile_size == 0` so CoreML reuses the single cached
        // compiled MLProgram without recompiling for every distinct ROI / image dimension.
        if !cfg!(target_os = "macos") && fixed_hw.is_none() && config.ai_onnx.tile_size == 0 {
            let max_dim = rgb.width.max(rgb.height);
            if max_dim < tile_size {
                tile_size = ((max_dim + 7) & !7).max(8);
            }
        }

        let max_overlap = tile_size / 2;
        let overlap = if rgb.width <= tile_size && rgb.height <= tile_size {
            0
        } else {
            let req = if config.ai_onnx.tile_overlap == 0 {
                32
            } else {
                config.ai_onnx.tile_overlap
            };
            req.min(max_overlap)
        };

        let grid = TileGrid::new(rgb.width, rgb.height, tile_size, overlap, expected_scale)?;
        let total_tiles = grid.len().max(1);

        let mut accumulator: Option<TileAccumulator> = None;
        let mut observed_scale = expected_scale;

        for (idx, tile) in grid.tiles().iter().enumerate() {
            if cancel_flag.is_some_and(|c| c.load(Ordering::Relaxed)) {
                return Err(UpscalerError::Cancelled);
            }

            let ep_label = session.active_ep.display_name();
            if let Some(cb) = progress_cb {
                let start_frac = 0.05 + 0.80 * (idx as f32 / total_tiles as f32);
                cb(
                    start_frac,
                    &format!("{ep_label}: тайл {}/{} ({tile_size}×{tile_size})…", idx + 1, total_tiles),
                );
            }

            let tile_in = extract_tile_padded(rgb, tile)?;
            let (tile_out, tile_scale) = session.infer_tile(&tile_in)?;

            if cancel_flag.is_some_and(|c| c.load(Ordering::Relaxed)) {
                return Err(UpscalerError::Cancelled);
            }

            if idx == 0 {
                observed_scale = tile_scale;
                let out_w = rgb.width.checked_mul(observed_scale).ok_or_else(|| {
                    UpscalerError::InvalidConfig("Upscaled width overflow".into())
                })?;
                let out_h = rgb.height.checked_mul(observed_scale).ok_or_else(|| {
                    UpscalerError::InvalidConfig("Upscaled height overflow".into())
                })?;
                accumulator = Some(TileAccumulator::new(
                    out_w,
                    out_h,
                    rgb.icc_profile.clone(),
                    rgb.color_space,
                )?);
            }

            let mut adjusted_tile = *tile;
            if observed_scale != expected_scale {
                adjusted_tile.dst_x = tile.src_x * observed_scale;
                adjusted_tile.dst_y = tile.src_y * observed_scale;
                adjusted_tile.dst_width = tile.src_width * observed_scale;
                adjusted_tile.dst_height = tile.src_height * observed_scale;
                adjusted_tile.dst_overlap = tile.overlap_adjusted(overlap, observed_scale);
            }

            if let Some(ref mut acc) = accumulator {
                acc.add_tile(&adjusted_tile, &tile_out)?;
            }

            let ep_after = session.active_ep.display_name();
            if let Some(cb) = progress_cb {
                let frac = 0.05 + 0.80 * ((idx + 1) as f32 / total_tiles as f32);
                cb(
                    frac,
                    &format!("{ep_after}: готово {}/{} тайлов", idx + 1, total_tiles),
                );
            }
        }

        // Release session lock before alpha merge / supersampling
        drop(guard);

        let rgb_upscaled = accumulator
            .ok_or_else(|| UpscalerError::Inference("Tile grid produced no tiles".into()))?
            .finalize()?;

        let merged = if let Some(ref alpha) = split.alpha_plane {
            let upscaled_alpha = upscale_alpha_plane(
                alpha,
                input.width,
                input.height,
                rgb_upscaled.width,
                rgb_upscaled.height,
            )?;
            merge_rgb_alpha(&rgb_upscaled, &upscaled_alpha)?
        } else {
            rgb_upscaled
        };

        Ok((merged, observed_scale))
    }

    fn supersample_to_target(
        &self,
        frame: &ImageFrame,
        target_w: u32,
        target_h: u32,
    ) -> Result<ImageFrame> {
        if frame.width == target_w && frame.height == target_h {
            return Ok(frame.clone());
        }

        if let Some(ref gpu) = self.gpu_engine {
            gpu.downscale_lanczos4(frame, target_w, target_h)
        } else {
            downscale_lanczos4_cpu(frame, target_w, target_h)
        }
    }

    fn apply_optional_post_process(
        &self,
        raw_ai: &ImageFrame,
        config: &PipelineConfig,
    ) -> Result<ImageFrame> {
        let needs_post = (config.clahe.enabled && config.clahe.strength > 0.001)
            || (config.sharpen.mode != SharpenMode::Off && config.sharpen.amount > 0.001);

        if needs_post {
            if let Some(ref gpu) = self.gpu_engine {
                return gpu.apply_post_process(raw_ai, &config.clahe, &config.sharpen);
            }
        }

        Ok(raw_ai.clone())
    }
}

trait TileSpecExt {
    fn overlap_adjusted(&self, src_overlap: u32, scale: u32) -> u32;
}

impl TileSpecExt for upscaler_core::tiling::TileSpec {
    fn overlap_adjusted(&self, src_overlap: u32, scale: u32) -> u32 {
        src_overlap.saturating_mul(scale)
    }
}

impl OnnxUpscaleEngine {
    /// Run full ONNX upscaling with optional cooperative cancellation checked between every tile.
    pub fn process_with_cancel(
        &self,
        frame: &ImageFrame,
        config: &PipelineConfig,
        progress_cb: Option<ProgressCallback<'_>>,
        cancel_flag: Option<&AtomicBool>,
    ) -> Result<ImageFrame> {
        let (target_w, target_h) = config.scale.target_dimensions(frame.width, frame.height);

        if cancel_flag.is_some_and(|c| c.load(Ordering::Relaxed)) {
            return Err(UpscalerError::Cancelled);
        }

        // Optional Level 1 Pre-Denoise before neural network (runs at source resolution)
        let working_input = if let Some(ref gpu) = self.gpu_engine {
            if config.pre_denoise.mode != DenoiseMode::Off && config.pre_denoise.strength > 0.001 {
                if let Some(cb) = progress_cb {
                    cb(0.01, "Очистка шума на GPU…");
                }
                gpu.apply_pre_denoise(frame, &config.pre_denoise)?
            } else {
                frame.clone()
            }
        } else {
            frame.clone()
        };

        let cache_key = StageCacheKey {
            frame_hash: compute_frame_hash(&working_input),
            model_id: config.ai_onnx.model_id.clone(),
            target_width: target_w,
            target_height: target_h,
            roi: None,
        };

        let raw_ai = if let Some(cached) = self.stage_cache.get(&cache_key) {
            if let Some(cb) = progress_cb {
                cb(0.90, "Кэш ИИ • пропуск нейросети");
            }
            cached
        } else {
            let (native_out, _scale) =
                self.run_onnx_tiled(&working_input, config, progress_cb, cancel_flag)?;

            if cancel_flag.is_some_and(|c| c.load(Ordering::Relaxed)) {
                return Err(UpscalerError::Cancelled);
            }
            if let Some(cb) = progress_cb {
                cb(0.88, "Супер-сэмплинг до целевого размера…");
            }
            let resized = self.supersample_to_target(&native_out, target_w, target_h)?;
            self.stage_cache.insert(cache_key, resized.clone());
            resized
        };

        if let Some(cb) = progress_cb {
            cb(0.95, "Пост-обработка на GPU…");
        }
        let final_frame = self.apply_optional_post_process(&raw_ai, config)?;

        if let Some(cb) = progress_cb {
            cb(1.0, "Готово");
        }
        Ok(final_frame)
    }
}

impl Default for OnnxUpscaleEngine {
    fn default() -> Self {
        Self::new()
    }
}

impl UpscaleEngine for OnnxUpscaleEngine {
    fn name(&self) -> &str {
        "onnx-ai-engine"
    }

    fn process(
        &self,
        frame: &ImageFrame,
        config: &PipelineConfig,
        progress_cb: Option<ProgressCallback<'_>>,
    ) -> Result<ImageFrame> {
        self.process_with_cancel(frame, config, progress_cb, None)
    }
}

impl ModelLifecycle for OnnxUpscaleEngine {
    fn active_memory_bytes(&self) -> u64 {
        let session_bytes = self
            .session
            .lock()
            .as_ref()
            .map(|s| s.estimated_ram_bytes)
            .unwrap_or(0);
        session_bytes.saturating_add(self.stage_cache.memory_bytes())
    }

    fn unload(&self) {
        let dropped_model = self.session.lock().take().map(|s| s.model_id);
        let cache_bytes = self.stage_cache.memory_bytes();
        self.stage_cache.clear();
        if let Some(model_id) = dropped_model {
            tracing::info!(
                "Unloaded ONNX session '{}' and cleared {:.1} MB stage cache",
                model_id,
                cache_bytes as f64 / (1024.0 * 1024.0)
            );
        }
    }
}
