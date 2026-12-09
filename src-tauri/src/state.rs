use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, OnceLock};
use std::time::Instant;

use parking_lot::RwLock;
use serde::{Deserialize, Serialize};
use upscaler_ai_diffusion::DiffusionEngine;
use upscaler_ai_onnx::OnnxUpscaleEngine;
use upscaler_core::{
    decode_image, encode_frame_to_bytes, export_frame_to_file, generate_thumbnail,
    is_supported_image_path, probe_image_metadata, BatchInputItem, BatchItemInfo,
    BatchOutputTarget, BatchPipeline, BatchProgressSink, BatchSummary, DenoiseMode, ExportConfig,
    ExportFormat, HardwareInfo, ImageFrame, ModelDescriptor, PipelineConfig, PostProcessEngine,
    PreDenoiseEngine, ProcessingTier, ProgressCallback, ProgressStage, Result, RoiRect, ScaleMode,
    UpscaleEngine, UpscalerError,
};
use upscaler_gpu::GpuMathEngine;
use upscaler_models::{
    ActiveModelTier, ModelDownloader, ModelLifecycleManager, ModelRegistry,
};

/// Maximum number of full decoded source frames kept in RAM simultaneously.
const MAX_CACHED_SOURCE_FRAMES: usize = 6;
/// Maximum number of raw pre-postprocess AI/Diffusion frames kept in RAM for <5ms post-process slider updates.
const MAX_CACHED_AI_RAW_FRAMES: usize = 6;
/// Maximum number of source `:orig` binary preview payloads eagerly pre-populated when adding a batch.
const MAX_EAGER_ORIG_PREVIEWS: usize = 16;
/// Maximum directory recursion depth when expanding dropped folders.
const MAX_FOLDER_DEPTH: usize = 16;
/// Thumbnail maximum dimension (pixels) for sidebar queue items.
const THUMBNAIL_MAX_DIM: u32 = 128;

/// Result returned by `render_preview`, matching `RenderPreviewResult` in `src/lib/ipc.ts`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct PreviewResult {
    pub orig_key: String,
    pub out_key: String,
    pub width: u32,
    pub height: u32,
    pub elapsed_ms: u64,
    pub is_roi: bool,
}

/// Event payload emitted on `"upscaler:model-download"`, matching `ModelDownloadEvent` in `src/lib/ipc.ts`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ModelDownloadEvent {
    pub model_id: String,
    pub downloaded_bytes: u64,
    pub total_bytes: u64,
    pub status: String,
}

/// Cached payload served by the custom `preview://` URI scheme protocol.
#[derive(Debug, Clone)]
pub struct CachedPreview {
    pub content_type: &'static str,
    pub bytes: Vec<u8>,
}

/// Single entry in the processing queue.
#[derive(Debug, Clone)]
pub struct QueueEntry {
    pub info: BatchItemInfo,
    pub path: PathBuf,
}

/// Cache key identifying a raw pre-postprocess AI / Diffusion output frame.
/// Changing `CLAHE` or `Sharpen` (CAS / USM) does NOT change this key, allowing <5ms GPU-only post-process.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct AiRawCacheKey {
    pub item_id: String,
    pub tier: u8,
    pub scale_sig: String,
    pub pre_denoise_sig: String,
    pub engine_sig: String,
    pub roi: Option<(u32, u32, u32, u32)>,
}

impl AiRawCacheKey {
    pub fn build(
        item_id: &str,
        config: &PipelineConfig,
        roi: Option<RoiRect>,
    ) -> Self {
        let tier = match config.tier {
            ProcessingTier::Math => 0,
            ProcessingTier::AiOnnx => 1,
            ProcessingTier::Diffusion => 2,
        };
        let scale_sig = serde_json::to_string(&config.scale).unwrap_or_default();
        let pre_denoise_sig = serde_json::to_string(&config.pre_denoise).unwrap_or_default();
        let engine_sig = match config.tier {
            ProcessingTier::Math => serde_json::to_string(&config.math).unwrap_or_default(),
            ProcessingTier::AiOnnx => serde_json::to_string(&config.ai_onnx).unwrap_or_default(),
            ProcessingTier::Diffusion => {
                serde_json::to_string(&config.diffusion).unwrap_or_default()
            }
        };
        let roi_tuple = roi.map(|r| (r.x, r.y, r.width, r.height));
        Self {
            item_id: item_id.to_string(),
            tier,
            scale_sig,
            pre_denoise_sig,
            engine_sig,
            roi: roi_tuple,
        }
    }
}

struct CachedFrameEntry {
    frame: Arc<ImageFrame>,
    last_used: Instant,
}

/// Shared application state managed by Tauri v2 and directly testable in integration tests.
#[derive(Clone)]
pub struct AppState {
    /// Raw binary `UPSP` preview payloads and PNG thumbnails served via `preview://`.
    pub preview_cache: Arc<RwLock<HashMap<String, CachedPreview>>>,
    /// Ordered queue of user-added image items.
    pub queue: Arc<RwLock<Vec<QueueEntry>>>,
    /// Bounded LRU cache of decoded source frames so Math-tier slider drags stay sub-15ms.
    source_frames: Arc<RwLock<HashMap<String, CachedFrameEntry>>>,
    /// Bounded LRU cache of raw pre-postprocess AI/Diffusion frames so CLAHE/CAS/USM drags take <5ms.
    ai_raw_cache: Arc<RwLock<HashMap<AiRawCacheKey, CachedFrameEntry>>>,
    /// Monotonic revision counter appended to `<item_id>:out:<rev>` and `<item_id>:roi:<rev>`.
    preview_rev: Arc<AtomicU64>,
    /// Active cancellable background jobs (batch exports and model downloads).
    pub active_jobs: Arc<RwLock<HashMap<String, Arc<AtomicBool>>>>,
    /// Cooperative cancellation flag for the currently running preview render.
    pub preview_cancel: Arc<AtomicBool>,
    /// Lazily initialized Level 1 `wgpu` GPU engine (Metal / DX12 / Vulkan).
    gpu_engine: Arc<OnceLock<std::result::Result<Arc<GpuMathEngine>, String>>>,
    /// Level 2 ONNX Runtime AI upscaling engine.
    pub onnx_engine: Arc<OnnxUpscaleEngine>,
    /// Level 3 Diffusion restoration engine (SeedVR2 3B / Z-Image-Turbo).
    pub diffusion_engine: Arc<DiffusionEngine>,
    /// Model registry (catalog, local storage path, bundled resources path).
    pub model_registry: Arc<RwLock<ModelRegistry>>,
    /// Memory lifecycle controller enforcing mutual Level 2 <-> Level 3 eviction & idle auto-unload.
    pub lifecycle: Arc<ModelLifecycleManager>,
}

impl Default for AppState {
    fn default() -> Self {
        Self::new()
    }
}

impl AppState {
    pub fn new() -> Self {
        Self::with_registry(ModelRegistry::new())
    }

    pub fn with_registry(registry: ModelRegistry) -> Self {
        let lifecycle = Arc::new(ModelLifecycleManager::new());
        let models_dir = registry.models_dir().to_path_buf();

        let mut onnx_builder = OnnxUpscaleEngine::new()
            .with_models_dir(models_dir.clone())
            .with_memory_budget_gb(lifecycle.safe_budget_gb());
        if let Some(bundled) = registry.bundled_dir() {
            onnx_builder = onnx_builder.with_bundled_dir(bundled);
        }
        let onnx_engine = Arc::new(onnx_builder);
        let diffusion_engine = Arc::new(DiffusionEngine::new().with_models_dir(models_dir));

        lifecycle.register_engine(
            ActiveModelTier::Level2Onnx,
            "onnx-ai-engine",
            onnx_engine.clone(),
        );
        lifecycle.register_engine(
            ActiveModelTier::Level3Diffusion,
            "diffusion-restoration-engine",
            diffusion_engine.clone(),
        );

        Self {
            preview_cache: Arc::new(RwLock::new(HashMap::new())),
            queue: Arc::new(RwLock::new(Vec::new())),
            source_frames: Arc::new(RwLock::new(HashMap::new())),
            ai_raw_cache: Arc::new(RwLock::new(HashMap::new())),
            preview_rev: Arc::new(AtomicU64::new(0)),
            active_jobs: Arc::new(RwLock::new(HashMap::new())),
            preview_cancel: Arc::new(AtomicBool::new(false)),
            gpu_engine: Arc::new(OnceLock::new()),
            onnx_engine,
            diffusion_engine,
            model_registry: Arc::new(RwLock::new(registry)),
            lifecycle,
        }
    }

    /// Update the model registry's bundled resources directory once Tauri's `AppHandle` is ready.
    pub fn set_bundled_models_dir(&self, bundled_dir: Option<PathBuf>) {
        let mut guard = self.model_registry.write();
        let models_dir = guard.models_dir().to_path_buf();
        *guard = ModelRegistry::with_dirs(models_dir, bundled_dir);
    }

    /// Lazily obtain the shared `GpuMathEngine` (initializing `wgpu` Metal/DX12/Vulkan once).
    pub fn gpu_engine(&self) -> Result<Arc<GpuMathEngine>> {
        let res = self.gpu_engine.get_or_init(|| {
            GpuMathEngine::new()
                .map(Arc::new)
                .map_err(|e| e.to_string())
        });
        match res {
            Ok(engine) => Ok(Arc::clone(engine)),
            Err(msg) => Err(UpscalerError::Gpu(msg.clone())),
        }
    }

    /// Populate `HardwareInfo` with real `GpuMathEngine::adapter_info()` and `ModelLifecycleManager` RAM budget.
    pub fn hardware_info(&self) -> HardwareInfo {
        let mut info = ModelRegistry::detect_hardware();
        info.total_ram_gb = self.lifecycle.total_ram_gb();
        info.safe_memory_budget_gb = self.lifecycle.safe_budget_gb();

        if let Ok(gpu) = self.gpu_engine() {
            let adapter = gpu.adapter_info();
            if !adapter.name.trim().is_empty() {
                info.gpu_name = adapter.name.clone();
            }
            if !adapter.backend.trim().is_empty() {
                info.gpu_backend = adapter.backend.clone();
            }
            #[cfg(not(target_os = "macos"))]
            {
                let lower = adapter.name.to_ascii_lowercase();
                if lower.contains("nvidia") || lower.contains("geforce") || lower.contains("rtx") {
                    info.has_cuda = true;
                }
            }
        }

        info
    }

    /// Recursively expand input file/folder paths, probe metadata, generate PNG thumbnails,
    /// cache source `UPSP` previews, and append items to the queue.
    pub fn add_files_sync(
        &self,
        paths: Vec<String>,
        config: &PipelineConfig,
    ) -> Result<Vec<BatchItemInfo>> {
        let image_files = expand_image_paths(&paths);
        let mut added = Vec::with_capacity(image_files.len());

        let existing_orig_count = {
            let cache = self.preview_cache.read();
            cache.keys().filter(|k| k.ends_with(":orig")).count()
        };
        let mut eager_orig_budget = MAX_EAGER_ORIG_PREVIEWS.saturating_sub(existing_orig_count);

        for file_path in image_files {
            // Probe lightweight header metadata first so corrupt/unsupported files are skipped cleanly
            let probed = match probe_image_metadata(&file_path) {
                Ok(meta) => meta,
                Err(err) => {
                    tracing::warn!(
                        path = %file_path.display(),
                        error = %err,
                        "Skipping unreadable image file"
                    );
                    continue;
                }
            };

            let decoded = decode_image(&file_path);
            let (src_width, src_height, frame_opt) = match decoded {
                Ok(frame) => {
                    let w = frame.width;
                    let h = frame.height;
                    (w, h, Some(frame))
                }
                Err(err) => {
                    tracing::warn!(
                        path = %file_path.display(),
                        error = %err,
                        "Failed to decode image for thumbnail; keeping probed metadata"
                    );
                    (probed.width, probed.height, None)
                }
            };

            let (dst_width, dst_height) = config.scale.target_dimensions(src_width, src_height);
            let item_id = uuid::Uuid::new_v4().to_string();
            let filename = file_path
                .file_name()
                .and_then(|n| n.to_str())
                .unwrap_or("image")
                .to_string();

            if let Some(frame) = frame_opt {
                // Generate and cache lightweight PNG thumbnail (`<item_id>:thumb`) for SidebarQueue
                if let Ok(thumb) = generate_thumbnail(&frame, THUMBNAIL_MAX_DIM) {
                    let thumb_cfg = ExportConfig {
                        format: ExportFormat::Png,
                        preserve_icc: false,
                        ..Default::default()
                    };
                    if let Ok(png_bytes) = encode_frame_to_bytes(&thumb, &thumb_cfg) {
                        self.preview_cache.write().insert(
                            format!("{item_id}:thumb"),
                            CachedPreview {
                                content_type: "image/png",
                                bytes: png_bytes,
                            },
                        );
                    }
                }

                // Eagerly cache `<item_id>:orig` binary UPSP frame within memory budget
                if eager_orig_budget > 0 {
                    eager_orig_budget -= 1;
                    let upsp = frame.encode_binary_preview(None);
                    self.preview_cache.write().insert(
                        format!("{item_id}:orig"),
                        CachedPreview {
                            content_type: "application/octet-stream",
                            bytes: upsp,
                        },
                    );
                    self.insert_source_frame(&item_id, Arc::new(frame));
                }
            }

            let info = BatchItemInfo {
                id: item_id,
                path: file_path.to_string_lossy().into_owned(),
                filename,
                src_width,
                src_height,
                dst_width,
                dst_height,
                status: ProgressStage::Queued,
                progress: 0.0,
                elapsed_ms: 0,
                error: None,
            };

            self.queue.write().push(QueueEntry {
                info: info.clone(),
                path: file_path,
            });
            added.push(info);
        }

        Ok(added)
    }

    /// Remove a single item and purge all associated cached frames and previews.
    pub fn remove_queue_item(&self, item_id: &str) {
        self.queue.write().retain(|entry| entry.info.id != item_id);
        let prefix = format!("{item_id}:");
        self.preview_cache
            .write()
            .retain(|k, _| !k.starts_with(&prefix));
        self.source_frames.write().remove(item_id);
        self.ai_raw_cache
            .write()
            .retain(|k, _| k.item_id != item_id);
    }

    /// Clear the entire queue and release all cached preview/source/AI buffers.
    pub fn clear_queue(&self) {
        self.queue.write().clear();
        self.preview_cache.write().clear();
        self.source_frames.write().clear();
        self.ai_raw_cache.write().clear();
    }

    /// Cancel the currently running preview render (checked between ONNX tiles).
    pub fn cancel_preview(&self) {
        self.preview_cancel.store(true, Ordering::Relaxed);
    }

    /// Look up the file path for a queued `item_id`.
    pub fn get_queue_path(&self, item_id: &str) -> Result<PathBuf> {
        self.queue
            .read()
            .iter()
            .find(|e| e.info.id == item_id)
            .map(|e| e.path.clone())
            .ok_or_else(|| UpscalerError::InvalidConfig(format!("Queue item not found: {item_id}")))
    }

    /// Obtain a decoded source `ImageFrame` (from bounded LRU cache or decoded from disk).
    pub fn load_source_frame(&self, item_id: &str) -> Result<Arc<ImageFrame>> {
        {
            let mut guard = self.source_frames.write();
            if let Some(entry) = guard.get_mut(item_id) {
                entry.last_used = Instant::now();
                return Ok(Arc::clone(&entry.frame));
            }
        }

        let path = self.get_queue_path(item_id)?;
        let frame = Arc::new(decode_image(&path)?);
        self.insert_source_frame(item_id, Arc::clone(&frame));
        Ok(frame)
    }

    fn insert_source_frame(&self, item_id: &str, frame: Arc<ImageFrame>) {
        let mut guard = self.source_frames.write();
        if guard.len() >= MAX_CACHED_SOURCE_FRAMES && !guard.contains_key(item_id) {
            if let Some(oldest_key) = guard
                .iter()
                .min_by_key(|(_, v)| v.last_used)
                .map(|(k, _)| k.clone())
            {
                guard.remove(&oldest_key);
            }
        }
        guard.insert(
            item_id.to_string(),
            CachedFrameEntry {
                frame,
                last_used: Instant::now(),
            },
        );
    }

    /// Insert a raw pre-postprocess AI/Diffusion frame into the bounded cache.
    pub fn insert_ai_raw_frame(&self, key: AiRawCacheKey, frame: Arc<ImageFrame>) {
        let mut guard = self.ai_raw_cache.write();
        if guard.len() >= MAX_CACHED_AI_RAW_FRAMES && !guard.contains_key(&key) {
            if let Some(oldest_key) = guard
                .iter()
                .min_by_key(|(_, v)| v.last_used)
                .map(|(k, _)| k.clone())
            {
                guard.remove(&oldest_key);
            }
        }
        guard.insert(
            key,
            CachedFrameEntry {
                frame,
                last_used: Instant::now(),
            },
        );
    }

    /// Look up a cached raw pre-postprocess AI/Diffusion frame.
    pub fn get_ai_raw_frame(&self, key: &AiRawCacheKey) -> Option<Arc<ImageFrame>> {
        let mut guard = self.ai_raw_cache.write();
        if let Some(entry) = guard.get_mut(key) {
            entry.last_used = Instant::now();
            return Some(Arc::clone(&entry.frame));
        }
        None
    }

    /// Compute estimated RAM bytes for loading a Level 2 ONNX or Level 3 Diffusion model.
    fn estimate_tier_memory_bytes(&self, config: &PipelineConfig) -> u64 {
        let reg = self.model_registry.read();
        match config.tier {
            ProcessingTier::Math => 0,
            ProcessingTier::AiOnnx => {
                let file_bytes = reg
                    .find_model(&config.ai_onnx.model_id)
                    .map(|m| m.size_bytes)
                    .unwrap_or(40 * 1024 * 1024);
                // Working activations + session buffers ~= 6x model weights, floored at 256 MB
                (file_bytes.saturating_mul(6)).max(256 * 1024 * 1024)
            }
            ProcessingTier::Diffusion => {
                let file_bytes = reg
                    .find_model(&config.diffusion.model_id)
                    .map(|m| m.size_bytes)
                    .unwrap_or(4_800_000_000);
                // Diffusion weights + tiled VAE buffers
                file_bytes.saturating_add(512 * 1024 * 1024)
            }
        }
    }

    /// Core frame processing router shared by `render_preview` and `export_single`.
    ///
    /// - `Math`: single-encoder 4-stage `GpuMathEngine::process`.
    /// - `AiOnnx` / `Diffusion`: checks `ai_raw_cache` first so adjusting `CLAHE` or `CAS/USM`
    ///   re-runs ONLY `GpuMathEngine::apply_post_process` in <5ms without re-invoking AI inference.
    ///   On cache miss, enforces `ModelLifecycleManager` mutual eviction before running the tier.
    pub fn process_item_frame(
        &self,
        item_id: &str,
        src_full: &ImageFrame,
        config: &PipelineConfig,
        roi: Option<RoiRect>,
    ) -> Result<(ImageFrame, ImageFrame, Option<RoiRect>)> {
        self.process_item_frame_with_progress(item_id, src_full, config, roi, None)
    }

    pub fn process_item_frame_with_progress(
        &self,
        item_id: &str,
        src_full: &ImageFrame,
        config: &PipelineConfig,
        roi: Option<RoiRect>,
        progress_cb: Option<ProgressCallback<'_>>,
    ) -> Result<(ImageFrame, ImageFrame, Option<RoiRect>)> {
        let gpu = self.gpu_engine()?;

        let (working_frame, clamped_roi, effective_config) = if let Some(r) = roi {
            let clamped = r.clamp_to(src_full.width, src_full.height);
            let cropped = src_full.crop_roi(clamped)?;
            let eff_cfg = adjust_config_for_roi(config, src_full.width, src_full.height, clamped);
            (cropped, Some(clamped), eff_cfg)
        } else {
            (src_full.clone(), None, config.clone())
        };

        let output_frame = match effective_config.tier {
            ProcessingTier::Math => gpu.process(&working_frame, &effective_config, progress_cb)?,
            ProcessingTier::AiOnnx => {
                let cache_key = AiRawCacheKey::build(item_id, &effective_config, clamped_roi);
                let raw_ai = if let Some(cached) = self.get_ai_raw_frame(&cache_key) {
                    if let Some(cb) = progress_cb {
                        cb(0.90, "Кэш ИИ • пост-обработка");
                    }
                    cached
                } else {
                    if let Some(cb) = progress_cb {
                        cb(0.02, "Подготовка ONNX-модели…");
                    }
                    let est = self.estimate_tier_memory_bytes(&effective_config);
                    self.lifecycle
                        .prepare_for_tier(ActiveModelTier::Level2Onnx, est)?;

                    let pre_frame = if effective_config.pre_denoise.mode != DenoiseMode::Off {
                        if let Some(cb) = progress_cb {
                            cb(0.04, "Очистка шума (Pre-Denoise)…");
                        }
                        gpu.apply_pre_denoise(&working_frame, &effective_config.pre_denoise)?
                    } else {
                        working_frame.clone()
                    };

                    let ai_out = self.onnx_engine.process_with_cancel(
                        &pre_frame,
                        &effective_config,
                        progress_cb,
                        Some(self.preview_cancel.as_ref()),
                    )?;
                    self.lifecycle.touch();
                    let arc = Arc::new(ai_out);
                    self.insert_ai_raw_frame(cache_key, Arc::clone(&arc));
                    arc
                };

                if let Some(cb) = progress_cb {
                    cb(0.95, "Резкость / CLAHE на GPU…");
                }
                gpu.apply_post_process(
                    &raw_ai,
                    &effective_config.clahe,
                    &effective_config.sharpen,
                )?
            }
            ProcessingTier::Diffusion => {
                let cache_key = AiRawCacheKey::build(item_id, &effective_config, clamped_roi);
                let raw_diff = if let Some(cached) = self.get_ai_raw_frame(&cache_key) {
                    if let Some(cb) = progress_cb {
                        cb(0.90, "Кэш реставрации • пост-обработка");
                    }
                    cached
                } else {
                    if let Some(cb) = progress_cb {
                        cb(0.02, "Подготовка диффузионного движка…");
                    }
                    let est = self.estimate_tier_memory_bytes(&effective_config);
                    self.lifecycle
                        .prepare_for_tier(ActiveModelTier::Level3Diffusion, est)?;

                    let pre_frame = if effective_config.pre_denoise.mode != DenoiseMode::Off {
                        gpu.apply_pre_denoise(&working_frame, &effective_config.pre_denoise)?
                    } else {
                        working_frame.clone()
                    };

                    let diff_out = self
                        .diffusion_engine
                        .process(&pre_frame, &effective_config, progress_cb)?;
                    self.lifecycle.touch();
                    let arc = Arc::new(diff_out);
                    self.insert_ai_raw_frame(cache_key, Arc::clone(&arc));
                    arc
                };

                if let Some(cb) = progress_cb {
                    cb(0.95, "Резкость / CLAHE на GPU…");
                }
                gpu.apply_post_process(
                    &raw_diff,
                    &effective_config.clahe,
                    &effective_config.sharpen,
                )?
            }
        };

        if let Some(cb) = progress_cb {
            cb(1.0, "Готово");
        }
        Ok((working_frame, output_frame, clamped_roi))
    }

    /// Render a preview (full image or ROI), store binary `UPSP` payloads in `preview_cache`,
    /// and return keys + timing metadata.
    pub fn render_preview_sync(
        &self,
        item_id: &str,
        config: &PipelineConfig,
        roi: Option<RoiRect>,
    ) -> Result<PreviewResult> {
        self.render_preview_sync_with_progress(item_id, config, roi, None)
    }

    pub fn render_preview_sync_with_progress(
        &self,
        item_id: &str,
        config: &PipelineConfig,
        roi: Option<RoiRect>,
        progress_cb: Option<ProgressCallback<'_>>,
    ) -> Result<PreviewResult> {
        self.preview_cancel.store(false, Ordering::Relaxed);
        if let Some(cb) = progress_cb {
            cb(0.01, "Декодирование кадра…");
        }
        let src_full = self.load_source_frame(item_id)?;
        let started = Instant::now();

        let (working_orig, out_frame, clamped_roi) = self.process_item_frame_with_progress(
            item_id,
            &src_full,
            config,
            roi,
            progress_cb,
        )?;

        let elapsed_ms = started.elapsed().as_millis() as u64;
        let rev = self.preview_rev.fetch_add(1, Ordering::Relaxed) + 1;
        let is_roi = clamped_roi.is_some();

        let (orig_key, out_key) = if let Some(clamped) = clamped_roi {
            let orig_k = format!("{item_id}:orig:roi:{rev}");
            let out_k = format!("{item_id}:roi:{rev}");
            let orig_upsp = working_orig.encode_binary_preview(Some(clamped));
            let out_upsp = out_frame.encode_binary_preview(Some(clamped));

            let mut cache = self.preview_cache.write();
            purge_old_revisions(&mut cache, item_id);
            cache.insert(
                orig_k.clone(),
                CachedPreview {
                    content_type: "application/octet-stream",
                    bytes: orig_upsp,
                },
            );
            cache.insert(
                out_k.clone(),
                CachedPreview {
                    content_type: "application/octet-stream",
                    bytes: out_upsp,
                },
            );
            (orig_k, out_k)
        } else {
            let orig_k = format!("{item_id}:orig");
            let out_k = format!("{item_id}:out:{rev}");
            let out_upsp = out_frame.encode_binary_preview(None);

            let mut cache = self.preview_cache.write();
            purge_old_revisions(&mut cache, item_id);
            if !cache.contains_key(&orig_k) {
                cache.insert(
                    orig_k.clone(),
                    CachedPreview {
                        content_type: "application/octet-stream",
                        bytes: src_full.encode_binary_preview(None),
                    },
                );
            }
            cache.insert(
                out_k.clone(),
                CachedPreview {
                    content_type: "application/octet-stream",
                    bytes: out_upsp,
                },
            );
            (orig_k, out_k)
        };

        Ok(PreviewResult {
            orig_key,
            out_key,
            width: out_frame.width,
            height: out_frame.height,
            elapsed_ms,
            is_roi,
        })
    }

    /// Process a single queued item at full resolution and write to `output_path`.
    /// Returns elapsed milliseconds (`u64`).
    pub fn export_single_sync(
        &self,
        item_id: &str,
        output_path: &Path,
        config: &PipelineConfig,
        export_config: &ExportConfig,
    ) -> Result<u64> {
        let started = Instant::now();
        let src_full = self.load_source_frame(item_id)?;
        let (_, out_frame, _) = self.process_item_frame(item_id, &src_full, config, None)?;
        export_frame_to_file(&out_frame, output_path, export_config)?;
        let elapsed_ms = (started.elapsed().as_millis() as u64).max(1);
        Ok(elapsed_ms)
    }

    /// Build a `BatchPipeline` configured for the requested `ProcessingTier` (enforcing mutual
    /// eviction for AI/Diffusion and avoiding double pre/post processing in Math tier).
    pub fn build_batch_pipeline(&self, config: &PipelineConfig) -> Result<BatchPipeline> {
        let gpu = self.gpu_engine()?;
        match config.tier {
            ProcessingTier::Math => {
                // `GpuMathEngine::process` runs PreDenoise + Upscale + CLAHE + Sharpen in one GPU pass.
                Ok(BatchPipeline::new(gpu))
            }
            ProcessingTier::AiOnnx => {
                let est = self.estimate_tier_memory_bytes(config);
                self.lifecycle
                    .prepare_for_tier(ActiveModelTier::Level2Onnx, est)?;
                Ok(BatchPipeline::new(self.onnx_engine.clone())
                    .with_pre_denoise(gpu.clone())
                    .with_post_process(gpu))
            }
            ProcessingTier::Diffusion => {
                let est = self.estimate_tier_memory_bytes(config);
                self.lifecycle
                    .prepare_for_tier(ActiveModelTier::Level3Diffusion, est)?;
                Ok(BatchPipeline::new(self.diffusion_engine.clone())
                    .with_pre_denoise(gpu.clone())
                    .with_post_process(gpu))
            }
        }
    }

    /// Resolve a list of `item_ids` from the queue into `BatchInputItem` descriptors.
    pub fn resolve_batch_items(&self, item_ids: &[String]) -> Result<Vec<BatchInputItem>> {
        let queue = self.queue.read();
        let mut items = Vec::with_capacity(item_ids.len());
        for id in item_ids {
            if let Some(entry) = queue.iter().find(|e| e.info.id == *id) {
                items.push(BatchInputItem::new(entry.info.id.clone(), entry.path.clone()));
            }
        }
        if items.is_empty() {
            return Err(UpscalerError::InvalidConfig(
                "No valid queue items selected for batch export".into(),
            ));
        }
        Ok(items)
    }

    /// Run a batch export (folder or streaming ZIP) with job registration & cancellation support.
    pub async fn run_batch_export(
        &self,
        item_ids: Vec<String>,
        target: BatchOutputTarget,
        config: PipelineConfig,
        export_config: ExportConfig,
        progress_sink: Option<BatchProgressSink>,
    ) -> Result<BatchSummary> {
        let items = self.resolve_batch_items(&item_ids)?;
        let pipeline = self.build_batch_pipeline(&config)?;
        let job_id = uuid::Uuid::new_v4().to_string();
        let cancel_flag = Arc::new(AtomicBool::new(false));

        self.active_jobs
            .write()
            .insert(job_id.clone(), Arc::clone(&cancel_flag));

        let result = pipeline
            .run(
                job_id.clone(),
                items,
                config,
                export_config,
                target,
                cancel_flag,
                progress_sink,
            )
            .await;

        self.active_jobs.write().remove(&job_id);
        self.lifecycle.touch();
        result
    }

    /// Cancel an active job by `job_id`, or all active jobs when `job_id` is `"current"` or empty.
    pub fn cancel_job(&self, job_id: &str) {
        let guard = self.active_jobs.read();
        if job_id.is_empty() || job_id == "current" {
            for flag in guard.values() {
                flag.store(true, Ordering::Relaxed);
            }
        } else if let Some(flag) = guard.get(job_id) {
            flag.store(true, Ordering::Relaxed);
        }
    }

    /// List all catalog models with live on-disk status.
    pub fn list_models(&self) -> Vec<ModelDescriptor> {
        self.model_registry.read().list_models()
    }

    /// Delete a downloaded model from disk.
    pub fn delete_model(&self, model_id: &str) -> Result<()> {
        let (models_dir, model_desc) = {
            let reg = self.model_registry.read();
            let desc = reg
                .find_model(model_id)
                .ok_or_else(|| UpscalerError::ModelNotFound(model_id.to_string()))?;
            (reg.models_dir().to_path_buf(), desc)
        };
        let downloader = ModelDownloader::new(models_dir)?;
        downloader.delete_model(&model_desc)
    }
}

/// Remove superseded `:out:*`, `:roi:*`, and `:orig:roi:*` preview entries for `item_id`
/// while preserving `<item_id>:orig` and `<item_id>:thumb`.
fn purge_old_revisions(cache: &mut HashMap<String, CachedPreview>, item_id: &str) {
    let out_prefix = format!("{item_id}:out:");
    let roi_prefix = format!("{item_id}:roi:");
    let orig_roi_prefix = format!("{item_id}:orig:roi:");
    cache.retain(|k, _| {
        !k.starts_with(&out_prefix)
            && !k.starts_with(&roi_prefix)
            && !k.starts_with(&orig_roi_prefix)
    });
}

/// Adjust `ScaleMode::Custom` proportionally when previewing a cropped ROI so the ROI
/// renders at the same effective zoom scale as the full output image.
fn adjust_config_for_roi(
    config: &PipelineConfig,
    full_w: u32,
    full_h: u32,
    roi: RoiRect,
) -> PipelineConfig {
    let mut eff = config.clone();
    if let ScaleMode::Custom { .. } = config.scale {
        let (full_dst_w, full_dst_h) = config.scale.target_dimensions(full_w, full_h);
        let scale_x = full_dst_w as f64 / full_w.max(1) as f64;
        let scale_y = full_dst_h as f64 / full_h.max(1) as f64;
        let roi_dst_w = ((roi.width as f64) * scale_x).round().max(1.0) as u32;
        let roi_dst_h = ((roi.height as f64) * scale_y).round().max(1.0) as u32;
        eff.scale = ScaleMode::Custom {
            width: roi_dst_w,
            height: roi_dst_h,
            lock_aspect: false,
        };
    }
    eff
}

/// Recursively expand input paths (files and directories) into a deduplicated, sorted list of
/// supported image files (including `.heic` / `.heif` on macOS).
pub fn expand_image_paths(inputs: &[String]) -> Vec<PathBuf> {
    let mut results = Vec::new();
    let mut seen_files = HashSet::<PathBuf>::new();
    let mut visited_dirs = HashSet::<PathBuf>::new();

    for raw in inputs {
        let path = PathBuf::from(raw);
        collect_paths_recursive(
            &path,
            0,
            &mut visited_dirs,
            &mut seen_files,
            &mut results,
        );
    }

    results
}

fn collect_paths_recursive(
    path: &Path,
    depth: usize,
    visited_dirs: &mut HashSet<PathBuf>,
    seen_files: &mut HashSet<PathBuf>,
    out: &mut Vec<PathBuf>,
) {
    if depth > MAX_FOLDER_DEPTH || !path.exists() {
        return;
    }

    if path.is_file() {
        if is_supported_image_path(path) {
            let key = std::fs::canonicalize(path).unwrap_or_else(|_| path.to_path_buf());
            if seen_files.insert(key) {
                out.push(path.to_path_buf());
            }
        }
        return;
    }

    if path.is_dir() {
        let dir_key = std::fs::canonicalize(path).unwrap_or_else(|_| path.to_path_buf());
        if !visited_dirs.insert(dir_key) {
            return;
        }
        let Ok(entries) = std::fs::read_dir(path) else {
            return;
        };
        let mut children: Vec<PathBuf> = entries
            .filter_map(|e| e.ok().map(|entry| entry.path()))
            .collect();
        children.sort();
        for child in children {
            // Skip hidden macOS metadata files/folders such as `.DS_Store` or `.__*`
            if let Some(name) = child.file_name().and_then(|n| n.to_str()) {
                if name.starts_with('.') {
                    continue;
                }
            }
            collect_paths_recursive(&child, depth + 1, visited_dirs, seen_files, out);
        }
    }
}

/// Percent-decode a URL path segment (e.g. `uuid%3Aout%3A1` -> `uuid:out:1`) without extra crates.
pub fn percent_decode_path(input: &str) -> String {
    let bytes = input.as_bytes();
    let mut out = Vec::with_capacity(bytes.len());
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] == b'%' && i + 2 < bytes.len() {
            if let (Some(hi), Some(lo)) = (hex_nibble(bytes[i + 1]), hex_nibble(bytes[i + 2])) {
                out.push((hi << 4) | lo);
                i += 3;
                continue;
            }
        }
        out.push(bytes[i]);
        i += 1;
    }
    String::from_utf8_lossy(&out).into_owned()
}

fn hex_nibble(b: u8) -> Option<u8> {
    match b {
        b'0'..=b'9' => Some(b - b'0'),
        b'a'..=b'f' => Some(b - b'a' + 10),
        b'A'..=b'F' => Some(b - b'A' + 10),
        _ => None,
    }
}
