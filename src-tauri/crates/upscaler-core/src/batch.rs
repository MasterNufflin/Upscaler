use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::Arc;
use std::time::Instant;

use parking_lot::Mutex;
use tokio::sync::{mpsc, Semaphore};

use crate::alpha::{merge_rgb_alpha, split_rgb_alpha, upscale_alpha_plane};
use crate::config::{DenoiseMode, ExportConfig, PipelineConfig, SharpenMode};
use crate::error::{Result, UpscalerError};
use crate::export::{
    encode_frame_to_bytes, export_extension, export_frame_to_file, StreamingZipExporter,
};
use crate::frame::ImageFrame;
use crate::io::decode_image;
use crate::progress::{ProgressEvent, ProgressStage};
use crate::traits::{PostProcessEngine, PreDenoiseEngine, UpscaleEngine};

/// Bounded channel capacity between pipeline stages (holds at most 2 frames in flight per boundary
/// to guarantee bounded RAM usage on 16 GB unified memory machines).
pub const PIPELINE_CHANNEL_CAPACITY: usize = 2;

/// Input descriptor for a single item in a batch pipeline run.
#[derive(Debug, Clone)]
pub struct BatchInputItem {
    pub id: String,
    pub path: PathBuf,
    /// Optional output file stem (defaults to source file stem if None).
    pub output_stem: Option<String>,
}

impl BatchInputItem {
    pub fn new(id: impl Into<String>, path: impl Into<PathBuf>) -> Self {
        Self {
            id: id.into(),
            path: path.into(),
            output_stem: None,
        }
    }

    pub fn resolved_stem(&self) -> String {
        if let Some(ref stem) = self.output_stem {
            if !stem.is_empty() {
                return stem.clone();
            }
        }
        self.path
            .file_stem()
            .and_then(|s| s.to_str())
            .filter(|s| !s.is_empty())
            .unwrap_or("image")
            .to_string()
    }
}

/// Destination for batch-exported frames.
#[derive(Debug, Clone)]
pub enum BatchOutputTarget {
    /// Write each completed image into this directory.
    Folder(PathBuf),
    /// Stream each completed image directly into a single ZIP archive on disk.
    Zip(PathBuf),
}

/// Per-item completion record.
#[derive(Debug, Clone)]
pub struct BatchItemResult {
    pub item_id: String,
    pub output_name: String,
    pub width: u32,
    pub height: u32,
    pub bytes_written: u64,
    pub elapsed_ms: u64,
}

/// Per-item failure record.
#[derive(Debug, Clone)]
pub struct BatchItemFailure {
    pub item_id: String,
    pub error: String,
}

/// Final summary returned when a 3-stage batch pipeline completes or is cancelled.
#[derive(Debug, Clone)]
pub struct BatchSummary {
    pub job_id: String,
    pub total_items: usize,
    pub completed: Vec<BatchItemResult>,
    pub failed: Vec<BatchItemFailure>,
    pub cancelled: bool,
    pub total_bytes_written: u64,
    pub total_elapsed_ms: u64,
}

/// Compute the CPU encode thread count for a given core count and eco-mode setting.
/// Eco-mode caps CPU encode threads to `(cpu_cores / 2).max(2)` to leave thermal headroom
/// on passive-cooled laptops (e.g. MacBook Air M4).
pub fn encode_thread_count_for_cores(cpu_cores: usize, eco_mode: bool) -> usize {
    if eco_mode {
        (cpu_cores / 2).max(2)
    } else {
        cpu_cores.max(1)
    }
}

/// Compute the CPU encode thread count for the current machine.
pub fn encode_thread_count(eco_mode: bool) -> usize {
    let cores = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(4);
    encode_thread_count_for_cores(cores, eco_mode)
}

/// Optional progress sink callback receiving every `ProgressEvent` emitted by the pipeline.
pub type BatchProgressSink = Arc<dyn Fn(ProgressEvent) + Send + Sync>;

struct Stage1Output {
    item: BatchInputItem,
    rgb_frame: ImageFrame,
    alpha_plane: Option<Vec<u8>>,
    src_width: u32,
    src_height: u32,
    item_started: Instant,
}

struct Stage2Output {
    item: BatchInputItem,
    upscaled_rgb: ImageFrame,
    upscaled_alpha: Option<Vec<u8>>,
    item_started: Instant,
}

/// 3-stage asynchronous bounded-channel batch pipeline:
///
/// 1. **Stage 1 — CPU Decode Pool** (2 concurrent decode tasks, bounded channel capacity 2):
///    File read → decode (JPEG/PNG/WebP/BMP/TIFF/HEIC) → optional pre-denoise → alpha split/unbleed.
/// 2. **Stage 2 — Exclusive Inference Worker**:
///    Exclusively invokes `UpscaleEngine` on GPU/ANE without contention while Stage 1 prefetches
///    and Stage 3 encodes in parallel.
/// 3. **Stage 3 — Post & Encode Pool** (`rayon` pool with Eco-mode thread cap):
///    Optional CLAHE/CAS post-processing → alpha merge → PNG/JPEG/WebP encode → folder or streaming ZIP write.
pub struct BatchPipeline {
    upscale_engine: Arc<dyn UpscaleEngine>,
    pre_denoise_engine: Option<Arc<dyn PreDenoiseEngine>>,
    post_process_engine: Option<Arc<dyn PostProcessEngine>>,
}

impl BatchPipeline {
    pub fn new(upscale_engine: Arc<dyn UpscaleEngine>) -> Self {
        Self {
            upscale_engine,
            pre_denoise_engine: None,
            post_process_engine: None,
        }
    }

    pub fn with_pre_denoise(mut self, engine: Arc<dyn PreDenoiseEngine>) -> Self {
        self.pre_denoise_engine = Some(engine);
        self
    }

    pub fn with_post_process(mut self, engine: Arc<dyn PostProcessEngine>) -> Self {
        self.post_process_engine = Some(engine);
        self
    }

    /// Execute the 3-stage batch pipeline over `items`.
    pub async fn run(
        &self,
        job_id: String,
        items: Vec<BatchInputItem>,
        pipeline_config: PipelineConfig,
        export_config: ExportConfig,
        target: BatchOutputTarget,
        cancel_flag: Arc<AtomicBool>,
        progress_sink: Option<BatchProgressSink>,
    ) -> Result<BatchSummary> {
        let total_items = items.len();
        let batch_started = Instant::now();

        if total_items == 0 {
            return Ok(BatchSummary {
                job_id,
                total_items: 0,
                completed: Vec::new(),
                failed: Vec::new(),
                cancelled: cancel_flag.load(Ordering::Relaxed),
                total_bytes_written: 0,
                total_elapsed_ms: 0,
            });
        }

        // Prepare output target up front so invalid paths fail fast before doing GPU work.
        let zip_exporter: Option<Arc<Mutex<Option<StreamingZipExporter>>>> = match &target {
            BatchOutputTarget::Folder(dir) => {
                std::fs::create_dir_all(dir)?;
                None
            }
            BatchOutputTarget::Zip(zip_path) => {
                let exporter = StreamingZipExporter::create(zip_path)?;
                Some(Arc::new(Mutex::new(Some(exporter))))
            }
        };

        let eco = pipeline_config.eco_mode || export_config.eco_mode;
        let encode_threads = encode_thread_count(eco);
        let rayon_pool = Arc::new(
            rayon::ThreadPoolBuilder::new()
                .num_threads(encode_threads)
                .thread_name(|i| format!("upscaler-encode-{i}"))
                .build()
                .map_err(|e| UpscalerError::Other(format!("Failed to build encode thread pool: {e}")))?,
        );

        let completed_counter = Arc::new(AtomicUsize::new(0));
        let completed_items: Arc<Mutex<Vec<BatchItemResult>>> = Arc::new(Mutex::new(Vec::new()));
        let failed_items: Arc<Mutex<Vec<BatchItemFailure>>> = Arc::new(Mutex::new(Vec::new()));

        let emit = {
            let job_id = job_id.clone();
            let sink = progress_sink.clone();
            let completed_counter = completed_counter.clone();
            Arc::new(
                move |item_id: &str,
                      stage: ProgressStage,
                      item_progress: f32,
                      item_elapsed_ms: u64,
                      message: Option<String>| {
                    let Some(ref cb) = sink else {
                        return;
                    };
                    let done = completed_counter.load(Ordering::Relaxed);
                    let batch_elapsed_ms = batch_started.elapsed().as_millis() as u64;
                    let eta_ms = compute_eta_ms(done, total_items, item_progress, batch_elapsed_ms);
                    cb(ProgressEvent {
                        job_id: job_id.clone(),
                        item_id: item_id.to_string(),
                        stage,
                        progress: item_progress.clamp(0.0, 1.0),
                        elapsed_ms: item_elapsed_ms,
                        eta_ms,
                        message,
                    });
                },
            )
        };

        // Bounded channels between stages (capacity 2 each).
        let (tx_decode_to_infer, mut rx_decode_to_infer) =
            mpsc::channel::<Stage1Output>(PIPELINE_CHANNEL_CAPACITY);
        let (tx_infer_to_encode, mut rx_infer_to_encode) =
            mpsc::channel::<Stage2Output>(PIPELINE_CHANNEL_CAPACITY);

        // ------------------------------------------------------------------
        // Stage 1: CPU Decode Pool (2 concurrent workers, bounded channel 2)
        // ------------------------------------------------------------------
        let stage1_handle = {
            let cancel = cancel_flag.clone();
            let pre_denoise_engine = self.pre_denoise_engine.clone();
            let pre_denoise_cfg = pipeline_config.pre_denoise.clone();
            let emit = emit.clone();
            let failed = failed_items.clone();
            let completed_counter = completed_counter.clone();

            tokio::spawn(async move {
                let decode_sem = Arc::new(Semaphore::new(PIPELINE_CHANNEL_CAPACITY));
                let mut tasks = Vec::with_capacity(items.len());

                for item in items {
                    if cancel.load(Ordering::Relaxed) {
                        emit(&item.id, ProgressStage::Cancelled, 0.0, 0, Some("Cancelled".into()));
                        continue;
                    }

                    let permit = match decode_sem.clone().acquire_owned().await {
                        Ok(p) => p,
                        Err(_) => break,
                    };
                    let tx = tx_decode_to_infer.clone();
                    let cancel = cancel.clone();
                    let pre_denoise_engine = pre_denoise_engine.clone();
                    let pre_denoise_cfg = pre_denoise_cfg.clone();
                    let emit = emit.clone();
                    let failed = failed.clone();
                    let completed_counter = completed_counter.clone();

                    tasks.push(tokio::spawn(async move {
                        let _permit = permit;
                        if cancel.load(Ordering::Relaxed) {
                            emit(&item.id, ProgressStage::Cancelled, 0.0, 0, None);
                            return;
                        }

                        let item_started = Instant::now();
                        emit(&item.id, ProgressStage::Decoding, 0.05, 0, None);

                        let path = item.path.clone();
                        let decode_res = tokio::task::spawn_blocking(move || decode_image(&path))
                            .await
                            .map_err(|e| UpscalerError::Other(format!("Decode task panicked: {e}")))
                            .and_then(|r| r);

                        let mut frame = match decode_res {
                            Ok(f) => f,
                            Err(e) => {
                                let msg = e.to_string();
                                failed.lock().push(BatchItemFailure {
                                    item_id: item.id.clone(),
                                    error: msg.clone(),
                                });
                                completed_counter.fetch_add(1, Ordering::Relaxed);
                                emit(
                                    &item.id,
                                    ProgressStage::Failed,
                                    1.0,
                                    item_started.elapsed().as_millis() as u64,
                                    Some(msg),
                                );
                                return;
                            }
                        };

                        if cancel.load(Ordering::Relaxed) {
                            emit(
                                &item.id,
                                ProgressStage::Cancelled,
                                0.0,
                                item_started.elapsed().as_millis() as u64,
                                None,
                            );
                            return;
                        }

                        // Optional pre-denoise at source resolution
                        if pre_denoise_cfg.mode != DenoiseMode::Off {
                            if let Some(ref denoise) = pre_denoise_engine {
                                emit(
                                    &item.id,
                                    ProgressStage::PreDenoise,
                                    0.15,
                                    item_started.elapsed().as_millis() as u64,
                                    None,
                                );
                                let denoise = denoise.clone();
                                let cfg = pre_denoise_cfg.clone();
                                let denoise_res = tokio::task::spawn_blocking(move || {
                                    denoise.apply_pre_denoise(&frame, &cfg)
                                })
                                .await
                                .map_err(|e| {
                                    UpscalerError::Other(format!("Pre-denoise panicked: {e}"))
                                })
                                .and_then(|r| r);

                                match denoise_res {
                                    Ok(denoised) => frame = denoised,
                                    Err(e) => {
                                        let msg = e.to_string();
                                        failed.lock().push(BatchItemFailure {
                                            item_id: item.id.clone(),
                                            error: msg.clone(),
                                        });
                                        completed_counter.fetch_add(1, Ordering::Relaxed);
                                        emit(
                                            &item.id,
                                            ProgressStage::Failed,
                                            1.0,
                                            item_started.elapsed().as_millis() as u64,
                                            Some(msg),
                                        );
                                        return;
                                    }
                                }
                            }
                        }

                        // Split alpha with premultiplied edge-color dilation (unbleed)
                        let src_width = frame.width;
                        let src_height = frame.height;
                        let split_res =
                            tokio::task::spawn_blocking(move || split_rgb_alpha(&frame))
                                .await
                                .map_err(|e| {
                                    UpscalerError::Other(format!("Alpha split panicked: {e}"))
                                })
                                .and_then(|r| r);

                        let split = match split_res {
                            Ok(s) => s,
                            Err(e) => {
                                let msg = e.to_string();
                                failed.lock().push(BatchItemFailure {
                                    item_id: item.id.clone(),
                                    error: msg.clone(),
                                });
                                completed_counter.fetch_add(1, Ordering::Relaxed);
                                emit(
                                    &item.id,
                                    ProgressStage::Failed,
                                    1.0,
                                    item_started.elapsed().as_millis() as u64,
                                    Some(msg),
                                );
                                return;
                            }
                        };

                        let payload = Stage1Output {
                            item,
                            rgb_frame: split.rgb_frame,
                            alpha_plane: split.alpha_plane,
                            src_width,
                            src_height,
                            item_started,
                        };

                        let _ = tx.send(payload).await;
                    }));
                }

                for t in tasks {
                    let _ = t.await;
                }
                drop(tx_decode_to_infer);
            })
        };

        // ------------------------------------------------------------------
        // Stage 2: Exclusive Inference Worker (GPU / ANE)
        // ------------------------------------------------------------------
        let stage2_handle = {
            let engine = self.upscale_engine.clone();
            let config = pipeline_config.clone();
            let cancel = cancel_flag.clone();
            let emit = emit.clone();
            let failed = failed_items.clone();
            let completed_counter = completed_counter.clone();

            tokio::spawn(async move {
                while let Some(s1) = rx_decode_to_infer.recv().await {
                    if cancel.load(Ordering::Relaxed) {
                        emit(
                            &s1.item.id,
                            ProgressStage::Cancelled,
                            0.0,
                            s1.item_started.elapsed().as_millis() as u64,
                            None,
                        );
                        continue;
                    }

                    emit(
                        &s1.item.id,
                        ProgressStage::Upscaling,
                        0.25,
                        s1.item_started.elapsed().as_millis() as u64,
                        None,
                    );

                    let engine = engine.clone();
                    let cfg = config.clone();
                    let item_id = s1.item.id.clone();
                    let item_started = s1.item_started;
                    let emit_cb = emit.clone();

                    let infer_res = tokio::task::spawn_blocking(move || {
                        let cb = |p: f32, msg: &str| {
                            let scaled_p = 0.25 + p.clamp(0.0, 1.0) * 0.50;
                            emit_cb(
                                &item_id,
                                ProgressStage::Upscaling,
                                scaled_p,
                                item_started.elapsed().as_millis() as u64,
                                if msg.is_empty() {
                                    None
                                } else {
                                    Some(msg.to_string())
                                },
                            );
                        };
                        let upscaled_rgb = engine.process(&s1.rgb_frame, &cfg, Some(&cb))?;
                        let upscaled_alpha = match s1.alpha_plane {
                            Some(ref alpha) => Some(upscale_alpha_plane(
                                alpha,
                                s1.src_width,
                                s1.src_height,
                                upscaled_rgb.width,
                                upscaled_rgb.height,
                            )?),
                            None => None,
                        };
                        Ok::<(ImageFrame, Option<Vec<u8>>), UpscalerError>((
                            upscaled_rgb,
                            upscaled_alpha,
                        ))
                    })
                    .await
                    .map_err(|e| UpscalerError::Other(format!("Inference task panicked: {e}")))
                    .and_then(|r| r);

                    match infer_res {
                        Ok((upscaled_rgb, upscaled_alpha)) => {
                            if cancel.load(Ordering::Relaxed) {
                                emit(
                                    &s1.item.id,
                                    ProgressStage::Cancelled,
                                    0.0,
                                    s1.item_started.elapsed().as_millis() as u64,
                                    None,
                                );
                                continue;
                            }
                            let _ = tx_infer_to_encode
                                .send(Stage2Output {
                                    item: s1.item,
                                    upscaled_rgb,
                                    upscaled_alpha,
                                    item_started: s1.item_started,
                                })
                                .await;
                        }
                        Err(e) => {
                            let msg = e.to_string();
                            failed.lock().push(BatchItemFailure {
                                item_id: s1.item.id.clone(),
                                error: msg.clone(),
                            });
                            completed_counter.fetch_add(1, Ordering::Relaxed);
                            emit(
                                &s1.item.id,
                                ProgressStage::Failed,
                                1.0,
                                s1.item_started.elapsed().as_millis() as u64,
                                Some(msg),
                            );
                        }
                    }
                }
                drop(tx_infer_to_encode);
            })
        };

        // ------------------------------------------------------------------
        // Stage 3: Post-Process & Encode Pool (rayon with Eco-mode cap)
        // ------------------------------------------------------------------
        let stage3_handle = {
            let post_engine = self.post_process_engine.clone();
            let clahe_cfg = pipeline_config.clahe.clone();
            let sharpen_cfg = pipeline_config.sharpen.clone();
            let export_cfg = export_config.clone();
            let target = target.clone();
            let zip_exporter = zip_exporter.clone();
            let rayon_pool = rayon_pool.clone();
            let cancel = cancel_flag.clone();
            let emit = emit.clone();
            let completed = completed_items.clone();
            let failed = failed_items.clone();
            let completed_counter = completed_counter.clone();

            tokio::spawn(async move {
                // Allow bounded concurrency in encode pool while preserving streaming ZIP safety.
                let encode_sem = Arc::new(Semaphore::new(encode_threads.max(1)));
                let mut tasks = Vec::new();
                let used_folder_names = Arc::new(Mutex::new(std::collections::HashSet::<String>::new()));

                while let Some(s2) = rx_infer_to_encode.recv().await {
                    if cancel.load(Ordering::Relaxed) {
                        emit(
                            &s2.item.id,
                            ProgressStage::Cancelled,
                            0.0,
                            s2.item_started.elapsed().as_millis() as u64,
                            None,
                        );
                        continue;
                    }

                    let permit = match encode_sem.clone().acquire_owned().await {
                        Ok(p) => p,
                        Err(_) => break,
                    };

                    let post_engine = post_engine.clone();
                    let clahe_cfg = clahe_cfg.clone();
                    let sharpen_cfg = sharpen_cfg.clone();
                    let export_cfg = export_cfg.clone();
                    let target = target.clone();
                    let zip_exporter = zip_exporter.clone();
                    let rayon_pool = rayon_pool.clone();
                    let cancel = cancel.clone();
                    let emit = emit.clone();
                    let completed = completed.clone();
                    let failed = failed.clone();
                    let completed_counter = completed_counter.clone();
                    let used_folder_names = used_folder_names.clone();

                    tasks.push(tokio::spawn(async move {
                        let _permit = permit;
                        let item_id = s2.item.id.clone();
                        let item_started = s2.item_started;

                        let needs_post = post_engine.is_some()
                            && (clahe_cfg.enabled || sharpen_cfg.mode != SharpenMode::Off);

                        if needs_post {
                            emit(
                                &item_id,
                                ProgressStage::PostProcess,
                                0.80,
                                item_started.elapsed().as_millis() as u64,
                                None,
                            );
                        }

                        emit(
                            &item_id,
                            ProgressStage::Encoding,
                            0.88,
                            item_started.elapsed().as_millis() as u64,
                            None,
                        );

                        let ext = export_extension(export_cfg.format);
                        let base_filename = format!("{}_upscaled.{ext}", s2.item.resolved_stem());

                        // Run post-processing, alpha merge, and image encoding inside the Eco-capped rayon pool.
                        let (done_tx, done_rx) = tokio::sync::oneshot::channel();
                        let post_res_fn = move || -> Result<(String, u32, u32, u64)> {
                            if cancel.load(Ordering::Relaxed) {
                                return Err(UpscalerError::Cancelled);
                            }

                            let mut frame = s2.upscaled_rgb;
                            if needs_post {
                                if let Some(ref post) = post_engine {
                                    frame = post.apply_post_process(&frame, &clahe_cfg, &sharpen_cfg)?;
                                }
                            }

                            if let Some(ref alpha) = s2.upscaled_alpha {
                                frame = merge_rgb_alpha(&frame, alpha)?;
                            }

                            let w = frame.width;
                            let h = frame.height;

                            match target {
                                BatchOutputTarget::Folder(ref dir) => {
                                    let unique_name = deduplicate_filename(
                                        &mut used_folder_names.lock(),
                                        &base_filename,
                                    );
                                    let out_path = dir.join(&unique_name);
                                    let bytes = export_frame_to_file(&frame, &out_path, &export_cfg)?;
                                    Ok((unique_name, w, h, bytes))
                                }
                                BatchOutputTarget::Zip(_) => {
                                    let encoded = encode_frame_to_bytes(&frame, &export_cfg)?;
                                    let Some(ref zip_arc) = zip_exporter else {
                                        return Err(UpscalerError::Encode(
                                            "Missing StreamingZipExporter".into(),
                                        ));
                                    };
                                    let mut guard = zip_arc.lock();
                                    let exporter = guard.as_mut().ok_or_else(|| {
                                        UpscalerError::Encode("ZIP exporter already finalized".into())
                                    })?;
                                    let bytes =
                                        exporter.write_encoded_entry(&base_filename, &encoded)?;
                                    Ok((base_filename, w, h, bytes))
                                }
                            }
                        };

                        rayon_pool.spawn(move || {
                            let _ = done_tx.send(post_res_fn());
                        });

                        let res = done_rx
                            .await
                            .map_err(|_| UpscalerError::Other("Encode worker dropped".into()))
                            .and_then(|r| r);

                        let elapsed_ms = item_started.elapsed().as_millis() as u64;
                        match res {
                            Ok((output_name, width, height, bytes_written)) => {
                                completed.lock().push(BatchItemResult {
                                    item_id: item_id.clone(),
                                    output_name,
                                    width,
                                    height,
                                    bytes_written,
                                    elapsed_ms,
                                });
                                completed_counter.fetch_add(1, Ordering::Relaxed);
                                emit(&item_id, ProgressStage::Completed, 1.0, elapsed_ms, None);
                            }
                            Err(UpscalerError::Cancelled) => {
                                emit(&item_id, ProgressStage::Cancelled, 0.0, elapsed_ms, None);
                            }
                            Err(e) => {
                                let msg = e.to_string();
                                failed.lock().push(BatchItemFailure {
                                    item_id: item_id.clone(),
                                    error: msg.clone(),
                                });
                                completed_counter.fetch_add(1, Ordering::Relaxed);
                                emit(
                                    &item_id,
                                    ProgressStage::Failed,
                                    1.0,
                                    elapsed_ms,
                                    Some(msg),
                                );
                            }
                        }
                    }));
                }

                for t in tasks {
                    let _ = t.await;
                }
            })
        };

        let _ = stage1_handle.await;
        let _ = stage2_handle.await;
        let _ = stage3_handle.await;

        // Finalize streaming ZIP archive if targeting ZIP.
        if let Some(zip_arc) = zip_exporter {
            let exporter = zip_arc.lock().take();
            if let Some(exp) = exporter {
                exp.finish()?;
            }
        }

        let completed = completed_items.lock().clone();
        let failed = failed_items.lock().clone();
        let total_bytes_written = completed.iter().map(|c| c.bytes_written).sum();

        Ok(BatchSummary {
            job_id,
            total_items,
            completed,
            failed,
            cancelled: cancel_flag.load(Ordering::Relaxed),
            total_bytes_written,
            total_elapsed_ms: batch_started.elapsed().as_millis() as u64,
        })
    }
}

fn deduplicate_filename(used: &mut std::collections::HashSet<String>, desired: &str) -> String {
    if used.insert(desired.to_string()) {
        return desired.to_string();
    }
    let (stem, ext) = match desired.rsplit_once('.') {
        Some((s, e)) => (s.to_string(), format!(".{e}")),
        None => (desired.to_string(), String::new()),
    };
    let mut idx = 2usize;
    loop {
        let candidate = format!("{stem}_{idx}{ext}");
        if used.insert(candidate.clone()) {
            return candidate;
        }
        idx += 1;
    }
}

/// Estimate remaining time in milliseconds for a batch job based on elapsed time and progress.
pub fn compute_eta_ms(
    completed_items: usize,
    total_items: usize,
    current_item_progress: f32,
    batch_elapsed_ms: u64,
) -> Option<u64> {
    if total_items == 0 {
        return Some(0);
    }
    let effective_done = (completed_items as f64) + (current_item_progress.clamp(0.0, 1.0) as f64);
    if effective_done < 0.05 || batch_elapsed_ms == 0 {
        return None;
    }
    let remaining = (total_items as f64 - effective_done).max(0.0);
    let ms_per_item = (batch_elapsed_ms as f64) / effective_done;
    Some((ms_per_item * remaining).round() as u64)
}
