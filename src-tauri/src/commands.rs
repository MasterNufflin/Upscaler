use std::path::PathBuf;
use std::sync::atomic::AtomicBool;
use std::sync::Arc;
use std::time::{Duration, Instant};

use tauri::{AppHandle, Emitter, State};
use upscaler_core::{
    built_in_presets, BatchItemInfo, BatchOutputTarget, BatchProgressSink, ExportConfig,
    HardwareInfo, ModelDescriptor, PipelineConfig, Preset, ProgressEvent, ProgressStage, RoiRect,
    UpscalerError,
};
use upscaler_models::ModelDownloader;

use crate::state::{AppState, ModelDownloadEvent, PreviewResult};

/// Tauri event name for batch pipeline progress updates.
pub const EVENT_UPSCALER_PROGRESS: &str = "upscaler:progress";
/// Tauri event name for model download progress updates.
pub const EVENT_MODEL_DOWNLOAD: &str = "upscaler:model-download";

/// 1. Return all built-in Level 1 presets.
#[tauri::command]
pub fn get_presets() -> Vec<Preset> {
    built_in_presets()
}

/// 2. Return real hardware info populated with `GpuMathEngine::adapter_info()` and `ModelLifecycleManager` RAM budget.
#[tauri::command]
pub async fn get_hardware_info(state: State<'_, AppState>) -> Result<HardwareInfo, UpscalerError> {
    let st = state.inner().clone();
    tokio::task::spawn_blocking(move || st.hardware_info())
        .await
        .map_err(|e| UpscalerError::Other(format!("Hardware probe task panicked: {e}")))
}

/// 3. Recursively expand files/folders, probe metadata, generate thumbnails, cache source `preview://` frames.
#[tauri::command]
pub async fn add_files_to_queue(
    paths: Vec<String>,
    config: PipelineConfig,
    state: State<'_, AppState>,
) -> Result<Vec<BatchItemInfo>, UpscalerError> {
    let st = state.inner().clone();
    tokio::task::spawn_blocking(move || st.add_files_sync(paths, &config))
        .await
        .map_err(|e| UpscalerError::Other(format!("Queue ingest task panicked: {e}")))?
}

/// 4. Remove a single item from the queue and free all cached frames/previews for it.
#[tauri::command]
pub fn remove_queue_item(item_id: String, state: State<'_, AppState>) {
    state.remove_queue_item(&item_id);
}

/// 4b. Make sure the full-res original is cached for `preview://` and return its key.
#[tauri::command]
pub async fn prepare_original(
    item_id: String,
    state: State<'_, AppState>,
) -> Result<String, UpscalerError> {
    let st = state.inner().clone();
    tokio::task::spawn_blocking(move || st.prepare_original(&item_id))
        .await
        .map_err(|e| UpscalerError::Other(format!("Prepare original task panicked: {e}")))?
}

/// 5. Clear the entire queue and release all cached frames/previews.
#[tauri::command]
pub fn clear_queue(state: State<'_, AppState>) {
    state.clear_queue();
}

/// 6. Render a full or ROI preview using the selected tier (Math / ONNX / Diffusion),
/// enforcing mutual model eviction and raw-AI-output caching for <5ms CLAHE/CAS updates.
#[tauri::command]
pub async fn render_preview(
    item_id: String,
    config: PipelineConfig,
    roi: Option<RoiRect>,
    app: AppHandle,
    state: State<'_, AppState>,
) -> Result<PreviewResult, UpscalerError> {
    let st = state.inner().clone();
    tokio::task::spawn_blocking(move || {
        let started = Instant::now();
        let cb_item_id = item_id.clone();
        let cb_app = app.clone();
        let cb = move |progress: f32, msg: &str| {
            let p = progress.clamp(0.0, 1.0);
            let elapsed_ms = started.elapsed().as_millis() as u64;
            let eta_ms = if p >= 0.05 && p < 0.995 && elapsed_ms >= 100 {
                let remaining = (elapsed_ms as f64) * ((1.0 - p as f64) / (p as f64));
                Some(remaining.round() as u64)
            } else {
                None
            };
            let ev = ProgressEvent {
                job_id: "preview".to_string(),
                item_id: cb_item_id.clone(),
                stage: if p >= 1.0 {
                    ProgressStage::Completed
                } else {
                    ProgressStage::Upscaling
                },
                progress: p,
                elapsed_ms,
                eta_ms,
                message: Some(msg.to_string()),
            };
            let _ = cb_app.emit(EVENT_UPSCALER_PROGRESS, &ev);
        };
        st.render_preview_sync_with_progress(&item_id, &config, roi, Some(&cb))
    })
    .await
    .map_err(|e| UpscalerError::Other(format!("Preview render task panicked: {e}")))?
}

/// 6b. Cooperatively cancel the currently running preview render between tiles.
#[tauri::command]
pub fn cancel_preview(state: State<'_, AppState>) {
    state.cancel_preview();
}

/// 7. Process and export a single queued item at full resolution to `output_path`.
/// Returns elapsed milliseconds (`u64`).
#[tauri::command]
pub async fn export_single(
    item_id: String,
    output_path: String,
    config: PipelineConfig,
    export_config: ExportConfig,
    state: State<'_, AppState>,
) -> Result<u64, UpscalerError> {
    let st = state.inner().clone();
    let out = PathBuf::from(output_path);
    tokio::task::spawn_blocking(move || {
        st.export_single_sync(&item_id, &out, &config, &export_config)
    })
    .await
    .map_err(|e| UpscalerError::Other(format!("Single export task panicked: {e}")))?
}

/// 8. Run `BatchPipeline` asynchronously exporting all `item_ids` into `output_dir`,
/// streaming `"upscaler:progress"` Tauri events and returning the `job_id`.
#[tauri::command]
pub async fn export_batch_folder(
    item_ids: Vec<String>,
    output_dir: String,
    config: PipelineConfig,
    export_config: ExportConfig,
    app: AppHandle,
    state: State<'_, AppState>,
) -> Result<String, UpscalerError> {
    let sink: BatchProgressSink = Arc::new(move |ev: ProgressEvent| {
        let _ = app.emit(EVENT_UPSCALER_PROGRESS, &ev);
    });

    let out_display = output_dir.clone();
    let summary = state
        .run_batch_export(
            item_ids,
            BatchOutputTarget::Folder(PathBuf::from(output_dir)),
            config,
            export_config,
            Some(sink),
        )
        .await?;

    if summary.cancelled {
        return Err(UpscalerError::Cancelled);
    }
    if summary.completed.is_empty() && !summary.failed.is_empty() {
        return Err(UpscalerError::Other(
            summary
                .failed
                .first()
                .map(|f| f.error.clone())
                .unwrap_or_else(|| "All batch items failed".into()),
        ));
    }

    Ok(out_display)
}

/// 9. Run `BatchPipeline` asynchronously streaming all `item_ids` directly into a ZIP archive on disk,
/// emitting `"upscaler:progress"` Tauri events and returning the `job_id`.
#[tauri::command]
pub async fn export_batch_zip(
    item_ids: Vec<String>,
    zip_path: String,
    config: PipelineConfig,
    export_config: ExportConfig,
    app: AppHandle,
    state: State<'_, AppState>,
) -> Result<String, UpscalerError> {
    let sink: BatchProgressSink = Arc::new(move |ev: ProgressEvent| {
        let _ = app.emit(EVENT_UPSCALER_PROGRESS, &ev);
    });

    let zip_display = zip_path.clone();
    let summary = state
        .run_batch_export(
            item_ids,
            BatchOutputTarget::Zip(PathBuf::from(zip_path)),
            config,
            export_config,
            Some(sink),
        )
        .await?;

    if summary.cancelled {
        return Err(UpscalerError::Cancelled);
    }
    if summary.completed.is_empty() && !summary.failed.is_empty() {
        return Err(UpscalerError::Other(
            summary
                .failed
                .first()
                .map(|f| f.error.clone())
                .unwrap_or_else(|| "All batch ZIP items failed".into()),
        ));
    }

    Ok(zip_display)
}

/// 10. Cancel an active batch export or download job (`job_id` or `"current"`).
#[tauri::command]
pub fn cancel_job(job_id: String, state: State<'_, AppState>) {
    state.cancel_job(&job_id);
}

/// 11. List all catalog models with live on-disk installation status and hardware badges.
#[tauri::command]
pub fn list_models(state: State<'_, AppState>) -> Vec<ModelDescriptor> {
    state.list_models()
}

/// 12. Download a model using HTTP Range resume in a background task, emitting
/// `"upscaler:model-download"` events with `{ modelId, downloadedBytes, totalBytes, status }`.
#[tauri::command]
pub async fn download_model(
    model_id: String,
    app: AppHandle,
    state: State<'_, AppState>,
) -> Result<String, UpscalerError> {
    let (models_dir, model_desc) = {
        let reg = state.model_registry.read();
        let desc = reg
            .find_model(&model_id)
            .ok_or_else(|| UpscalerError::ModelNotFound(model_id.clone()))?;
        (reg.models_dir().to_path_buf(), desc)
    };

    let job_key = format!("download:{model_id}");
    let cancel_flag = Arc::new(AtomicBool::new(false));
    state
        .active_jobs
        .write()
        .insert(job_key.clone(), Arc::clone(&cancel_flag));

    let _ = app.emit(
        EVENT_MODEL_DOWNLOAD,
        ModelDownloadEvent {
            model_id: model_id.clone(),
            downloaded_bytes: 0,
            total_bytes: model_desc.size_bytes,
            status: "downloading".into(),
        },
    );

    let app_for_task = app.clone();
    let model_id_for_task = model_id.clone();
    let cancel_for_task = Arc::clone(&cancel_flag);

    let handle = tokio::spawn(async move {
        let downloader = ModelDownloader::new(models_dir)?;
        let mut last_emit = Instant::now()
            .checked_sub(Duration::from_secs(1))
            .unwrap_or_else(Instant::now);

        let saved_path = downloader
            .download_model(&model_desc, Some(cancel_for_task), |prog| {
                let finished = prog.total_bytes > 0 && prog.downloaded_bytes >= prog.total_bytes;
                if finished || last_emit.elapsed() >= Duration::from_millis(60) {
                    last_emit = Instant::now();
                    let _ = app_for_task.emit(
                        EVENT_MODEL_DOWNLOAD,
                        ModelDownloadEvent {
                            model_id: prog.model_id,
                            downloaded_bytes: prog.downloaded_bytes,
                            total_bytes: prog.total_bytes,
                            status: "downloading".into(),
                        },
                    );
                }
            })
            .await?;

        let final_size = tokio::fs::metadata(&saved_path)
            .await
            .map(|m| m.len())
            .unwrap_or(model_desc.size_bytes);

        let _ = app_for_task.emit(
            EVENT_MODEL_DOWNLOAD,
            ModelDownloadEvent {
                model_id: model_id_for_task,
                downloaded_bytes: final_size,
                total_bytes: final_size,
                status: "completed".into(),
            },
        );

        Ok::<PathBuf, UpscalerError>(saved_path)
    });

    let join_res = handle
        .await
        .map_err(|e| UpscalerError::Download(format!("Model download task panicked: {e}")));

    state.active_jobs.write().remove(&job_key);

    match join_res {
        Ok(Ok(saved_path)) => Ok(saved_path.to_string_lossy().into_owned()),
        Ok(Err(err)) => {
            let _ = app.emit(
                EVENT_MODEL_DOWNLOAD,
                ModelDownloadEvent {
                    model_id,
                    downloaded_bytes: 0,
                    total_bytes: 0,
                    status: format!("error: {err}"),
                },
            );
            Err(err)
        }
        Err(err) => {
            let _ = app.emit(
                EVENT_MODEL_DOWNLOAD,
                ModelDownloadEvent {
                    model_id,
                    downloaded_bytes: 0,
                    total_bytes: 0,
                    status: format!("error: {err}"),
                },
            );
            Err(err)
        }
    }
}

/// 13. Delete a downloaded model (and any `.part` file) from disk.
#[tauri::command]
pub fn delete_model(model_id: String, state: State<'_, AppState>) -> Result<(), UpscalerError> {
    state.delete_model(&model_id)
}

/// 14. Synchronize native application menu bar with the active UI language (`"en"` | `"ru"`).
#[tauri::command]
pub fn set_language(lang: String, app: AppHandle) -> Result<(), UpscalerError> {
    let norm = crate::menu::normalize_language(&lang);
    let menu = crate::menu::build_app_menu(&app, norm)
        .map_err(|e| UpscalerError::Other(format!("Failed to build app menu: {e}")))?;
    app.set_menu(menu)
        .map_err(|e| UpscalerError::Other(format!("Failed to update app menu: {e}")))?;
    Ok(())
}
