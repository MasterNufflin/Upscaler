use std::fs::File;
use std::io::{BufReader, Read};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;

use futures_util::StreamExt;
use reqwest::header::{CONTENT_RANGE, RANGE};
use reqwest::StatusCode;
use sha2::{Digest, Sha256};
use tokio::fs::OpenOptions;
use tokio::io::AsyncWriteExt;

use upscaler_core::{ModelDescriptor, Result, UpscalerError};

use crate::catalog::{
    is_seedvr2_bundle_complete, sd_cli_binary_path, sd_cpp_release_archive_url,
    seedvr2_python_binary_path, seedvr2_runtime_ready_marker, uv_binary_path,
    uv_release_archive_url, MODEL_ID_SEEDVR2, MODEL_ID_Z_IMAGE_TURBO, SEEDVR2_RUNTIME_ZIP_URL,
    SEEDVR2_VAE_ESTIMATED_BYTES, SEEDVR2_VAE_FILENAME, SEEDVR2_VAE_URL, Z_IMAGE_TURBO_LLM_FILENAME,
    Z_IMAGE_TURBO_LLM_SIZE_BYTES, Z_IMAGE_TURBO_LLM_URL, Z_IMAGE_TURBO_VAE_FILENAME,
    Z_IMAGE_TURBO_VAE_SIZE_BYTES, Z_IMAGE_TURBO_VAE_URL,
};

/// Streaming progress payload emitted while downloading a model.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DownloadProgress {
    pub model_id: String,
    pub downloaded_bytes: u64,
    pub total_bytes: u64,
    pub resumed: bool,
}

/// Streaming SHA-256 computation over a file on disk (256 KB buffer; never loads multi-GB
/// models into RAM).
pub fn compute_sha256_file(path: &Path) -> Result<String> {
    let file = File::open(path)?;
    let mut reader = BufReader::with_capacity(256 * 1024, file);
    let mut hasher = Sha256::new();
    let mut buf = vec![0u8; 256 * 1024];

    loop {
        let n = reader.read(&mut buf)?;
        if n == 0 {
            break;
        }
        hasher.update(&buf[..n]);
    }

    Ok(hex::encode(hasher.finalize()))
}

/// Verify a file's SHA-256 digest against `expected_hex` (case-insensitive).
/// If `expected_hex` is empty, verification succeeds without failing (for catalog entries
/// whose upstream digest is dynamically fetched or optional).
pub fn verify_sha256_file(path: &Path, expected_hex: &str, model_id: &str) -> Result<String> {
    let actual = compute_sha256_file(path)?;
    let expected_norm = expected_hex.trim().to_ascii_lowercase();
    if !expected_norm.is_empty() && actual != expected_norm {
        return Err(UpscalerError::ModelCorrupted {
            id: model_id.to_string(),
            expected: expected_norm,
            actual,
        });
    }
    Ok(actual)
}

/// Return the `.part` staging path used during resumable downloads.
pub fn part_path_for(final_path: &Path) -> PathBuf {
    let mut os = final_path.as_os_str().to_os_string();
    os.push(".part");
    PathBuf::from(os)
}

/// Resumable HTTP model downloader with `.part` Range resume, streaming progress callbacks,
/// SHA-256 integrity verification, atomic move, and model deletion.
pub struct ModelDownloader {
    models_dir: PathBuf,
    client: reqwest::Client,
}

impl ModelDownloader {
    pub fn new(models_dir: impl Into<PathBuf>) -> Result<Self> {
        let client = reqwest::Client::builder()
            .user_agent("Upscaler/0.1 (Cross-Platform Local AI Upscaler)")
            .build()
            .map_err(|e| UpscalerError::Download(format!("Failed to initialize HTTP client: {e}")))?;

        Ok(Self {
            models_dir: models_dir.into(),
            client,
        })
    }

    pub fn models_dir(&self) -> &Path {
        &self.models_dir
    }

    /// Download a model from `model.download_url` into `models_dir/<filename>`.
    ///
    /// - Automatically resumes from `<filename>.part` using HTTP `Range: bytes=<offset>-`.
    /// - Emits streaming `DownloadProgress` updates.
    /// - Verifies `SHA-256` if `model.sha256` is non-empty (deleting corrupted `.part` on mismatch).
    /// - Atomically moves `.part` to the final path upon completion.
    /// - If `cancel_flag` is set mid-download, stops cleanly leaving `.part` intact for future resume.
    pub async fn download_model<F>(
        &self,
        model: &ModelDescriptor,
        cancel_flag: Option<Arc<AtomicBool>>,
        mut on_progress: F,
    ) -> Result<PathBuf>
    where
        F: FnMut(DownloadProgress) + Send,
    {
        if model.download_url.trim().is_empty() {
            return Err(UpscalerError::Download(format!(
                "Model '{}' has no download URL configured",
                model.id
            )));
        }

        tokio::fs::create_dir_all(&self.models_dir).await?;

        if model.id == MODEL_ID_Z_IMAGE_TURBO {
            return self
                .download_z_image_turbo_bundle(model, cancel_flag, on_progress)
                .await;
        }

        if model.id == MODEL_ID_SEEDVR2 {
            return self
                .download_seedvr2_bundle(model, cancel_flag, on_progress)
                .await;
        }

        let final_path = self.models_dir.join(&model.filename);
        self.download_single_file(
            &model.id,
            &model.download_url,
            &final_path,
            &model.sha256,
            model.size_bytes,
            cancel_flag,
            &mut on_progress,
        )
        .await
    }

    /// Download all components required by `Ultimate Tile Diffusion (Z-Image-Turbo 2K GGUF)`:
    /// 1. Main Z-Image-Turbo GGUF diffusion weights
    /// 2. Companion FLUX VAE (`ae.safetensors`)
    /// 3. Companion Qwen3-4B LLM text encoder (`Qwen3-4B-Instruct-2507-Q4_K_M.gguf`)
    /// 4. Prebuilt `stable-diffusion.cpp` (`sd-cli` + shared libraries) extracted into `models/bin/`
    async fn download_z_image_turbo_bundle<F>(
        &self,
        model: &ModelDescriptor,
        cancel_flag: Option<Arc<AtomicBool>>,
        mut on_progress: F,
    ) -> Result<PathBuf>
    where
        F: FnMut(DownloadProgress) + Send,
    {
        const MAIN_GGUF_ESTIMATE: u64 = 3_864_250_304;
        let sd_archive = sd_cpp_release_archive_url();
        let sd_archive_size = sd_archive.map(|(_, sz)| sz).unwrap_or(0);

        let total_bundle_bytes = MAIN_GGUF_ESTIMATE
            + Z_IMAGE_TURBO_VAE_SIZE_BYTES
            + Z_IMAGE_TURBO_LLM_SIZE_BYTES
            + sd_archive_size;

        let mut completed_bytes: u64 = 0;

        // 1. Main Z-Image-Turbo GGUF weights
        let main_path = self.models_dir.join(&model.filename);
        let main_saved = self
            .download_single_file(
                &model.id,
                &model.download_url,
                &main_path,
                &model.sha256,
                MAIN_GGUF_ESTIMATE,
                cancel_flag.clone(),
                &mut |p| {
                    on_progress(DownloadProgress {
                        model_id: model.id.clone(),
                        downloaded_bytes: completed_bytes + p.downloaded_bytes,
                        total_bytes: total_bundle_bytes.max(completed_bytes + p.total_bytes),
                        resumed: p.resumed,
                    });
                },
            )
            .await?;
        completed_bytes += tokio::fs::metadata(&main_saved)
            .await
            .map(|m| m.len())
            .unwrap_or(MAIN_GGUF_ESTIMATE);

        // 2. Companion FLUX VAE (`ae.safetensors`)
        let vae_path = self.models_dir.join(Z_IMAGE_TURBO_VAE_FILENAME);
        let vae_saved = self
            .download_single_file(
                &model.id,
                Z_IMAGE_TURBO_VAE_URL,
                &vae_path,
                "",
                Z_IMAGE_TURBO_VAE_SIZE_BYTES,
                cancel_flag.clone(),
                &mut |p| {
                    on_progress(DownloadProgress {
                        model_id: model.id.clone(),
                        downloaded_bytes: completed_bytes + p.downloaded_bytes,
                        total_bytes: total_bundle_bytes.max(completed_bytes + p.total_bytes),
                        resumed: p.resumed,
                    });
                },
            )
            .await?;
        completed_bytes += tokio::fs::metadata(&vae_saved)
            .await
            .map(|m| m.len())
            .unwrap_or(Z_IMAGE_TURBO_VAE_SIZE_BYTES);

        // 3. Companion Qwen3-4B LLM text encoder
        let llm_path = self.models_dir.join(Z_IMAGE_TURBO_LLM_FILENAME);
        let llm_saved = self
            .download_single_file(
                &model.id,
                Z_IMAGE_TURBO_LLM_URL,
                &llm_path,
                "",
                Z_IMAGE_TURBO_LLM_SIZE_BYTES,
                cancel_flag.clone(),
                &mut |p| {
                    on_progress(DownloadProgress {
                        model_id: model.id.clone(),
                        downloaded_bytes: completed_bytes + p.downloaded_bytes,
                        total_bytes: total_bundle_bytes.max(completed_bytes + p.total_bytes),
                        resumed: p.resumed,
                    });
                },
            )
            .await?;
        completed_bytes += tokio::fs::metadata(&llm_saved)
            .await
            .map(|m| m.len())
            .unwrap_or(Z_IMAGE_TURBO_LLM_SIZE_BYTES);

        // 4. Prebuilt `stable-diffusion.cpp` (`sd-cli` + shared libs) extracted into `models/bin/`
        let sd_bin = sd_cli_binary_path(&self.models_dir);
        if !sd_bin.is_file() {
            if let Some((archive_url, archive_est)) = sd_archive {
                let archive_path = self.models_dir.join("sd-cpp-runtime.zip");
                self.download_single_file(
                    &model.id,
                    archive_url,
                    &archive_path,
                    "",
                    archive_est,
                    cancel_flag,
                    &mut |p| {
                        on_progress(DownloadProgress {
                            model_id: model.id.clone(),
                            downloaded_bytes: completed_bytes + p.downloaded_bytes,
                            total_bytes: total_bundle_bytes.max(completed_bytes + p.total_bytes),
                            resumed: p.resumed,
                        });
                    },
                )
                .await?;

                let bin_dir = self.models_dir.join("bin");
                let zip_for_extract = archive_path.clone();
                let bin_for_extract = bin_dir.clone();
                tokio::task::spawn_blocking(move || {
                    extract_sd_cpp_archive(&zip_for_extract, &bin_for_extract)
                })
                .await
                .map_err(|e| UpscalerError::Download(format!("Archive extraction panicked: {e}")))??;

                let _ = tokio::fs::remove_file(&archive_path).await;
            }
        }

        let final_total = completed_bytes + sd_archive_size;
        on_progress(DownloadProgress {
            model_id: model.id.clone(),
            downloaded_bytes: final_total,
            total_bytes: final_total,
            resumed: false,
        });

        Ok(main_saved)
    }

    /// Download all components required by `SeedVR2 Photo Restore 3B (FP8)`:
    /// 1. SeedVR2 3B FP8 safetensors weights
    /// 2. Standalone `uv` binary (if not already present)
    /// 3. Self-contained portable Python 3.12 venv (`models/seedvr2-venv/`) with
    ///    `numpy`, `pillow`, `safetensors`, `torch` (and `pywin32` on Windows).
    async fn download_seedvr2_bundle<F>(
        &self,
        model: &ModelDescriptor,
        cancel_flag: Option<Arc<AtomicBool>>,
        mut on_progress: F,
    ) -> Result<PathBuf>
    where
        F: FnMut(DownloadProgress) + Send,
    {
        let uv_archive = uv_release_archive_url();
        let uv_archive_size = uv_archive.map(|(_, _, sz)| sz).unwrap_or(0);
        // Reserve ~450 MB in progress reporting for the portable Python + CUDA/MPS wheel setup phase.
        const RUNTIME_SETUP_ESTIMATE: u64 = 450 * 1024 * 1024;
        const RUNTIME_REPO_ESTIMATE: u64 = 6 * 1024 * 1024;
        let total_bundle_bytes = model.size_bytes
            + SEEDVR2_VAE_ESTIMATED_BYTES
            + RUNTIME_REPO_ESTIMATE
            + uv_archive_size
            + RUNTIME_SETUP_ESTIMATE;

        let mut completed_bytes: u64 = 0;

        // 1. Main SeedVR2 3B FP8 weights
        let main_path = self.models_dir.join(&model.filename);
        let main_saved = self
            .download_single_file(
                &model.id,
                &model.download_url,
                &main_path,
                &model.sha256,
                model.size_bytes,
                cancel_flag.clone(),
                &mut |p| {
                    on_progress(DownloadProgress {
                        model_id: model.id.clone(),
                        downloaded_bytes: completed_bytes + p.downloaded_bytes,
                        total_bytes: total_bundle_bytes.max(completed_bytes + p.total_bytes),
                        resumed: p.resumed,
                    });
                },
            )
            .await?;
        completed_bytes += tokio::fs::metadata(&main_saved)
            .await
            .map(|m| m.len())
            .unwrap_or(model.size_bytes);

        // 1b. SeedVR2 EMA VAE (ema_vae_fp16.safetensors)
        let vae_path = self.models_dir.join(SEEDVR2_VAE_FILENAME);
        let vae_saved = self
            .download_single_file(
                &model.id,
                SEEDVR2_VAE_URL,
                &vae_path,
                "",
                SEEDVR2_VAE_ESTIMATED_BYTES,
                cancel_flag.clone(),
                &mut |p| {
                    on_progress(DownloadProgress {
                        model_id: model.id.clone(),
                        downloaded_bytes: completed_bytes + p.downloaded_bytes,
                        total_bytes: total_bundle_bytes.max(completed_bytes + p.total_bytes),
                        resumed: p.resumed,
                    });
                },
            )
            .await?;
        completed_bytes += tokio::fs::metadata(&vae_saved)
            .await
            .map(|m| m.len())
            .unwrap_or(SEEDVR2_VAE_ESTIMATED_BYTES);

        // 1c. SeedVR2 inference runtime (src/, configs_3b/, pos_emb.pt, neg_emb.pt)
        let runtime_dir = self.models_dir.join("seedvr2-runtime");
        if !runtime_dir.join("src").is_dir() || !runtime_dir.join("pos_emb.pt").is_file() {
            let runtime_zip = self.models_dir.join("seedvr2-runtime.zip");
            self.download_single_file(
                &model.id,
                SEEDVR2_RUNTIME_ZIP_URL,
                &runtime_zip,
                "",
                RUNTIME_REPO_ESTIMATE,
                cancel_flag.clone(),
                &mut |p| {
                    on_progress(DownloadProgress {
                        model_id: model.id.clone(),
                        downloaded_bytes: completed_bytes + p.downloaded_bytes,
                        total_bytes: total_bundle_bytes.max(completed_bytes + p.total_bytes),
                        resumed: p.resumed,
                    });
                },
            )
            .await?;

            let zip_for_extract = runtime_zip.clone();
            let dir_for_extract = runtime_dir.clone();
            tokio::task::spawn_blocking(move || {
                extract_seedvr2_runtime_archive(&zip_for_extract, &dir_for_extract)
            })
            .await
            .map_err(|e| UpscalerError::Download(format!("SeedVR2 runtime extract panicked: {e}")))??;
            let _ = tokio::fs::remove_file(&runtime_zip).await;
        }
        completed_bytes += RUNTIME_REPO_ESTIMATE;

        if is_seedvr2_bundle_complete(&self.models_dir, &model.filename) {
            on_progress(DownloadProgress {
                model_id: model.id.clone(),
                downloaded_bytes: total_bundle_bytes,
                total_bytes: total_bundle_bytes,
                resumed: false,
            });
            return Ok(main_saved);
        }

        // 2. Download & extract `uv` if not already installed in `models/bin/`
        let uv_bin = uv_binary_path(&self.models_dir);
        if !uv_bin.is_file() {
            if let Some((archive_url, archive_name, archive_est)) = uv_archive {
                let archive_path = self.models_dir.join(archive_name);
                self.download_single_file(
                    &model.id,
                    archive_url,
                    &archive_path,
                    "",
                    archive_est,
                    cancel_flag.clone(),
                    &mut |p| {
                        on_progress(DownloadProgress {
                            model_id: model.id.clone(),
                            downloaded_bytes: completed_bytes + p.downloaded_bytes,
                            total_bytes: total_bundle_bytes.max(completed_bytes + p.total_bytes),
                            resumed: p.resumed,
                        });
                    },
                )
                .await?;

                let bin_dir = self.models_dir.join("bin");
                let archive_for_extract = archive_path.clone();
                let bin_for_extract = bin_dir.clone();
                tokio::task::spawn_blocking(move || {
                    extract_uv_archive(&archive_for_extract, &bin_for_extract)
                })
                .await
                .map_err(|e| UpscalerError::Download(format!("uv extraction panicked: {e}")))??;

                let _ = tokio::fs::remove_file(&archive_path).await;
            }
        }
        completed_bytes += uv_archive_size;

        if let Some(ref flag) = cancel_flag {
            if flag.load(Ordering::Relaxed) {
                return Err(UpscalerError::Cancelled);
            }
        }

        // Emit progress while bootstrapping portable Python 3.12 + PyTorch dependencies
        on_progress(DownloadProgress {
            model_id: model.id.clone(),
            downloaded_bytes: completed_bytes + (RUNTIME_SETUP_ESTIMATE / 4),
            total_bytes: total_bundle_bytes.max(completed_bytes + RUNTIME_SETUP_ESTIMATE),
            resumed: false,
        });

        // 3. Bootstrap `models/seedvr2-venv/` using `uv`
        let models_dir_clone = self.models_dir.clone();
        tokio::task::spawn_blocking(move || bootstrap_seedvr2_venv(&models_dir_clone))
            .await
            .map_err(|e| UpscalerError::Download(format!("SeedVR2 runtime setup panicked: {e}")))??;

        let final_total = completed_bytes + RUNTIME_SETUP_ESTIMATE;
        on_progress(DownloadProgress {
            model_id: model.id.clone(),
            downloaded_bytes: final_total,
            total_bytes: final_total,
            resumed: false,
        });

        Ok(main_saved)
    }

    async fn download_single_file<F>(
        &self,
        model_id: &str,
        download_url: &str,
        final_path: &Path,
        expected_sha256: &str,
        fallback_size_bytes: u64,
        cancel_flag: Option<Arc<AtomicBool>>,
        on_progress: &mut F,
    ) -> Result<PathBuf>
    where
        F: FnMut(DownloadProgress) + Send,
    {
        let part_path = part_path_for(final_path);

        // If already present and valid, return immediately.
        if final_path.is_file() {
            let verify_path = final_path.to_path_buf();
            let expected = expected_sha256.to_string();
            let mid = model_id.to_string();
            let ok = tokio::task::spawn_blocking(move || {
                verify_sha256_file(&verify_path, &expected, &mid)
            })
            .await
            .map_err(|e| UpscalerError::Download(format!("Checksum task panicked: {e}")))?;

            if ok.is_ok() {
                let len = tokio::fs::metadata(final_path)
                    .await
                    .map(|m| m.len())
                    .unwrap_or(fallback_size_bytes);
                on_progress(DownloadProgress {
                    model_id: model_id.to_string(),
                    downloaded_bytes: len,
                    total_bytes: len,
                    resumed: false,
                });
                return Ok(final_path.to_path_buf());
            }
        }

        // Check existing partial download size for HTTP Range resume.
        let mut existing_bytes = match tokio::fs::metadata(&part_path).await {
            Ok(meta) => meta.len(),
            Err(_) => 0,
        };

        let mut req = self.client.get(download_url);
        if existing_bytes > 0 {
            req = req.header(RANGE, format!("bytes={existing_bytes}-"));
        }

        let response = req
            .send()
            .await
            .map_err(|e| UpscalerError::Download(format!("HTTP request failed: {e}")))?;

        let status = response.status();
        let (resumed, total_bytes, mut file) = match status {
            StatusCode::PARTIAL_CONTENT => {
                let total = parse_content_range_total(
                    response
                        .headers()
                        .get(CONTENT_RANGE)
                        .and_then(|v| v.to_str().ok()),
                )
                .or_else(|| response.content_length().map(|cl| existing_bytes + cl))
                .unwrap_or(fallback_size_bytes);

                let file = OpenOptions::new()
                    .create(true)
                    .append(true)
                    .open(&part_path)
                    .await?;
                (true, total, file)
            }
            StatusCode::OK => {
                // Server ignored Range or we started fresh: truncate `.part` from byte 0.
                existing_bytes = 0;
                let total = response.content_length().unwrap_or(fallback_size_bytes);
                let file = OpenOptions::new()
                    .create(true)
                    .write(true)
                    .truncate(true)
                    .open(&part_path)
                    .await?;
                (false, total, file)
            }
            StatusCode::RANGE_NOT_SATISFIABLE => {
                // `.part` may already be complete (or stale). Verify SHA-256; if valid, finalize.
                let part_clone = part_path.clone();
                let expected = expected_sha256.to_string();
                let mid = model_id.to_string();
                let verified = tokio::task::spawn_blocking(move || {
                    verify_sha256_file(&part_clone, &expected, &mid)
                })
                .await
                .map_err(|e| UpscalerError::Download(format!("Checksum task panicked: {e}")))?;

                if verified.is_ok() && existing_bytes > 0 {
                    atomic_move_file(&part_path, final_path).await?;
                    on_progress(DownloadProgress {
                        model_id: model_id.to_string(),
                        downloaded_bytes: existing_bytes,
                        total_bytes: existing_bytes,
                        resumed: true,
                    });
                    return Ok(final_path.to_path_buf());
                }

                // Stale `.part` file: remove and fail clearly so retry starts clean.
                let _ = tokio::fs::remove_file(&part_path).await;
                return Err(UpscalerError::Download(format!(
                    "HTTP 416 Range Not Satisfiable for '{model_id}'; cleared stale partial file"
                )));
            }
            other => {
                return Err(UpscalerError::Download(format!(
                    "HTTP {other} while downloading '{model_id}' from {download_url}"
                )));
            }
        };

        let mut downloaded = existing_bytes;
        on_progress(DownloadProgress {
            model_id: model_id.to_string(),
            downloaded_bytes: downloaded,
            total_bytes: total_bytes.max(downloaded),
            resumed,
        });

        let mut stream = response.bytes_stream();
        while let Some(chunk_res) = stream.next().await {
            if let Some(ref flag) = cancel_flag {
                if flag.load(Ordering::Relaxed) {
                    file.flush().await?;
                    return Err(UpscalerError::Cancelled);
                }
            }

            let chunk = chunk_res
                .map_err(|e| UpscalerError::Download(format!("Stream read error: {e}")))?;
            file.write_all(&chunk).await?;
            downloaded += chunk.len() as u64;

            on_progress(DownloadProgress {
                model_id: model_id.to_string(),
                downloaded_bytes: downloaded,
                total_bytes: total_bytes.max(downloaded),
                resumed,
            });
        }

        file.flush().await?;
        drop(file);

        // Verify SHA-256 on blocking pool before atomic move.
        let verify_part = part_path.clone();
        let expected = expected_sha256.to_string();
        let mid = model_id.to_string();
        let verify_res = tokio::task::spawn_blocking(move || {
            verify_sha256_file(&verify_part, &expected, &mid)
        })
        .await
        .map_err(|e| UpscalerError::Download(format!("Checksum task panicked: {e}")))?;

        if let Err(err) = verify_res {
            let _ = tokio::fs::remove_file(&part_path).await;
            return Err(err);
        }

        atomic_move_file(&part_path, final_path).await?;
        Ok(final_path.to_path_buf())
    }

    /// Delete a downloaded model and any associated `.part` staging file from disk.
    pub fn delete_model(&self, model: &ModelDescriptor) -> Result<()> {
        if model.bundled {
            return Err(UpscalerError::InvalidConfig(format!(
                "Model '{}' is bundled with the application and cannot be deleted",
                model.id
            )));
        }

        let final_path = self.models_dir.join(&model.filename);
        let part_path = part_path_for(&final_path);

        if final_path.exists() {
            std::fs::remove_file(&final_path)?;
        }
        if part_path.exists() {
            std::fs::remove_file(&part_path)?;
        }

        if model.id == MODEL_ID_Z_IMAGE_TURBO {
            for extra in [Z_IMAGE_TURBO_VAE_FILENAME, Z_IMAGE_TURBO_LLM_FILENAME, "sd-cpp-runtime.zip"] {
                let p = self.models_dir.join(extra);
                let pp = part_path_for(&p);
                if p.exists() {
                    let _ = std::fs::remove_file(&p);
                }
                if pp.exists() {
                    let _ = std::fs::remove_file(&pp);
                }
            }
            let bin_dir = self.models_dir.join("bin");
            if bin_dir.is_dir() {
                let _ = std::fs::remove_dir_all(&bin_dir);
            }
        }

        if model.id == MODEL_ID_SEEDVR2 {
            for dir_name in ["seedvr2-venv", "seedvr2-python", "seedvr2-runtime"] {
                let d = self.models_dir.join(dir_name);
                if d.is_dir() {
                    let _ = std::fs::remove_dir_all(&d);
                }
            }
            for extra in [
                "uv-runtime.zip",
                "uv-runtime.tar.gz",
                "seedvr2-runtime.zip",
                SEEDVR2_VAE_FILENAME,
                "seedvr2_ema_3b_fp8_e4m3fn.safetensors",
            ] {
                let p = self.models_dir.join(extra);
                if p.exists() {
                    let _ = std::fs::remove_file(&p);
                }
            }
        }
        Ok(())
    }
}

/// Helper to create a `std::process::Command` that does not flash a console window on Windows.
fn quiet_command(program: &Path) -> std::process::Command {
    #[allow(unused_mut)]
    let mut cmd = std::process::Command::new(program);
    #[cfg(target_os = "windows")]
    {
        use std::os::windows::process::CommandExt;
        const CREATE_NO_WINDOW: u32 = 0x0800_0000;
        cmd.creation_flags(CREATE_NO_WINDOW);
    }
    cmd
}

/// Extract the downloaded `uv` binary archive (`.zip` on Windows, `.tar.gz` on macOS/Linux)
/// into `bin_dir`.
fn extract_uv_archive(archive_path: &Path, bin_dir: &Path) -> Result<()> {
    std::fs::create_dir_all(bin_dir)?;
    let name = archive_path
        .file_name()
        .map(|s| s.to_string_lossy().to_ascii_lowercase())
        .unwrap_or_default();

    if name.ends_with(".zip") {
        let file = File::open(archive_path)?;
        let mut archive = zip::ZipArchive::new(file)
            .map_err(|e| UpscalerError::Download(format!("Invalid uv zip archive: {e}")))?;
        for i in 0..archive.len() {
            let mut entry = archive.by_index(i).map_err(|e| {
                UpscalerError::Download(format!("Failed to read uv zip entry {i}: {e}"))
            })?;
            if entry.is_dir() {
                continue;
            }
            let Some(enclosed) = entry.enclosed_name() else {
                continue;
            };
            let Some(file_name) = enclosed.file_name() else {
                continue;
            };
            let fname = file_name.to_string_lossy();
            if fname == "uv.exe" || fname == "uv" {
                let out_path = bin_dir.join(file_name);
                let mut out_file = File::create(&out_path)?;
                std::io::copy(&mut entry, &mut out_file)?;
            }
        }
        return Ok(());
    }

    // macOS / Linux `.tar.gz` archive: extract `uv` using system `tar`.
    let tmp_extract = bin_dir.join(".uv-extract-tmp");
    let _ = std::fs::remove_dir_all(&tmp_extract);
    std::fs::create_dir_all(&tmp_extract)?;

    let status = std::process::Command::new("tar")
        .args(["-xzf"])
        .arg(archive_path)
        .arg("-C")
        .arg(&tmp_extract)
        .status()
        .map_err(|e| UpscalerError::Download(format!("Failed to launch tar for uv archive: {e}")))?;
    if !status.success() {
        let _ = std::fs::remove_dir_all(&tmp_extract);
        return Err(UpscalerError::Download(format!(
            "tar failed extracting uv archive (exit {:?})",
            status.code()
        )));
    }

    // Locate extracted `uv` binary inside the top-level directory (e.g., `uv-aarch64-apple-darwin/uv`).
    let mut found = None;
    for entry in std::fs::read_dir(&tmp_extract)? {
        let p = entry?.path();
        if p.is_file() && p.file_name().is_some_and(|n| n == "uv") {
            found = Some(p);
            break;
        }
        if p.is_dir() {
            let nested = p.join("uv");
            if nested.is_file() {
                found = Some(nested);
                break;
            }
        }
    }

    let uv_src = found.ok_or_else(|| {
        UpscalerError::Download("Extracted uv archive did not contain 'uv' binary".into())
    })?;
    let uv_dst = bin_dir.join("uv");
    std::fs::copy(&uv_src, &uv_dst)?;
    let _ = std::fs::remove_dir_all(&tmp_extract);

    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let mut perms = std::fs::metadata(&uv_dst)?.permissions();
        perms.set_mode(0o755);
        std::fs::set_permissions(&uv_dst, perms)?;
    }

    Ok(())
}

/// Create `models/seedvr2-venv/` using standalone `uv` (downloading portable Python 3.12 into
/// `models/seedvr2-python/`) and install `numpy`, `pillow`, `safetensors`, `torch` (plus `pywin32`
/// on Windows).
fn bootstrap_seedvr2_venv(models_dir: &Path) -> Result<()> {
    let uv_bin = uv_binary_path(models_dir);
    if !uv_bin.is_file() {
        return Err(UpscalerError::Download(format!(
            "uv runtime bootstrapper not found at '{}'",
            uv_bin.display()
        )));
    }

    let venv_dir = models_dir.join("seedvr2-venv");
    let python_install_dir = models_dir.join("seedvr2-python");
    std::fs::create_dir_all(&python_install_dir)?;

    let venv_out = quiet_command(&uv_bin)
        .args(["venv", "--python", "3.12", "--clear"])
        .arg(&venv_dir)
        .env("UV_PYTHON_INSTALL_DIR", &python_install_dir)
        .output()
        .map_err(|e| UpscalerError::Download(format!("Failed to run uv venv: {e}")))?;

    if !venv_out.status.success() {
        let stderr = String::from_utf8_lossy(&venv_out.stderr);
        let stdout = String::from_utf8_lossy(&venv_out.stdout);
        return Err(UpscalerError::Download(format!(
            "uv venv failed (exit {:?}): {} {}",
            venv_out.status.code(),
            stderr.trim(),
            stdout.trim()
        )));
    }

    let venv_python = seedvr2_python_binary_path(models_dir);
    if !venv_python.is_file() {
        return Err(UpscalerError::Download(format!(
            "SeedVR2 venv created but python interpreter missing at '{}'",
            venv_python.display()
        )));
    }

    #[cfg(target_os = "windows")]
    let runtime_pkgs: &[&str] = &[
        "numpy",
        "pillow",
        "safetensors",
        "pywin32",
        "einops",
        "omegaconf>=2.3.0",
        "diffusers>=0.33.1",
        "peft>=0.17.0",
        "rotary_embedding_torch>=0.5.3",
        "opencv-python-headless",
        "tqdm",
        "psutil",
    ];
    #[cfg(not(target_os = "windows"))]
    let runtime_pkgs: &[&str] = &[
        "numpy",
        "pillow",
        "safetensors",
        "einops",
        "omegaconf>=2.3.0",
        "diffusers>=0.33.1",
        "peft>=0.17.0",
        "rotary_embedding_torch>=0.5.3",
        "opencv-python-headless",
        "tqdm",
        "psutil",
    ];

    #[cfg(target_os = "windows")]
    let use_cuda_index = quiet_command(Path::new("nvidia-smi"))
        .output()
        .map(|o| o.status.success())
        .unwrap_or(false);
    #[cfg(not(target_os = "windows"))]
    let use_cuda_index = false;

    // Install torch + torchvision first from the CUDA index alone (no PyPI override, so
    // CPU wheels from PyPI never shadow CUDA wheels).
    let mut torch_ok = false;
    if use_cuda_index {
        let cuda_out = quiet_command(&uv_bin)
            .args(["pip", "install", "--python"])
            .arg(&venv_python)
            .args([
                "--index-url",
                "https://download.pytorch.org/whl/cu124",
                "torch",
                "torchvision",
            ])
            .env("UV_PYTHON_INSTALL_DIR", &python_install_dir)
            .output();
        if let Ok(out) = cuda_out {
            if out.status.success() {
                torch_ok = true;
            }
        }
    }

    if !torch_ok {
        let pip_out = quiet_command(&uv_bin)
            .args(["pip", "install", "--python"])
            .arg(&venv_python)
            .args(["torch", "torchvision"])
            .env("UV_PYTHON_INSTALL_DIR", &python_install_dir)
            .output()
            .map_err(|e| UpscalerError::Download(format!("Failed to install torch: {e}")))?;
        if !pip_out.status.success() {
            let stderr = String::from_utf8_lossy(&pip_out.stderr);
            let stdout = String::from_utf8_lossy(&pip_out.stdout);
            return Err(UpscalerError::Download(format!(
                "SeedVR2 torch install failed (exit {:?}): {} {}",
                pip_out.status.code(),
                stderr.trim(),
                stdout.trim()
            )));
        }
    }

    let deps_out = quiet_command(&uv_bin)
        .args(["pip", "install", "--python"])
        .arg(&venv_python)
        .args(runtime_pkgs)
        .env("UV_PYTHON_INSTALL_DIR", &python_install_dir)
        .output()
        .map_err(|e| UpscalerError::Download(format!("Failed to run uv pip install: {e}")))?;

    if !deps_out.status.success() {
        let stderr = String::from_utf8_lossy(&deps_out.stderr);
        let stdout = String::from_utf8_lossy(&deps_out.stdout);
        return Err(UpscalerError::Download(format!(
            "SeedVR2 dependency install failed (exit {:?}): {} {}",
            deps_out.status.code(),
            stderr.trim(),
            stdout.trim()
        )));
    }

    let marker = seedvr2_runtime_ready_marker(models_dir);
    std::fs::write(&marker, b"ready\n")?;
    Ok(())
}

/// Extract a downloaded `stable-diffusion.cpp` release zip into `bin_dir` (flattening top-level
/// entries safely and marking Unix executables/dylibs with `0o755`).
fn extract_sd_cpp_archive(zip_path: &Path, bin_dir: &Path) -> Result<()> {
    std::fs::create_dir_all(bin_dir)?;
    let file = File::open(zip_path).map_err(|e| {
        UpscalerError::Download(format!(
            "Failed to open sd.cpp archive '{}': {e}",
            zip_path.display()
        ))
    })?;
    let mut archive = zip::ZipArchive::new(file)
        .map_err(|e| UpscalerError::Download(format!("Invalid sd.cpp zip archive: {e}")))?;

    for i in 0..archive.len() {
        let mut entry = archive
            .by_index(i)
            .map_err(|e| UpscalerError::Download(format!("Failed to read zip entry {i}: {e}")))?;
        if entry.is_dir() {
            continue;
        }
        let Some(enclosed) = entry.enclosed_name() else {
            continue;
        };
        let Some(file_name) = enclosed.file_name() else {
            continue;
        };
        let out_path = bin_dir.join(file_name);
        let mut out_file = File::create(&out_path)?;
        std::io::copy(&mut entry, &mut out_file)?;

        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let name_str = file_name.to_string_lossy();
            let is_exec = name_str == "sd-cli"
                || name_str == "sd"
                || name_str == "sd-server"
                || name_str.ends_with(".dylib")
                || name_str.ends_with(".so")
                || name_str.ends_with(".sh");
            if is_exec {
                let mut perms = std::fs::metadata(&out_path)?.permissions();
                perms.set_mode(0o755);
                std::fs::set_permissions(&out_path, perms)?;
            }
        }
    }

    Ok(())
}

/// Extract the `ComfyUI-SeedVR2_VideoUpscaler` GitHub zip into `runtime_dir`, stripping the
/// single top-level archive folder (`ComfyUI-SeedVR2_VideoUpscaler-main/`).
fn extract_seedvr2_runtime_archive(zip_path: &Path, runtime_dir: &Path) -> Result<()> {
    if runtime_dir.exists() {
        let _ = std::fs::remove_dir_all(runtime_dir);
    }
    std::fs::create_dir_all(runtime_dir)?;
    let file = File::open(zip_path).map_err(|e| {
        UpscalerError::Download(format!(
            "Failed to open SeedVR2 runtime archive '{}': {e}",
            zip_path.display()
        ))
    })?;
    let mut archive = zip::ZipArchive::new(file).map_err(|e| {
        UpscalerError::Download(format!("Invalid SeedVR2 runtime zip archive: {e}"))
    })?;

    for i in 0..archive.len() {
        let mut entry = archive
            .by_index(i)
            .map_err(|e| UpscalerError::Download(format!("Failed to read zip entry {i}: {e}")))?;
        if entry.is_dir() {
            continue;
        }
        let Some(enclosed) = entry.enclosed_name() else {
            continue;
        };
        let mut comps = enclosed.components();
        // Strip top-level directory (e.g. `ComfyUI-SeedVR2_VideoUpscaler-main`)
        let _root = comps.next();
        let rel: PathBuf = comps.collect();
        if rel.as_os_str().is_empty() {
            continue;
        }
        let out_path = runtime_dir.join(&rel);
        if let Some(parent) = out_path.parent() {
            std::fs::create_dir_all(parent)?;
        }
        let mut out_file = File::create(&out_path)?;
        std::io::copy(&mut entry, &mut out_file)?;
    }

    Ok(())
}

/// Parse total entity length from an HTTP `Content-Range: bytes start-end/total` header.
fn parse_content_range_total(header: Option<&str>) -> Option<u64> {
    let val = header?;
    let (_, total_str) = val.rsplit_once('/')?;
    if total_str == "*" {
        return None;
    }
    total_str.trim().parse::<u64>().ok()
}

/// Atomically move `src` to `dst`, falling back to copy + remove across filesystems.
async fn atomic_move_file(src: &Path, dst: &Path) -> Result<()> {
    match tokio::fs::rename(src, dst).await {
        Ok(()) => Ok(()),
        Err(_) => {
            tokio::fs::copy(src, dst).await?;
            tokio::fs::remove_file(src).await?;
            Ok(())
        }
    }
}
