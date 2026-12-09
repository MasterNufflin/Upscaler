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
        let final_path = self.models_dir.join(&model.filename);
        let part_path = part_path_for(&final_path);

        // If already present and valid, return immediately.
        if final_path.is_file() {
            let verify_path = final_path.clone();
            let expected = model.sha256.clone();
            let model_id = model.id.clone();
            let ok = tokio::task::spawn_blocking(move || {
                verify_sha256_file(&verify_path, &expected, &model_id)
            })
            .await
            .map_err(|e| UpscalerError::Download(format!("Checksum task panicked: {e}")))?;

            if ok.is_ok() {
                let len = tokio::fs::metadata(&final_path)
                    .await
                    .map(|m| m.len())
                    .unwrap_or(model.size_bytes);
                on_progress(DownloadProgress {
                    model_id: model.id.clone(),
                    downloaded_bytes: len,
                    total_bytes: len,
                    resumed: false,
                });
                return Ok(final_path);
            }
        }

        // Check existing partial download size for HTTP Range resume.
        let mut existing_bytes = match tokio::fs::metadata(&part_path).await {
            Ok(meta) => meta.len(),
            Err(_) => 0,
        };

        let mut req = self.client.get(&model.download_url);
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
                .unwrap_or(model.size_bytes);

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
                let total = response.content_length().unwrap_or(model.size_bytes);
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
                let expected = model.sha256.clone();
                let model_id = model.id.clone();
                let verified = tokio::task::spawn_blocking(move || {
                    verify_sha256_file(&part_clone, &expected, &model_id)
                })
                .await
                .map_err(|e| UpscalerError::Download(format!("Checksum task panicked: {e}")))?;

                if verified.is_ok() && existing_bytes > 0 {
                    atomic_move_file(&part_path, &final_path).await?;
                    on_progress(DownloadProgress {
                        model_id: model.id.clone(),
                        downloaded_bytes: existing_bytes,
                        total_bytes: existing_bytes,
                        resumed: true,
                    });
                    return Ok(final_path);
                }

                // Stale `.part` file: remove and fail clearly so retry starts clean.
                let _ = tokio::fs::remove_file(&part_path).await;
                return Err(UpscalerError::Download(format!(
                    "HTTP 416 Range Not Satisfiable for '{}'; cleared stale partial file",
                    model.id
                )));
            }
            other => {
                return Err(UpscalerError::Download(format!(
                    "HTTP {other} while downloading '{}' from {}",
                    model.id, model.download_url
                )));
            }
        };

        let mut downloaded = existing_bytes;
        on_progress(DownloadProgress {
            model_id: model.id.clone(),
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
                model_id: model.id.clone(),
                downloaded_bytes: downloaded,
                total_bytes: total_bytes.max(downloaded),
                resumed,
            });
        }

        file.flush().await?;
        drop(file);

        // Verify SHA-256 on blocking pool before atomic move.
        let verify_part = part_path.clone();
        let expected = model.sha256.clone();
        let model_id = model.id.clone();
        let verify_res = tokio::task::spawn_blocking(move || {
            verify_sha256_file(&verify_part, &expected, &model_id)
        })
        .await
        .map_err(|e| UpscalerError::Download(format!("Checksum task panicked: {e}")))?;

        if let Err(err) = verify_res {
            let _ = tokio::fs::remove_file(&part_path).await;
            return Err(err);
        }

        atomic_move_file(&part_path, &final_path).await?;
        Ok(final_path)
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
        Ok(())
    }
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
