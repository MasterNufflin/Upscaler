//! Level 3B: **SeedVR2 3B (FP8/GGUF)** isolated background worker orchestrator & cross-platform
//! local binary IPC client.
//!
//! - Materializes the bundled `seedvr2_worker.py` script (`include_str!`) into app data dir.
//! - Communicates via **Unix Domain Socket** (`tokio::net::UnixStream`) on macOS/Linux and
//!   **Named Pipe** (`tokio::net::windows::named_pipe`) on Windows.
//! - Binary protocol: `u32_le(header_len) || utf8_json || u32_le(payload_len) || raw_rgba8_bytes`.
//! - Streams progress events (`stage`, `step`, `total_steps`, `progress`) to the UI callback.
//! - Applies `LAB / Wavelet Color Fix` + `restoration_fidelity` blending and alpha split/merge.
//! - Terminates the worker process & cleans up the socket on `ModelLifecycle::unload()`.

use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::Arc;
use std::time::{Duration, Instant};

use parking_lot::Mutex;
use serde::{Deserialize, Serialize};
use tokio::io::{AsyncRead, AsyncReadExt, AsyncWrite, AsyncWriteExt};
use upscaler_core::alpha::{merge_rgb_alpha, split_rgb_alpha, upscale_alpha_plane};
use upscaler_core::{ImageFrame, PipelineConfig, ProgressCallback, Result, UpscalerError};
use upscaler_gpu::GpuMathEngine;
use uuid::Uuid;

use crate::color_fix::{apply_color_fix, blend_frames};
use crate::z_image_turbo::{base_upscale_rgb, default_models_dir};

/// Embedded portable Python worker script materialized to disk on start.
pub const SEEDVR2_WORKER_SCRIPT: &str = include_str!("seedvr2_worker.py");

/// Canonical SeedVR2 3B FP8 weights filename (matches `upscaler-models` catalog).
pub const SEEDVR2_MODEL_FILENAME: &str = "seedvr2-3b-fp8.safetensors";

/// Estimated active unified/VRAM footprint while a SeedVR2 3B FP8 worker is resident (~5.8 GB).
pub const SEEDVR2_ESTIMATED_RAM_BYTES: u64 = 5_800 * 1024 * 1024;

/// Maximum allowed IPC JSON header size (16 MB).
const MAX_IPC_HEADER_BYTES: usize = 16 * 1024 * 1024;

/// Maximum allowed IPC RGBA8 payload size (512 MB — supports up to ~11K RGBA8).
const MAX_IPC_PAYLOAD_BYTES: usize = 512 * 1024 * 1024;

/// Request header sent from Rust host to the SeedVR2 worker.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "op", rename_all = "snake_case")]
pub enum WorkerRequest {
    Ping,
    Shutdown,
    Restore {
        width: u32,
        height: u32,
        target_width: u32,
        target_height: u32,
        model_path: String,
        fidelity: f32,
        steps: u32,
        tiled_vae: bool,
    },
}

/// Response / streaming event header sent from the SeedVR2 worker to the Rust host.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum WorkerMessage {
    Pong {
        device: String,
        pid: u32,
    },
    Progress {
        stage: String,
        step: u32,
        total_steps: u32,
        progress: f32,
    },
    Result {
        width: u32,
        height: u32,
    },
    Ack {
        status: String,
    },
    Error {
        message: String,
    },
}

/// Write a single binary length-prefixed JSON + raw payload IPC frame to any async stream.
pub async fn write_ipc_frame<W, T>(
    writer: &mut W,
    header: &T,
    payload: &[u8],
) -> Result<()>
where
    W: AsyncWrite + Unpin,
    T: Serialize,
{
    let header_bytes = serde_json::to_vec(header)
        .map_err(|e| UpscalerError::Diffusion(format!("Failed to serialize IPC header: {e}")))?;
    let header_len = u32::try_from(header_bytes.len())
        .map_err(|_| UpscalerError::Diffusion("IPC header exceeds u32 length".into()))?;
    let payload_len = u32::try_from(payload.len())
        .map_err(|_| UpscalerError::Diffusion("IPC payload exceeds u32 length".into()))?;

    writer.write_all(&header_len.to_le_bytes()).await?;
    writer.write_all(&header_bytes).await?;
    writer.write_all(&payload_len.to_le_bytes()).await?;
    if !payload.is_empty() {
        writer.write_all(payload).await?;
    }
    writer.flush().await?;
    Ok(())
}

/// Read a single binary length-prefixed JSON + raw payload IPC frame from any async stream.
pub async fn read_ipc_frame<R, T>(reader: &mut R) -> Result<(T, Vec<u8>)>
where
    R: AsyncRead + Unpin,
    T: for<'de> Deserialize<'de>,
{
    let mut len_buf = [0u8; 4];
    reader.read_exact(&mut len_buf).await?;
    let header_len = u32::from_le_bytes(len_buf) as usize;
    if header_len > MAX_IPC_HEADER_BYTES {
        return Err(UpscalerError::Diffusion(format!(
            "IPC header length {header_len} exceeds safety limit"
        )));
    }

    let mut header_bytes = vec![0u8; header_len];
    reader.read_exact(&mut header_bytes).await?;
    let header: T = serde_json::from_slice(&header_bytes)
        .map_err(|e| UpscalerError::Diffusion(format!("Invalid IPC JSON header: {e}")))?;

    reader.read_exact(&mut len_buf).await?;
    let payload_len = u32::from_le_bytes(len_buf) as usize;
    if payload_len > MAX_IPC_PAYLOAD_BYTES {
        return Err(UpscalerError::Diffusion(format!(
            "IPC payload length {payload_len} exceeds safety limit"
        )));
    }

    let mut payload = vec![0u8; payload_len];
    if payload_len > 0 {
        reader.read_exact(&mut payload).await?;
    }

    Ok((header, payload))
}

/// Cross-platform local IPC endpoint (Unix Domain Socket path on macOS/Linux, Named Pipe on Windows).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum IpcEndpoint {
    #[cfg(unix)]
    UnixSocket(PathBuf),
    #[cfg(windows)]
    NamedPipe(String),
}

impl IpcEndpoint {
    /// Generate a fresh process-scoped unique IPC endpoint.
    ///
    /// On macOS, `sockaddr_un.sun_path` (`SUN_LEN`) is strictly 104 bytes, while
    /// `std::env::temp_dir()` is often a 50+ char `/var/folders/...` path. We therefore
    /// use a short 8-hex-char suffix and fall back to `/tmp` if the combined path would
    /// exceed 90 bytes.
    pub fn generate_unique() -> Self {
        let short_id = &Uuid::new_v4().simple().to_string()[..8];
        let pid = std::process::id();
        #[cfg(unix)]
        {
            let name = format!("uvr2-{pid}-{short_id}.sock");
            let candidate = std::env::temp_dir().join(&name);
            let path = if candidate.as_os_str().len() < 90 {
                candidate
            } else {
                PathBuf::from("/tmp").join(name)
            };
            Self::UnixSocket(path)
        }
        #[cfg(windows)]
        {
            Self::NamedPipe(format!(r"\\.\pipe\upscaler-seedvr2-{pid}-{short_id}"))
        }
    }

    pub fn as_cli_arg(&self) -> String {
        match self {
            #[cfg(unix)]
            Self::UnixSocket(p) => p.to_string_lossy().into_owned(),
            #[cfg(windows)]
            Self::NamedPipe(name) => name.clone(),
        }
    }

    pub fn cleanup(&self) {
        #[cfg(unix)]
        {
            let Self::UnixSocket(p) = self;
            if p.exists() {
                let _ = std::fs::remove_file(p);
            }
        }
    }
}

/// Materialize the embedded `seedvr2_worker.py` script into `<models_dir>/workers/seedvr2_worker.py`.
pub fn materialize_worker_script(models_dir: &Path) -> Result<PathBuf> {
    let worker_dir = models_dir.join("workers");
    std::fs::create_dir_all(&worker_dir)?;
    let script_path = worker_dir.join("seedvr2_worker.py");

    let needs_write = match std::fs::read_to_string(&script_path) {
        Ok(existing) => existing != SEEDVR2_WORKER_SCRIPT,
        Err(_) => true,
    };
    if needs_write {
        std::fs::write(&script_path, SEEDVR2_WORKER_SCRIPT)?;
    }
    Ok(script_path)
}

/// Resolve the isolated portable Python interpreter for the SeedVR2 worker.
pub fn resolve_seedvr2_python(
    explicit_python: Option<&Path>,
    models_dir: Option<&Path>,
) -> Result<PathBuf> {
    if let Some(p) = explicit_python {
        if p.is_file() {
            return Ok(p.to_path_buf());
        }
    }

    if let Ok(env_py) = std::env::var("UPSCALER_SEEDVR2_PYTHON") {
        let p = PathBuf::from(env_py.trim());
        if p.is_file() {
            return Ok(p);
        }
    }

    let mdir = models_dir
        .map(Path::to_path_buf)
        .unwrap_or_else(default_models_dir);

    #[cfg(target_os = "windows")]
    let candidates = [
        mdir.join("seedvr2-venv").join("Scripts").join("python.exe"),
        mdir.join("seedvr2-python").join("python.exe"),
    ];
    #[cfg(not(target_os = "windows"))]
    let candidates = [
        mdir.join("seedvr2-venv").join("bin").join("python3"),
        mdir.join("seedvr2-python").join("bin").join("python3"),
    ];

    for c in candidates {
        if c.is_file() {
            return Ok(c);
        }
    }

    Err(UpscalerError::ModelNotFound(
        "SeedVR2 portable Python runtime is not installed yet. \
         Open Model Manager and download the 'SeedVR2 Photo Restore 3B (FP8)' module."
            .into(),
    ))
}

/// Resolve the SeedVR2 3B FP8/GGUF weights file path.
pub fn resolve_seedvr2_model(model_id: &str, models_dir: Option<&Path>) -> Result<PathBuf> {
    let direct = Path::new(model_id);
    if direct.is_file() {
        return Ok(direct.to_path_buf());
    }

    let filename = match model_id {
        "seedvr2-3b-fp8" | "" => SEEDVR2_MODEL_FILENAME.to_string(),
        other if other.ends_with(".safetensors") || other.ends_with(".gguf") => other.to_string(),
        other => format!("{other}.safetensors"),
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
        "SeedVR2 3B weights ('{filename}') are not downloaded yet. \
         Open Model Manager and download 'SeedVR2 Photo Restore 3B (FP8)' (expected at '{}').",
        user_path.display()
    )))
}

struct ActiveWorkerState {
    child: Option<Child>,
    endpoint: IpcEndpoint,
    external_endpoint: bool,
    estimated_ram_bytes: u64,
}

/// Isolated SeedVR2 3B background worker orchestrator + local IPC client.
pub struct SeedVr2Orchestrator {
    models_dir: Option<PathBuf>,
    python_bin: Option<PathBuf>,
    external_endpoint: Option<IpcEndpoint>,
    gpu_engine: Option<Arc<GpuMathEngine>>,
    idle_timeout_secs: u64,
    state: Mutex<Option<ActiveWorkerState>>,
}

impl SeedVr2Orchestrator {
    pub fn new(
        models_dir: Option<PathBuf>,
        python_bin: Option<PathBuf>,
        external_endpoint: Option<IpcEndpoint>,
        gpu_engine: Option<Arc<GpuMathEngine>>,
        idle_timeout_secs: u64,
    ) -> Self {
        Self {
            models_dir,
            python_bin,
            external_endpoint,
            gpu_engine,
            idle_timeout_secs: idle_timeout_secs.max(10),
            state: Mutex::new(None),
        }
    }

    pub fn active_memory_bytes(&self) -> u64 {
        self.state
            .lock()
            .as_ref()
            .map(|s| s.estimated_ram_bytes)
            .unwrap_or(0)
    }

    /// Connect to the active worker (spawning it lazily if needed) and run the full
    /// SeedVR2 restoration + Color Fix + restoration_fidelity blend + alpha split/merge pipeline.
    pub async fn restore_async(
        &self,
        frame: &ImageFrame,
        config: &PipelineConfig,
        progress_cb: Option<ProgressCallback<'_>>,
    ) -> Result<ImageFrame> {
        let (target_w, target_h) = config.scale.target_dimensions(frame.width, frame.height);

        let endpoint = self.ensure_worker_started().await?;
        let model_path = if self.external_endpoint.is_some() {
            config.diffusion.model_id.clone()
        } else {
            resolve_seedvr2_model(&config.diffusion.model_id, self.models_dir.as_deref())?
                .to_string_lossy()
                .into_owned()
        };

        if let Some(cb) = progress_cb {
            cb(0.02, "Preparing frame for SeedVR2 worker");
        }

        let split = split_rgb_alpha(frame)?;
        let base_reference = base_upscale_rgb(
            &split.rgb_frame,
            target_w,
            target_h,
            self.gpu_engine.as_ref(),
        )?;

        let req = WorkerRequest::Restore {
            width: split.rgb_frame.width,
            height: split.rgb_frame.height,
            target_width: target_w,
            target_height: target_h,
            model_path,
            fidelity: config.diffusion.restoration_fidelity.clamp(0.0, 1.0),
            steps: config.diffusion.steps.clamp(1, 50),
            tiled_vae: config.diffusion.tiled_vae,
        };

        let restored_rgb = send_restore_over_ipc(
            &endpoint,
            &req,
            &split.rgb_frame.data,
            frame.icc_profile.clone(),
            frame.color_space,
            progress_cb,
        )
        .await?;

        if let Some(cb) = progress_cb {
            cb(0.94, "Applying LAB/Wavelet color fix and fidelity blend");
        }

        let color_fixed = apply_color_fix(
            &restored_rgb,
            &base_reference,
            config.diffusion.color_fix,
        )?;
        let blended = blend_frames(
            &base_reference,
            &color_fixed,
            config.diffusion.restoration_fidelity,
        )?;

        let final_frame = if let Some(ref alpha) = split.alpha_plane {
            let up_alpha = upscale_alpha_plane(alpha, frame.width, frame.height, target_w, target_h)?;
            merge_rgb_alpha(&blended, &up_alpha)?
        } else {
            blended
        };

        if let Some(cb) = progress_cb {
            cb(1.0, "SeedVR2 restoration complete");
        }
        Ok(final_frame)
    }

    async fn ensure_worker_started(&self) -> Result<IpcEndpoint> {
        // Fast path: reuse already-running worker if alive
        {
            let mut guard = self.state.lock();
            if let Some(ref mut active) = *guard {
                if active.external_endpoint {
                    return Ok(active.endpoint.clone());
                }
                if let Some(ref mut child) = active.child {
                    match child.try_wait() {
                        Ok(None) => return Ok(active.endpoint.clone()),
                        _ => {
                            active.endpoint.cleanup();
                            *guard = None;
                        }
                    }
                }
            }
        }

        // External endpoint mode (for live IPC tests or pre-launched worker daemon)
        if let Some(ref ep) = self.external_endpoint {
            // Verify endpoint responds to ping
            ping_endpoint(ep).await?;
            let mut guard = self.state.lock();
            *guard = Some(ActiveWorkerState {
                child: None,
                endpoint: ep.clone(),
                external_endpoint: true,
                estimated_ram_bytes: SEEDVR2_ESTIMATED_RAM_BYTES,
            });
            return Ok(ep.clone());
        }

        // Spawn managed isolated Python worker
        let python = resolve_seedvr2_python(self.python_bin.as_deref(), self.models_dir.as_deref())?;
        let mdir = self
            .models_dir
            .clone()
            .unwrap_or_else(default_models_dir);
        let script_path = materialize_worker_script(&mdir)?;
        let endpoint = IpcEndpoint::generate_unique();

        let mut cmd = Command::new(&python);
        cmd.arg(&script_path)
            .arg("--endpoint")
            .arg(endpoint.as_cli_arg())
            .arg("--idle-timeout")
            .arg(self.idle_timeout_secs.to_string())
            .env("PYTHONIOENCODING", "utf-8")
            .env("PYTHONUTF8", "1")
            .stdin(Stdio::null());
        #[cfg(target_os = "windows")]
        {
            use std::os::windows::process::CommandExt;
            const CREATE_NO_WINDOW: u32 = 0x0800_0000;
            cmd.creation_flags(CREATE_NO_WINDOW);
        }
        let child = cmd
            .stdout(Stdio::null())
            .stderr(Stdio::piped())
            .spawn()
            .map_err(|e| {
                UpscalerError::Diffusion(format!(
                    "Failed to spawn SeedVR2 worker ('{}'): {e}",
                    python.display()
                ))
            })?;

        // Wait up to 15s for the worker socket/pipe to respond to ping
        let start = Instant::now();
        let mut child_opt = Some(child);
        loop {
            if ping_endpoint(&endpoint).await.is_ok() {
                break;
            }
            if let Some(ref mut c) = child_opt {
                if let Ok(Some(status)) = c.try_wait() {
                    endpoint.cleanup();
                    return Err(UpscalerError::Diffusion(format!(
                        "SeedVR2 worker exited prematurely during startup ({status})"
                    )));
                }
            }
            if start.elapsed() > Duration::from_secs(15) {
                if let Some(mut c) = child_opt.take() {
                    let _ = c.kill();
                    let _ = c.wait();
                }
                endpoint.cleanup();
                return Err(UpscalerError::Diffusion(
                    "Timed out waiting for SeedVR2 worker IPC endpoint".into(),
                ));
            }
            tokio::time::sleep(Duration::from_millis(50)).await;
        }

        let mut guard = self.state.lock();
        *guard = Some(ActiveWorkerState {
            child: child_opt,
            endpoint: endpoint.clone(),
            external_endpoint: false,
            estimated_ram_bytes: SEEDVR2_ESTIMATED_RAM_BYTES,
        });

        Ok(endpoint)
    }

    /// Gracefully shut down the SeedVR2 worker, kill any lingering process, remove socket file,
    /// and zero `active_memory_bytes`.
    pub fn unload(&self) {
        let taken = self.state.lock().take();
        let Some(mut active) = taken else {
            return;
        };

        // Best-effort graceful IPC shutdown request
        let ep_clone = active.endpoint.clone();
        let _ = run_async_blocking(async move {
            let _ = tokio::time::timeout(
                Duration::from_millis(500),
                send_shutdown_over_ipc(&ep_clone),
            )
            .await;
            Ok(())
        });

        if let Some(mut child) = active.child.take() {
            // Give child a brief grace period to release MPS/CUDA memory cleanly
            let deadline = Instant::now() + Duration::from_millis(400);
            let mut exited = false;
            while Instant::now() < deadline {
                if matches!(child.try_wait(), Ok(Some(_))) {
                    exited = true;
                    break;
                }
                std::thread::sleep(Duration::from_millis(25));
            }
            if !exited {
                let _ = child.kill();
                let _ = child.wait();
            }
        }

        if !active.external_endpoint {
            active.endpoint.cleanup();
        }
        tracing::info!("Unloaded SeedVR2 worker and cleaned up IPC endpoint");
    }
}

impl Drop for SeedVr2Orchestrator {
    fn drop(&mut self) {
        self.unload();
    }
}

#[cfg(unix)]
async fn connect_stream(endpoint: &IpcEndpoint) -> Result<tokio::net::UnixStream> {
    let IpcEndpoint::UnixSocket(path) = endpoint;
    tokio::net::UnixStream::connect(path).await.map_err(|e| {
        UpscalerError::Diffusion(format!(
            "Failed to connect to SeedVR2 Unix socket '{}': {e}",
            path.display()
        ))
    })
}

#[cfg(windows)]
async fn connect_stream(
    endpoint: &IpcEndpoint,
) -> Result<tokio::net::windows::named_pipe::NamedPipeClient> {
    const ERROR_FILE_NOT_FOUND: i32 = 2;
    const ERROR_PIPE_BUSY: i32 = 231;
    let IpcEndpoint::NamedPipe(name) = endpoint;
    let started = Instant::now();
    let busy_deadline = started + Duration::from_secs(5);
    let not_found_deadline = started + Duration::from_secs(1);
    loop {
        match tokio::net::windows::named_pipe::ClientOptions::new().open(name) {
            Ok(client) => return Ok(client),
            Err(e)
                if (e.raw_os_error() == Some(ERROR_PIPE_BUSY) && Instant::now() < busy_deadline)
                    || (e.raw_os_error() == Some(ERROR_FILE_NOT_FOUND)
                        && Instant::now() < not_found_deadline) =>
            {
                tokio::time::sleep(Duration::from_millis(15)).await;
            }
            Err(e) => {
                return Err(UpscalerError::Diffusion(format!(
                    "Failed to connect to SeedVR2 Named Pipe '{name}': {e}"
                )));
            }
        }
    }
}

async fn ping_endpoint(endpoint: &IpcEndpoint) -> Result<()> {
    let mut stream = connect_stream(endpoint).await?;
    write_ipc_frame(&mut stream, &WorkerRequest::Ping, &[]).await?;
    let (msg, _): (WorkerMessage, Vec<u8>) = read_ipc_frame(&mut stream).await?;
    match msg {
        WorkerMessage::Pong { .. } => Ok(()),
        WorkerMessage::Error { message } => Err(UpscalerError::Diffusion(message)),
        other => Err(UpscalerError::Diffusion(format!(
            "Unexpected ping response from SeedVR2 worker: {other:?}"
        ))),
    }
}

async fn send_shutdown_over_ipc(endpoint: &IpcEndpoint) -> Result<()> {
    let mut stream = connect_stream(endpoint).await?;
    write_ipc_frame(&mut stream, &WorkerRequest::Shutdown, &[]).await?;
    let _: (WorkerMessage, Vec<u8>) = read_ipc_frame(&mut stream).await?;
    Ok(())
}

async fn send_restore_over_ipc(
    endpoint: &IpcEndpoint,
    req: &WorkerRequest,
    rgba_payload: &[u8],
    icc_profile: Option<Vec<u8>>,
    color_space: upscaler_core::ColorSpace,
    progress_cb: Option<ProgressCallback<'_>>,
) -> Result<ImageFrame> {
    let mut stream = connect_stream(endpoint).await?;
    write_ipc_frame(&mut stream, req, rgba_payload).await?;

    loop {
        let (msg, payload): (WorkerMessage, Vec<u8>) = read_ipc_frame(&mut stream).await?;
        match msg {
            WorkerMessage::Progress {
                stage,
                step,
                total_steps,
                progress,
            } => {
                if let Some(cb) = progress_cb {
                    let mapped = 0.05 + 0.88 * progress.clamp(0.0, 1.0);
                    cb(mapped, &format!("SeedVR2 {stage} ({step}/{total_steps})"));
                }
            }
            WorkerMessage::Result { width, height } => {
                let mut out = ImageFrame::new_rgba8(width, height, payload)?
                    .with_color_metadata(icc_profile, color_space);
                out.exif_orientation = 1;
                return Ok(out);
            }
            WorkerMessage::Error { message } => {
                return Err(UpscalerError::Diffusion(format!(
                    "SeedVR2 worker error: {message}"
                )));
            }
            other => {
                return Err(UpscalerError::Diffusion(format!(
                    "Unexpected IPC message from SeedVR2 worker: {other:?}"
                )));
            }
        }
    }
}

/// Safely execute a `Future` synchronously even if already inside a Tokio `current_thread` runtime.
pub(crate) fn run_async_blocking<F, T>(fut: F) -> Result<T>
where
    F: std::future::Future<Output = Result<T>> + Send,
    T: Send,
{
    std::thread::scope(|s| {
        s.spawn(|| -> Result<T> {
            let rt = tokio::runtime::Builder::new_current_thread()
                .enable_all()
                .build()
                .map_err(|e| UpscalerError::Diffusion(format!("Tokio runtime error: {e}")))?;
            rt.block_on(fut)
        })
        .join()
        .map_err(|_| UpscalerError::Diffusion("SeedVR2 async worker thread panicked".into()))?
    })
}
