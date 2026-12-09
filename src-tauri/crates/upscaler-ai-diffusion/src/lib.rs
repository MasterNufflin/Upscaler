//! Level 3 diffusion restoration engine (NO ComfyUI):
//! - **Mode A (SeedVR2 3B FP8/GGUF)**: isolated portable Python worker over local Unix Domain Socket
//!   (macOS/Linux) or Named Pipe (Windows) with streaming progress, `LAB / Wavelet Color Fix`,
//!   and `restoration_fidelity` blending.
//! - **Mode B (Ultimate SD Upscale + Z-Image-Turbo GGUF)**: tiled `img2img` orchestration over
//!   `stable-diffusion.cpp` (`sd` / `sd-cli`) with 2D Hann feathering and `LAB / Wavelet Color Fix`.

pub mod color_fix;
pub mod seedvr2;
pub mod z_image_turbo;

use std::path::PathBuf;
use std::sync::Arc;

use upscaler_core::{
    DiffusionMode, ImageFrame, ModelLifecycle, PipelineConfig, ProgressCallback, Result,
    UpscaleEngine,
};
use upscaler_gpu::GpuMathEngine;

pub use color_fix::{
    apply_color_fix, apply_lab_color_match, apply_wavelet_color_fix, blend_frames, lab_to_srgb,
    srgb_to_lab, DEFAULT_WAVELET_LEVELS,
};
pub use seedvr2::{
    materialize_worker_script, read_ipc_frame, resolve_seedvr2_model, resolve_seedvr2_python,
    write_ipc_frame, IpcEndpoint, SeedVr2Orchestrator, WorkerMessage, WorkerRequest,
    SEEDVR2_ESTIMATED_RAM_BYTES, SEEDVR2_MODEL_FILENAME, SEEDVR2_WORKER_SCRIPT,
};
pub use z_image_turbo::{
    base_upscale_rgb, build_diffusion_tile_grid, build_sd_cli_args, resolve_gguf_model,
    resolve_sd_binary, SdTileInvocation, ZImageTurboRunner, DEFAULT_Z_IMAGE_PROMPT,
    Z_IMAGE_TURBO_GGUF_FILENAME,
};

/// Default idle auto-shutdown timeout for the isolated SeedVR2 worker (2 minutes, PLAN.md Section 2.1).
const DEFAULT_SEEDVR2_IDLE_TIMEOUT_SECS: u64 = 120;

/// Unified Level 3 diffusion restoration engine implementing `UpscaleEngine` and `ModelLifecycle`.
pub struct DiffusionEngine {
    models_dir: Option<PathBuf>,
    sd_binary: Option<PathBuf>,
    seedvr2_python: Option<PathBuf>,
    seedvr2_endpoint: Option<IpcEndpoint>,
    gpu_engine: Option<Arc<GpuMathEngine>>,
    idle_timeout_secs: u64,
    seedvr2: SeedVr2Orchestrator,
}

impl DiffusionEngine {
    /// Zero-argument constructor (kept intact for workspace callers).
    pub fn new() -> Self {
        Self::rebuild(None, None, None, None, None, DEFAULT_SEEDVR2_IDLE_TIMEOUT_SECS)
    }

    fn rebuild(
        models_dir: Option<PathBuf>,
        sd_binary: Option<PathBuf>,
        seedvr2_python: Option<PathBuf>,
        seedvr2_endpoint: Option<IpcEndpoint>,
        gpu_engine: Option<Arc<GpuMathEngine>>,
        idle_timeout_secs: u64,
    ) -> Self {
        let seedvr2 = SeedVr2Orchestrator::new(
            models_dir.clone(),
            seedvr2_python.clone(),
            seedvr2_endpoint.clone(),
            gpu_engine.clone(),
            idle_timeout_secs,
        );
        Self {
            models_dir,
            sd_binary,
            seedvr2_python,
            seedvr2_endpoint,
            gpu_engine,
            idle_timeout_secs,
            seedvr2,
        }
    }

    /// Override the directory where downloaded diffusion models/workers live.
    pub fn with_models_dir(self, dir: impl Into<PathBuf>) -> Self {
        Self::rebuild(
            Some(dir.into()),
            self.sd_binary,
            self.seedvr2_python,
            self.seedvr2_endpoint,
            self.gpu_engine,
            self.idle_timeout_secs,
        )
    }

    /// Attach a `GpuMathEngine` for fast GPU Lanczos4 base upscaling prior to diffusion tiling.
    pub fn with_gpu_engine(self, gpu: Arc<GpuMathEngine>) -> Self {
        Self::rebuild(
            self.models_dir,
            self.sd_binary,
            self.seedvr2_python,
            self.seedvr2_endpoint,
            Some(gpu),
            self.idle_timeout_secs,
        )
    }

    /// Explicitly specify the `stable-diffusion.cpp` (`sd` / `sd-cli`) binary path.
    pub fn with_sd_binary(self, path: impl Into<PathBuf>) -> Self {
        Self::rebuild(
            self.models_dir,
            Some(path.into()),
            self.seedvr2_python,
            self.seedvr2_endpoint,
            self.gpu_engine,
            self.idle_timeout_secs,
        )
    }

    /// Explicitly specify the isolated portable Python interpreter for SeedVR2.
    pub fn with_seedvr2_python(self, path: impl Into<PathBuf>) -> Self {
        Self::rebuild(
            self.models_dir,
            self.sd_binary,
            Some(path.into()),
            self.seedvr2_endpoint,
            self.gpu_engine,
            self.idle_timeout_secs,
        )
    }

    /// Attach a pre-bound SeedVR2 local IPC endpoint (e.g. for live socket testing or external daemon).
    pub fn with_seedvr2_endpoint(self, endpoint: IpcEndpoint) -> Self {
        Self::rebuild(
            self.models_dir,
            self.sd_binary,
            self.seedvr2_python,
            Some(endpoint),
            self.gpu_engine,
            self.idle_timeout_secs,
        )
    }

    /// Configure idle auto-shutdown timeout (seconds) for the managed SeedVR2 worker.
    pub fn with_idle_timeout_secs(self, secs: u64) -> Self {
        Self::rebuild(
            self.models_dir,
            self.sd_binary,
            self.seedvr2_python,
            self.seedvr2_endpoint,
            self.gpu_engine,
            secs,
        )
    }
}

impl Default for DiffusionEngine {
    fn default() -> Self {
        Self::new()
    }
}

impl UpscaleEngine for DiffusionEngine {
    fn name(&self) -> &str {
        "diffusion-restoration-engine"
    }

    fn process(
        &self,
        frame: &ImageFrame,
        config: &PipelineConfig,
        progress_cb: Option<ProgressCallback<'_>>,
    ) -> Result<ImageFrame> {
        match config.diffusion.mode {
            DiffusionMode::ZImageTurbo => {
                // Ensure any resident SeedVR2 worker is unloaded before running heavy sd.cpp tiling
                // so peak RAM stays safely within the 16 GB budget.
                if self.seedvr2.active_memory_bytes() > 0 {
                    self.seedvr2.unload();
                }
                let runner = ZImageTurboRunner::new(
                    self.models_dir.clone(),
                    self.sd_binary.clone(),
                    self.gpu_engine.clone(),
                );
                runner.run(frame, config, progress_cb)
            }
            DiffusionMode::SeedVr2 => seedvr2::run_async_blocking(
                self.seedvr2.restore_async(frame, config, progress_cb),
            ),
        }
    }
}

impl ModelLifecycle for DiffusionEngine {
    fn active_memory_bytes(&self) -> u64 {
        self.seedvr2.active_memory_bytes()
    }

    fn unload(&self) {
        self.seedvr2.unload();
    }
}
