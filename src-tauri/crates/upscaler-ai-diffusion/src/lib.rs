//! Level 3 diffusion restoration engine (Ultimate SD Upscale + Z-Image-Turbo via sd.cpp,
//! and isolated SeedVR2 3B worker via Unix socket / Named Pipe).
//! Owned by the `ai-engines` worker.

use upscaler_core::{
    ImageFrame, ModelLifecycle, PipelineConfig, ProgressCallback, Result, UpscaleEngine,
    UpscalerError,
};

pub struct DiffusionEngine;

impl DiffusionEngine {
    pub fn new() -> Self {
        Self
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
        _frame: &ImageFrame,
        _config: &PipelineConfig,
        _progress_cb: Option<ProgressCallback<'_>>,
    ) -> Result<ImageFrame> {
        Err(UpscalerError::Diffusion(
            "Diffusion engine not yet initialized".into(),
        ))
    }
}

impl ModelLifecycle for DiffusionEngine {
    fn active_memory_bytes(&self) -> u64 {
        0
    }

    fn unload(&self) {}
}
