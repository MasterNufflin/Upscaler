//! Level 2 classical AI upscaler (`ort` / ONNX Runtime: CoreML ANE/GPU on macOS, DirectML/CUDA on Windows).
//! Owned by the `ai-engines` worker.

use upscaler_core::{
    ImageFrame, ModelLifecycle, PipelineConfig, ProgressCallback, Result, UpscaleEngine,
    UpscalerError,
};

pub struct OnnxUpscaleEngine;

impl OnnxUpscaleEngine {
    pub fn new() -> Self {
        Self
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
        _frame: &ImageFrame,
        _config: &PipelineConfig,
        _progress_cb: Option<ProgressCallback<'_>>,
    ) -> Result<ImageFrame> {
        Err(UpscalerError::Inference(
            "ONNX AI engine not yet initialized".into(),
        ))
    }
}

impl ModelLifecycle for OnnxUpscaleEngine {
    fn active_memory_bytes(&self) -> u64 {
        0
    }

    fn unload(&self) {}
}
