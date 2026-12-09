//! Level 1 algorithmic GPU upscaling & image processing engine (`wgpu`).
//! Owned by the `gpu-math` worker.

use upscaler_core::{
    ClaheConfig, ImageFrame, PipelineConfig, PostProcessEngine, PreDenoiseConfig,
    PreDenoiseEngine, ProgressCallback, Result, SharpenConfig, UpscaleEngine, UpscalerError,
};

pub struct GpuMathEngine;

impl GpuMathEngine {
    pub fn new() -> Result<Self> {
        Ok(Self)
    }
}

impl UpscaleEngine for GpuMathEngine {
    fn name(&self) -> &str {
        "wgpu-math-engine"
    }

    fn process(
        &self,
        _frame: &ImageFrame,
        _config: &PipelineConfig,
        _progress_cb: Option<ProgressCallback<'_>>,
    ) -> Result<ImageFrame> {
        Err(UpscalerError::Gpu("GPU math engine not yet initialized".into()))
    }
}

impl PreDenoiseEngine for GpuMathEngine {
    fn apply_pre_denoise(
        &self,
        _frame: &ImageFrame,
        _config: &PreDenoiseConfig,
    ) -> Result<ImageFrame> {
        Err(UpscalerError::Gpu("Pre-denoise not yet initialized".into()))
    }
}

impl PostProcessEngine for GpuMathEngine {
    fn apply_post_process(
        &self,
        _frame: &ImageFrame,
        _clahe: &ClaheConfig,
        _sharpen: &SharpenConfig,
    ) -> Result<ImageFrame> {
        Err(UpscalerError::Gpu("Post-process not yet initialized".into()))
    }
}
