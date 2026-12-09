use crate::config::{ClaheConfig, PipelineConfig, PreDenoiseConfig, SharpenConfig};
use crate::error::Result;
use crate::frame::ImageFrame;

/// Progress callback invoked by upscaling engines: `(progress_0_to_1, message)`.
pub type ProgressCallback<'a> = &'a (dyn Fn(f32, &str) + Send + Sync);

/// Common trait for any Level 1 / Level 2 / Level 3 upscaling engine.
pub trait UpscaleEngine: Send + Sync {
    fn name(&self) -> &str;

    fn process(
        &self,
        frame: &ImageFrame,
        config: &PipelineConfig,
        progress_cb: Option<ProgressCallback<'_>>,
    ) -> Result<ImageFrame>;
}

/// Pre-denoise stage (Bilateral / Fast Non-Local Means) running at source resolution.
pub trait PreDenoiseEngine: Send + Sync {
    fn apply_pre_denoise(
        &self,
        frame: &ImageFrame,
        config: &PreDenoiseConfig,
    ) -> Result<ImageFrame>;
}

/// Real-time post-processing stage (CIE LAB CLAHE + CAS / Unsharp Mask).
pub trait PostProcessEngine: Send + Sync {
    fn apply_post_process(
        &self,
        frame: &ImageFrame,
        clahe: &ClaheConfig,
        sharpen: &SharpenConfig,
    ) -> Result<ImageFrame>;
}

/// Memory lifecycle control for heavy Level 2 & Level 3 models (16 GB RAM budget).
pub trait ModelLifecycle: Send + Sync {
    fn active_memory_bytes(&self) -> u64;
    fn unload(&self);
}
