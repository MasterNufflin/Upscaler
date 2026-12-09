//! Level 2 classical AI upscaler (`ort` / ONNX Runtime: CoreML ANE/GPU on macOS,
//! DirectML/CUDA/TensorRT on Windows, zero-seam Hann tiling, alpha-safe unbleed,
//! Lanczos4 supersampling, stage caching, and ROI preview).

pub mod cache;
pub mod engine;
pub mod session;
pub mod tensor;

pub use cache::{compute_frame_hash, AiStageCache, StageCacheKey};
pub use engine::OnnxUpscaleEngine;
pub use session::{
    canonical_onnx_filename, default_models_dir, get_or_init_ort_env, infer_scale_from_model_id,
    platform_ep_candidates, resolve_model_file, ExecutionProviderKind, ModelIoInfo,
    OnnxSessionHandle,
};
pub use tensor::{
    downscale_lanczos4_cpu, pack_rgba_to_nchw_f16, pack_rgba_to_nchw_f32,
    unpack_nchw_f16_to_rgba, unpack_nchw_f32_to_rgba, TensorDtype,
};
