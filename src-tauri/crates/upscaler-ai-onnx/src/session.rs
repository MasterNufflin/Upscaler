//! Cross-platform ONNX Runtime (`ort`) session manager with hardware Execution Providers:
//! - macOS: CoreML Execution Provider (Apple Neural Engine / Metal GPU) with CPU fallback
//! - Windows: DirectML Execution Provider (+ optional CUDA / TensorRT) with CPU fallback
//! - Auto-detects FP16 vs FP32 input/output tensor precision and spatial scale factor.

use std::path::{Path, PathBuf};
use std::sync::OnceLock;

use half::f16;
use ort::environment::Environment;
use ort::ep::ExecutionProviderDispatch;
use ort::session::builder::{AutoDevicePolicy, GraphOptimizationLevel};
use ort::session::Session;
use ort::value::{Tensor, TensorElementType, ValueType};
use upscaler_core::{ImageFrame, Result, UpscalerError};

use crate::tensor::{
    pack_rgba_to_nchw_f16, pack_rgba_to_nchw_f32, unpack_nchw_f16_to_rgba, unpack_nchw_f32_to_rgba,
    TensorDtype,
};

/// Process-wide ONNX Runtime `Environment` (`ort` allows exactly one active environment per process).
static ORT_ENV: OnceLock<std::result::Result<Environment, String>> = OnceLock::new();

/// Initialize (or reuse) the process-global ONNX Runtime environment.
pub fn get_or_init_ort_env() -> Result<&'static Environment> {
    let res = ORT_ENV.get_or_init(|| {
        ort::init()
            .with_name("upscaler-ai-onnx")
            .build()
            .map_err(|e| format!("Failed to initialize ONNX Runtime environment: {e}"))
    });
    res.as_ref()
        .map_err(|msg| UpscalerError::Inference(msg.clone()))
}

/// Hardware execution provider active for a loaded ONNX session.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ExecutionProviderKind {
    CoreMl { compute_units: String },
    DirectMl,
    Cuda,
    TensorRt,
    Cpu,
}

impl ExecutionProviderKind {
    pub fn display_name(&self) -> String {
        match self {
            Self::CoreMl { compute_units } => format!("CoreML ({compute_units})"),
            Self::DirectMl => "DirectML".into(),
            Self::Cuda => "CUDA".into(),
            Self::TensorRt => "TensorRT".into(),
            Self::Cpu => "CPU".into(),
        }
    }
}

/// Auto-detected ONNX model input/output tensor contract.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ModelIoInfo {
    pub input_name: String,
    pub output_name: String,
    pub input_dtype: TensorDtype,
    pub output_dtype: TensorDtype,
    pub scale_factor: u32,
    pub fixed_input_hw: Option<(u32, u32)>,
}

/// Managed ONNX Runtime inference session plus metadata and estimated RAM footprint.
pub struct OnnxSessionHandle {
    session: Session,
    pub model_id: String,
    pub model_path: Option<PathBuf>,
    pub io_info: ModelIoInfo,
    pub active_ep: ExecutionProviderKind,
    pub estimated_ram_bytes: u64,
    eco_mode: bool,
}

impl OnnxSessionHandle {
    /// Load an ONNX model from disk with platform-optimal Execution Providers and CPU fallback.
    pub fn load_from_file(model_id: &str, path: &Path, eco_mode: bool) -> Result<Self> {
        if !path.is_file() {
            return Err(UpscalerError::ModelNotFound(format!(
                "ONNX model file not found at '{}'. Download it via Model Manager.",
                path.display()
            )));
        }

        let file_bytes = std::fs::metadata(path).map(|m| m.len()).unwrap_or(0);
        let (session, active_ep) = build_session_with_fallback(
            model_id,
            eco_mode,
            |mut builder| builder.commit_from_file(path),
        )?;

        let io_info = inspect_model_io(&session, model_id)?;
        let estimated_ram_bytes = estimate_session_ram_bytes(file_bytes, io_info.input_dtype);

        tracing::info!(
            "Loaded ONNX model '{}' from '{}' on {} (in={:?}, out={:?}, scale={}x, est={:.1} MB)",
            model_id,
            path.display(),
            active_ep.display_name(),
            io_info.input_dtype,
            io_info.output_dtype,
            io_info.scale_factor,
            estimated_ram_bytes as f64 / (1024.0 * 1024.0),
        );

        Ok(Self {
            session,
            model_id: model_id.to_string(),
            model_path: Some(path.to_path_buf()),
            io_info,
            active_ep,
            estimated_ram_bytes,
            eco_mode,
        })
    }

    /// Load an ONNX model directly from in-memory protobuf bytes with platform-optimal EPs and CPU fallback.
    pub fn load_from_memory(model_id: &str, model_bytes: &[u8], eco_mode: bool) -> Result<Self> {
        if model_bytes.is_empty() {
            return Err(UpscalerError::InvalidConfig(
                "ONNX model buffer is empty".into(),
            ));
        }

        let (session, active_ep) = build_session_with_fallback(
            model_id,
            eco_mode,
            |mut builder| builder.commit_from_memory(model_bytes),
        )?;

        let io_info = inspect_model_io(&session, model_id)?;
        let estimated_ram_bytes =
            estimate_session_ram_bytes(model_bytes.len() as u64, io_info.input_dtype);

        tracing::info!(
            "Loaded in-memory ONNX model '{}' ({} bytes) on {} (in={:?}, out={:?}, scale={}x)",
            model_id,
            model_bytes.len(),
            active_ep.display_name(),
            io_info.input_dtype,
            io_info.output_dtype,
            io_info.scale_factor,
        );

        Ok(Self {
            session,
            model_id: model_id.to_string(),
            model_path: None,
            io_info,
            active_ep,
            estimated_ram_bytes,
            eco_mode,
        })
    }

    /// Run inference on a single opaque RGB tile (`RGBA8` with alpha ignored/255).
    /// Returns the upscaled RGB tile and the observed spatial scale factor.
    ///
    /// If a hardware EP (e.g. CoreML / DirectML) succeeds at session load time but fails at
    /// runtime (for instance CoreML rejecting a dynamic 0-element intermediate tensor), this
    /// automatically reloads the session on CPU and retries transparently.
    pub fn infer_tile(&mut self, tile_rgb: &ImageFrame) -> Result<(ImageFrame, u32)> {
        match self.infer_tile_once(tile_rgb) {
            Ok(res) => Ok(res),
            Err(err) if self.active_ep != ExecutionProviderKind::Cpu => {
                if let Some(ref path) = self.model_path.clone() {
                    tracing::warn!(
                        "ONNX hardware EP {} failed at runtime for '{}': {}. Reloading on CPU fallback...",
                        self.active_ep.display_name(),
                        self.model_id,
                        err
                    );
                    let cpu_session = build_cpu_only_session(&self.model_id, self.eco_mode, |mut b| {
                        b.commit_from_file(path)
                    })?;
                    self.session = cpu_session;
                    self.active_ep = ExecutionProviderKind::Cpu;
                    self.infer_tile_once(tile_rgb)
                } else {
                    Err(err)
                }
            }
            Err(err) => Err(err),
        }
    }

    fn infer_tile_once(&mut self, tile_rgb: &ImageFrame) -> Result<(ImageFrame, u32)> {
        let h = tile_rgb.height as usize;
        let w = tile_rgb.width as usize;
        let in_name = self.io_info.input_name.clone();
        let out_name = self.io_info.output_name.clone();
        let in_dtype = self.io_info.input_dtype;
        let out_dtype = self.io_info.output_dtype;

        let outputs = match in_dtype {
            TensorDtype::Float16 => {
                let packed = pack_rgba_to_nchw_f16(tile_rgb);
                let tensor = Tensor::<f16>::from_array(([1usize, 3, h, w], packed))
                    .map_err(|e| UpscalerError::Inference(format!("FP16 input tensor error: {e}")))?;
                self.session
                    .run(ort::inputs![in_name.as_str() => tensor])
                    .map_err(|e| UpscalerError::Inference(format!("ONNX FP16 inference failed: {e}")))?
            }
            TensorDtype::Float32 => {
                let packed = pack_rgba_to_nchw_f32(tile_rgb);
                let tensor = Tensor::<f32>::from_array(([1usize, 3, h, w], packed))
                    .map_err(|e| UpscalerError::Inference(format!("FP32 input tensor error: {e}")))?;
                self.session
                    .run(ort::inputs![in_name.as_str() => tensor])
                    .map_err(|e| UpscalerError::Inference(format!("ONNX FP32 inference failed: {e}")))?
            }
        };

        let out_val = outputs.get(out_name.as_str()).unwrap_or(&outputs[0]);

        let (frame, out_w, out_h) = match out_dtype {
            TensorDtype::Float16 => {
                let (shape, data) = out_val.try_extract_tensor::<f16>().map_err(|e| {
                    UpscalerError::Inference(format!("Failed to extract FP16 output tensor: {e}"))
                })?;
                let (ow, oh) = parse_nchw_hw(shape)?;
                (unpack_nchw_f16_to_rgba(data, ow, oh)?, ow, oh)
            }
            TensorDtype::Float32 => {
                let (shape, data) = out_val.try_extract_tensor::<f32>().map_err(|e| {
                    UpscalerError::Inference(format!("Failed to extract FP32 output tensor: {e}"))
                })?;
                let (ow, oh) = parse_nchw_hw(shape)?;
                (unpack_nchw_f32_to_rgba(data, ow, oh)?, ow, oh)
            }
        };

        let observed_scale = if tile_rgb.width > 0 && out_w >= tile_rgb.width {
            (out_w / tile_rgb.width).max(1)
        } else if tile_rgb.height > 0 && out_h >= tile_rgb.height {
            (out_h / tile_rgb.height).max(1)
        } else {
            self.io_info.scale_factor
        };

        Ok((frame, observed_scale))
    }
}

fn parse_nchw_hw(shape: &[i64]) -> Result<(u32, u32)> {
    if shape.len() != 4 {
        return Err(UpscalerError::Inference(format!(
            "Expected 4D NCHW output tensor, got shape {shape:?}"
        )));
    }
    let c = shape[1];
    let h = shape[2];
    let w = shape[3];
    if c != 3 || h <= 0 || w <= 0 {
        return Err(UpscalerError::Inference(format!(
            "Unsupported output tensor shape {shape:?} (expected [1, 3, H, W])"
        )));
    }
    Ok((w as u32, h as u32))
}

fn build_cpu_only_session<F>(
    model_id: &str,
    eco_mode: bool,
    mut commit_fn: F,
) -> Result<Session>
where
    F: FnMut(ort::session::builder::SessionBuilder) -> ort::Result<Session>,
{
    let env = get_or_init_ort_env()?;
    let mut builder = Session::builder(env).map_err(|e| {
        UpscalerError::Inference(format!("Failed to create CPU ONNX SessionBuilder: {e}"))
    })?;
    builder = builder
        .with_auto_device(AutoDevicePolicy::PreferCPU)
        .unwrap_or_else(|e| e.recover())
        .with_optimization_level(GraphOptimizationLevel::Level3)
        .unwrap_or_else(|e| e.recover())
        .with_intra_threads(recommended_cpu_threads(eco_mode))
        .unwrap_or_else(|e| e.recover())
        .with_inter_threads(1)
        .unwrap_or_else(|e| e.recover())
        .with_execution_providers([ort::ep::CPU::default().build()])
        .unwrap_or_else(|e| e.recover());
    commit_fn(builder).map_err(|e| {
        UpscalerError::Inference(format!(
            "Failed to load ONNX CPU fallback session for '{model_id}': {e}"
        ))
    })
}

fn build_session_with_fallback<F>(
    model_id: &str,
    eco_mode: bool,
    mut commit_fn: F,
) -> Result<(Session, ExecutionProviderKind)>
where
    F: FnMut(ort::session::builder::SessionBuilder) -> ort::Result<Session>,
{
    let env = get_or_init_ort_env()?;
    let candidates = platform_ep_candidates(model_id, eco_mode);

    for (kind, eps) in candidates {
        let mut builder = match Session::builder(env) {
            Ok(b) => b,
            Err(e) => {
                return Err(UpscalerError::Inference(format!(
                    "Failed to create ONNX SessionBuilder: {e}"
                )));
            }
        };

        builder = builder
            .with_auto_device(AutoDevicePolicy::PreferCPU)
            .unwrap_or_else(|e| e.recover())
            .with_optimization_level(GraphOptimizationLevel::Level3)
            .unwrap_or_else(|e| e.recover());

        // Limit CPU threads in Eco Mode on MacBook Air passive cooling (PLAN.md Section 2.2)
        let threads = recommended_cpu_threads(eco_mode);
        builder = builder
            .with_intra_threads(threads)
            .unwrap_or_else(|e| e.recover())
            .with_inter_threads(1)
            .unwrap_or_else(|e| e.recover());

        if !eps.is_empty() {
            match builder.with_execution_providers(eps) {
                Ok(b) => builder = b,
                Err(e) => {
                    tracing::warn!(
                        "Execution provider {} registration failed for '{}': {}; trying fallback",
                        kind.display_name(),
                        model_id,
                        e
                    );
                    continue;
                }
            }
        }

        match commit_fn(builder) {
            Ok(session) => return Ok((session, kind)),
            Err(e) => {
                if kind == ExecutionProviderKind::Cpu {
                    return Err(UpscalerError::Inference(format!(
                        "Failed to load ONNX session for '{}' even on CPU fallback: {e}",
                        model_id
                    )));
                }
                tracing::warn!(
                    "ONNX session commit failed with {} for '{}': {}; falling back to next provider",
                    kind.display_name(),
                    model_id,
                    e
                );
            }
        }
    }

    Err(UpscalerError::Inference(format!(
        "No usable ONNX Runtime execution provider available for '{model_id}'"
    )))
}

fn recommended_cpu_threads(eco_mode: bool) -> usize {
    let cores = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(4);
    if eco_mode {
        (cores / 2).clamp(1, 4)
    } else {
        cores.clamp(1, 8)
    }
}

/// Build the ordered list of platform Execution Provider candidates (hardware first, CPU last).
pub fn platform_ep_candidates(
    model_id: &str,
    eco_mode: bool,
) -> Vec<(ExecutionProviderKind, Vec<ExecutionProviderDispatch>)> {
    let mut candidates: Vec<(ExecutionProviderKind, Vec<ExecutionProviderDispatch>)> = Vec::new();

    #[cfg(target_os = "macos")]
    {
        use ort::ep::coreml::{ComputeUnits, ModelFormat, SpecializationStrategy};

        // SwinIR ONNX graphs contain dynamic Shifted-Window Pad/Slice ops that produce 0-element
        // intermediate tensors rejected by Apple CoreML EP (`coreml_execution_provider.cc:226`).
        // Skip CoreML for SwinIR directly (saving ~5s of failed CoreML compile overhead); all
        // ESRGAN-family models (4x-UltraSharp, NMKD-Siax, Real-ESRGAN, BSRGAN) run on CoreML ANE+GPU.
        let is_swinir = model_id.to_ascii_lowercase().contains("swinir");
        if !is_swinir {
            let (compute_units, label) = if eco_mode {
                (ComputeUnits::CPUAndNeuralEngine, "ANE/Eco".to_string())
            } else {
                (ComputeUnits::All, "ANE+GPU".to_string())
            };

            let mut coreml_builder = ort::ep::CoreML::default()
                .with_compute_units(compute_units)
                .with_model_format(ModelFormat::MLProgram)
                .with_specialization_strategy(SpecializationStrategy::FastPrediction)
                .with_low_precision_accumulation_on_gpu(true);

            if let Some(cache_dir) = coreml_model_cache_dir() {
                coreml_builder = coreml_builder.with_model_cache_dir(cache_dir);
            }

            let coreml_ep = coreml_builder.build();

            candidates.push((
                ExecutionProviderKind::CoreMl {
                    compute_units: label,
                },
                vec![coreml_ep, ort::ep::CPU::default().build()],
            ));
        }
    }

    #[cfg(target_os = "windows")]
    {
        let _ = model_id;
        #[cfg(feature = "tensorrt")]
        {
            let trt = ort::ep::TensorRT::default()
                .with_fp16(true)
                .build();
            candidates.push((
                ExecutionProviderKind::TensorRt,
                vec![trt, ort::ep::CPU::default().build()],
            ));
        }
        #[cfg(feature = "cuda")]
        {
            let cuda = ort::ep::CUDA::default().build();
            candidates.push((
                ExecutionProviderKind::Cuda,
                vec![cuda, ort::ep::CPU::default().build()],
            ));
        }

        let pref = if eco_mode {
            ort::ep::directml::PerformancePreference::MinimumPower
        } else {
            ort::ep::directml::PerformancePreference::HighPerformance
        };
        let dml = ort::ep::DirectML::default()
            .with_performance_preference(pref)
            .build();
        candidates.push((
            ExecutionProviderKind::DirectMl,
            vec![dml, ort::ep::CPU::default().build()],
        ));
    }

    #[cfg(not(any(target_os = "macos", target_os = "windows")))]
    {
        let _ = (model_id, eco_mode);
        #[cfg(feature = "cuda")]
        {
            let cuda = ort::ep::CUDA::default().build();
            candidates.push((
                ExecutionProviderKind::Cuda,
                vec![cuda, ort::ep::CPU::default().build()],
            ));
        }
    }

    // Guaranteed clean CPU fallback on every OS
    candidates.push((
        ExecutionProviderKind::Cpu,
        vec![ort::ep::CPU::default().build()],
    ));

    candidates
}

#[cfg(target_os = "macos")]
fn coreml_model_cache_dir() -> Option<String> {
    let home = std::env::var_os("HOME")?;
    let dir = PathBuf::from(home)
        .join("Library")
        .join("Caches")
        .join("Upscaler")
        .join("coreml_cache");
    if std::fs::create_dir_all(&dir).is_ok() {
        dir.to_str().map(|s| s.to_string())
    } else {
        None
    }
}

fn inspect_model_io(session: &Session, model_id: &str) -> Result<ModelIoInfo> {
    let inputs = session.inputs();
    let outputs = session.outputs();
    if inputs.is_empty() || outputs.is_empty() {
        return Err(UpscalerError::Inference(format!(
            "ONNX model '{model_id}' must expose at least one input and one output tensor"
        )));
    }

    let input = &inputs[0];
    let output = &outputs[0];

    let (input_dtype, in_hw) = extract_tensor_dtype_and_hw(input.dtype(), "input")?;
    let (output_dtype, out_hw) = extract_tensor_dtype_and_hw(output.dtype(), "output")?;

    let scale_factor = match (in_hw, out_hw) {
        (Some((ih, iw)), Some((oh, ow))) if ih > 0 && iw > 0 && oh >= ih && ow >= iw => {
            (oh / ih).max(1)
        }
        _ => infer_scale_from_model_id(model_id),
    };

    Ok(ModelIoInfo {
        input_name: input.name().to_string(),
        output_name: output.name().to_string(),
        input_dtype,
        output_dtype,
        scale_factor,
        fixed_input_hw: in_hw,
    })
}

fn extract_tensor_dtype_and_hw(
    val_type: &ValueType,
    role: &str,
) -> Result<(TensorDtype, Option<(u32, u32)>)> {
    match val_type {
        ValueType::Tensor { ty, shape, .. } => {
            let dtype = match ty {
                TensorElementType::Float16 => TensorDtype::Float16,
                TensorElementType::Float32 => TensorDtype::Float32,
                other => {
                    return Err(UpscalerError::Inference(format!(
                        "Unsupported ONNX {role} tensor dtype {other:?} (expected Float16 or Float32)"
                    )));
                }
            };
            let hw = if shape.len() == 4 && shape[2] > 0 && shape[3] > 0 {
                Some((shape[2] as u32, shape[3] as u32))
            } else {
                None
            };
            Ok((dtype, hw))
        }
        other => Err(UpscalerError::Inference(format!(
            "ONNX {role} must be a Tensor, got {other:?}"
        ))),
    }
}

/// Infer default upscale factor from model identifier when spatial dims are dynamic (`-1`).
pub fn infer_scale_from_model_id(model_id: &str) -> u32 {
    let lower = model_id.to_ascii_lowercase();
    if lower.contains("1x") || lower.contains("x1") || lower.contains("identity") {
        1
    } else if lower.contains("2x") || lower.contains("x2") {
        2
    } else if lower.contains("3x") || lower.contains("x3") {
        3
    } else if lower.contains("8x") || lower.contains("x8") {
        8
    } else {
        4
    }
}

fn estimate_session_ram_bytes(model_file_bytes: u64, dtype: TensorDtype) -> u64 {
    // ONNX session holds deserialized weights + compiled EP graph + activation scratchpad.
    // Typically ~2.5x model weights for FP16 and ~3.5x for FP32, with a 64 MB floor for non-trivial sessions.
    let mult = match dtype {
        TensorDtype::Float16 => 3u64,
        TensorDtype::Float32 => 4u64,
    };
    model_file_bytes
        .saturating_mul(mult)
        .max(64 * 1024 * 1024)
}

/// Map canonical catalog `model_id` values to their standard on-disk filenames.
pub fn canonical_onnx_filename(model_id: &str) -> String {
    match model_id {
        "4x-ultrasharp-fp16" => "4x-UltraSharp-fp16.onnx".into(),
        "4x-nmkd-siax-fp16" => "4x-NMKD-Siax-fp16.onnx".into(),
        "realesrgan-x4plus-fp16" => "realesrgan-x4plus-fp16.onnx".into(),
        "bsrgan-x4-fp16" => "bsrgan-x4-fp16.onnx".into(),
        "swinir-m-x4-fp16" => "swinir-m-x4-fp16.onnx".into(),
        other => {
            if other.ends_with(".onnx") {
                other.to_string()
            } else {
                format!("{other}.onnx")
            }
        }
    }
}

/// Default platform models directory matching `upscaler-models::default_models_dir()`.
pub fn default_models_dir() -> PathBuf {
    #[cfg(target_os = "macos")]
    {
        if let Ok(home) = std::env::var("HOME") {
            return PathBuf::from(home)
                .join("Library")
                .join("Application Support")
                .join("Upscaler")
                .join("models");
        }
    }

    #[cfg(target_os = "windows")]
    {
        if let Ok(local_app_data) = std::env::var("LOCALAPPDATA") {
            return PathBuf::from(local_app_data).join("Upscaler").join("models");
        }
    }

    if let Ok(xdg) = std::env::var("XDG_DATA_HOME") {
        return PathBuf::from(xdg).join("Upscaler").join("models");
    }
    if let Ok(home) = std::env::var("HOME") {
        return PathBuf::from(home)
            .join(".local")
            .join("share")
            .join("Upscaler")
            .join("models");
    }
    PathBuf::from(".").join("models")
}

/// Resolve the local ONNX model file path for `model_id`.
///
/// Search order:
/// 1. Direct path if `model_id` already points to an existing file.
/// 2. `UPSCALER_MODELS_DIR` environment variable override.
/// 3. Configured `models_dir` (or platform default `~/Library/Application Support/Upscaler/models` / `%LOCALAPPDATA%\Upscaler\models`).
/// 4. Configured `bundled_dir` (if provided).
/// 5. Bundled resource locations (`resources/models/<file>`, `src-tauri/resources/models/<file>`, next to executable).
pub fn resolve_model_file(
    model_id: &str,
    models_dir: Option<&Path>,
    bundled_dir: Option<&Path>,
) -> Result<PathBuf> {
    let direct = Path::new(model_id);
    if direct.is_file() {
        return Ok(direct.to_path_buf());
    }

    let filename = canonical_onnx_filename(model_id);
    let mut searched: Vec<PathBuf> = Vec::new();

    // 1. Environment variable override (`UPSCALER_MODELS_DIR`)
    if let Ok(env_dir) = std::env::var("UPSCALER_MODELS_DIR") {
        if !env_dir.trim().is_empty() {
            let p = PathBuf::from(env_dir).join(&filename);
            if p.is_file() {
                return Ok(p);
            }
            searched.push(p);
        }
    }

    // 2. User models_dir (explicit or platform default)
    let user_dir = models_dir
        .map(Path::to_path_buf)
        .unwrap_or_else(default_models_dir);
    let user_path = user_dir.join(&filename);
    if user_path.is_file() {
        return Ok(user_path);
    }
    searched.push(user_path);

    // 3. Explicit bundled_dir
    if let Some(bdir) = bundled_dir {
        let p = bdir.join(&filename);
        if p.is_file() {
            return Ok(p);
        }
        searched.push(p);
    }

    // 4. Relative / bundled resource locations
    let mut resource_candidates = vec![
        PathBuf::from("resources").join("models").join(&filename),
        PathBuf::from("src-tauri")
            .join("resources")
            .join("models")
            .join(&filename),
    ];

    if let Ok(exe) = std::env::current_exe() {
        if let Some(exe_dir) = exe.parent() {
            resource_candidates.push(exe_dir.join("resources").join("models").join(&filename));
            // macOS `.app/Contents/MacOS/<bin>` -> `../Resources/resources/models/<file>`
            resource_candidates.push(
                exe_dir
                    .join("..")
                    .join("Resources")
                    .join("resources")
                    .join("models")
                    .join(&filename),
            );
            resource_candidates.push(
                exe_dir
                    .join("..")
                    .join("Resources")
                    .join("models")
                    .join(&filename),
            );
        }
    }

    for candidate in resource_candidates {
        if candidate.is_file() {
            return Ok(candidate);
        }
        searched.push(candidate);
    }

    let searched_list = searched
        .iter()
        .map(|p| p.display().to_string())
        .collect::<Vec<_>>()
        .join(", ");

    Err(UpscalerError::ModelNotFound(format!(
        "ONNX model '{model_id}' ({filename}) not found. Open Model Manager to download it. Searched: [{searched_list}]"
    )))
}
