//! Cross-platform ONNX Runtime (`ort`) session manager with hardware Execution Providers:
//! - macOS: Static-Shape CoreML EP (Apple Neural Engine + Metal GPU) & WebGPU (Dawn Metal GPU) with CPU fallback
//! - Windows: DirectML EP (+ optional CUDA / TensorRT) with CPU fallback
//! - Auto-detects FP16 vs FP32 input/output tensor precision, symbolic input dimensions, and spatial scale factor.

use std::path::{Path, PathBuf};
use std::sync::OnceLock;

use half::f16;
use ort::environment::Environment;
use ort::ep::ExecutionProviderDispatch;
use ort::session::builder::{AutoDevicePolicy, GraphOptimizationLevel, SessionBuilder};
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
    WebGpu,
    DirectMl,
    Cuda,
    TensorRt,
    Cpu,
}

impl ExecutionProviderKind {
    pub fn display_name(&self) -> String {
        match self {
            Self::CoreMl { compute_units } => format!("CoreML ({compute_units})"),
            Self::WebGpu => {
                if cfg!(target_os = "macos") {
                    "Metal GPU (WebGPU)".into()
                } else {
                    "WebGPU".into()
                }
            }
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

/// Symbolic dimension names extracted from an ONNX graph's 4D `[N, C, H, W]` primary input.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct SymbolicInputDims {
    pub batch_param: Option<String>,
    pub height_param: Option<String>,
    pub width_param: Option<String>,
}

/// Managed ONNX Runtime inference session plus metadata and estimated RAM footprint.
pub struct OnnxSessionHandle {
    session: Session,
    pub model_id: String,
    pub model_path: Option<PathBuf>,
    in_memory_bytes: Option<Vec<u8>>,
    pub io_info: ModelIoInfo,
    pub active_ep: ExecutionProviderKind,
    pub estimated_ram_bytes: u64,
    pub compiled_tile_size: Option<u32>,
    pub eco_mode: bool,
    symbolic_dims: SymbolicInputDims,
    failed_eps: Vec<ExecutionProviderKind>,
}

impl OnnxSessionHandle {
    /// Load an ONNX model from disk (dynamic or default tile specialization).
    pub fn load_from_file(model_id: &str, path: &Path, eco_mode: bool) -> Result<Self> {
        Self::load_from_file_with_tile(model_id, path, eco_mode, None)
    }

    /// Load an ONNX model from disk specialized for `static_tile_size` (`[1, 3, T, T]`) when provided.
    /// Binding symbolic dimensions statically unlocks Apple Neural Engine (ANE) + static Metal fusion
    /// in CoreML and constant-folds dynamic `Shape/Mod/Pad` subgraphs in models like SwinIR.
    pub fn load_from_file_with_tile(
        model_id: &str,
        path: &Path,
        eco_mode: bool,
        static_tile_size: Option<u32>,
    ) -> Result<Self> {
        if !path.is_file() {
            return Err(UpscalerError::ModelNotFound(format!(
                "ONNX model file not found at '{}'. Download it via Model Manager.",
                path.display()
            )));
        }

        let raw_bytes = std::fs::read(path).ok();
        let file_bytes = raw_bytes
            .as_ref()
            .map(|b| b.len() as u64)
            .or_else(|| std::fs::metadata(path).map(|m| m.len()).ok())
            .unwrap_or(0);
        let symbolic_dims = raw_bytes
            .as_deref()
            .and_then(extract_onnx_symbolic_input_dims)
            .unwrap_or_default();

        let orig_scale_hint = raw_bytes
            .as_deref()
            .and_then(infer_scale_from_onnx_bytes)
            .unwrap_or_else(|| infer_scale_from_model_id(model_id));

        let (session, active_ep) = build_session_with_fallback(
            model_id,
            eco_mode,
            static_tile_size,
            &symbolic_dims,
            &[],
            |mut builder| builder.commit_from_file(path),
        )?;

        let mut io_info = inspect_model_io(&session, model_id)?;
        if static_tile_size.is_some() && io_info.scale_factor == 1 && orig_scale_hint > 1 {
            io_info.scale_factor = orig_scale_hint;
        }
        let estimated_ram_bytes = estimate_session_ram_bytes(file_bytes, io_info.input_dtype);

        tracing::info!(
            "Loaded ONNX model '{}' from '{}' on {} (tile={:?}, dims={:?}, in={:?}, out={:?}, scale={}x, est={:.1} MB)",
            model_id,
            path.display(),
            active_ep.display_name(),
            static_tile_size,
            symbolic_dims,
            io_info.input_dtype,
            io_info.output_dtype,
            io_info.scale_factor,
            estimated_ram_bytes as f64 / (1024.0 * 1024.0),
        );

        Ok(Self {
            session,
            model_id: model_id.to_string(),
            model_path: Some(path.to_path_buf()),
            in_memory_bytes: None,
            io_info,
            active_ep,
            estimated_ram_bytes,
            compiled_tile_size: static_tile_size,
            eco_mode,
            symbolic_dims,
            failed_eps: Vec::new(),
        })
    }

    /// Load an ONNX model directly from in-memory protobuf bytes with platform-optimal EPs and CPU fallback.
    pub fn load_from_memory(model_id: &str, model_bytes: &[u8], eco_mode: bool) -> Result<Self> {
        Self::load_from_memory_with_tile(model_id, model_bytes, eco_mode, None)
    }

    /// Load an in-memory ONNX model optionally specialized for `static_tile_size`.
    pub fn load_from_memory_with_tile(
        model_id: &str,
        model_bytes: &[u8],
        eco_mode: bool,
        static_tile_size: Option<u32>,
    ) -> Result<Self> {
        if model_bytes.is_empty() {
            return Err(UpscalerError::InvalidConfig(
                "ONNX model buffer is empty".into(),
            ));
        }

        let symbolic_dims = extract_onnx_symbolic_input_dims(model_bytes).unwrap_or_default();
        let (session, active_ep) = build_session_with_fallback(
            model_id,
            eco_mode,
            static_tile_size,
            &symbolic_dims,
            &[],
            |mut builder| builder.commit_from_memory(model_bytes),
        )?;

        let io_info = inspect_model_io(&session, model_id)?;
        let estimated_ram_bytes =
            estimate_session_ram_bytes(model_bytes.len() as u64, io_info.input_dtype);

        tracing::info!(
            "Loaded in-memory ONNX model '{}' ({} bytes) on {} (tile={:?}, in={:?}, out={:?}, scale={}x)",
            model_id,
            model_bytes.len(),
            active_ep.display_name(),
            static_tile_size,
            io_info.input_dtype,
            io_info.output_dtype,
            io_info.scale_factor,
        );

        Ok(Self {
            session,
            model_id: model_id.to_string(),
            model_path: None,
            in_memory_bytes: Some(model_bytes.to_vec()),
            io_info,
            active_ep,
            estimated_ram_bytes,
            compiled_tile_size: static_tile_size,
            eco_mode,
            symbolic_dims,
            failed_eps: Vec::new(),
        })
    }

    /// Run inference on a single opaque RGB tile (`RGBA8` with alpha ignored/255).
    /// Returns the upscaled RGB tile and the observed spatial scale factor.
    ///
    /// If a hardware EP fails at runtime (e.g. CoreML rejecting a dynamic op), this steps
    /// cleanly to the next available hardware EP (e.g. `Metal GPU (WebGPU)`) before falling back to CPU.
    pub fn infer_tile(&mut self, tile_rgb: &ImageFrame) -> Result<(ImageFrame, u32)> {
        loop {
            match self.infer_tile_once(tile_rgb) {
                Ok(res) => return Ok(res),
                Err(err) if self.active_ep != ExecutionProviderKind::Cpu => {
                    let failed = self.active_ep.clone();
                    tracing::warn!(
                        "ONNX hardware EP {} failed at runtime for '{}': {}. Trying next fallback provider...",
                        failed.display_name(),
                        self.model_id,
                        err
                    );
                    self.failed_eps.push(failed);

                    let reload_res = if let Some(ref path) = self.model_path.clone() {
                        build_session_with_fallback(
                            &self.model_id,
                            self.eco_mode,
                            self.compiled_tile_size,
                            &self.symbolic_dims,
                            &self.failed_eps,
                            |mut b| b.commit_from_file(path),
                        )
                    } else if let Some(ref bytes) = self.in_memory_bytes.clone() {
                        build_session_with_fallback(
                            &self.model_id,
                            self.eco_mode,
                            self.compiled_tile_size,
                            &self.symbolic_dims,
                            &self.failed_eps,
                            |mut b| b.commit_from_memory(bytes),
                        )
                    } else {
                        return Err(err);
                    };

                    let (next_session, next_ep) = reload_res?;
                    tracing::info!(
                        "Reloaded '{}' on fallback EP {}",
                        self.model_id,
                        next_ep.display_name()
                    );
                    self.session = next_session;
                    self.active_ep = next_ep;
                }
                Err(err) => return Err(err),
            }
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

fn apply_static_dimension_overrides(
    mut builder: SessionBuilder,
    tile_size: u32,
    symbolic_dims: &SymbolicInputDims,
) -> SessionBuilder {
    let t = tile_size as i64;

    if let Some(ref b_name) = symbolic_dims.batch_param {
        builder = builder
            .with_dimension_override(b_name, 1)
            .unwrap_or_else(|e| e.recover());
    }
    if let Some(ref h_name) = symbolic_dims.height_param {
        builder = builder
            .with_dimension_override(h_name, t)
            .unwrap_or_else(|e| e.recover());
    }
    if let Some(ref w_name) = symbolic_dims.width_param {
        builder = builder
            .with_dimension_override(w_name, t)
            .unwrap_or_else(|e| e.recover());
    }

    // Also cover standard symbolic aliases when protobuf header wasn't available.
    if symbolic_dims.batch_param.is_none() {
        for alias in ["batch_size", "batch", "N", "n"] {
            builder = builder
                .with_dimension_override(alias, 1)
                .unwrap_or_else(|e| e.recover());
        }
    }
    if symbolic_dims.height_param.is_none() && symbolic_dims.width_param.is_none() {
        for alias in ["height", "width", "h", "w", "in_h", "in_w"] {
            builder = builder
                .with_dimension_override(alias, t)
                .unwrap_or_else(|e| e.recover());
        }
    }

    builder
}

fn build_session_with_fallback<F>(
    model_id: &str,
    eco_mode: bool,
    static_tile_size: Option<u32>,
    symbolic_dims: &SymbolicInputDims,
    skip_eps: &[ExecutionProviderKind],
    mut commit_fn: F,
) -> Result<(Session, ExecutionProviderKind)>
where
    F: FnMut(SessionBuilder) -> ort::Result<Session>,
{
    let env = get_or_init_ort_env()?;
    let candidates = platform_ep_candidates_with_tile(model_id, eco_mode, static_tile_size);

    for (kind, eps) in candidates {
        if skip_eps.contains(&kind) {
            continue;
        }

        let mut builder = Session::builder(env).map_err(|e| {
            UpscalerError::Inference(format!("Failed to create ONNX SessionBuilder: {e}"))
        })?;

        // Prevent ORT from auto-injecting default CoreML when we configure explicit EPs or CPU fallback.
        builder = builder
            .with_auto_device(AutoDevicePolicy::PreferCPU)
            .unwrap_or_else(|e| e.recover())
            .with_optimization_level(GraphOptimizationLevel::Level3)
            .unwrap_or_else(|e| e.recover())
            .with_memory_pattern(static_tile_size.is_some())
            .unwrap_or_else(|e| e.recover());

        if let Some(tile_hw) = static_tile_size {
            builder = apply_static_dimension_overrides(builder, tile_hw, symbolic_dims);
        }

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

/// Backwards-compatible Execution Provider candidate list (uses default platform static tile assumption).
pub fn platform_ep_candidates(
    model_id: &str,
    eco_mode: bool,
) -> Vec<(ExecutionProviderKind, Vec<ExecutionProviderDispatch>)> {
    platform_ep_candidates_with_tile(model_id, eco_mode, Some(256))
}

/// Build the ordered list of platform Execution Provider candidates (hardware first, CPU last).
pub fn platform_ep_candidates_with_tile(
    model_id: &str,
    eco_mode: bool,
    static_tile_size: Option<u32>,
) -> Vec<(ExecutionProviderKind, Vec<ExecutionProviderDispatch>)> {
    let mut candidates: Vec<(ExecutionProviderKind, Vec<ExecutionProviderDispatch>)> = Vec::new();

    #[cfg(target_os = "macos")]
    {
        use ort::ep::coreml::{ComputeUnits, ModelFormat, SpecializationStrategy};
        use ort::ep::webgpu::{BufferCacheMode, PreferredLayout};

        let is_swinir = model_id.to_ascii_lowercase().contains("swinir");

        let webgpu_ep = || {
            ort::ep::WebGPU::default()
                .with_preferred_layout(PreferredLayout::NHWC)
                .with_storage_buffer_cache_mode(BufferCacheMode::Bucket)
                .with_uniform_buffer_cache_mode(BufferCacheMode::Simple)
                .build()
        };

        let build_coreml = |units: ComputeUnits, label: &str| {
            let mut coreml_builder = ort::ep::CoreML::default()
                .with_compute_units(units)
                .with_model_format(ModelFormat::MLProgram)
                .with_specialization_strategy(SpecializationStrategy::FastPrediction)
                .with_low_precision_accumulation_on_gpu(true)
                .with_static_input_shapes(static_tile_size.is_some());

            let cache_tag = format!(
                "t{}_{}",
                static_tile_size.unwrap_or(0),
                label.to_ascii_lowercase().replace(['/', '+', ' '], "_")
            );
            if let Some(cache_dir) = coreml_model_cache_dir(&cache_tag) {
                coreml_builder = coreml_builder.with_model_cache_dir(cache_dir);
            }

            (
                ExecutionProviderKind::CoreMl {
                    compute_units: label.to_string(),
                },
                vec![coreml_builder.build(), ort::ep::CPU::default().build()],
            )
        };

        // Allow forcing a specific macOS EP via `UPSCALER_MACOS_EP=webgpu|coreml` for benchmarking/override.
        let forced_ep = std::env::var("UPSCALER_MACOS_EP")
            .unwrap_or_default()
            .to_ascii_lowercase();

        if forced_ep == "webgpu" {
            candidates.push((
                ExecutionProviderKind::WebGpu,
                vec![webgpu_ep(), ort::ep::CPU::default().build()],
            ));
        } else if forced_ep == "coreml" {
            let (units, label) = if eco_mode {
                (ComputeUnits::CPUAndNeuralEngine, "ANE/Eco")
            } else if is_swinir {
                (ComputeUnits::CPUAndGPU, "GPU")
            } else {
                (ComputeUnits::All, "ANE+GPU")
            };
            candidates.push(build_coreml(units, label));
        } else if is_swinir {
            // Transformer models (SwinIR): use Dawn Metal WebGPU directly on macOS.
            // CoreML shatters SwinIR's shifted-window ops into 100+ tiny subgraphs (>60s compile),
            // whereas Dawn Metal WebGPU compiles WGSL/MSL shaders in <1s and runs natively on M-series GPU.
            candidates.push((
                ExecutionProviderKind::WebGpu,
                vec![webgpu_ep(), ort::ep::CPU::default().build()],
            ));
        } else if eco_mode {
            // Eco mode on MacBook Air: prioritize static-shape CoreML ANE (~2W power), then Metal WebGPU.
            candidates.push(build_coreml(ComputeUnits::CPUAndNeuralEngine, "ANE/Eco"));
            candidates.push((
                ExecutionProviderKind::WebGpu,
                vec![webgpu_ep(), ort::ep::CPU::default().build()],
            ));
        } else {
            // Standard macOS performance mode: WebGPU (Dawn Metal GPU) vs Static CoreML (ANE+GPU).
            // Try Static CoreML (ANE+GPU) when static tile shapes are bound, with WebGPU Metal right behind,
            // OR WebGPU Metal first if dynamic. (We will tune the default winner from live M4 benchmarks!)
            if static_tile_size.is_some() {
                candidates.push(build_coreml(ComputeUnits::All, "ANE+GPU"));
            }
            candidates.push((
                ExecutionProviderKind::WebGpu,
                vec![webgpu_ep(), ort::ep::CPU::default().build()],
            ));
        }
    }

    #[cfg(target_os = "windows")]
    {
        let _ = (model_id, static_tile_size);
        #[cfg(feature = "tensorrt")]
        {
            let trt = ort::ep::TensorRT::default().with_fp16(true).build();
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
        let _ = (model_id, eco_mode, static_tile_size);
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
fn coreml_model_cache_dir(sub_key: &str) -> Option<String> {
    let home = std::env::var_os("HOME")?;
    let dir = PathBuf::from(home)
        .join("Library")
        .join("Caches")
        .join("Upscaler")
        .join("coreml_cache_v2")
        .join(sub_key);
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
            let s = (oh / ih).max(1);
            // Note: When `batch_size, height, width` share symbolic names between input and output
            // (as in `4x-UltraSharp-fp16.onnx`), overriding input `height=256` makes metadata report
            // `oh=256` even though actual Conv/Resize ops output `1024` (4x). Guard against false `1x`!
            if s == 1 {
                let id_scale = infer_scale_from_model_id(model_id);
                if id_scale > 1 {
                    id_scale
                } else {
                    1
                }
            } else {
                s
            }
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

/// Lightweight zero-dependency ONNX protobuf scanner that extracts the 4D `[N, C, H, W]`
/// symbolic `dim_param` names from `ModelProto.graph.input[0]` in `< 0.1 ms` (skipping weight blobs).
pub fn extract_onnx_symbolic_input_dims(onnx_bytes: &[u8]) -> Option<SymbolicInputDims> {
    let (_, graph_range) = find_first_len_field(onnx_bytes, 0, onnx_bytes.len(), 7)?;
    let (_, input_range) = find_first_len_field(onnx_bytes, graph_range.0, graph_range.1, 11)?;
    let dims = parse_value_info_dims(onnx_bytes, input_range.0, input_range.1)?;
    if dims.len() != 4 {
        return None;
    }
    Some(SymbolicInputDims {
        batch_param: dims[0].clone(),
        height_param: dims[2].clone(),
        width_param: dims[3].clone(),
    })
}

fn infer_scale_from_onnx_bytes(onnx_bytes: &[u8]) -> Option<u32> {
    let (_, graph_range) = find_first_len_field(onnx_bytes, 0, onnx_bytes.len(), 7)?;
    let (_, in_range) = find_first_len_field(onnx_bytes, graph_range.0, graph_range.1, 11)?;
    let (_, out_range) = find_first_len_field(onnx_bytes, graph_range.0, graph_range.1, 12)?;
    let in_dims = parse_value_info_dim_values(onnx_bytes, in_range.0, in_range.1)?;
    let out_dims = parse_value_info_dim_values(onnx_bytes, out_range.0, out_range.1)?;
    if in_dims.len() == 4 && out_dims.len() == 4 {
        if let (Some(ih), Some(oh)) = (in_dims[2], out_dims[2]) {
            if ih > 0 && oh >= ih {
                return Some((oh / ih).max(1) as u32);
            }
        }
    }
    None
}

fn read_pb_varint(buf: &[u8], mut pos: usize, end: usize) -> Option<(u64, usize)> {
    let mut res = 0u64;
    let mut shift = 0u32;
    while pos < end && shift < 64 {
        let b = buf[pos];
        pos += 1;
        res |= ((b & 0x7F) as u64) << shift;
        if (b & 0x80) == 0 {
            return Some((res, pos));
        }
        shift += 7;
    }
    None
}

fn skip_pb_field(buf: &[u8], pos: usize, end: usize, wire_type: u64) -> Option<usize> {
    match wire_type {
        0 => read_pb_varint(buf, pos, end).map(|(_, p)| p),
        1 => pos.checked_add(8).filter(|&p| p <= end),
        2 => {
            let (len, p) = read_pb_varint(buf, pos, end)?;
            p.checked_add(len as usize).filter(|&next| next <= end)
        }
        5 => pos.checked_add(4).filter(|&p| p <= end),
        _ => None,
    }
}

fn find_first_len_field(
    buf: &[u8],
    mut pos: usize,
    end: usize,
    target_field: u64,
) -> Option<(u64, (usize, usize))> {
    while pos < end {
        let (tag, p) = read_pb_varint(buf, pos, end)?;
        let field_num = tag >> 3;
        let wire_type = tag & 7;
        if field_num == target_field && wire_type == 2 {
            let (len, data_start) = read_pb_varint(buf, p, end)?;
            let data_end = data_start.checked_add(len as usize)?;
            if data_end <= end {
                return Some((field_num, (data_start, data_end)));
            }
            return None;
        }
        pos = skip_pb_field(buf, p, end, wire_type)?;
    }
    None
}

fn parse_value_info_dims(buf: &[u8], start: usize, end: usize) -> Option<Vec<Option<String>>> {
    let (_, type_range) = find_first_len_field(buf, start, end, 2)?;
    let (_, tensor_range) = find_first_len_field(buf, type_range.0, type_range.1, 1)?;
    let (_, shape_range) = find_first_len_field(buf, tensor_range.0, tensor_range.1, 2)?;

    let mut dims = Vec::new();
    let mut pos = shape_range.0;
    while pos < shape_range.1 {
        let (tag, p) = read_pb_varint(buf, pos, shape_range.1)?;
        let field_num = tag >> 3;
        let wire_type = tag & 7;
        if field_num == 1 && wire_type == 2 {
            let (len, d_start) = read_pb_varint(buf, p, shape_range.1)?;
            let d_end = d_start.checked_add(len as usize)?;
            if d_end > shape_range.1 {
                return None;
            }
            let mut sym: Option<String> = None;
            let mut dpos = d_start;
            while dpos < d_end {
                let (dtag, dp) = read_pb_varint(buf, dpos, d_end)?;
                let dfn = dtag >> 3;
                let dwt = dtag & 7;
                if dfn == 2 && dwt == 2 {
                    let (slen, s_start) = read_pb_varint(buf, dp, d_end)?;
                    let s_end = s_start.checked_add(slen as usize)?;
                    if s_end <= d_end {
                        if let Ok(s) = std::str::from_utf8(&buf[s_start..s_end]) {
                            if !s.is_empty() {
                                sym = Some(s.to_string());
                            }
                        }
                    }
                    dpos = s_end;
                } else {
                    dpos = skip_pb_field(buf, dp, d_end, dwt)?;
                }
            }
            dims.push(sym);
            pos = d_end;
        } else {
            pos = skip_pb_field(buf, p, shape_range.1, wire_type)?;
        }
    }
    Some(dims)
}

fn parse_value_info_dim_values(buf: &[u8], start: usize, end: usize) -> Option<Vec<Option<i64>>> {
    let (_, type_range) = find_first_len_field(buf, start, end, 2)?;
    let (_, tensor_range) = find_first_len_field(buf, type_range.0, type_range.1, 1)?;
    let (_, shape_range) = find_first_len_field(buf, tensor_range.0, tensor_range.1, 2)?;

    let mut dims = Vec::new();
    let mut pos = shape_range.0;
    while pos < shape_range.1 {
        let (tag, p) = read_pb_varint(buf, pos, shape_range.1)?;
        let field_num = tag >> 3;
        let wire_type = tag & 7;
        if field_num == 1 && wire_type == 2 {
            let (len, d_start) = read_pb_varint(buf, p, shape_range.1)?;
            let d_end = d_start.checked_add(len as usize)?;
            if d_end > shape_range.1 {
                return None;
            }
            let mut val: Option<i64> = None;
            let mut dpos = d_start;
            while dpos < d_end {
                let (dtag, dp) = read_pb_varint(buf, dpos, d_end)?;
                let dfn = dtag >> 3;
                let dwt = dtag & 7;
                if dfn == 1 && dwt == 0 {
                    let (v, next) = read_pb_varint(buf, dp, d_end)?;
                    val = Some(v as i64);
                    dpos = next;
                } else {
                    dpos = skip_pb_field(buf, dp, d_end, dwt)?;
                }
            }
            dims.push(val);
            pos = d_end;
        } else {
            pos = skip_pb_field(buf, p, shape_range.1, wire_type)?;
        }
    }
    Some(dims)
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

    if let Ok(env_dir) = std::env::var("UPSCALER_MODELS_DIR") {
        if !env_dir.trim().is_empty() {
            let p = PathBuf::from(env_dir).join(&filename);
            if p.is_file() {
                return Ok(p);
            }
            searched.push(p);
        }
    }

    let user_dir = models_dir
        .map(Path::to_path_buf)
        .unwrap_or_else(default_models_dir);
    let user_path = user_dir.join(&filename);
    if user_path.is_file() {
        return Ok(user_path);
    }
    searched.push(user_path);

    if let Some(bdir) = bundled_dir {
        let p = bdir.join(&filename);
        if p.is_file() {
            return Ok(p);
        }
        searched.push(p);
    }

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
