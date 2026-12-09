//! Model registry, resumable HTTP downloads with SHA-256 verification,
//! and Model Lifecycle Manager enforcing the 16 GB RAM budget.

pub mod catalog;
pub mod downloader;
pub mod lifecycle;

use std::path::{Path, PathBuf};

use upscaler_core::{HardwareInfo, ModelDescriptor};

pub use catalog::*;
pub use downloader::*;
pub use lifecycle::*;

/// High-level model registry combining hardware detection, cross-platform storage paths,
/// and catalog status resolution.
pub struct ModelRegistry {
    models_dir: PathBuf,
    bundled_dir: Option<PathBuf>,
}

impl ModelRegistry {
    /// Create a registry backed by the platform-standard models directory:
    /// - macOS: `~/Library/Application Support/Upscaler/models`
    /// - Windows: `%LOCALAPPDATA%\Upscaler\models`
    pub fn new() -> Self {
        Self {
            models_dir: catalog::default_models_dir(),
            bundled_dir: None,
        }
    }

    pub fn with_dirs(models_dir: impl Into<PathBuf>, bundled_dir: Option<PathBuf>) -> Self {
        Self {
            models_dir: models_dir.into(),
            bundled_dir,
        }
    }

    pub fn models_dir(&self) -> &Path {
        &self.models_dir
    }

    pub fn bundled_dir(&self) -> Option<&Path> {
        self.bundled_dir.as_deref()
    }

    /// Return the full catalog with live on-disk status and hardware compatibility badges.
    pub fn list_models(&self) -> Vec<ModelDescriptor> {
        let hw = Self::detect_hardware();
        catalog::build_catalog(&hw, &self.models_dir, self.bundled_dir.as_deref())
    }

    /// Look up a single model descriptor by ID.
    pub fn find_model(&self, model_id: &str) -> Option<ModelDescriptor> {
        self.list_models().into_iter().find(|m| m.id == model_id)
    }

    /// Resolve the local file path of a model if installed or bundled.
    pub fn resolve_path(&self, model_id: &str) -> Option<PathBuf> {
        let desc = self.find_model(model_id)?;
        catalog::resolve_model_path(&desc, &self.models_dir, self.bundled_dir.as_deref())
    }

    /// Return the default catalog using the standard models directory and detected hardware.
    pub fn default_catalog() -> Vec<ModelDescriptor> {
        let registry = Self::new();
        registry.list_models()
    }

    /// Detect real hardware capabilities (RAM via `sysinfo`, CPU cores, GPU backend, ANE/DirectML).
    pub fn detect_hardware() -> HardwareInfo {
        let (total_ram_gb, _) = lifecycle::detect_system_memory_gb();
        let safe_memory_budget_gb = lifecycle::compute_safe_memory_budget_gb(total_ram_gb);
        let cpu_cores = std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(4);

        let is_apple_silicon = cfg!(all(target_os = "macos", target_arch = "aarch64"));
        let is_windows = cfg!(target_os = "windows");

        HardwareInfo {
            os: std::env::consts::OS.to_string(),
            arch: std::env::consts::ARCH.to_string(),
            total_ram_gb,
            safe_memory_budget_gb,
            gpu_name: if is_apple_silicon {
                "Apple Silicon GPU (Unified Memory)".into()
            } else if cfg!(target_os = "macos") {
                "Apple Metal GPU".into()
            } else {
                "DirectX 12 / Vulkan GPU".into()
            },
            gpu_backend: if cfg!(target_os = "macos") {
                "Metal (FP16)".into()
            } else {
                "DX12 / Vulkan".into()
            },
            onnx_provider: if is_apple_silicon {
                "CoreML (ANE + GPU)".into()
            } else if cfg!(target_os = "macos") {
                "CoreML (GPU)".into()
            } else if is_windows {
                "DirectML".into()
            } else {
                "CPU / CUDA".into()
            },
            has_ane: is_apple_silicon,
            has_cuda: false,
            has_directml: is_windows,
            cpu_cores,
            eco_recommended: is_apple_silicon,
        }
    }
}

impl Default for ModelRegistry {
    fn default() -> Self {
        Self::new()
    }
}
