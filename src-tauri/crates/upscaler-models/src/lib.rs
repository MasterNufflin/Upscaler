//! Model registry, resumable HTTP downloads with SHA-256 verification,
//! and Model Lifecycle Manager enforcing the 16 GB RAM budget.
//! Owned by the `core-pipeline` worker.

use upscaler_core::{HardwareInfo, ModelDescriptor};

pub struct ModelRegistry;

impl ModelRegistry {
    pub fn default_catalog() -> Vec<ModelDescriptor> {
        Vec::new()
    }

    pub fn detect_hardware() -> HardwareInfo {
        HardwareInfo {
            os: std::env::consts::OS.to_string(),
            arch: std::env::consts::ARCH.to_string(),
            total_ram_gb: 16.0,
            safe_memory_budget_gb: 9.0,
            gpu_name: "Detecting...".into(),
            gpu_backend: if cfg!(target_os = "macos") {
                "Metal".into()
            } else {
                "DX12/Vulkan".into()
            },
            onnx_provider: if cfg!(target_os = "macos") {
                "CoreML (ANE/GPU)".into()
            } else {
                "DirectML".into()
            },
            has_ane: cfg!(all(target_os = "macos", target_arch = "aarch64")),
            has_cuda: false,
            has_directml: cfg!(target_os = "windows"),
            cpu_cores: std::thread::available_parallelism()
                .map(|n| n.get())
                .unwrap_or(4),
            eco_recommended: cfg!(all(target_os = "macos", target_arch = "aarch64")),
        }
    }
}
