use std::path::{Path, PathBuf};

use upscaler_core::{HardwareInfo, ModelDescriptor, ModelStatus, ModelTier};

/// Canonical model identifiers matching PLAN.md Section 4.
pub const MODEL_ID_ULTRASHARP: &str = "4x-ultrasharp-fp16";
pub const MODEL_ID_NMKD_SIAX: &str = "4x-nmkd-siax-fp16";
pub const MODEL_ID_REALESRGAN: &str = "realesrgan-x4plus-fp16";
pub const MODEL_ID_BSRGAN: &str = "bsrgan-x4-fp16";
pub const MODEL_ID_SWINIR: &str = "swinir-m-x4-fp16";
pub const MODEL_ID_Z_IMAGE_TURBO: &str = "z-image-turbo-2k-gguf";
pub const MODEL_ID_SEEDVR2: &str = "seedvr2-3b-fp8";
pub const SEEDVR2_VAE_FILENAME: &str = "ema_vae_fp16.safetensors";
pub const SEEDVR2_VAE_URL: &str =
    "https://huggingface.co/numz/SeedVR2_comfyUI/resolve/main/ema_vae_fp16.safetensors";
pub const SEEDVR2_VAE_ESTIMATED_BYTES: u64 = 502_000_000;
pub const SEEDVR2_RUNTIME_ZIP_URL: &str =
    "https://github.com/numz/ComfyUI-SeedVR2_VideoUpscaler/archive/refs/heads/main.zip";
pub const MODEL_ID_NVIDIA_CUDA_WIN: &str = "nvidia-cuda-tensorrt-win";

/// Companion weights and runtime archive required by `z-image-turbo-2k-gguf`.
pub const Z_IMAGE_TURBO_VAE_FILENAME: &str = "ae.safetensors";
pub const Z_IMAGE_TURBO_VAE_URL: &str =
    "https://huggingface.co/Comfy-Org/z_image_turbo/resolve/main/split_files/vae/ae.safetensors";
pub const Z_IMAGE_TURBO_VAE_SIZE_BYTES: u64 = 335_304_388;

pub const Z_IMAGE_TURBO_LLM_FILENAME: &str = "Qwen3-4B-Instruct-2507-Q4_K_M.gguf";
pub const Z_IMAGE_TURBO_LLM_URL: &str =
    "https://huggingface.co/unsloth/Qwen3-4B-Instruct-2507-GGUF/resolve/main/Qwen3-4B-Instruct-2507-Q4_K_M.gguf";
pub const Z_IMAGE_TURBO_LLM_SIZE_BYTES: u64 = 2_497_281_120;

/// Prebuilt `stable-diffusion.cpp` release archive URL for the current platform.
pub fn sd_cpp_release_archive_url() -> Option<(&'static str, u64)> {
    #[cfg(target_os = "macos")]
    {
        Some((
            "https://github.com/leejet/stable-diffusion.cpp/releases/download/master-1221-9e2415c/sd-master-9e2415c-bin-Darwin-macOS-26.7.3-arm64.zip",
            48_482_591,
        ))
    }
    #[cfg(target_os = "windows")]
    {
        Some((
            "https://github.com/leejet/stable-diffusion.cpp/releases/download/master-1221-9e2415c/sd-master-9e2415c-bin-win-vulkan-x64.zip",
            35_000_000,
        ))
    }
    #[cfg(not(any(target_os = "macos", target_os = "windows")))]
    {
        None
    }
}

/// Expected relative path of the `sd-cli` executable inside `models_dir`.
pub fn sd_cli_binary_path(models_dir: &Path) -> PathBuf {
    #[cfg(target_os = "windows")]
    {
        models_dir.join("bin").join("sd-cli.exe")
    }
    #[cfg(not(target_os = "windows"))]
    {
        models_dir.join("bin").join("sd-cli")
    }
}

/// Check whether all required files for `z-image-turbo-2k-gguf` are present on disk.
pub fn is_z_image_turbo_bundle_complete(models_dir: &Path, main_filename: &str) -> bool {
    let required = [
        models_dir.join(main_filename),
        models_dir.join(Z_IMAGE_TURBO_VAE_FILENAME),
        models_dir.join(Z_IMAGE_TURBO_LLM_FILENAME),
        sd_cli_binary_path(models_dir),
    ];
    required
        .iter()
        .all(|p| p.is_file() && std::fs::metadata(p).map(|m| m.len() > 0).unwrap_or(false))
}

/// Prebuilt Astral `uv` standalone binary archive URL used to bootstrap an isolated
/// portable Python 3.12 runtime for SeedVR2 without requiring system Python.
pub fn uv_release_archive_url() -> Option<(&'static str, &'static str, u64)> {
    #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
    {
        Some((
            "https://github.com/astral-sh/uv/releases/download/0.13.14/uv-aarch64-apple-darwin.tar.gz",
            "uv-runtime.tar.gz",
            14_966_628,
        ))
    }
    #[cfg(all(target_os = "macos", target_arch = "x86_64"))]
    {
        Some((
            "https://github.com/astral-sh/uv/releases/download/0.13.14/uv-x86_64-apple-darwin.tar.gz",
            "uv-runtime.tar.gz",
            15_500_000,
        ))
    }
    #[cfg(target_os = "windows")]
    {
        Some((
            "https://github.com/astral-sh/uv/releases/download/0.13.14/uv-x86_64-pc-windows-msvc.zip",
            "uv-runtime.zip",
            16_057_989,
        ))
    }
    #[cfg(not(any(target_os = "macos", target_os = "windows")))]
    {
        None
    }
}

/// Expected path of the extracted `uv` executable inside `models_dir/bin/`.
pub fn uv_binary_path(models_dir: &Path) -> PathBuf {
    #[cfg(target_os = "windows")]
    {
        models_dir.join("bin").join("uv.exe")
    }
    #[cfg(not(target_os = "windows"))]
    {
        models_dir.join("bin").join("uv")
    }
}

/// Expected path of the isolated SeedVR2 Python interpreter inside `models_dir/seedvr2-venv/`.
pub fn seedvr2_python_binary_path(models_dir: &Path) -> PathBuf {
    #[cfg(target_os = "windows")]
    {
        models_dir
            .join("seedvr2-venv")
            .join("Scripts")
            .join("python.exe")
    }
    #[cfg(not(target_os = "windows"))]
    {
        models_dir.join("seedvr2-venv").join("bin").join("python3")
    }
}

/// Marker file written after `seedvr2-venv` dependencies (`torch`, `safetensors`, `numpy`, `pillow`,
/// and `pywin32` on Windows) finish installing cleanly.
pub fn seedvr2_runtime_ready_marker(models_dir: &Path) -> PathBuf {
    models_dir.join("seedvr2-venv").join(".upscaler-ready")
}

/// Check whether SeedVR2 weights, VAE, runtime code, AND isolated portable Python runtime are installed.
pub fn is_seedvr2_bundle_complete(models_dir: &Path, main_filename: &str) -> bool {
    let weights = models_dir.join(main_filename);
    let weights_ok = weights.is_file()
        && std::fs::metadata(&weights)
            .map(|m| m.len() > 0)
            .unwrap_or(false);
    let vae = models_dir.join(SEEDVR2_VAE_FILENAME);
    let vae_ok = vae.is_file()
        && std::fs::metadata(&vae)
            .map(|m| m.len() > 0)
            .unwrap_or(false);
    let runtime_ok = models_dir.join("seedvr2-runtime").join("src").is_dir()
        && models_dir.join("seedvr2-runtime").join("pos_emb.pt").is_file();
    let python_ok = seedvr2_python_binary_path(models_dir).is_file();
    let ready_ok = seedvr2_runtime_ready_marker(models_dir).is_file();
    weights_ok && vae_ok && runtime_ok && python_ok && ready_ok
}

/// Cross-platform model storage directory:
/// - macOS: `~/Library/Application Support/Upscaler/models`
/// - Windows: `%LOCALAPPDATA%\Upscaler\models`
/// - Other Unix: `$XDG_DATA_HOME/Upscaler/models` or `~/.local/share/Upscaler/models`
pub fn default_models_dir() -> PathBuf {
    #[cfg(target_os = "macos")]
    {
        if let Some(home) = dirs::home_dir() {
            return home
                .join("Library")
                .join("Application Support")
                .join("Upscaler")
                .join("models");
        }
    }

    #[cfg(target_os = "windows")]
    {
        if let Some(local_app_data) = dirs::data_local_dir() {
            return local_app_data.join("Upscaler").join("models");
        }
    }

    dirs::data_local_dir()
        .or_else(dirs::data_dir)
        .unwrap_or_else(|| PathBuf::from("."))
        .join("Upscaler")
        .join("models")
}

/// Complete catalog of built-in and downloadable models/modules matching PLAN.md Section 4.
pub fn build_catalog(
    hardware: &HardwareInfo,
    models_dir: &Path,
    bundled_dir: Option<&Path>,
) -> Vec<ModelDescriptor> {
    let is_macos = hardware.os == "macos";
    let is_windows = hardware.os == "windows";
    let has_12gb_plus = hardware.total_ram_gb >= 12.0;

    let mut models = vec![
        ModelDescriptor {
            id: MODEL_ID_ULTRASHARP.into(),
            name: "4x-UltraSharp (FP16)".into(),
            description: "Универсальная коробочная модель ONNX FP16: фото, графика и иллюстрации с высокой чёткостью.".into(),
            tier: ModelTier::Onnx,
            scale_factor: 4,
            size_bytes: 33_605_809, // ~32.0 MB true FP16
            sha256: String::new(),
            download_url: "https://huggingface.co/Kim2091/UltraSharp/resolve/main/ONNX/4x-UltraSharp-fp16-opset17.onnx".into(),
            filename: "4x-UltraSharp-fp16.onnx".into(),
            bundled: true,
            min_ram_gb: 4,
            recommended_ep: if is_macos {
                "CoreML (ANE/GPU)".into()
            } else if hardware.has_cuda {
                "CUDA / TensorRT".into()
            } else {
                "DirectML".into()
            },
            compatibility_badge: if hardware.has_ane {
                "В комплекте • ANE FP16 (~2 Вт)".into()
            } else if is_macos {
                "В комплекте • Metal FP16".into()
            } else if hardware.has_cuda {
                "В комплекте • CUDA FP16".into()
            } else {
                "В комплекте • DirectML FP16".into()
            },
            status: ModelStatus::Bundled,
        },
        ModelDescriptor {
            id: MODEL_ID_NMKD_SIAX.into(),
            name: "4x-NMKD-Siax (FP32)".into(),
            description: "Восстановление пережатых JPEG, скриншотов, мемов и мелкого текста с очисткой артефактов.".into(),
            tier: ModelTier::Onnx,
            scale_factor: 4,
            size_bytes: 67_167_471, // ~64.1 MB (community ONNX is FP32)
            sha256: String::new(),
            download_url: "https://huggingface.co/notaneimu/onnx-image-models/resolve/main/4x_NMKD-Siax_200k.onnx".into(),
            filename: "4x-NMKD-Siax-fp16.onnx".into(),
            bundled: false,
            min_ram_gb: 4,
            recommended_ep: if is_macos {
                "CoreML (ANE/GPU)".into()
            } else {
                "DirectML / CUDA".into()
            },
            compatibility_badge: if hardware.has_ane {
                "Оптимально • ANE FP16".into()
            } else {
                "Совместимо • FP16".into()
            },
            status: ModelStatus::NotInstalled,
        },
        ModelDescriptor {
            id: MODEL_ID_REALESRGAN.into(),
            name: "Real-ESRGAN x4plus (FP16)".into(),
            description: "Классическая универсальная реставрация фотографий и сжатых картинок с подавлением шума.".into(),
            tier: ModelTier::Onnx,
            scale_factor: 4,
            size_bytes: 33_606_180, // ~32.0 MB true FP16
            sha256: String::new(),
            download_url: "https://huggingface.co/MonsterMMORPG/files1/resolve/main/RealESRGAN_x4plus.fp16.onnx".into(),
            filename: "realesrgan-x4plus-fp16.onnx".into(),
            bundled: false,
            min_ram_gb: 4,
            recommended_ep: if is_macos {
                "CoreML (ANE/GPU)".into()
            } else {
                "DirectML / CUDA".into()
            },
            compatibility_badge: if hardware.has_ane {
                "Оптимально • ANE FP16".into()
            } else {
                "Совместимо • FP16".into()
            },
            status: ModelStatus::NotInstalled,
        },
        ModelDescriptor {
            id: MODEL_ID_BSRGAN.into(),
            name: "BSRGAN x4 (FP16)".into(),
            description: "Усиленная слепая реставрация размытых и сильно деградировавших фото/JPEG.".into(),
            tier: ModelTier::Onnx,
            scale_factor: 4,
            size_bytes: 33_606_180, // ~32.0 MB true FP16
            sha256: String::new(),
            download_url: "https://huggingface.co/MonsterMMORPG/files1/resolve/main/BSRGANx4.fp16.onnx".into(),
            filename: "bsrgan-x4-fp16.onnx".into(),
            bundled: false,
            min_ram_gb: 4,
            recommended_ep: if is_macos {
                "CoreML (ANE/GPU)".into()
            } else {
                "DirectML / CUDA".into()
            },
            compatibility_badge: if hardware.has_ane {
                "Оптимально • ANE FP16".into()
            } else {
                "Совместимо • FP16".into()
            },
            status: ModelStatus::NotInstalled,
        },
        ModelDescriptor {
            id: MODEL_ID_SWINIR.into(),
            name: "SwinIR-M x4".into(),
            description: "Трансформер для естественных текстур кожи, ткани, природы и портретов без пластикового перешарпа.".into(),
            tier: ModelTier::Onnx,
            scale_factor: 4,
            size_bytes: 52_681_177, // ~50.2 MB SwinIR-M
            sha256: String::new(),
            download_url: "https://huggingface.co/notaneimu/onnx-image-models/resolve/main/003_realSR_BSRGAN_DFO_s64w8_SwinIR-M_x4_GAN.onnx".into(),
            filename: "swinir-m-x4-fp16.onnx".into(),
            bundled: false,
            min_ram_gb: 6,
            recommended_ep: if is_macos {
                "Metal GPU (FP16)".into()
            } else {
                "DirectML / CUDA".into()
            },
            compatibility_badge: if is_macos {
                "Metal GPU • Естественные текстуры".into()
            } else {
                "GPU FP16 • Естественные текстуры".into()
            },
            status: ModelStatus::NotInstalled,
        },
        ModelDescriptor {
            id: MODEL_ID_Z_IMAGE_TURBO.into(),
            name: "Ultimate Tile Diffusion (Z-Image-Turbo 2K GGUF)".into(),
            description: "Модуль stable-diffusion.cpp + GGUF Q4_K_M + Tiled VAE для генеративной детализации иллюстраций, рендеров и пейзажей до 4K/8K.".into(),
            tier: ModelTier::DiffusionSdCpp,
            scale_factor: 2,
            size_bytes: 6_745_318_403, // ~6.3 GiB (Z-Image-Turbo GGUF + Qwen3-4B LLM + FLUX VAE + sd-cli)
            sha256: String::new(),
            download_url: "https://huggingface.co/leejet/Z-Image-Turbo-GGUF/resolve/main/z_image_turbo-Q4_K.gguf".into(),
            filename: "z-image-turbo-2k-q4_k_m.gguf".into(),
            bundled: false,
            min_ram_gb: 12,
            recommended_ep: if is_macos {
                "Metal (sd.cpp + Tiled VAE)".into()
            } else if hardware.has_cuda {
                "CUDA (sd.cpp + Tiled VAE)".into()
            } else {
                "Vulkan (sd.cpp + Tiled VAE)".into()
            },
            compatibility_badge: if has_12gb_plus {
                format!("Совместимо • {:.0} ГБ RAM (Tiled VAE)", hardware.total_ram_gb)
            } else {
                "Требуется >= 12 ГБ RAM".into()
            },
            status: ModelStatus::NotInstalled,
        },
        ModelDescriptor {
            id: MODEL_ID_SEEDVR2.into(),
            name: "SeedVR2 Photo Restore 3B (FP8)".into(),
            description: "Честное диффузионное восстановление реальных фото, лиц, товаров и надписей с LAB/Wavelet Color Fix без галлюцинаций.".into(),
            tier: ModelTier::DiffusionSeedVr2,
            scale_factor: 4,
            size_bytes: 5_153_960_755, // ~4.8 GB
            sha256: String::new(),
            download_url: "https://huggingface.co/numz/SeedVR2_comfyUI/resolve/main/seedvr2_ema_3b_fp8_e4m3fn.safetensors".into(),
            filename: "seedvr2-3b-fp8.safetensors".into(),
            bundled: false,
            min_ram_gb: 12,
            recommended_ep: if is_macos {
                "PyTorch MPS (Apple Silicon)".into()
            } else {
                "PyTorch CUDA".into()
            },
            compatibility_badge: if has_12gb_plus {
                format!("Совместимо • {:.0} ГБ RAM (FP8)", hardware.total_ram_gb)
            } else {
                "Требуется >= 12 ГБ RAM".into()
            },
            status: ModelStatus::NotInstalled,
        },
        ModelDescriptor {
            id: MODEL_ID_NVIDIA_CUDA_WIN.into(),
            name: "NVIDIA CUDA / TensorRT Turbo (Windows)".into(),
            description: "Дополнительные DLL ускорения ONNX Runtime поверх DirectML для видеокарт NVIDIA RTX/GTX (+40–70% к скорости).".into(),
            tier: ModelTier::RuntimeExtension,
            scale_factor: 1,
            size_bytes: 367_001_600, // ~350 MB
            sha256: String::new(),
            download_url: "https://github.com/microsoft/onnxruntime/releases/download/v1.20.1/onnxruntime-win-x64-gpu-1.20.1.zip".into(),
            filename: "nvidia-cuda-tensorrt-win-x64.zip".into(),
            bundled: false,
            min_ram_gb: 8,
            recommended_ep: "CUDA / TensorRT (Windows x64)".into(),
            compatibility_badge: if is_windows {
                "Рекомендуется для NVIDIA RTX/GTX".into()
            } else {
                "Только для Windows NVIDIA".into()
            },
            status: ModelStatus::NotInstalled,
        },
    ];

    for model in &mut models {
        model.status = resolve_model_status(model, models_dir, bundled_dir);
    }

    models
}

/// Resolve the on-disk status of a model descriptor.
pub fn resolve_model_status(
    model: &ModelDescriptor,
    models_dir: &Path,
    bundled_dir: Option<&Path>,
) -> ModelStatus {
    if model.id == MODEL_ID_Z_IMAGE_TURBO {
        return if is_z_image_turbo_bundle_complete(models_dir, &model.filename) {
            ModelStatus::Installed
        } else {
            ModelStatus::NotInstalled
        };
    }

    if model.id == MODEL_ID_SEEDVR2 {
        return if is_seedvr2_bundle_complete(models_dir, &model.filename) {
            ModelStatus::Installed
        } else {
            ModelStatus::NotInstalled
        };
    }

    let user_path = models_dir.join(&model.filename);
    if user_path.is_file() {
        if let Ok(meta) = std::fs::metadata(&user_path) {
            if meta.len() > 0 {
                return if model.bundled {
                    ModelStatus::Bundled
                } else {
                    ModelStatus::Installed
                };
            }
        }
    }

    if model.bundled {
        if let Some(bdir) = bundled_dir {
            if bdir.join(&model.filename).is_file() {
                return ModelStatus::Bundled;
            }
        }
        return ModelStatus::Bundled;
    }

    ModelStatus::NotInstalled
}

/// Resolve the local file path for a model (checking user models dir first, then bundled resources dir).
pub fn resolve_model_path(
    model: &ModelDescriptor,
    models_dir: &Path,
    bundled_dir: Option<&Path>,
) -> Option<PathBuf> {
    let user_path = models_dir.join(&model.filename);
    if user_path.is_file() {
        return Some(user_path);
    }
    if model.bundled {
        if let Some(bdir) = bundled_dir {
            let bundled_path = bdir.join(&model.filename);
            if bundled_path.is_file() {
                return Some(bundled_path);
            }
        }
    }
    None
}
