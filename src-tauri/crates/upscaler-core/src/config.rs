use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "camelCase")]
pub enum ProcessingTier {
    #[default]
    Math,
    AiOnnx,
    Diffusion,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "camelCase")]
pub enum ScaleMode {
    Factor {
        factor: f32,
    },
    Custom {
        width: u32,
        height: u32,
        #[serde(rename = "lockAspect")]
        lock_aspect: bool,
    },
}

impl Default for ScaleMode {
    fn default() -> Self {
        Self::Factor { factor: 2.0 }
    }
}

impl ScaleMode {
    pub fn target_dimensions(&self, src_w: u32, src_h: u32) -> (u32, u32) {
        match *self {
            ScaleMode::Factor { factor } => {
                let f = factor.clamp(0.25, 16.0);
                let w = ((src_w as f32) * f).round().max(1.0) as u32;
                let h = ((src_h as f32) * f).round().max(1.0) as u32;
                (w, h)
            }
            ScaleMode::Custom {
                width,
                height,
                lock_aspect,
            } => {
                let w = width.max(1);
                if lock_aspect && src_w > 0 && src_h > 0 {
                    let ratio = src_h as f64 / src_w as f64;
                    let h = ((w as f64) * ratio).round().max(1.0) as u32;
                    (w, h)
                } else {
                    (w, height.max(1))
                }
            }
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "camelCase")]
pub enum DenoiseMode {
    #[default]
    Off,
    Bilateral,
    NonLocalMeans,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct PreDenoiseConfig {
    pub mode: DenoiseMode,
    /// Normalized strength 0.0..=1.0
    pub strength: f32,
    pub spatial_sigma: f32,
    pub range_sigma: f32,
}

impl Default for PreDenoiseConfig {
    fn default() -> Self {
        Self {
            mode: DenoiseMode::Off,
            strength: 0.35,
            spatial_sigma: 2.0,
            range_sigma: 0.12,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "camelCase")]
pub enum MathAlgorithm {
    Nearest,
    Bicubic,
    #[default]
    Lanczos4,
    IterativeLanczos,
    SuperXbr,
    Fsr1,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct MathConfig {
    pub algorithm: MathAlgorithm,
    pub anti_ringing: bool,
    pub fsr_sharpness: f32,
}

impl Default for MathConfig {
    fn default() -> Self {
        Self {
            algorithm: MathAlgorithm::Lanczos4,
            anti_ringing: true,
            fsr_sharpness: 0.5,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct AiOnnxConfig {
    pub model_id: String,
    /// 0 = auto based on memory budget; otherwise 256 or 512
    pub tile_size: u32,
    pub tile_overlap: u32,
    pub use_fp16: bool,
}

impl Default for AiOnnxConfig {
    fn default() -> Self {
        Self {
            model_id: "4x-ultrasharp-fp16".to_string(),
            tile_size: 0,
            tile_overlap: 32,
            use_fp16: true,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "camelCase")]
pub enum DiffusionMode {
    #[default]
    SeedVr2,
    ZImageTurbo,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "camelCase")]
pub enum ColorFixMode {
    Off,
    #[default]
    Lab,
    Wavelet,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct DiffusionConfig {
    pub mode: DiffusionMode,
    pub model_id: String,
    /// Denoising strength for Z-Image-Turbo img2img (0.15..=0.35 recommended)
    pub denoise: f32,
    /// Restoration fidelity for SeedVR2 (0.0..=1.0)
    pub restoration_fidelity: f32,
    /// Sampling steps (4..=8 for Z-Image-Turbo)
    pub steps: u32,
    pub tile_size: u32,
    pub tile_overlap: u32,
    pub prompt: String,
    pub color_fix: ColorFixMode,
    pub tiled_vae: bool,
}

impl Default for DiffusionConfig {
    fn default() -> Self {
        Self {
            mode: DiffusionMode::SeedVr2,
            model_id: "seedvr2-3b-fp8".to_string(),
            denoise: 0.25,
            restoration_fidelity: 0.75,
            steps: 6,
            tile_size: 1024,
            tile_overlap: 128,
            prompt: "high resolution, sharp focus, intricate details".to_string(),
            color_fix: ColorFixMode::Lab,
            tiled_vae: true,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ClaheConfig {
    pub enabled: bool,
    pub clip_limit: f32,
    pub grid_size: u32,
    pub strength: f32,
}

impl Default for ClaheConfig {
    fn default() -> Self {
        Self {
            enabled: false,
            clip_limit: 1.5,
            grid_size: 8,
            strength: 0.5,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "camelCase")]
pub enum SharpenMode {
    Off,
    #[default]
    Cas,
    UnsharpMask,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct SharpenConfig {
    pub mode: SharpenMode,
    /// 0.0..=1.0 for CAS; 0.0..=2.0 for USM
    pub amount: f32,
    pub radius: f32,
    pub threshold: f32,
}

impl Default for SharpenConfig {
    fn default() -> Self {
        Self {
            mode: SharpenMode::Cas,
            amount: 0.35,
            radius: 1.0,
            threshold: 0.04,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, Default)]
#[serde(rename_all = "camelCase")]
pub struct PipelineConfig {
    pub tier: ProcessingTier,
    pub scale: ScaleMode,
    pub pre_denoise: PreDenoiseConfig,
    pub math: MathConfig,
    pub ai_onnx: AiOnnxConfig,
    pub diffusion: DiffusionConfig,
    pub clahe: ClaheConfig,
    pub sharpen: SharpenConfig,
    pub eco_mode: bool,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct Preset {
    pub id: String,
    pub name: String,
    pub description: String,
    pub built_in: bool,
    pub config: PipelineConfig,
}

/// Built-in presets defined in PLAN.md section 5.1.
pub fn built_in_presets() -> Vec<Preset> {
    vec![
        Preset {
            id: "old-photo-anti-jpeg".into(),
            name: "Старое фото / Анти-JPEG".into(),
            description: "GPU NLM → Iterative Lanczos → CLAHE (1.5) → CAS (0.45)".into(),
            built_in: true,
            config: PipelineConfig {
                tier: ProcessingTier::Math,
                scale: ScaleMode::Factor { factor: 2.0 },
                pre_denoise: PreDenoiseConfig {
                    mode: DenoiseMode::NonLocalMeans,
                    strength: 0.5,
                    spatial_sigma: 2.0,
                    range_sigma: 0.15,
                },
                math: MathConfig {
                    algorithm: MathAlgorithm::IterativeLanczos,
                    anti_ringing: true,
                    fsr_sharpness: 0.5,
                },
                clahe: ClaheConfig {
                    enabled: true,
                    clip_limit: 1.5,
                    grid_size: 8,
                    strength: 0.45,
                },
                sharpen: SharpenConfig {
                    mode: SharpenMode::Cas,
                    amount: 0.45,
                    radius: 1.0,
                    threshold: 0.04,
                },
                ..Default::default()
            },
        },
        Preset {
            id: "text-graphics-ui".into(),
            name: "Текст / Графика / UI".into(),
            description: "Bilateral → Super-xBR → CLAHE Off → CAS (0.75)".into(),
            built_in: true,
            config: PipelineConfig {
                tier: ProcessingTier::Math,
                scale: ScaleMode::Factor { factor: 2.0 },
                pre_denoise: PreDenoiseConfig {
                    mode: DenoiseMode::Bilateral,
                    strength: 0.25,
                    spatial_sigma: 1.5,
                    range_sigma: 0.08,
                },
                math: MathConfig {
                    algorithm: MathAlgorithm::SuperXbr,
                    anti_ringing: true,
                    fsr_sharpness: 0.6,
                },
                clahe: ClaheConfig {
                    enabled: false,
                    clip_limit: 1.5,
                    grid_size: 8,
                    strength: 0.0,
                },
                sharpen: SharpenConfig {
                    mode: SharpenMode::Cas,
                    amount: 0.75,
                    radius: 1.0,
                    threshold: 0.02,
                },
                ..Default::default()
            },
        },
        Preset {
            id: "soft-portrait".into(),
            name: "Мягкий (Портрет / Естественный)".into(),
            description: "Bilateral (легкий) → Bicubic → CLAHE Off → Unsharp Mask".into(),
            built_in: true,
            config: PipelineConfig {
                tier: ProcessingTier::Math,
                scale: ScaleMode::Factor { factor: 2.0 },
                pre_denoise: PreDenoiseConfig {
                    mode: DenoiseMode::Bilateral,
                    strength: 0.2,
                    spatial_sigma: 1.5,
                    range_sigma: 0.1,
                },
                math: MathConfig {
                    algorithm: MathAlgorithm::Bicubic,
                    anti_ringing: false,
                    fsr_sharpness: 0.3,
                },
                clahe: ClaheConfig {
                    enabled: false,
                    clip_limit: 1.2,
                    grid_size: 8,
                    strength: 0.0,
                },
                sharpen: SharpenConfig {
                    mode: SharpenMode::UnsharpMask,
                    amount: 0.35,
                    radius: 1.2,
                    threshold: 0.08,
                },
                ..Default::default()
            },
        },
        Preset {
            id: "pixel-art-retro".into(),
            name: "Пиксель-арт / Ретро".into(),
            description: "Denoise Off → Nearest → CLAHE Off → Sharpen Off".into(),
            built_in: true,
            config: PipelineConfig {
                tier: ProcessingTier::Math,
                scale: ScaleMode::Factor { factor: 4.0 },
                pre_denoise: PreDenoiseConfig {
                    mode: DenoiseMode::Off,
                    ..Default::default()
                },
                math: MathConfig {
                    algorithm: MathAlgorithm::Nearest,
                    anti_ringing: false,
                    fsr_sharpness: 0.0,
                },
                clahe: ClaheConfig {
                    enabled: false,
                    ..Default::default()
                },
                sharpen: SharpenConfig {
                    mode: SharpenMode::Off,
                    amount: 0.0,
                    radius: 1.0,
                    threshold: 0.0,
                },
                ..Default::default()
            },
        },
    ]
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "camelCase")]
pub enum ExportFormat {
    #[default]
    Png,
    Jpeg,
    Webp,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ExportConfig {
    pub format: ExportFormat,
    /// 1..=100, default 92
    pub jpeg_quality: u8,
    /// 1..=100, default 90
    pub webp_quality: u8,
    pub preserve_icc: bool,
    pub eco_mode: bool,
}

impl Default for ExportConfig {
    fn default() -> Self {
        Self {
            format: ExportFormat::Png,
            jpeg_quality: 92,
            webp_quality: 90,
            preserve_icc: true,
            eco_mode: false,
        }
    }
}
