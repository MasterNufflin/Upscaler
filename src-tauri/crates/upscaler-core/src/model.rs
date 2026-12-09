use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub enum ModelTier {
    Onnx,
    DiffusionSdCpp,
    DiffusionSeedVr2,
    RuntimeExtension,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "state", rename_all = "camelCase")]
pub enum ModelStatus {
    Bundled,
    Installed,
    NotInstalled,
    Downloading {
        #[serde(rename = "downloadedBytes")]
        downloaded_bytes: u64,
        #[serde(rename = "totalBytes")]
        total_bytes: u64,
    },
    Error {
        message: String,
    },
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ModelDescriptor {
    pub id: String,
    pub name: String,
    pub description: String,
    pub tier: ModelTier,
    pub scale_factor: u32,
    pub size_bytes: u64,
    pub sha256: String,
    pub download_url: String,
    pub filename: String,
    pub bundled: bool,
    pub min_ram_gb: u32,
    pub recommended_ep: String,
    pub compatibility_badge: String,
    pub status: ModelStatus,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct HardwareInfo {
    pub os: String,
    pub arch: String,
    pub total_ram_gb: f32,
    pub safe_memory_budget_gb: f32,
    pub gpu_name: String,
    pub gpu_backend: String,
    pub onnx_provider: String,
    pub has_ane: bool,
    pub has_cuda: bool,
    pub has_directml: bool,
    pub cpu_cores: usize,
    pub eco_recommended: bool,
}
