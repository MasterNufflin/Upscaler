use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "camelCase")]
pub enum ProgressStage {
    Queued,
    Decoding,
    PreDenoise,
    Upscaling,
    Tiling {
        #[serde(rename = "currentTile")]
        current_tile: u32,
        #[serde(rename = "totalTiles")]
        total_tiles: u32,
    },
    PostProcess,
    Encoding,
    Completed,
    Failed,
    Cancelled,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ProgressEvent {
    pub job_id: String,
    pub item_id: String,
    pub stage: ProgressStage,
    /// 0.0..=1.0
    pub progress: f32,
    pub elapsed_ms: u64,
    pub eta_ms: Option<u64>,
    pub message: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct BatchItemInfo {
    pub id: String,
    pub path: String,
    pub filename: String,
    pub src_width: u32,
    pub src_height: u32,
    pub dst_width: u32,
    pub dst_height: u32,
    pub status: ProgressStage,
    pub progress: f32,
    pub elapsed_ms: u64,
    pub error: Option<String>,
}
