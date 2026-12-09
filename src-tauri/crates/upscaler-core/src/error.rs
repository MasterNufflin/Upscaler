use serde::Serialize;
use thiserror::Error;

pub type Result<T> = std::result::Result<T, UpscalerError>;

#[derive(Debug, Error)]
pub enum UpscalerError {
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),

    #[error("Image decode error: {0}")]
    Decode(String),

    #[error("Image encode error: {0}")]
    Encode(String),

    #[error("GPU error: {0}")]
    Gpu(String),

    #[error("ONNX inference error: {0}")]
    Inference(String),

    #[error("Diffusion error: {0}")]
    Diffusion(String),

    #[error("Model not found: {0}")]
    ModelNotFound(String),

    #[error("Model checksum mismatch for {id}: expected {expected}, got {actual}")]
    ModelCorrupted {
        id: String,
        expected: String,
        actual: String,
    },

    #[error("Download error: {0}")]
    Download(String),

    #[error("Invalid configuration: {0}")]
    InvalidConfig(String),

    #[error("Memory budget exceeded: {0}")]
    OutOfMemory(String),

    #[error("Operation cancelled")]
    Cancelled,

    #[error("{0}")]
    Other(String),
}

impl Serialize for UpscalerError {
    fn serialize<S>(&self, serializer: S) -> std::result::Result<S::Ok, S::Error>
    where
        S: serde::Serializer,
    {
        serializer.serialize_str(&self.to_string())
    }
}
