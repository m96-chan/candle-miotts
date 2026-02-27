use thiserror::Error;

#[derive(Debug, Error)]
pub enum TtsError {
    #[error("{0}")]
    Model(String),
    #[error("{0}")]
    Inference(String),
    #[error("{0}")]
    Download(String),
    #[error("IO: {0}")]
    Io(#[from] std::io::Error),
    #[error("JSON: {0}")]
    Json(#[from] serde_json::Error),
}
