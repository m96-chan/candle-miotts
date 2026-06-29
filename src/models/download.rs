use std::path::PathBuf;
use tracing::info;

use crate::error::TtsError;

/// HuggingFace model repository identifiers.
const LFM2_REPO: &str = "Aratako/MioTTS-2.6B";
const MIOCODEC_REPO: &str = "Aratako/MioCodec-25Hz-44.1kHz-v2";
const WAVLM_REPO: &str = "microsoft/wavlm-base-plus";

/// Environment variable pointing at a pre-provisioned local model directory.
///
/// When set, each component is looked up under a fixed offline layout before
/// falling back to a HuggingFace download:
///   - `${MIOTTS_MODEL_DIR}/lfm2/{config.json,tokenizer.json,model.safetensors}`
///   - `${MIOTTS_MODEL_DIR}/miocodec/{model.safetensors,config.yaml}`
///   - `${MIOTTS_MODEL_DIR}/wavlm/pytorch_model.bin`
///
/// This lets mobile/offline embedders ship the models via their own asset
/// pipeline instead of pulling ~1GB+ from HuggingFace at init time.
const MODEL_DIR_ENV: &str = "MIOTTS_MODEL_DIR";

/// Environment variable holding the LFM2 GGUF path. When set, an external
/// llama.cpp backend owns LFM2 inference, so the candle backend never loads
/// the LFM2 SafeTensors — we skip that (~5GB) download entirely and only
/// resolve the tiny config.json / tokenizer.json that the engine still needs.
const GGUF_PATH_ENV: &str = "MIOTTS_GGUF_PATH";

/// Paths to downloaded model files.
#[derive(Debug, Clone)]
pub struct ModelPaths {
    /// LFM2 SafeTensors model files (may be sharded).
    /// Empty when an external GGUF (llama.cpp) backend owns LFM2.
    pub lfm2_safetensors: Vec<PathBuf>,
    /// LFM2 tokenizer.json
    pub lfm2_tokenizer: PathBuf,
    /// LFM2 config.json
    pub lfm2_config: PathBuf,
    /// MioCodec model.safetensors
    pub miocodec_safetensors: PathBuf,
    /// MioCodec config.yaml
    pub miocodec_config: PathBuf,
    /// WavLM pytorch_model.bin (no safetensors available)
    pub wavlm_pth: PathBuf,
}

/// Optional pre-provisioned local model directory (`MIOTTS_MODEL_DIR`).
fn local_model_dir() -> Option<PathBuf> {
    let raw = std::env::var(MODEL_DIR_ENV).ok()?;
    if raw.is_empty() {
        return None;
    }
    Some(PathBuf::from(raw))
}

/// Resolve `<MIOTTS_MODEL_DIR>/<subdir>/<file>` if it exists on disk.
fn local_file(subdir: &str, file: &str) -> Option<PathBuf> {
    let path = local_model_dir()?.join(subdir).join(file);
    if path.is_file() {
        info!("Using local model file: {}", path.display());
        Some(path)
    } else {
        None
    }
}

/// Download all required models from HuggingFace Hub (or read pre-provisioned
/// local files when `MIOTTS_MODEL_DIR` is set).
/// HuggingFace downloads use the hf-hub crate with the default cache directory
/// and are only fetched on first run; subsequent calls are instant.
pub async fn ensure_models_downloaded() -> Result<ModelPaths, TtsError> {
    info!("Ensuring TTS models are downloaded...");

    let (lfm2, miocodec, wavlm) = tokio::join!(
        download_lfm2(),
        download_miocodec(),
        download_wavlm(),
    );

    let lfm2 = lfm2?;
    let miocodec = miocodec?;
    let wavlm = wavlm?;

    info!("All TTS models ready");

    Ok(ModelPaths {
        lfm2_safetensors: lfm2.0,
        lfm2_tokenizer: lfm2.1,
        lfm2_config: lfm2.2,
        miocodec_safetensors: miocodec.0,
        miocodec_config: miocodec.1,
        wavlm_pth: wavlm,
    })
}

async fn download_lfm2() -> Result<(Vec<PathBuf>, PathBuf, PathBuf), TtsError> {
    tokio::task::spawn_blocking(|| {
        // When an external GGUF (llama.cpp) backend owns LFM2, the candle
        // backend never loads the LFM2 SafeTensors. Skip that ~5GB download
        // entirely and resolve only the small config / tokenizer files the
        // engine still needs (tokenizer for prompt encoding, config for eos).
        let skip_safetensors = std::env::var(GGUF_PATH_ENV)
            .map(|v| !v.is_empty())
            .unwrap_or(false);

        // Fast path: config/tokenizer available locally (offline).
        let local_config = local_file("lfm2", "config.json");
        let local_tokenizer = local_file("lfm2", "tokenizer.json");
        if let (Some(config_path), Some(tokenizer_path)) =
            (local_config.clone(), local_tokenizer.clone())
        {
            if skip_safetensors {
                info!("LFM2: using local config/tokenizer, SafeTensors owned by GGUF backend");
                return Ok((Vec::new(), tokenizer_path, config_path));
            }
            if let Some(local_st) = local_file("lfm2", "model.safetensors") {
                info!("LFM2: using local config/tokenizer/safetensors");
                return Ok((vec![local_st], tokenizer_path, config_path));
            }
        }

        let api = hf_hub::api::sync::Api::new()
            .map_err(|e| TtsError::Download(format!("HF API init: {e}")))?;
        let repo = api.model(LFM2_REPO.to_string());

        info!("Downloading LFM2 model from {LFM2_REPO}...");

        // config.json / tokenizer.json: local first, else HF.
        let config_path = match local_config {
            Some(p) => p,
            None => repo
                .get("config.json")
                .map_err(|e| TtsError::Download(format!("LFM2 config.json: {e}")))?,
        };
        let tokenizer_path = match local_tokenizer {
            Some(p) => p,
            None => repo
                .get("tokenizer.json")
                .map_err(|e| TtsError::Download(format!("LFM2 tokenizer.json: {e}")))?,
        };

        if skip_safetensors {
            info!("LFM2: SafeTensors owned by GGUF backend, skipping {LFM2_REPO} weights");
            return Ok((Vec::new(), tokenizer_path, config_path));
        }

        // Try model.safetensors.index.json for sharded model
        let safetensor_paths = match repo.get("model.safetensors.index.json") {
            Ok(index_path) => {
                // Sharded model — parse index to get shard filenames
                let index_json: serde_json::Value = serde_json::from_str(
                    &std::fs::read_to_string(&index_path)
                        .map_err(|e| TtsError::Download(format!("Read index: {e}")))?
                )
                .map_err(|e| TtsError::Download(format!("Parse index: {e}")))?;

                let weight_map = index_json
                    .get("weight_map")
                    .and_then(|m| m.as_object())
                    .ok_or_else(|| TtsError::Download("Missing weight_map".into()))?;

                // Collect unique shard filenames
                let mut shards: Vec<String> = weight_map
                    .values()
                    .filter_map(|v| v.as_str().map(String::from))
                    .collect();
                shards.sort();
                shards.dedup();

                info!("LFM2: downloading {} shards", shards.len());

                let mut paths = Vec::with_capacity(shards.len());
                for shard in &shards {
                    let path = repo.get(shard)
                        .map_err(|e| TtsError::Download(format!("LFM2 {shard}: {e}")))?;
                    paths.push(path);
                }
                paths
            }
            Err(_) => {
                // Single file model
                let path = repo.get("model.safetensors")
                    .map_err(|e| TtsError::Download(format!("LFM2 model.safetensors: {e}")))?;
                vec![path]
            }
        };

        info!("LFM2 model ready ({} files)", safetensor_paths.len());
        Ok((safetensor_paths, tokenizer_path, config_path))
    })
    .await
    .map_err(|e| TtsError::Download(format!("Join error: {e}")))?
}

async fn download_miocodec() -> Result<(PathBuf, PathBuf), TtsError> {
    tokio::task::spawn_blocking(|| {
        let local_model = local_file("miocodec", "model.safetensors");
        let local_config = local_file("miocodec", "config.yaml");
        if let (Some(model_path), Some(config_path)) = (local_model.clone(), local_config.clone()) {
            info!("MioCodec: using local model/config");
            return Ok((model_path, config_path));
        }

        let api = hf_hub::api::sync::Api::new()
            .map_err(|e| TtsError::Download(format!("HF API init: {e}")))?;
        let repo = api.model(MIOCODEC_REPO.to_string());

        info!("Downloading MioCodec from {MIOCODEC_REPO}...");

        let model_path = match local_model {
            Some(p) => p,
            None => repo
                .get("model.safetensors")
                .map_err(|e| TtsError::Download(format!("MioCodec model: {e}")))?,
        };
        let config_path = match local_config {
            Some(p) => p,
            None => repo
                .get("config.yaml")
                .map_err(|e| TtsError::Download(format!("MioCodec config: {e}")))?,
        };

        info!("MioCodec model ready");
        Ok((model_path, config_path))
    })
    .await
    .map_err(|e| TtsError::Download(format!("Join error: {e}")))?
}

async fn download_wavlm() -> Result<PathBuf, TtsError> {
    tokio::task::spawn_blocking(|| {
        if let Some(model_path) = local_file("wavlm", "pytorch_model.bin") {
            info!("WavLM: using local model");
            return Ok(model_path);
        }

        let api = hf_hub::api::sync::Api::new()
            .map_err(|e| TtsError::Download(format!("HF API init: {e}")))?;
        let repo = api.model(WAVLM_REPO.to_string());

        info!("Downloading WavLM from {WAVLM_REPO}...");

        let model_path = repo.get("pytorch_model.bin")
            .map_err(|e| TtsError::Download(format!("WavLM model: {e}")))?;

        info!("WavLM model ready");
        Ok(model_path)
    })
    .await
    .map_err(|e| TtsError::Download(format!("Join error: {e}")))?
}
