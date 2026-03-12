use serde::Deserialize;

/// LFM2 model configuration, parsed from config.json.
#[derive(Debug, Clone, Deserialize)]
#[allow(dead_code)]
pub struct Lfm2Config {
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    pub num_key_value_heads: usize,
    pub vocab_size: usize,
    pub rope_theta: f64,
    #[serde(default = "default_norm_eps")]
    pub norm_eps: f64,
    #[serde(rename = "conv_L_cache", default = "default_conv_l_cache")]
    pub conv_l_cache: usize,
    #[serde(default)]
    pub layer_types: Vec<String>,
    #[serde(default = "default_true")]
    pub tie_embedding: bool,
    #[serde(default)]
    pub bos_token_id: u32,
    #[serde(default = "default_eos")]
    pub eos_token_id: u32,
    #[serde(default)]
    pub pad_token_id: u32,
    #[serde(default = "default_max_pos")]
    pub max_position_embeddings: usize,
}

fn default_norm_eps() -> f64 {
    1e-5
}
fn default_conv_l_cache() -> usize {
    3
}
fn default_true() -> bool {
    true
}
fn default_eos() -> u32 {
    7
}
fn default_max_pos() -> usize {
    128000
}

/// MioCodec decoder configuration, parsed from config.yaml.
#[derive(Debug, Clone, Deserialize)]
pub struct MioCodecConfig {
    #[serde(default = "default_sample_rate")]
    pub sample_rate: usize,
    #[serde(default = "default_n_fft")]
    pub n_fft: usize,
    #[serde(default = "default_hop_length")]
    pub hop_length: usize,
    #[serde(alias = "downsample_factor", default = "default_wave_upsample_factor")]
    pub wave_upsample_factor: usize,
    #[serde(default = "default_wave_decoder_dim")]
    pub wave_decoder_dim: usize,
    #[serde(default = "default_wave_resnet_num_blocks")]
    pub wave_resnet_num_blocks: usize,
    #[serde(default = "default_wave_resnet_kernel_size")]
    pub wave_resnet_kernel_size: usize,
    #[serde(default = "default_wave_resnet_num_groups")]
    pub wave_resnet_num_groups: usize,
    #[serde(default = "default_wave_upsampler_factors")]
    pub wave_upsampler_factors: Vec<usize>,
    #[serde(default = "default_wave_upsampler_kernel_sizes")]
    pub wave_upsampler_kernel_sizes: Vec<usize>,
    #[serde(default = "default_fsq_levels")]
    pub fsq_levels: Vec<usize>,
    #[serde(default = "default_global_ssl_layers")]
    pub global_ssl_layers: Vec<usize>,
}

fn default_sample_rate() -> usize { 44100 }
fn default_n_fft() -> usize { 392 }
fn default_hop_length() -> usize { 98 }
fn default_wave_upsample_factor() -> usize { 2 }
fn default_wave_decoder_dim() -> usize { 512 }
fn default_wave_resnet_num_blocks() -> usize { 2 }
fn default_wave_resnet_kernel_size() -> usize { 3 }
fn default_wave_resnet_num_groups() -> usize { 32 }
fn default_wave_upsampler_factors() -> Vec<usize> { vec![3, 3] }
fn default_wave_upsampler_kernel_sizes() -> Vec<usize> { vec![9, 9] }
fn default_fsq_levels() -> Vec<usize> { vec![8, 8, 8, 5, 5] }
fn default_global_ssl_layers() -> Vec<usize> { vec![1, 2] }

impl Default for MioCodecConfig {
    fn default() -> Self {
        Self {
            sample_rate: default_sample_rate(),
            n_fft: default_n_fft(),
            hop_length: default_hop_length(),
            wave_upsample_factor: default_wave_upsample_factor(),
            wave_decoder_dim: default_wave_decoder_dim(),
            wave_resnet_num_blocks: default_wave_resnet_num_blocks(),
            wave_resnet_kernel_size: default_wave_resnet_kernel_size(),
            wave_resnet_num_groups: default_wave_resnet_num_groups(),
            wave_upsampler_factors: default_wave_upsampler_factors(),
            wave_upsampler_kernel_sizes: default_wave_upsampler_kernel_sizes(),
            fsq_levels: default_fsq_levels(),
            global_ssl_layers: default_global_ssl_layers(),
        }
    }
}

impl MioCodecConfig {
    pub fn from_yaml(yaml: &str) -> Self {
        serde_yaml::from_str(yaml).unwrap_or_default()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn miocodec_from_yaml_full() {
        let yaml = r#"
sample_rate: 22050
n_fft: 512
hop_length: 128
wave_upsample_factor: 4
wave_decoder_dim: 256
wave_resnet_num_blocks: 4
wave_resnet_kernel_size: 5
wave_resnet_num_groups: 16
wave_upsampler_factors: [2, 4]
wave_upsampler_kernel_sizes: [7, 11]
fsq_levels: [10, 10, 5]
global_ssl_layers: [0, 3, 5]
"#;
        let cfg = MioCodecConfig::from_yaml(yaml);
        assert_eq!(cfg.sample_rate, 22050);
        assert_eq!(cfg.n_fft, 512);
        assert_eq!(cfg.hop_length, 128);
        assert_eq!(cfg.wave_upsample_factor, 4);
        assert_eq!(cfg.wave_decoder_dim, 256);
        assert_eq!(cfg.wave_resnet_num_blocks, 4);
        assert_eq!(cfg.wave_resnet_kernel_size, 5);
        assert_eq!(cfg.wave_resnet_num_groups, 16);
        assert_eq!(cfg.wave_upsampler_factors, vec![2, 4]);
        assert_eq!(cfg.wave_upsampler_kernel_sizes, vec![7, 11]);
        assert_eq!(cfg.fsq_levels, vec![10, 10, 5]);
        assert_eq!(cfg.global_ssl_layers, vec![0, 3, 5]);
    }

    #[test]
    fn miocodec_from_yaml_empty_uses_defaults() {
        let cfg = MioCodecConfig::from_yaml("");
        let def = MioCodecConfig::default();
        assert_eq!(cfg.sample_rate, def.sample_rate);
        assert_eq!(cfg.n_fft, def.n_fft);
        assert_eq!(cfg.fsq_levels, def.fsq_levels);
    }

    #[test]
    fn miocodec_from_yaml_partial_fills_defaults() {
        let yaml = "sample_rate: 16000\n";
        let cfg = MioCodecConfig::from_yaml(yaml);
        assert_eq!(cfg.sample_rate, 16000);
        assert_eq!(cfg.n_fft, 392); // default
        assert_eq!(cfg.fsq_levels, vec![8, 8, 8, 5, 5]); // default
    }

    #[test]
    fn miocodec_from_yaml_invalid_returns_default() {
        let cfg = MioCodecConfig::from_yaml("{{{{garbage!@#$%");
        let def = MioCodecConfig::default();
        assert_eq!(cfg.sample_rate, def.sample_rate);
    }

    #[test]
    fn miocodec_from_yaml_unknown_fields_ignored() {
        let yaml = "sample_rate: 48000\nunknown_field: 999\n";
        let cfg = MioCodecConfig::from_yaml(yaml);
        assert_eq!(cfg.sample_rate, 48000);
    }

    #[test]
    fn miocodec_default_matches_documented_values() {
        let cfg = MioCodecConfig::default();
        assert_eq!(cfg.sample_rate, 44100);
        assert_eq!(cfg.n_fft, 392);
        assert_eq!(cfg.hop_length, 98);
        assert_eq!(cfg.wave_upsample_factor, 2);
        assert_eq!(cfg.wave_decoder_dim, 512);
        assert_eq!(cfg.wave_resnet_num_blocks, 2);
        assert_eq!(cfg.wave_resnet_kernel_size, 3);
        assert_eq!(cfg.wave_resnet_num_groups, 32);
        assert_eq!(cfg.wave_upsampler_factors, vec![3, 3]);
        assert_eq!(cfg.wave_upsampler_kernel_sizes, vec![9, 9]);
        assert_eq!(cfg.fsq_levels, vec![8, 8, 8, 5, 5]);
        assert_eq!(cfg.global_ssl_layers, vec![1, 2]);
    }

    #[test]
    fn lfm2_config_json_with_defaults() {
        let json = r#"{
            "hidden_size": 2048,
            "intermediate_size": 8192,
            "num_hidden_layers": 24,
            "num_attention_heads": 32,
            "num_key_value_heads": 8,
            "vocab_size": 77824,
            "rope_theta": 500000.0
        }"#;
        let cfg: Lfm2Config = serde_json::from_str(json).unwrap();
        assert_eq!(cfg.hidden_size, 2048);
        assert_eq!(cfg.vocab_size, 77824);
        // Check serde defaults
        assert!((cfg.norm_eps - 1e-5).abs() < 1e-12);
        assert_eq!(cfg.conv_l_cache, 3);
        assert!(cfg.tie_embedding);
        assert_eq!(cfg.eos_token_id, 7);
        assert_eq!(cfg.max_position_embeddings, 128000);
        assert!(cfg.layer_types.is_empty());
    }
}
