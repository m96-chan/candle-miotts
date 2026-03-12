use candle_core::{Device, Result, Tensor};
use candle_nn::{linear_no_bias, Linear, Module, VarBuilder};

use super::RmsNorm;
use crate::models::config::Lfm2Config;
use crate::models::rope;

/// Grouped Query Attention with RoPE and QK LayerNorm.
pub struct Lfm2Attention {
    q_proj: Linear,
    k_proj: Linear,
    v_proj: Linear,
    out_proj: Linear,
    q_layernorm: RmsNorm,
    k_layernorm: RmsNorm,
    num_heads: usize,
    num_kv_heads: usize,
    head_dim: usize,
    /// Pre-computed RoPE inverse frequencies on device, shape (1, half_d)
    rope_freq: Tensor,
}

impl Lfm2Attention {
    pub fn load(vb: VarBuilder, cfg: &Lfm2Config) -> Result<Self> {
        let head_dim = cfg.hidden_size / cfg.num_attention_heads;
        let kv_dim = cfg.num_key_value_heads * head_dim;

        let q_proj = linear_no_bias(cfg.hidden_size, cfg.hidden_size, vb.pp("q_proj"))?;
        let k_proj = linear_no_bias(cfg.hidden_size, kv_dim, vb.pp("k_proj"))?;
        let v_proj = linear_no_bias(cfg.hidden_size, kv_dim, vb.pp("v_proj"))?;
        let out_proj = linear_no_bias(cfg.hidden_size, cfg.hidden_size, vb.pp("out_proj"))?;

        let q_layernorm =
            RmsNorm::load(vb.pp("q_layernorm"), head_dim, cfg.norm_eps)?;
        let k_layernorm =
            RmsNorm::load(vb.pp("k_layernorm"), head_dim, cfg.norm_eps)?;

        let device = q_proj.weight().device();
        let rope_freq = rope::compute_rope_freq(head_dim, cfg.rope_theta, device)?;

        Ok(Self {
            q_proj,
            k_proj,
            v_proj,
            out_proj,
            q_layernorm,
            k_layernorm,
            num_heads: cfg.num_attention_heads,
            num_kv_heads: cfg.num_key_value_heads,
            head_dim,
            rope_freq,
        })
    }

    pub fn forward(
        &self,
        x: &Tensor,
        kv_cache: &mut Option<(Tensor, Tensor)>,
        seq_offset: usize,
    ) -> Result<Tensor> {
        let (b, t, _d) = x.dims3()?;

        let q = self.q_proj.forward(x)?;
        let k = self.k_proj.forward(x)?;
        let v = self.v_proj.forward(x)?;

        // Reshape: (B, T, H*D) → (B, T, H, D)
        let q = q.reshape((b, t, self.num_heads, self.head_dim))?;
        let k = k.reshape((b, t, self.num_kv_heads, self.head_dim))?;
        let v = v.reshape((b, t, self.num_kv_heads, self.head_dim))?;

        // QK LayerNorm (applied per head)
        let q = self.q_layernorm.forward(&q)?;
        let k = self.k_layernorm.forward(&k)?;

        // Transpose: (B, H, T, D)
        let q = q.transpose(1, 2)?;
        let k = k.transpose(1, 2)?;
        let v = v.transpose(1, 2)?;

        // Apply RoPE
        let q = rope::apply_rope_half_split(&q, seq_offset, &self.rope_freq)?;
        let k = rope::apply_rope_half_split(&k, seq_offset, &self.rope_freq)?;

        // KV cache handling
        let (k, v) = match kv_cache.take() {
            Some((prev_k, prev_v)) => {
                let k = Tensor::cat(&[&prev_k, &k], 2)?;
                let v = Tensor::cat(&[&prev_v, &v], 2)?;
                (k, v)
            }
            None => (k, v),
        };
        *kv_cache = Some((k.clone(), v.clone()));

        // GQA: expand KV heads to match Q heads
        let k = expand_kv_heads(&k, self.num_heads, self.num_kv_heads)?;
        let v = expand_kv_heads(&v, self.num_heads, self.num_kv_heads)?;

        // Scaled dot-product attention
        let scale = (self.head_dim as f64).sqrt();
        let attn_weights = (q.matmul(&k.t()?)? / scale)?;

        // Causal mask (only for prefill; single token needs no mask)
        let kv_len = attn_weights.dim(3)?;
        let q_len = attn_weights.dim(2)?;
        let attn_weights = if q_len > 1 {
            let mask = create_causal_mask(q_len, kv_len, attn_weights.device())?
                .to_dtype(attn_weights.dtype())?;
            attn_weights.broadcast_add(&mask)?
        } else {
            attn_weights
        };

        let attn_weights = candle_nn::ops::softmax_last_dim(&attn_weights)?;
        let out = attn_weights.matmul(&v)?;
        let out = out
            .transpose(1, 2)?
            .contiguous()?
            .reshape((b, t, self.num_heads * self.head_dim))?;
        self.out_proj.forward(&out)
    }
}

/// Expand KV heads for Grouped Query Attention.
/// input: (B, KV_H, T, D) → output: (B, Q_H, T, D)
fn expand_kv_heads(
    x: &Tensor,
    num_q_heads: usize,
    num_kv_heads: usize,
) -> Result<Tensor> {
    if num_q_heads == num_kv_heads {
        return Ok(x.clone());
    }
    let repeat = num_q_heads / num_kv_heads;
    let (b, _h, t, d) = x.dims4()?;

    x.unsqueeze(2)?
        .expand((b, num_kv_heads, repeat, t, d))?
        .reshape((b, num_q_heads, t, d))
}

/// Create a causal attention mask.
fn create_causal_mask(q_len: usize, kv_len: usize, device: &Device) -> Result<Tensor> {
    let mask: Vec<f32> = (0..q_len)
        .flat_map(|i| {
            let row_start = kv_len - q_len;
            (0..kv_len).map(move |j| {
                if j <= row_start + i {
                    0.0f32
                } else {
                    f32::NEG_INFINITY
                }
            })
        })
        .collect();

    Tensor::from_vec(mask, (1, 1, q_len, kv_len), device)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn causal_mask_shape() {
        let mask = create_causal_mask(4, 6, &Device::Cpu).unwrap();
        assert_eq!(mask.dims(), &[1, 1, 4, 6]);
    }

    #[test]
    fn causal_mask_square_is_lower_triangular() {
        let mask = create_causal_mask(3, 3, &Device::Cpu).unwrap();
        let vals: Vec<f32> = mask.reshape(9).unwrap().to_vec1().unwrap();
        // Row 0: [0, -inf, -inf]
        // Row 1: [0, 0, -inf]
        // Row 2: [0, 0, 0]
        assert_eq!(vals[0], 0.0);
        assert!(vals[1].is_infinite() && vals[1] < 0.0);
        assert!(vals[2].is_infinite() && vals[2] < 0.0);
        assert_eq!(vals[3], 0.0);
        assert_eq!(vals[4], 0.0);
        assert!(vals[5].is_infinite() && vals[5] < 0.0);
        assert_eq!(vals[6], 0.0);
        assert_eq!(vals[7], 0.0);
        assert_eq!(vals[8], 0.0);
    }

    #[test]
    fn causal_mask_prefill_with_kv_cache() {
        // q_len=2 (new tokens), kv_len=5 (3 cached + 2 new)
        let mask = create_causal_mask(2, 5, &Device::Cpu).unwrap();
        let vals: Vec<f32> = mask.reshape(10).unwrap().to_vec1().unwrap();
        // Row 0 (position 3): can attend to 0..3 → [0,0,0,0,-inf]
        assert_eq!(vals[0], 0.0);
        assert_eq!(vals[1], 0.0);
        assert_eq!(vals[2], 0.0);
        assert_eq!(vals[3], 0.0);
        assert!(vals[4].is_infinite() && vals[4] < 0.0);
        // Row 1 (position 4): can attend to all → [0,0,0,0,0]
        for i in 5..10 {
            assert_eq!(vals[i], 0.0);
        }
    }

    #[test]
    fn causal_mask_single_token() {
        let mask = create_causal_mask(1, 1, &Device::Cpu).unwrap();
        let val: f32 = mask.reshape(1).unwrap().to_vec1::<f32>().unwrap()[0];
        assert_eq!(val, 0.0);
    }

    #[test]
    fn causal_mask_diagonal_allows_self_attention() {
        let n = 16;
        let mask = create_causal_mask(n, n, &Device::Cpu).unwrap();
        let vals: Vec<f32> = mask.reshape(n * n).unwrap().to_vec1().unwrap();
        for i in 0..n {
            // Diagonal element mask[i][i] should be 0.0
            assert_eq!(vals[i * n + i], 0.0, "diagonal at {i} is not 0.0");
        }
    }

    #[test]
    fn expand_kv_heads_identity_when_equal() {
        let dev = &Device::Cpu;
        let x = Tensor::randn(0f32, 1.0, (1, 4, 3, 8), dev).unwrap();
        let y = expand_kv_heads(&x, 4, 4).unwrap();
        let diff: f32 = (x - y)
            .unwrap()
            .abs()
            .unwrap()
            .sum_all()
            .unwrap()
            .to_scalar()
            .unwrap();
        assert!(diff < 1e-10);
    }

    #[test]
    fn expand_kv_heads_shape() {
        let dev = &Device::Cpu;
        let x = Tensor::randn(0f32, 1.0, (1, 2, 5, 8), dev).unwrap();
        let y = expand_kv_heads(&x, 8, 2).unwrap();
        assert_eq!(y.dims(), &[1, 8, 5, 8]);
    }

    #[test]
    fn expand_kv_heads_values_repeated() {
        let dev = &Device::Cpu;
        let x = Tensor::randn(0f32, 1.0, (1, 2, 3, 4), dev).unwrap();
        let y = expand_kv_heads(&x, 8, 2).unwrap();
        // Head 0 and heads 0,1,2,3 should be identical
        let h0: Vec<f32> = x.narrow(1, 0, 1).unwrap().reshape(12).unwrap().to_vec1().unwrap();
        for rep in 0..4 {
            let hr: Vec<f32> = y.narrow(1, rep, 1).unwrap().reshape(12).unwrap().to_vec1().unwrap();
            assert_eq!(h0, hr, "head repeat {rep} doesn't match original head 0");
        }
        // Head 1 and heads 4,5,6,7 should be identical
        let h1: Vec<f32> = x.narrow(1, 1, 1).unwrap().reshape(12).unwrap().to_vec1().unwrap();
        for rep in 4..8 {
            let hr: Vec<f32> = y.narrow(1, rep, 1).unwrap().reshape(12).unwrap().to_vec1().unwrap();
            assert_eq!(h1, hr, "head repeat {rep} doesn't match original head 1");
        }
    }
}
