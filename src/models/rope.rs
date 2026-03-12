use candle_core::{DType, Device, Result, Tensor};

/// Compute RoPE inverse frequencies: `1 / (theta^(2i/d))` for `i = 0..half_d`.
///
/// Returns a tensor of shape `(1, half_d)` on the given device.
pub fn compute_rope_freq(head_dim: usize, theta: f64, device: &Device) -> Result<Tensor> {
    let half_d = head_dim / 2;
    let freq: Vec<f32> = (0..half_d)
        .map(|i| 1.0f32 / (theta as f32).powf(2.0 * i as f32 / head_dim as f32))
        .collect();
    Tensor::from_vec(freq, (1, half_d), device)
}

/// Apply RoPE using the half-split convention (LLaMA-style).
///
/// Splits the last dimension into two halves `[x1, x2]` and applies:
///   `[x1*cos - x2*sin, x1*sin + x2*cos]`
///
/// - `x`: shape `(B, H, T, D)`
/// - `freq`: shape `(1, D/2)`, pre-computed on device
/// - `offset`: position offset for KV-cache decoding
pub fn apply_rope_half_split(x: &Tensor, offset: usize, freq: &Tensor) -> Result<Tensor> {
    let (_b, _h, t, d) = x.dims4()?;
    let half_d = d / 2;
    let device = x.device();
    let dtype = x.dtype();

    let positions = Tensor::arange(offset as u32, (offset + t) as u32, device)?
        .to_dtype(DType::F32)?
        .unsqueeze(1)?; // (T, 1)

    let angles = positions.matmul(freq)?; // (T, D/2)
    let cos = angles.cos()?.to_dtype(dtype)?.unsqueeze(0)?.unsqueeze(0)?;
    let sin = angles.sin()?.to_dtype(dtype)?.unsqueeze(0)?.unsqueeze(0)?;

    let x1 = x.narrow(3, 0, half_d)?;
    let x2 = x.narrow(3, half_d, half_d)?;

    let r1 = (x1.broadcast_mul(&cos)? - x2.broadcast_mul(&sin)?)?;
    let r2 = (x1.broadcast_mul(&sin)? + x2.broadcast_mul(&cos)?)?;

    Tensor::cat(&[&r1, &r2], 3)
}

/// Apply RoPE using the interleaved-pairs convention (complex multiply).
///
/// Treats consecutive pairs `(x[0],x[1]), (x[2],x[3]), ...` as complex numbers
/// `(real, imag)` and multiplies by `exp(i*theta)`.
///
/// - `x`: shape `(B, H, T, D)`
/// - `theta`: RoPE base frequency
pub fn apply_rope_interleaved(x: &Tensor, theta: f64) -> Result<Tensor> {
    let (b, h, t, d) = x.dims4()?;
    let half_d = d / 2;
    let device = x.device();
    let dtype = x.dtype();

    let freq = compute_rope_freq(d, theta, device)?; // (1, half_d)

    let positions: Vec<f32> = (0..t).map(|i| i as f32).collect();
    let positions = Tensor::from_vec(positions, t, device)?;

    let angles = positions.unsqueeze(1)?.matmul(&freq)?; // (T, half_d)
    let cos = angles.cos()?.to_dtype(dtype)?.unsqueeze(0)?.unsqueeze(0)?;
    let sin = angles.sin()?.to_dtype(dtype)?.unsqueeze(0)?.unsqueeze(0)?;

    // Reshape to extract interleaved pairs
    let x_pairs = x.reshape((b, h, t, half_d, 2))?;
    let x_even = x_pairs.narrow(4, 0, 1)?.squeeze(4)?; // real
    let x_odd = x_pairs.narrow(4, 1, 1)?.squeeze(4)?;  // imag

    let r_even = (x_even.broadcast_mul(&cos)? - x_odd.broadcast_mul(&sin)?)?;
    let r_odd = (x_even.broadcast_mul(&sin)? + x_odd.broadcast_mul(&cos)?)?;

    let r_even = r_even.unsqueeze(4)?;
    let r_odd = r_odd.unsqueeze(4)?;
    Tensor::cat(&[&r_even, &r_odd], 4)?.reshape((b, h, t, d))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn compute_rope_freq_shape_and_values() {
        let freq = compute_rope_freq(4, 10000.0, &Device::Cpu).unwrap();
        assert_eq!(freq.dims(), &[1, 2]);
        let vals: Vec<f32> = freq.squeeze(0).unwrap().to_vec1().unwrap();
        // freq[0] = 1 / 10000^(0/4) = 1.0
        // freq[1] = 1 / 10000^(2/4) = 1/100 = 0.01
        assert!((vals[0] - 1.0).abs() < 1e-5);
        assert!((vals[1] - 0.01).abs() < 1e-5);
    }

    #[test]
    fn compute_rope_freq_head_dim_8() {
        let theta = 10000.0f64;
        let freq = compute_rope_freq(8, theta, &Device::Cpu).unwrap();
        assert_eq!(freq.dims(), &[1, 4]);
        let vals: Vec<f32> = freq.squeeze(0).unwrap().to_vec1().unwrap();
        for i in 0..4 {
            let expected = 1.0 / (theta as f32).powf(2.0 * i as f32 / 8.0);
            assert!(
                (vals[i] - expected).abs() < 1e-5,
                "freq[{i}]: got {}, expected {expected}",
                vals[i]
            );
        }
    }

    #[test]
    fn apply_rope_half_split_preserves_norm() {
        let dev = &Device::Cpu;
        let x = Tensor::randn(0f32, 1.0, (1, 2, 4, 8), dev).unwrap();
        let freq = compute_rope_freq(8, 10000.0, dev).unwrap();
        let y = apply_rope_half_split(&x, 0, &freq).unwrap();

        let x_norm: f32 = x.sqr().unwrap().sum_all().unwrap().to_scalar().unwrap();
        let y_norm: f32 = y.sqr().unwrap().sum_all().unwrap().to_scalar().unwrap();
        assert!(
            (x_norm - y_norm).abs() / x_norm < 1e-4,
            "norm changed: {x_norm} vs {y_norm}"
        );
    }

    #[test]
    fn apply_rope_half_split_shape_preserved() {
        let dev = &Device::Cpu;
        let x = Tensor::randn(0f32, 1.0, (2, 4, 3, 16), dev).unwrap();
        let freq = compute_rope_freq(16, 10000.0, dev).unwrap();
        let y = apply_rope_half_split(&x, 0, &freq).unwrap();
        assert_eq!(y.dims(), x.dims());
    }

    #[test]
    fn apply_rope_half_split_offset_shifts_position() {
        let dev = &Device::Cpu;
        let x = Tensor::randn(0f32, 1.0, (1, 1, 1, 8), dev).unwrap();
        let freq = compute_rope_freq(8, 10000.0, dev).unwrap();
        let y0 = apply_rope_half_split(&x, 0, &freq).unwrap();
        let y5 = apply_rope_half_split(&x, 5, &freq).unwrap();
        let diff: f32 = (y0 - y5)
            .unwrap()
            .abs()
            .unwrap()
            .sum_all()
            .unwrap()
            .to_scalar()
            .unwrap();
        assert!(diff > 1e-6, "offset=0 and offset=5 should differ, diff={diff}");
    }

    #[test]
    fn apply_rope_interleaved_preserves_norm() {
        let dev = &Device::Cpu;
        let x = Tensor::randn(0f32, 1.0, (1, 2, 4, 8), dev).unwrap();
        let y = apply_rope_interleaved(&x, 10000.0).unwrap();
        let x_norm: f32 = x.sqr().unwrap().sum_all().unwrap().to_scalar().unwrap();
        let y_norm: f32 = y.sqr().unwrap().sum_all().unwrap().to_scalar().unwrap();
        assert!(
            (x_norm - y_norm).abs() / x_norm < 1e-4,
            "norm changed: {x_norm} vs {y_norm}"
        );
    }

    #[test]
    fn apply_rope_interleaved_shape_preserved() {
        let dev = &Device::Cpu;
        let x = Tensor::randn(0f32, 1.0, (2, 4, 3, 16), dev).unwrap();
        let y = apply_rope_interleaved(&x, 10000.0).unwrap();
        assert_eq!(y.dims(), x.dims());
    }
}
