# candle-miotts

Pure-Rust [MioTTS](https://huggingface.co/Aratako/MioTTS-2.6B) inference on [candle](https://github.com/huggingface/candle). No Python, no PyTorch — just Rust + CUDA.

Implements the full text-to-speech pipeline:
1. **LFM2 2.6B** — causal language model that generates codec tokens from text
2. **MioCodec** — neural audio codec that decodes tokens into 44.1 kHz waveform
3. **WavLM + GlobalEncoder** — extracts 128-dim speaker embedding from a reference WAV

## Quick Start

```bash
# Build with CUDA support
cargo build --features cuda --example synthesize

# Synthesize (models auto-download from HuggingFace on first run)
cargo run --features cuda --example synthesize -- "こんにちは、世界！" \
    --wav reference.wav --out output.wav
```

## API

```rust
use candle_miotts::engine::TtsEngine;

// Initialize (downloads models, loads onto GPU, computes speaker embedding)
let engine = TtsEngine::initialize(Path::new("reference.wav")).await?;

// Optional: warmup cuBLAS JIT kernels
engine.warmup()?;

// Synthesize — returns PCM f32 samples at 44.1 kHz
let pcm = engine.synthesize_blocking("Hello, world!")?;
```

## Performance (RTX 5090, BF16)

| Stage | Time |
|-------|------|
| LFM2 prefill (19 tok) | 17–19 ms |
| LFM2 decode | ~125 tok/s |
| MioCodec decode | ~6.5 ms |
| **3s audio total** | **RTF 0.208** |

## Features

- `cuda` — enable CUDA GPU acceleration (requires CUDA toolkit)
- Without `cuda`, falls back to CPU (F32, significantly slower)

## Model Licenses

This crate (inference code) is MIT/Apache-2.0.
Downloaded model weights have their own licenses:

| Model | License |
|-------|---------|
| [Aratako/MioTTS-2.6B](https://huggingface.co/Aratako/MioTTS-2.6B) | LFM Open License v1.0 (commercial use free under $10M revenue) |
| [Aratako/MioCodec-25Hz-44.1kHz-v2](https://huggingface.co/Aratako/MioCodec-25Hz-44.1kHz-v2) | Apache-2.0 |
| [microsoft/wavlm-base-plus](https://huggingface.co/microsoft/wavlm-base-plus) | MIT |

## License

Licensed under either of

- Apache License, Version 2.0 ([LICENSE-APACHE](LICENSE-APACHE))
- MIT license ([LICENSE](LICENSE))

at your option.
