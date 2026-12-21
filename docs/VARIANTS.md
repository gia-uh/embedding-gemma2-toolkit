# Variants

All variants are builds of the same model, same 768d space, same preprocessing
and same contracts. Changing variant changes weights and therefore vectors:
**re-index** when switching; never mix variants in one index.

| Variant | Text graph | Vision graph | Audio graph | Weights (MB) | Download incl. tokenizer (approx.) | Role |
|---|---|---|---|---:|---:|---|
| `q8` ★ | `model_quantized` | `vision_encoder_quantized` | `audio_encoder_quantized` | 849.9 | ~882 MB | **Default** for CPU; near-fp32 parity per model card (worst-case cosine 0.9997) |
| `q4-a8` | `model_q4` | `vision_encoder_q4` | `audio_encoder_quantized` | 623.9 | ~656 MB | Balanced edge: 4-bit text/vision, audio kept 8-bit (audio is most sensitive to 4-bit) |
| `q4` | `model_q4` | `vision_encoder_q4` | `audio_encoder_q4` | 473.0 | ~505 MB | Smallest CPU build; validate quality on your corpus |
| `fp32` | `model` | `vision_encoder` | `audio_encoder` | 2928.7 | ~2961 MB | Quality/reference baseline (parity reference) |

Sizes count `.onnx` graph files plus `.onnx_data` external weights; the ~32 MB
`tokenizer.json` and small JSON configs are added on download.

## Not catalogued

`fp16` (1,465 MB) and `q4f16` (426 MB) exist upstream for GPU/WebGPU. They are
not in the CPU catalog until they are measured on `CPUExecutionProvider`.
The upstream model card warns against PyTorch `fp16` (never use fp16 with
PyTorch); ONNX Runtime CPU graphs here consume `float32` inputs and outputs.

## Choosing

- Start with `q8`. It is the default and matches the model card's parity claim.
- Low RAM/disk budget: `q4`; if audio quality matters, prefer `q4-a8`.
- Benchmarking or chasing maximum fidelity: `fp32` (~2.9 GB weights plus
  activations).
- Before putting a smaller variant in production, compare retrieval quality on
  your labelled corpus (`bench/run.py` parity + Recall@k/MRR/nDCG helper
  scripts). The model card numbers are upstream reference, not a substitute for
  your own measurement.

**Measured on CPU (2026-12-21):** `q4-a8` and `q4` matched `q8` with mean
cosine 0.9871 / 0.9869 (min 0.9760 / 0.9741) over 14 probes, with text p50
27.9/31.0 ms vs 66.8 ms for `q8`; see `docs/BENCH.md`. `fp32` verification and
parity vs `fp32` remain pending (download stalled and was cancelled).

`etk config set device cpu` is the only supported device. `threads` sets ONNX
Runtime intra-op threads: `auto` (default; physical cores available, capped at
8) or a positive integer.
