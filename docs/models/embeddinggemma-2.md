# Model card: EmbeddingGemma 2 (`embeddinggemma-2`)

## Identity

| Field | Value |
|---|---|
| Model | EmbeddingGemma 2, 740M parameters (text 270M + vision 170M + audio 300M) |
| Provider | Google DeepMind (`google/embeddinggemma-2`) |
| ONNX conversion | `onnx-community/embeddinggemma-2-ONNX` |
| Pinned revision | `daa72c51243991dfcaf9f9137d2c573d8f7790c0` |
| License | Apache-2.0 (model/ONNX repo); wrapper toolkit MIT |
| Paper | *EmbeddingGemma 2: Unified and Efficient Multimodal Representations*, arXiv:2610.37364v2 |
| Modalities | text/code, images, audio, video, interleaved mixtures in one 768d space |
| Context | 8,192 shared tokens; image 280 soft tokens (budget 70–1120), video 140/frame at 1 fps (max 32 frames/call), audio 25 tokens/s (16 kHz mono) |
| Output | 768d native, L2-normalized; MRL truncation 512/256/128 with re-normalization |
| Runtime | ONNX Runtime `CPUExecutionProvider`, float32 I/O; one engine, three graphs: text/vision/audio |

## Variants in the catalog

| Variant | Weights | Role | Upstream card parity vs fp32 (reference only) |
|---|---:|---|---|
| `q8` | 849.9 MB | default | 0.9997 worst-case cosine |
| `q4-a8` | 623.9 MB | edge (audio q8) | mixture of q4 (0.975 text 0.988) and q8 audio |
| `q4` | 473.0 MB | edge minimum | 0.975 (text 0.988) |
| `fp32` | 2928.7 MB | quality/reference | 1.0 |

All files and SHA256 hashes are pinned (`embedding_toolkit.catalog`). `fp16`
and `q4f16` exist upstream for GPU/WebGPU and are not catalogued for CPU.

## Contract implemented by `embeddinggemma2`

1. Optional text prefixes (task recipes; media never prefixed), `universal`
   raw default.
2. Placeholder expansion `<|image|>`, `<|video|>`, `<|audio|>` →
   `<|image> ... <image|>`, per-frame `<|image> <|video|>×N <image|>`,
   `<|audio> ... <audio|>`.
3. Image preprocessing: RGB, aspect-preserving bicubic resize to the soft-token
   budget (280 image default; 140 per video frame), 16×16 patches, 3×3 pooling
   grid, zero padding to `max_soft_tokens × 9` patches, 2D position ids with
   `-1` padding.
4. Video: frames sampled at 1 fps, uniformly capped to 32 frames per call.
5. Audio: mono 16 kHz log-mel (128 bins, 20 ms frames, 10 ms hop, 512 FFT,
   semicausal padding, floor 0.001), SSCP token count (two stride-2 layers),
   batch padding with frame mask; default 30 s input cap (480,000 samples).
6. Text: tokenizer with BOS/EOS; MRL slice to requested dimensions + L2
   re-normalization; strict mode raises `TruncationError` on context overflow.

## Evidence and status

- Graph I/O names and shapes were inspected from the pinned ONNX graphs:
  text inputs `input_ids`, `attention_mask`, `image_features`,
  `video_features`, `audio_features` → `sentence_embedding`/`last_hidden_state`;
  vision inputs `pixel_values`, `pixel_position_ids` → `image_features`;
  audio inputs `input_features`, `input_features_mask` → `audio_features`.
- SHA256 hashes of all catalogued files were collected from the pinned upstream
  revision.
- **Verified on CPU on 2026-12-21:** `q8`, `q4-a8` and `q4` were downloaded,
  matched every pinned SHA256, opened all three ONNX sessions, passed
  `pytest -m integration` (q8) and real CLI/REST smoke flows. `onnxruntime`
  **1.32.0** was required (1.22.1 rejected `GatherBlockQuantized` attribute
  `bits`); `onnxruntime>=1.32` is now the declared floor.
- Smoke outputs (q8): query/doc Mars ranking put Mars first (scores 0.8535
  Mars vs 0.6754–0.7773 others); MRL 256d unit norm; image/audio/video/mixed
  embedding paths return unit 768d vectors; usage totals equal the sequence
  length (e.g. 64×64 image: 4 text/boundary tokens + 256 image tokens = 260).
- **Bench (CPU, 4 threads, 2026-12-21, `bench/results/2026-12-21-cpu-q8base.json`):**
  `q8` text p50 66.8 ms; `q4-a8` text p50 27.9 ms; `q4` text p50 31.0 ms
  (single sample latencies are noisy). Parity **vs q8** over 14 probes (10 text
  + image/audio/video/mixed): `q4-a8` mean cosine 0.9871 (min 0.9760, 100% ≥
  0.97), `q4` mean 0.9869 (min 0.9741, 100% ≥ 0.97). Single-variant process
  peak RSS: q8 ~822 MB, q4-a8 ~624 MB, q4 ~762 MB. Bench with three variants
  loaded together peaked at 6.0 GB RSS.
- **Not yet measured:** parity **vs fp32**, and Recall@k/MRR/nDCG task quality.
  The first `fp32` download stalled on `model.onnx_data` (0 bytes after 15 min)
  and was cancelled/cleaned; `fp32` remains uncached and `verified_at` unset.
  `verified_at`/`latency`/`parity` for the other three variants are populated in
  the catalog from the evidence above.

## Known limitations

- Multilingual performance varies by language; 128d degrades multimodal quality
  and is only recommended for text.
- Video is frame-based at 1 fps (no fine motion capture); long videos must be
  split into clips.
- Audio quality is the most sensitive to 4-bit quantization (`q4`); prefer
  `q8`/`q4-a8` for audio-heavy workloads.
- No calibrated classification logits: zero-shot classification scores are
  cosine similarities.
- Prefix benefit without public quantitative ablation: measure on your corpus.
- Inherits upstream biases/limitations; deployment must follow applicable
  Google Gemma use policies in addition to Apache-2.0 terms.

## Usage

```bash
etk models download embeddinggemma-2 --variant q8
etk models verify embeddinggemma-2 --variant q8 --json
etk embed --text "hola" --json
```

```python
from embedding_toolkit import EmbeddingModel

with EmbeddingModel("embeddinggemma-2", variant="q8") as model:
    v = model.embed("hola")                         # universal, raw
    q = model.embed_query("consulta", task="search")
    d = model.embed_document("documento", title="T", task="search")
```
