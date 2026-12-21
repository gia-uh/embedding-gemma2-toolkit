# Model cards

These are the models available through `embedding-gemma2-toolkit`. Each card
explains how to load and use the model, its variants, the measured evidence and
its known limitations.

| Model | Adapter | Variants (default *) | Pinned | Latency (CPU) | Evidence |
|---|---|---|---|---|---|
| [EmbeddingGemma 2](embeddinggemma-2.md) | `embeddinggemma2` | q8* · 849.9 MB; q4-a8 · 623.9 MB; q4 · 473.0 MB; fp32 · 2928.7 MB | `daa72c51` | text p50 66.8 ms (q8); image ~3.5 s | q8/q4-a8/q4 SHA256 + sessions verified; q4-a8/q4 mean cosine 0.9871/0.9869 vs q8 |

A `*` marks the default. To inspect sizes, hashes and exact commands, run
`etk models variants embeddinggemma-2` or read
[Variants and quantization](../VARIANTS.md). For cache locations, offline
installs and model selection, see [Models and the model cache](../MODELS.md).

Latencies above are CPU measurements from the 4-thread benchmark in
[BENCH.md](../BENCH.md); the default is now `threads="auto"`. The current
shipped state is the same ONNX `q8` graph with the full multimodal contract
(text, image, audio, video and mixed inputs, 280 image tokens); `fp32`
verification and parity remain pending.
