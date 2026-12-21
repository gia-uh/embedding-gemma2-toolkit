# Glossary

- **EmbeddingGemma 2**: Google DeepMind open-weights multimodal embedding model
  (740M: text 270M + vision 170M + audio 300M), 768d output, 8,192-token shared
  context. Apache-2.0. Paper arXiv:2610.37364v2.
- **Engine**: the single ONNX Runtime CPU runtime (`OnnxEngine`) that owns the
  three graph sessions (text, vision, audio).
- **Adapter (`embeddinggemma2`)**: code translating requests into graph inputs
  (prefixes, placeholders, preprocessing, feature slicing, MRL) and results.
- **Variant**: a named, pinned mapping of role→ONNX file with a quantization
  (`q8`, `q4-a8`, `q4`, `fp32`).
- **Universal mode**: raw embeddings with no task prefix; default mode and one
  index for any future use.
- **Task prefix / recipe**: literal text prepended to text inputs
  (`task: search result | query: ...`, etc.); seven model tasks plus universal.
- **Asymmetric task**: query and document use different text formats (`search`,
  `qa`, `fact_check`, `code`).
- **Symmetric task**: same prefix on all texts (`classification`, `clustering`,
  `similarity`).
- **MRL (Matryoshka Representation Learning)**: truncatable output dimensions
  768/512/256/128; truncation requires L2 re-normalization.
- **Soft tokens**: media tokens inserted into the shared sequence (image 280
  default, video frame 140, audio 25/second); they count against the 8,192
  token context.
- **SSCP**: audio subsampling (two stride-2 conv layers) reducing mel frames to
  audio soft tokens.
- **View**: isolated embedding collection with its own manifest/ids/vectors
  for one recipe; `universal` view is always present, optimized views are
  optional.
- **Space (`EmbeddingSpace`)**: export manifest identifying vector
  comparability (model, variant, dimensions, normalization, task/role recipe,
  media preprocessing).
- **Export**: versioned header+records file (`embedding-export` v1) produced by
  `exporter.py`.
- **Parity**: cosine similarity of a variant's vectors to the `fp32` baseline
  on fixed probes.
- **Cache / home**: `~/.local/share/embedding-toolkit/` containing
  `config.json` and `models/<id>@<variant>/`.
