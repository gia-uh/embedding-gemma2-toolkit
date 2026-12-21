# Changelog

## 0.1.0 — first implementation

- Core: `EmbeddingModel` with universal raw embeddings by default and optional
  text task recipes (`search`, `qa`, `fact_check`, `code`, `classification`,
  `clustering`, `similarity`), MRL dimensions 768/512/256/128 and strict
  truncation mode.
- Single CPU ONNX engine (`OnnxEngine`, `CPUExecutionProvider`) and
  `embeddinggemma2` adapter over the three-graph conversion (text, vision,
  audio), with self-contained processor for text/image/video/audio/mixed.
- Model catalog with one pinned model (`embeddinggemma-2`, revision
  `daa72c51243991dfcaf9f9137d2c573d8f7790c0`, SHA256 for all files) and four
  variants: `q8` (default), `q4-a8`, `q4`, `fp32`.
- `ModelStore` cache (`models/<id>@<variant>/`), dry-run download plans,
  atomic downloads, SHA256 verification, import, use, delete, resolve.
- CLI `etk`: models, embed (single + JSONL batch), classify, export, search,
  views, serve, config, doctor, version, completion.
- REST server: `/v1/embeddings` (OpenAI-compatible, symmetric default task),
  `/v1/embed` (native JSON/multipart), models/catalog/info/health/ready/metrics,
  API key, CORS, body limit, rate limit, concurrency gate, request ids.
- v0.2 modules: versioned exports (`formats`, `exporter`) with incremental
  updates, `EmbeddingSpace` manifests, retrieval (`EmbeddingIndex`, cosine
  ranking, RRF, similarity drop), serializable filters, hybrid `ViewStore`
  (universal + isolated optimized views, media vector sharing, dimension change
  without re-embedding) and zero-shot cosine classification.
- Bench harness (`bench/run.py`, `bench/load.py`, fixed probe suite), docs,
  model card and fast test suite (no downloads, no network).
- Real CPU verification (2026-12-21): downloaded and verified `q8`, `q4-a8`,
  `q4` (all SHA256 + three ONNX sessions); integration test and CLI/REST real
  flows passed; bench vs `q8` recorded in
  `bench/results/2026-12-21-cpu-q8base.json`.
- Fixes found with real model: `onnxruntime>=1.32` required for quantized
  graphs (`GatherBlockQuantized` `bits`); media usage totals no longer
  double-count placeholder tokens (`total_tokens` now equals sequence length).

### Pending measurements

- `fp32` has not been downloaded/verified (first download stalled on
  `model.onnx_data` and was cancelled); parity vs `fp32` and Recall@k/MRR/nDCG
  task-quality ablations remain pending.
