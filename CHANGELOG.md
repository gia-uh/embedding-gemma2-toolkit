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

### Pending measurements

- Real-model CPU parity/latency/RSS for `q8`/`q4-a8`/`q4` vs `fp32` was not
  measured in this environment because weights were not downloaded.
