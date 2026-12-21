# Changelog

## 0.1.1 — 2026-12-21

- Metadata and documentation refresh after the first release: recorded the
  published **0.1.0** on PyPI/TestPyPI, the GitHub environments `testpypi` and
  `pypi` (manual reviewer for `pypi`), and the Trusted Publishing setup.
- Validates the OIDC release workflow end to end (build once → TestPyPI →
  verify → PyPI approval → verify → GitHub Release) without stored API tokens.

## 0.1.0 — 2026-12-21

### First implementation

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
- Threads: `threads="auto"` default (physical cores available, capped at 8)
  with explicit positive-integer overrides in library, CLI, server and config.

### Examples and documentation

- Added runnable examples for multimodal inputs (`examples/multimodal.py`) and
  zero-shot classification (`examples/classify.py`); removed an unused import
  from `examples/export_search.py`, and made its default corpus self-contained.
- Added [docs/EXAMPLES.md](docs/EXAMPLES.md) covering library, recipes, MRL,
  media, classification, hybrid views, exports/retrieval, variants, threads,
  CLI and REST; expanded `mkdocs.yml`, docs index and README documentation map.
- Added [CONTRIBUTING.md](CONTRIBUTING.md), [SECURITY.md](SECURITY.md) and the
  model-card index [docs/models/README.md](docs/models/README.md).
- Documented the current performance boundary in README,
  [docs/BENCH.md](docs/BENCH.md), [docs/FAQ.md](docs/FAQ.md) and
  [docs/TROUBLESHOOTING.md](docs/TROUBLESHOOTING.md): ONNX Runtime CPU is the
  ceiling for the same ONNX `q8` graph, preprocessing, four modalities and 280
  image tokens, including the evaluated/rejected alternatives.
- Tests cover the new documentation, example scripts, mkdocs navigation,
  local Markdown links and packaging metadata.

### Packaging and release

- PyPI-ready metadata and description (absolute README links, MIT license,
  `py.typed`, pinned extras, `etk` console entry point).
- Pinned `tokenizers>=0.19,<1` in the `[onnx]` extra after the pre-release
  tokenizers 1.0.0 (API rework) broke the legacy `encode`/`token_to_id` path
  in clean-install CI; added explicit `[tool.ruff.lint]` selection so CI lint
  is stable across Ruff releases.
- Trusted Publishing release workflow (`release.yml`: build, TestPyPI, verify,
  PyPI, verify, GitHub Release) and updated CI (Python 3.12/3.13, lint, build
  and clean wheel install).
- Added [docs/RELEASE.md](docs/RELEASE.md) with exact build, verification,
  trusted-publisher and tagging steps.
- Published **0.1.0** to PyPI and TestPyPI on 2026-12-21 and verified clean
  installs from both indexes.

### Pending measurements

- `fp32` has not been downloaded/verified (first download stalled on
  `model.onnx_data` and was cancelled); parity vs `fp32` and Recall@k/MRR/nDCG
  task-quality ablations remain pending.
