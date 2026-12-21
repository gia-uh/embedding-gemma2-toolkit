# Contributing

embedding-gemma2-toolkit is a curated runtime, not a mirror of model hubs.
Changes that touch the model contract, preprocessing or an engine must bring
**real evidence**, not a promising README.

## Development setup

Python ≥ 3.12 is required. The repository convention is a local `.venv/`:

```bash
python3 -m venv --system-site-packages .venv
.venv/bin/python -m pip install -e ".[onnx,media,server]" \
  pytest httpx ruff "build>=1.2" "twine>=7.0"
.venv/bin/etk --version
```

Release builds need `twine>=7.0` because Hatchling emits
`Metadata-Version: 2.5` (PEP 639); older Twine releases reject that metadata.

`onnxruntime>=1.32` is required for the quantized graphs (`GatherBlockQuantized`
`bits` attribute); older runtimes fail to open them.

## Tests and lint

The fast suite must not download models, use the network or load real weights:

```bash
.venv/bin/pytest -q                       # fast suite
.venv/bin/pytest -q -m fuzz               # malformed REST corpus
.venv/bin/ruff check src tests bench examples
.venv/bin/etk --version
```

Integration tests are opt-in and use an already cached variant; they never
download:

```bash
.venv/bin/pytest -m integration -o addopts="" -s
```

`tests/test_docs.py` checks required documentation, index links, examples and
the mkdocs navigation. The examples themselves compile-check automatically; run
the full examples against a populated cache before a release:

```bash
python examples/quickstart.py
python examples/multimodal.py
python examples/classify.py
python examples/hybrid_views.py /tmp/etk-views
python examples/export_search.py
```

Docs are built with MkDocs Material (the `docs` dependency group in
`pyproject.toml`):

```bash
python -m pip install mkdocs-material
mkdocs build --strict
```

CI runs lint, the fast suite on Python 3.12 and 3.13, and a package job that
builds the wheel and installs it in a clean venv. The tag-triggered release
workflow publishes to TestPyPI, verifies, publishes to PyPI and creates the
GitHub release; see [RELEASE.md](docs/RELEASE.md) for the trusted-publisher
setup and tagging steps.

## Code rules

- Keep model-specific logic in the adapter (`adapters/embeddinggemma2.py`); the
  engine, CLI and REST call the core.
- The core is the superset. Do not add wire-specific concepts to it.
- The REST layer may only project core capabilities; if a standard needs
  something, add it to the core first.
- Keep universal raw embeddings as the default; task prefixes are opt-in text
  recipes and media are always raw.
- No silent truncation: mark `truncated`/`warnings` or fail in strict mode.
- Logs carry model/variant/modality counts and request id, never input text,
  media bytes or vectors.
- Threads default to `auto` (physical cores available, capped at 8); preserve
  explicit positive-integer overrides in library, CLI, server and config.
- Do not change **weights, quantization, preprocessing or model logic** without
  explicit authorization and updated parity/latency evidence. The current
  contract is the same pinned ONNX `q8` graph, four modalities (text, image,
  audio, video), 280 image soft tokens and shared 768d space.

## Model admission

A model enters `CATALOG` only when it has:

1. a clean commercial license;
2. a real public ONNX export;
3. an adapter contract implemented from that export;
4. a **pinned commit SHA** and SHA256 for every declared file;
5. measured parity against a named baseline;
6. CPU latency measured on a known machine;
7. a model card and reproducibility commands.

The current catalog contains one model family, `embeddinggemma-2`, with four
variants (`q8` default, `q4-a8`, `q4`, `fp32`). `fp32` is pinned but remains
pending verification/parity; do not claim measurements that were not recorded
in `bench/results/`.

## Bench evidence

Re-run the harness when a variant, adapter or engine changes:

```bash
.venv/bin/python bench/run.py \
  --variants q8,q4-a8,q4 --baseline fp32 \
  --suite bench/suites/embed_probes.jsonl --repeat 3 \
  --out bench/results/YYYY-MM-DD-cpu.json
```

Do not overwrite an old result with a different machine or thread count
silently; add a new dated file and record the environment. Latency is
post-warmup and is not the same metric as the historical table in the model
card. `bench/run.py` never downloads or touches the network.

The current performance boundary is documented in
[BENCH.md](docs/BENCH.md) and [FAQ.md](docs/FAQ.md): under the same ONNX `q8`
graph, preprocessing, four modalities and 280 image tokens, ONNX Runtime CPU is
the ceiling. ORT session options were exhausted, and OpenVINO, `accuracy_level=4`,
LiteRT-LM, CPU-Max/GGUF and requantization were evaluated and rejected for
parity, contract or model-change reasons. Do not re-run those rejected
experiments without new upstream evidence or an explicit decision to change
engine/quantization.

## Commits

Use a short imperative subject. Mention the layer (`core`, `engine`, `rest`,
`cli`, `docs`, `bench`) and whether catalog evidence changed.
