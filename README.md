# embedding-gemma2-toolkit

[![PyPI](https://img.shields.io/pypi/v/embedding-gemma2-toolkit.svg?style=flat-square)](https://pypi.org/project/embedding-gemma2-toolkit/)
[![CI](https://github.com/gia-uh/embedding-gemma2-toolkit/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/gia-uh/embedding-gemma2-toolkit/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg?style=flat-square)](https://github.com/gia-uh/embedding-gemma2-toolkit/blob/main/LICENSE)

Local-first Python toolkit for **EmbeddingGemma 2** on **ONNX Runtime CPU**:
one engine, four quantization variants of the same multimodal model, a typed
library, a CLI (`etk`) and an optional REST server (`/v1/embeddings` and
`/v1/embed`). Follows the architecture and conventions of
[`decision-toolkit`](https://github.com/gia-uh/decision-toolkit): curated catalog, owned model cache,
lazy ONNX sessions, thin CLI/REST projections over the same core.

- **One model family:** `embeddinggemma-2` (740M, Apache-2.0) from
  `onnx-community/embeddinggemma-2-ONNX`, pinned at revision
  `daa72c51243991dfcaf9f9137d2c573d8f7790c0`.
- **One shared multimodal space:** text/code, images, video frames and audio
  all produce one L2-normalized 768d vector; MRL truncation to 512/256/128 with
  re-normalization.
- **Universal mode by default:** `embed(...)` uses raw content with no task
  prefix: one vector, one index, useful for any later operation.
- **Task prefixes are opt-in recipes (text only):** `embed_query`,
  `embed_document`, `embed_text(task=...)`. Media never receive prefixes.
- **Hybrid views (v0.2):** a universal view for every source plus isolated
  optimized views (`search`, `clustering`, ...). Pure media vectors are shared
  across views; only text/mixed sources are re-embedded when adding a view.
- **Versioned exports, retrieval helpers and filters (v0.2)**, plus zero-shot
  classification by cosine similarity (not calibrated probabilities).

> **Status (2026-12-21):** `q8`, `q4-a8` and `q4` were downloaded, hash/session
> verified and tested on CPU with real weights (CLI, REST, integration test,
> bench). `fp32` was **not** verified: its first download stalled on
> `model.onnx_data` and was cancelled; parity vs `fp32` is still pending.
> `onnxruntime>=1.32` is required for the quantized graphs. See
> `docs/models/embeddinggemma-2.md` and `docs/BENCH.md`.

## Documentation map

| If you want to… | Read |
| --- | --- |
| Go from install to a first embedding | [Quickstart](https://github.com/gia-uh/embedding-gemma2-toolkit/blob/main/docs/QUICKSTART.md) |
| Run copyable library, CLI and REST examples | [Examples](https://github.com/gia-uh/embedding-gemma2-toolkit/blob/main/docs/EXAMPLES.md) |
| Understand the architecture and contracts | [Core](https://github.com/gia-uh/embedding-gemma2-toolkit/blob/main/docs/CORE.md) |
| Use the Python API in depth | [Library guide](https://github.com/gia-uh/embedding-gemma2-toolkit/blob/main/docs/LIBRARY.md) |
| Use the command line | [CLI](https://github.com/gia-uh/embedding-gemma2-toolkit/blob/main/docs/CLI.md) |
| Call the REST service | [REST](https://github.com/gia-uh/embedding-gemma2-toolkit/blob/main/docs/REST.md) |
| Download, inspect or choose a model | [Models](https://github.com/gia-uh/embedding-gemma2-toolkit/blob/main/docs/MODELS.md) · [Variants](https://github.com/gia-uh/embedding-gemma2-toolkit/blob/main/docs/VARIANTS.md) · [Model card](https://github.com/gia-uh/embedding-gemma2-toolkit/blob/main/docs/models/embeddinggemma-2.md) |
| Choose universal vs task recipes | [Recipes](https://github.com/gia-uh/embedding-gemma2-toolkit/blob/main/docs/RECIPES.md) |
| Keep universal and optimized views | [Hybrid views](https://github.com/gia-uh/embedding-gemma2-toolkit/blob/main/docs/HYBRID.md) |
| Export, update and search an index | [Export & retrieval](https://github.com/gia-uh/embedding-gemma2-toolkit/blob/main/docs/EXPORT.md) |
| Operate a server | [Operations](https://github.com/gia-uh/embedding-gemma2-toolkit/blob/main/docs/OPERATIONS.md) |
| Reproduce latency and parity | [Benchmarks](https://github.com/gia-uh/embedding-gemma2-toolkit/blob/main/docs/BENCH.md) |
| Fix a problem / check a term | [Troubleshooting](https://github.com/gia-uh/embedding-gemma2-toolkit/blob/main/docs/TROUBLESHOOTING.md) · [FAQ](https://github.com/gia-uh/embedding-gemma2-toolkit/blob/main/docs/FAQ.md) · [Glossary](https://github.com/gia-uh/embedding-gemma2-toolkit/blob/main/docs/GLOSSARY.md) |
| Build or publish a release | [Release](https://github.com/gia-uh/embedding-gemma2-toolkit/blob/main/docs/RELEASE.md) |
| Contribute or report a vulnerability | [Contributing](https://github.com/gia-uh/embedding-gemma2-toolkit/blob/main/CONTRIBUTING.md) · [Security](https://github.com/gia-uh/embedding-gemma2-toolkit/blob/main/SECURITY.md) |

## Install

Python ≥ 3.12. The package is published as `embedding-gemma2-toolkit` on
PyPI; the base package keeps dependencies small and runtime extras are
opt-in:

```bash
pip install embedding-gemma2-toolkit                # base: catalog, CLI and config (no inference runtime)
pip install "embedding-gemma2-toolkit[onnx]"        # ONNX Runtime, tokenizers, Pillow
pip install "embedding-gemma2-toolkit[onnx,media]"  # + soundfile (audio files) and av (video files)
pip install "embedding-gemma2-toolkit[onnx,server]" # + FastAPI/uvicorn for `etk serve`
```

From a source checkout, use the editable form:

```bash
pip install -e ".[onnx]"
pip install -e ".[onnx,media,server]"
```

There is no umbrella extra: combine the extras you need explicitly as shown
above.

Runtime extras:

| Extra | Packages | Needed for |
|---|---|---|
| `[onnx]` | `onnxruntime>=1.32`, `tokenizers>=0.19,<1`, `Pillow` | Core inference and text/image preprocessing |
| `[media]` | `soundfile`, `av` | Decoding audio/video files or bytes |
| `[server]` | `fastapi`, `uvicorn`, `python-multipart` | REST server |
| `[tracing]` | `opentelemetry-api` | Optional spans |

No `torch` or `transformers` is required at runtime: the `embeddinggemma2`
adapter includes a self-contained preprocessor ported from the upstream
Gemma 4 / EmbeddingGemma 2 processor contract (Apache-2.0). The numpy array
interfaces accept `PIL` images, mono 16 kHz `float32` audio and frame lists.

## Quick start (library)

```python
from embedding_toolkit import EmbeddingModel

# Download once (the only network command):
#   etk models download embeddinggemma-2 --variant q8

with EmbeddingModel("embeddinggemma-2", variant="q8") as model:
    # Universal default: raw content, no task choice, one index for anything.
    u = model.embed("Charged particles excite gases in the upper atmosphere.")
    q = model.embed("What causes the northern lights?")

    # Optional optimized search recipe (asymmetric query/document formats):
    d = model.embed_document(
        "Charged particles from the Sun excite gases in the upper atmosphere.",
        title="Aurora",
        task="search",
    )
    query = model.embed_query("What causes the northern lights?", task="search")
    print(query.vector @ d.vector)

    # Media and mixed inputs (media are always raw; prefixes only touch text):
    # img = model.embed_image("photo.jpg")
    # aud = model.embed_audio("memo.wav")          # decoded to 16 kHz mono
    # vid = model.embed_video("clip.mp4")          # sampled at 1 fps, max 32 frames
    # post = model.embed_mixed("post <|image|>", images=["photo.jpg"])
```

Results are `EmbeddingResult` objects with `vector` (`np.float32`, L2 norm 1),
`modality`, `task`, `role`, `dimensions`, `usage`, `latency_ms`, `truncated`,
`warnings`, `model`, `variant`, `adapter`, `request_id` and `to_dict()`.
`model.classify(content, labels)` ranks labels by cosine similarity (not
calibrated probabilities).

### Task recipes

`universal` (None) is the default. Task prefixes only apply to text; media are
always raw. Asymmetric tasks need `role="query"` or `role="document"`; symmetric
tasks use the same prefix on every text.

| Task | Query | Document / symmetric |
|---|---|---|
| `search` | `task: search result \| query: {text}` | `title: {title or none} \| text: {text}` |
| `qa` | `task: question answering \| query: {text}` | `title: ... \| text: {text}` |
| `fact_check` | `task: fact checking \| query: {text}` | `title: ... \| text: {text}` |
| `code` | `task: code retrieval \| query: {text}` | `title: {file or none} \| text: {code}` |
| `classification` | `task: classification \| query: {text}` (same both sides) | |
| `clustering` | `task: clustering \| query: {text}` (same both sides) | |
| `similarity` | `task: sentence similarity \| query: {text}` (same both sides) | |

Omitting a prefix still works but the model card states it reduces precision;
no public number for the delta is available. Measure on your own labelled
corpus before adding optimized views.

## CLI (`etk`)

```bash
etk models list --json
etk models variants embeddinggemma-2
etk models download embeddinggemma-2 --variant q8 --dry-run   # plan only
etk models download embeddinggemma-2 --variant q8             # network
etk models use embeddinggemma-2 --variant q8
etk models verify --all --json                                 # exit 3 on failure

etk embed --text "¿Qué causa las auroras?" --json
etk embed --text "consulta" --task search --role query --dimensions 256 --json
etk embed --text "documento" --title "Doc" --task search --role document --json
etk embed --image photo.jpg --json
etk embed --text "post <|image|>" --image photo.jpg --json
etk embed --input-jsonl in.jsonl --output-jsonl out.jsonl

etk classify --text "Se me cobró dos veces" --labels factura,soporte --json
etk export --input ./corpus --output index.jsonl --task universal
etk search --index index.jsonl --query "auroras" --top-k 5 --json

etk views list --root ./store
etk views ingest --root ./store --id doc1 --text "hola mundo" --title Doc
etk views add-view --root ./store search --task search
etk views query --root ./store search --text "hola" --top-k 5

etk serve --model embeddinggemma-2 --variant q8 --warmup
etk config list|get|set
etk doctor --json
```

Global options: `--home DIR`, `--json`, `-q/-v`, `--log-level`,
`--log-format text|json`. Exit codes: `0` success, `1` runtime/model failure,
`2` usage/invalid input, `3` verification failure. Only `etk models download`
uses the network; the cache is `~/.local/share/embedding-toolkit/` with one
directory per variant (`models/embeddinggemma-2@q8/`, ...).

## REST server

Needs `[server]`. `etk serve` exposes:

* `POST /v1/embeddings` — OpenAI-compatible. `model` accepts
  `embeddinggemma-2@<variant>`; `input` is a string or list of strings;
  `dimensions` and `encoding_format` (`float`/`base64`) supported. The standard
  body has no `task`/`role`, so the server uses `--default-task` (symmetric
  `similarity` by default) on every call: indexing and querying through this
  endpoint never mix asymmetric formats. Use `/v1/embed` for RAG task recipes.
* `POST /v1/embed` — native contract: JSON (media as base64/data URLs) or
  multipart (`images`, `audio`, `video` files) with `task`, `role`, `title`,
  `dimensions`, `encoding_format`.
* `GET /v1/embedding-models`, `GET /v1/models`, `GET /v1/models/{id}`,
  `GET /v1/info`, `GET /health`, `GET /ready`, `GET /metrics`.
* Optional `--api-key` (Bearer), CORS, per-key rate limit (`429` +
  `Retry-After`), bounded concurrency (`503 server_busy`), request body limit
  (`413`), `x-request-id`, Prometheus metrics and optional OTel tracing.

```bash
curl -s http://127.0.0.1:8000/v1/embeddings \
  -H 'Content-Type: application/json' \
  -d '{"model":"embeddinggemma-2@q8","input":"hola","dimensions":256}'

curl -s http://127.0.0.1:8000/v1/embed \
  -H 'Content-Type: application/json' \
  -d '{"model":"embeddinggemma-2@q8","text":"consulta","task":"search","role":"query"}'
```

## Hybrid views (universal + optimized)

`ViewStore` persists sources (`sources.jsonl` + media) and independent
collections under `views/<name>/{manifest.json, ids.json, vectors.npy}`:

```python
from embedding_toolkit import EmbeddingModel, ViewStore

model = EmbeddingModel("embeddinggemma-2", variant="q8")
store = ViewStore("./store", model)
store.ingest("doc1", text="hola mundo", title="Doc")
store.ingest("img1", images=["photo.jpg"])
store.add_view("search", task="search")      # re-embeds text/mixed only
store.query("universal", text="hola")
store.query("search", text="hola")           # query formatted with search recipe
```

Each view has its own manifest, ids and vectors; vectors from different views
are never mixed in one query. Pure-media sources share the same vector across
views (no text prefix). A view stores native 768d vectors, so
`set_dimensions(view, 256)` changes the effective MRL dimension without
re-embedding.

## CPU threads and performance boundary (current proposal)

`threads="auto"` is the default everywhere: the engine uses one thread per
physical core available to the process, capped at 8. Override it per model
(`EmbeddingModel(..., threads=4)`), per CLI call (`--threads 4|auto`), server
(`etk serve --threads ...`) or persistently in config
(`etk config set threads auto|N`).

The current constraints are explicit: **same ONNX `q8` graph, same
preprocessing, four modalities and 280 image tokens**. Under those rules, ONNX
Runtime CPU is the ceiling:

- Clean runs on the audit machine (varies with host load): text ~70 ms,
  audio ~0.3 s, image ~3.5 s. The bottleneck is ORT's 8-bit `MatMulNBits` kernel
  (plus `MultiHeadAttention`).
- Portable ORT session options gave no improvement over the defaults.
- `accuracy_level=4` gave only 1.12× and changed vectors (final cosine
  0.99933), so it was not applied.
- OpenVINO on the same ONNX was faster on vision (~1.48×) but broke text parity
  (cosine 0.811), so it was rejected.
- LiteRT-LM trims the contract (140 image tokens max, no video in its embedding
  engine, audio only in the 740M), CPU-Max/GGUF is not a general library and
  targets AVX-VNNI, and requantization/QDQ creates a different model (different
  weights/scales/vectors), so all were rejected.

Details, numbers and the rejected-experiment log are in
[docs/BENCH.md](https://github.com/gia-uh/embedding-gemma2-toolkit/blob/main/docs/BENCH.md#threads-and-cpu-performance-boundary) and
[docs/FAQ.md](https://github.com/gia-uh/embedding-gemma2-toolkit/blob/main/docs/FAQ.md). The default and the pinned `q8` artifacts remain
unchanged until a future ONNX Runtime kernel or an explicit engine/quantization
decision changes them.

## Export, retrieval and filters (v0.2)

`export_corpus(model, corpus_dir, "index.jsonl", ExportConfig(...))` scans a
directory (text/code chunks, images, audio segments, video clips) and writes a
versioned header+records file (JSONL or pickle). The `EmbeddingSpace` manifest
records model, variant, dimensions, normalization, task/role recipe and
media/chunking preprocessing. Incremental exports reuse records for unchanged
files; incompatible spaces are refused with `SchemaMismatchError`.
`EmbeddingIndex.from_export(...)` provides cosine search with modality,
filters, and similarity-drop; `filters.field(...)` builds JSON-serializable
predicates; `fuse_rrf` fuses multiple rankings.

## Catalog variants

Model weights size excludes the ~32 MB tokenizer/companions. All files and
SHA256 hashes are pinned to revision `daa72c51...`.

| Variant | Text | Vision | Audio | Weights | Role |
|---|---|---|---|---:|---|
| `q8` ★ | `model_quantized` | `vision_encoder_quantized` | `audio_encoder_quantized` | 849.9 MB | default |
| `q4-a8` | `model_q4` | `vision_encoder_q4` | `audio_encoder_quantized` | 623.9 MB | edge, audio kept 8-bit |
| `q4` | `model_q4` | `vision_encoder_q4` | `audio_encoder_q4` | 473.0 MB | edge minimum |
| `fp32` | `model` | `vision_encoder` | `audio_encoder` | 2928.7 MB | quality baseline |

`fp16` and `q4f16` exist upstream but target GPU/WebGPU and are deliberately
not catalogued for CPU until measured. Audio is the most sensitive modality to
4-bit quantization; `q4-a8` keeps the audio encoder at q8. See
`docs/VARIANTS.md` and `docs/models/embeddinggemma-2.md`.

## Repository layout

```text
src/embedding_toolkit/
  errors.py config.py catalog.py prefixes.py schema.py results.py
  models.py embedding_model.py registry.py
  engine/__init__.py                     # OnnxEngine (CPUExecutionProvider)
  adapters/base.py processor.py media.py embeddinggemma2.py
  server.py cli.py limits.py metrics.py observability.py tracing.py
  formats.py exporter.py retrieval.py filters.py views.py   # v0.2
bench/     run.py  load.py  suites/  results/
tests/     unit + REST + CLI + fuzz tests (integration opt-in)
docs/      guides, examples guide and model card
examples/  quickstart.py  multimodal.py  classify.py
           hybrid_views.py  export_search.py
```

## Tests and development

```bash
pip install -e ".[onnx,media,server]" pytest httpx ruff
pytest                        # fast suite; no model download, no network
pytest -m integration         # opt-in; needs a downloaded variant in the cache
ruff check src tests bench examples
```

The fast suite uses deterministic in-process adapters and covers catalog and
hash pinning, prefix contract, processor geometry/mel/SSCP math, adapter feed
shapes, truncation/MRL, CLI, REST contracts, auth/rate/body limits, hybrid
views, exports/incremental export, retrieval/filters, malformed REST inputs and
documentation/example checks. Real-model parity/latency is measured by
`bench/run.py` once a variant is downloaded; current results are in
`bench/results/` and [docs/BENCH.md](https://github.com/gia-uh/embedding-gemma2-toolkit/blob/main/docs/BENCH.md).

See [CONTRIBUTING.md](https://github.com/gia-uh/embedding-gemma2-toolkit/blob/main/CONTRIBUTING.md) for the development workflow, code and
model-admission rules, and [SECURITY.md](https://github.com/gia-uh/embedding-gemma2-toolkit/blob/main/SECURITY.md) for the security model.
Runnable examples live in the `examples/` directory and are documented in
[docs/EXAMPLES.md](https://github.com/gia-uh/embedding-gemma2-toolkit/blob/main/docs/EXAMPLES.md).

## License

The toolkit code is licensed under the **MIT License** (see [`LICENSE`](https://github.com/gia-uh/embedding-gemma2-toolkit/blob/main/LICENSE)).
EmbeddingGemma 2 and its ONNX conversion are Apache-2.0; preprocessing math
follows HuggingFace Transformers (Apache-2.0). See
[`THIRD_PARTY_NOTICES.md`](https://github.com/gia-uh/embedding-gemma2-toolkit/blob/main/THIRD_PARTY_NOTICES.md).

---

Co-developed by [GIA-UH](https://github.com/gia-uh) and
[Syalia S.R.L.](https://github.com/syalia-srl).
