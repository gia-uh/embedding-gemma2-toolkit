# embedding-gemma2-toolkit

**Local-first multimodal embeddings on CPU**: **EmbeddingGemma 2** (740M) on
ONNX Runtime, one engine, four quantization variants, text/code, images, audio,
video and mixed inputs in a shared 768d space. Three surfaces over the same
core: library, CLI (`etk`) and REST server.

Co-developed by [GIA-UH](https://github.com/gia-uh) and
[Syalia S.R.L.](https://github.com/syalia-srl).

[Quickstart](QUICKSTART.md){ .md-button .md-button--primary }
[Installation](INSTALLATION.md){ .md-button }

[![PyPI](https://img.shields.io/pypi/v/embedding-gemma2-toolkit.svg)](https://pypi.org/project/embedding-gemma2-toolkit/)
[![CI](https://github.com/gia-uh/embedding-gemma2-toolkit/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/gia-uh/embedding-gemma2-toolkit/actions/workflows/ci.yml)
[![Python](https://img.shields.io/badge/python-3.12%2B-blue.svg)](https://github.com/gia-uh/embedding-gemma2-toolkit)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](https://github.com/gia-uh/embedding-gemma2-toolkit/blob/main/LICENSE)

## What it is

- A **library** that turns text, code, images, audio, video or mixed inputs into
  L2-normalized vectors in one shared space.
- A **CLI** (`etk`) for embeddings, zero-shot classification, corpus export,
  search, hybrid views and model-cache management.
- An optional **REST server** with OpenAI-compatible `/v1/embeddings` and a
  native multimodal `/v1/embed` contract.
- A **curated catalog** of one pinned model family with selectable
  quantizations (variants): `q8` (default), `q4-a8`, `q4` and `fp32`.
- A **local-first** toolkit: only `etk models download` uses the network;
  inference runs in process on CPU with no PyTorch or Transformers dependency.

## What it is not

- It is **not a generative LLM** or a chat server; it returns embeddings and
  cosine-similarity rankings.
- It is **not a vector database**: exports and views are portable file formats
  and helpers, not a hosted search service.
- It is **not a calibrated classifier**: zero-shot classification scores are
  cosine similarities, not probabilities.
- It does **not** download models implicitly or change weights behind your
  back; catalog variants are pinned by revision and SHA256.
- It does **not** mix incompatible spaces: model, variant, dimensions, recipe
  and preprocessing changes require a new index/store.

## Highlights

- **One ONNX engine** (`OnnxEngine`, `CPUExecutionProvider`) with three graph
  sessions (text, vision, audio) opened lazily.
- **Universal by default**: raw content, no task prefix, one index useful for
  any later operation. Task prefixes (`search`, `qa`, `fact_check`, `code`,
  `classification`, `clustering`, `similarity`) are opt-in text-only recipes;
  media are always raw.
- **Full multimodal contract**: text/code, image (280 soft tokens by default),
  video (1 fps, 140 tokens/frame, max 32 frames/call), audio (16 kHz mono,
  25 tokens/s) and interleaved mixtures, with MRL truncation to 512/256/128.
- **Hybrid views**: a universal view for every source plus isolated optimized
  views; pure media vectors are shared without re-embedding.
- **Versioned exports and retrieval**: incremental `embedding-export` v1 files,
  cosine search, metadata filters and RRF fusion.
- **CPU threads `auto` by default**: physical cores available to the process,
  capped at 8; explicit `--threads N`/`threads=N` overrides remain.

## Install

```bash
pip install embedding-gemma2-toolkit                 # base: catalog, CLI, config
pip install "embedding-gemma2-toolkit[onnx]"         # inference, tokenizer, image preprocessing
pip install "embedding-gemma2-toolkit[onnx,media]"   # + soundfile (audio) and av (video)
pip install "embedding-gemma2-toolkit[onnx,server]"  # + FastAPI/uvicorn REST server
```

Python ≥ 3.12 and `onnxruntime>=1.32` are required for the quantized graphs.
See [Installation](INSTALLATION.md) for source checkouts, offline machines,
extras and the cache layout.

## 30-second example

```bash
etk models download embeddinggemma-2 --variant q8
etk embed --text "¿Qué causa las auroras?" --json
```

```python
from embedding_toolkit import EmbeddingModel

with EmbeddingModel("embeddinggemma-2", variant="q8") as model:
    universal = model.embed("Charged particles excite gases in the upper atmosphere.")
    query = model.embed_query("What causes the northern lights?", task="search")
    doc = model.embed_document(
        "Charged particles from the Sun excite gases in the upper atmosphere.",
        title="Aurora",
        task="search",
    )
    print(universal.vector.shape, query.vector.shape)
    print(float(query.vector @ doc.vector))
```

More runnable snippets, including media, hybrid views, exports, CLI and REST,
are in [Examples](EXAMPLES.md).

## CPU threads and performance boundary

The default `threads="auto"` uses the physical cores available to the process,
capped at 8 (`etk config set threads auto|N`, `--threads N|auto`). On the audit
machine, clean runs are ~70 ms text, ~0.3 s audio and ~3.5 s image (varies with
host load). Under the current rules — same ONNX `q8` graph, same preprocessing,
four modalities and 280 image tokens — ONNX Runtime CPU is the ceiling: its
portable session options gave no gain, and alternative engines or
requantization either break text parity, trim modalities/tokens or change the
model. Details and rejected experiments are in
[Benchmarks](BENCH.md#threads-and-cpu-performance-boundary) and
[FAQ](FAQ.md).

## Documentation map

| If you want to… | Read |
| --- | --- |
| Go from install to a first embedding | [Quickstart](QUICKSTART.md) |
| Install, verify or work offline | [Installation](INSTALLATION.md) |
| Run copyable library/CLI/REST examples | [Examples](EXAMPLES.md) |
| Understand the architecture and contracts | [Core](CORE.md) |
| Use the Python API in depth | [Library guide](LIBRARY.md) |
| Use the command line | [CLI](CLI.md) |
| Call the REST service | [REST](REST.md) |
| Download, inspect or choose a model | [Models and the cache](MODELS.md) |
| Compare every catalogued variant | [Variants and quantization](VARIANTS.md) |
| Read the model card | [EmbeddingGemma 2](models/embeddinggemma-2.md) |
| Choose universal vs task recipes | [Recipes](RECIPES.md) |
| Keep universal and optimized views | [Hybrid views](HYBRID.md) |
| Export, update and search an index | [Export & retrieval](EXPORT.md) |
| Operate a server | [Operations](OPERATIONS.md) |
| Reproduce latency and parity | [Benchmarks](BENCH.md) |
| Fix a problem | [Troubleshooting](TROUBLESHOOTING.md) |
| Check a concept or term | [FAQ](FAQ.md) · [Glossary](GLOSSARY.md) |
| Build or publish a release | [Release](RELEASE.md) |
| Contribute or report a vulnerability | [CONTRIBUTING](https://github.com/gia-uh/embedding-gemma2-toolkit/blob/main/CONTRIBUTING.md) · [SECURITY](https://github.com/gia-uh/embedding-gemma2-toolkit/blob/main/SECURITY.md) |

## Status

The current release line is **0.1.x**. `q8`, `q4-a8` and `q4` were downloaded,
hash/session verified and tested on CPU with real weights (CLI, REST,
integration test, bench). `fp32` was not verified: its download stalled and was
cancelled; parity vs `fp32` is pending. See
[the model card](models/embeddinggemma-2.md) and [Benchmarks](BENCH.md).

## License

The toolkit is MIT licensed. EmbeddingGemma 2 and its ONNX conversion are
Apache-2.0; preprocessing math follows HuggingFace Transformers (Apache-2.0).
See [THIRD_PARTY_NOTICES](https://github.com/gia-uh/embedding-gemma2-toolkit/blob/main/THIRD_PARTY_NOTICES.md).
