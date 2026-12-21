# Installation

## Requirements

- Python ≥ 3.12.
- **`onnxruntime>=1.32`** is required for the quantized graphs: older runtimes
  (tested: 1.22.1) reject `com.microsoft.GatherBlockQuantized` with
  `Unrecognized attribute: bits`. Upgrade `onnxruntime` in the active
  environment and re-run `etk models verify`.
- The ONNX model variant you want to use, stored in the toolkit cache.

## Extras

| Extra | Packages | Purpose |
|---|---|---|
| base | `huggingface_hub`, `numpy`, `PyYAML` | catalog, cache, manifests, filters, CLI/config |
| `[onnx]` | `onnxruntime>=1.32`, `tokenizers>=0.19,<1`, `Pillow` | inference, tokenizer, image preprocessing |
| `[media]` | `soundfile`, `av` | decoding audio/video files or bytes |
| `[server]` | `fastapi`, `uvicorn[standard]`, `python-multipart` | REST server |
| `[tracing]` | `opentelemetry-api` | optional OTel spans |

## From PyPI

```bash
pip install embedding-gemma2-toolkit                 # base
pip install "embedding-gemma2-toolkit[onnx]"         # inference + text/image preprocessing
pip install "embedding-gemma2-toolkit[onnx,media]"   # + audio/video decoding
pip install "embedding-gemma2-toolkit[onnx,server]"  # + REST server
```

## From a source checkout

On Debian/Ubuntu Python is often marked externally managed (PEP 668); create a
local virtualenv (the repository convention is `.venv/`):

```bash
python3 -m venv --system-site-packages .venv
.venv/bin/python -m pip install -e ".[onnx,media,server]"
.venv/bin/etk --version
```

```bash
pip install -e ".[onnx]"
pip install -e ".[onnx,media]"
pip install -e ".[onnx,server]"
```

No PyTorch and no Transformers are needed: the adapter implements tokenizer
loading (`tokenizers>=0.19,<1`; 1.0.0 is a pre-release API rework that removed
the legacy `encode`/`token_to_id` methods) and the preprocessing contract (aspect-preserving image
resize, patchification with 2D position ids, video frame sampling, Gemma 4
log-mel audio features, SSCP token arithmetic and placeholder expansion) in
NumPy/Pillow.

## Cache and configuration

There are **no environment variables**. The default home is
`~/.local/share/embedding-toolkit/`; override with `home=` or `etk --home`:

```text
~/.local/share/embedding-toolkit/
  config.json                          # cache_dir, current, current_variant, device, threads
  models/
    embeddinggemma-2@q8/
      model.json                       # identifier, variant, repo, revision, role -> file map, SHA256
      onnx/model_quantized.onnx (+ .onnx_data)
      onnx/vision_encoder_quantized.onnx (+ .onnx_data)
      onnx/audio_encoder_quantized.onnx (+ .onnx_data)
      tokenizer.json  tokenizer_config.json  config.json
      processor_config.json  preprocessor_config.json  config_sentence_transformers.json
    embeddinggemma-2@q4-a8/
    embeddinggemma-2@q4/
    embeddinggemma-2@fp32/
```

The HuggingFace global cache (`~/.cache/huggingface`) is not used by this
toolkit. Downloads happen into a temporary sibling directory and are renamed
atomically after SHA256 verification; a failed download leaves no cache entry.

`config.json` stores `threads` as `"auto"` by default (physical cores available
to the process, capped at 8). Change it with `etk config set threads auto|N`,
override per call with `etk embed --threads N|auto`, or pass `threads=` to
`EmbeddingModel`. See [BENCH.md](BENCH.md#threads-and-cpu-performance-boundary)
for the measured CPU performance boundary.
