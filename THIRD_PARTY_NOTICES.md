# Third-party notices

`embedding-gemma2-toolkit` is released under the MIT License (`LICENSE`). It
interoperates with and ports contracts from the following third-party works:

## EmbeddingGemma 2 (model weights and model card)

- **Source:** Google DeepMind, `google/embeddinggemma-2` and
  `onnx-community/embeddinggemma-2-ONNX` (revision
  `daa72c51243991dfcaf9f9137d2c573d8f7790c0`).
- **License:** Apache License 2.0 (the upstream ONNX repository declares
  `license: apache-2.0`; the model card references Apache-2.0 / Gemma 4 terms).
- **Use:** weights are downloaded separately by the user through
  `etk models download`; they are not bundled in this repository. Deployers
  must also follow Google's Gemma Prohibited Use Policy where applicable.
- **Paper:** “EmbeddingGemma 2: Unified and Efficient Multimodal
  Representations”, arXiv:2610.37364v2.

## Preprocessing contract (ported algorithms)

- **HuggingFace Transformers** (`transformers` models `gemma4` and
  `embedding_gemma2`: image patchification, video frame sampling, Gemma 4 audio
  feature extraction, placeholder expansion rules).
- **License:** Apache License 2.0, Copyright 2026 the HuggingFace Team.
- **Use:** `src/embedding_toolkit/adapters/processor.py` reimplements the
  NumPy/Pillow/tokenizers path needed for the three ONNX graphs; no
  Transformers source files are vendored.

## Runtime dependencies (installed separately by pip)

| Package | License | Role |
|---|---|---|
| `onnxruntime` | MIT | CPU inference runtime |
| `tokenizers` | Apache-2.0 | Tokenizer loading (`tokenizer.json`) |
| `Pillow` | MIT-CMU | Image decoding/preprocessing |
| `numpy` | BSD-3-Clause | Arrays and math |
| `huggingface_hub` | Apache-2.0 | Downloading pinned files (`models download` only) |
| `PyYAML` | MIT | CLI labels-file parsing |
| `soundfile` | BSD-3-Clause | Optional audio file decoding |
| `av` (PyAV) | BSD-3-Clause | Optional video file decoding |
| `fastapi` | MIT | Optional REST server |
| `uvicorn` | BSD-3-Clause | Optional ASGI server |
| `python-multipart` | Apache-2.0 | Optional multipart parsing |
| `opentelemetry-api` | Apache-2.0 | Optional tracing |

## Architecture inspiration

The toolkit structure (catalog, owned model cache, lazy ONNX engine, thin
CLI/REST) follows `decision-toolkit` by the same authors (MIT).
