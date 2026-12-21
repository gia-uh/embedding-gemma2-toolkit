# Troubleshooting

## `model_not_downloaded: 'embeddinggemma-2' is not downloaded yet`

Run `etk models download embeddinggemma-2 --variant q8` (the only network
command), or `etk models import` a local ONNX directory. Check disk space first:
weights are 473 MB–2.9 GB plus ~32 MB companion files.

## `onnxruntime` / `tokenizers` / `Pillow` import errors

Install the runtime extra: `pip install -e ".[onnx]"`. Audio/video file
decoding additionally needs `.[media]` (`soundfile`, `av`); the REST server
needs `.[server]`.

## `AttributeError: 'tokenizers.Tokenizer' object has no attribute 'token_to_id'` or missing `encode`

`tokenizers` 1.0.0 is a pre-release API rework that removed the legacy
`encode`/`token_to_id` pipeline; the `[onnx]` extra pins `tokenizers>=0.19,<1`
for now. Reinstall with `pip install "tokenizers>=0.19,<1"` (or upgrade the
toolkit package) so the pinned `<1` constraint is applied.

## `INVALID_GRAPH ... GatherBlockQuantized ... Unrecognized attribute: bits`

The quantized EmbeddingGemma 2 graphs need `onnxruntime>=1.32`. Upgrade the
runtime in the active environment (`pip install -U "onnxruntime>=1.32"`) and
run `etk models verify embeddinggemma-2 --variant q8` again.

## `media_decode_error`

Audio files are decoded to mono and resampled to 16 kHz with `soundfile`; video
needs `av` and at least one video stream. Check the path/permissions, or pass
decoded arrays (`float32` waveform, PIL frames) directly.

`value contains N <|image|> marker(s) but M image item(s) were provided`:
for mixed inputs each placeholder in `text` must have exactly one matching
media item, in order (`<|image|>`, `<|video|>`, `<|audio|>`). Plain text
passed to `embed_text` or exported from a text file is also validated, so
literal placeholder tokens in code/markdown require the matching media or must
be kept out of that input/corpus.

## `truncated_input` (strict mode)

The shared 8,192-token context was exceeded (text + image 280/image + video
140/frame + audio 25/s). Reduce input size, split audio into segments or video
into clips, or use non-strict mode (returns `truncated=True` and warnings).

## `invalid_dimensions`

Only `768`, `512`, `256`, `128` are valid (MRL). After truncation the vector is
re-normalized automatically.

## `invalid_request: task 'search' is asymmetric; pass role='query' or role='document'`

Use `embed_query` / `embed_document` or pass `role=`. Symmetric tasks accept
`role=None`. `universal`/`none` means no prefix.

## `schema_mismatch`

- An export or view store was created with a different model/variant/task/
  dimensions/media preprocessing and cannot be mixed. Use a new path or
  rebuild (`incremental=False` for exports; new view task for views).
- A query vector length differs from the index's `space.dimensions`; embed the
  query with the same dimensions (the CLI `search` command does this
  automatically from the manifest).

## `verification_failed` / `etk models verify` exit 3

A pinned file is missing or its SHA256 differs from the catalog, or an ONNX
session cannot open. Delete the variant directory (`etk models delete` after
switching away from it) and re-download; never hand-edit cached weights.

## REST 401 / 429 / 503 / 413

- 401: missing/wrong `Authorization: Bearer <api-key>`; `/health`, `/ready`,
  `/metrics`, docs are public.
- 429: rate limit; wait `Retry-After` seconds or raise `--rate-limit`.
- 503 `server_busy`: concurrency gate full; retry or raise `--max-concurrent`.
- 413: request body exceeds `--max-body-mb`.
- OpenAI `/v1/embeddings` rejects `task`/`role`: use `/v1/embed`.

## CPU is slow / memory high

`q8` default is the recommended balance; `q4` is smaller but quality-sensitive
(especially audio). `threads="auto"` is the default (physical cores available,
capped at 8); reduce `--threads` only if sharing a machine, or set e.g.
`etk config set threads 4`. Keep video clips short (max 32 frames per call,
1 fps default) and audio segments modest.

Measured on 2026-12-21 (clean runs vary with host load): text ~70 ms,
audio ~0.3 s, image ~3.5 s. The bottleneck is ONNX Runtime's 8-bit
`MatMulNBits` kernel; portable ORT options gave no gain and alternative
engines/requantization were rejected under the current contract. See
[BENCH.md](BENCH.md#threads-and-cpu-performance-boundary).
