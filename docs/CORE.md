# Core architecture

```
CLI (etk) ──┐
REST (server) ┼──> EmbeddingModel ──> Adapter (embeddinggemma2) ──> OnnxEngine
Library ────┘        │                     │                          │
                     │                     ├─ LocalProcessor         ├─ text session
                     │                     ├─ media decoders         ├─ vision session
                     │                     └─ prefixes               └─ audio session
                     ├─ catalog (one model, four variants)
                     ├─ ModelStore (models/<id>@<variant>/)
                     └─ results / errors / observability
```

## Engine (`embedding_toolkit.engine`)

`OnnxEngine` owns files by role and opens `onnxruntime.InferenceSession`
lazily with `CPUExecutionProvider`, `intra_op_num_threads=threads` and
`inter_op_num_threads=1`. `threads` defaults to `auto` (physical cores
available to the process, capped at 8); pass a positive integer to override it.
A text-only request opens only the `text` session;
images/video frames open `vision`; audio opens `audio`. `close()` drops all
sessions.

## Adapter (`embeddinggemma2`)

The only model-specific module. It knows:

1. **Prefixes** for text only (`prefixes.format_text`).
2. **Placeholders**: `<|image|>`, `<|video|>`, `<|audio|>` expand to
   `<|image> ... <image|>`, per-frame `<|image> <|video|>×N <image|>`, and
   `<|audio> ... <audio|>` blocks.
3. **Feature flow**:
   - vision graph: `pixel_values` `[N, max_patches, 768]` +
     `pixel_position_ids` `[N, max_patches, 2]` → `image_features` `[rows, 512]`
   - audio graph: `input_features` `[B, T, 128]` + `input_features_mask`
     `[B, T]` → `audio_features` `[rows, 512]`
   - text graph: `input_ids`, `attention_mask`, `image_features`,
     `video_features`, `audio_features` → `sentence_embedding` `[1, 768]`
4. **MRL**: slice `[:dim]` and always L2 re-normalize (768/512/256/128).
5. **Accounting**: exact text token count from the tokenized sequence, media
   placeholder counts for image/video/audio, truncation flag/warnings when the
   8,192-token shared context overflows.

Input contracts: PIL image / path / bytes / HWC array; mono 16 kHz `float32`
waveform (or path/bytes decoded via `soundfile` with linear resampling); video
as frame list, 4-D array, dict with `frames`, or path/bytes decoded via `av`
(1 fps, uniform cap at 32 frames; exporter caps total frames). Images: RGB,
aspect-preserving BICUBIC resize to the soft-token budget (280 default for
images, 140 for video frames; supported budgets 70/140/280/560/1120), 16×16
patches, 3×3 pooling grid (patch budget = soft tokens × 9), padded with zero
pixels and `-1` position ids.

## Model and cache

`catalog.py` is data-only: one `CatalogModel` (`embeddinggemma-2`) with four
`Variant` entries pinned to a single revision and SHA256 for every file
(including external `.onnx_data`). `ModelStore` resolves identifiers, aliases
(`id@variant`), cached imports and local paths, downloads atomically, verifies
hashes/sessions, and persists the active model/variant in `config.json`.
Precedence: explicit call argument > persisted `models use` > catalog default
(`q8`).

## Error hierarchy

All intentional failures derive from `EmbeddingToolkitError` with a stable
snake_case `code`: `model_not_found`, `model_not_downloaded`,
`adapter_not_available`, `adapter_not_implemented`, `invalid_request`,
`invalid_dimensions`, `media_decode_error`, `unsupported_capability`,
`truncated_input`, `adapter_error`, `backend_failure`, `schema_mismatch`,
`verification_failed`, `server_busy`. CLI maps them to exit codes and REST to
HTTP statuses in one place.
