# Library guide

## Lifecycle

```python
from embedding_toolkit import EmbeddingModel

model = EmbeddingModel("embeddinggemma-2", variant="q8", dimensions=768, threads="auto")
# Nothing is loaded until the first embed/warmup/count_tokens call.
model.warmup()           # loads adapter/processor and opens all three sessions
model.close()            # idempotent; releases sessions
```

Constructor options: `adapter=` (name or ready-made adapter), `adapter_options=`,
`variant=`, `files=` (custom local role map), `home=`, `threads=` (`"auto"` by
default, or a positive integer), `strict=`,
`dimensions=`. `EmbeddingModel.from_onnx(path, adapter="embeddinggemma2",
files={...})` opens a custom local variant.

## Universal API (default: no prefix)

| Method | Input | Notes |
|---|---|---|
| `embed(content)` | str / PIL image / dict | Dict keys: `text`, `title`, `images`, `audio`, `video`/`videos`, optional `task`/`role` |
| `embed_text(text)` | str | Raw text when `task=None` |
| `embed_image(image)` / `embed_audio(audio)` / `embed_video(video)` | media | Always raw |
| `embed_mixed(text=None, images=..., audio=..., video=...)` | text with `<|image|>`/`<|video|>`/`<|audio|>` markers + media | Media raw; optional task prefix applies to the text part only |
| `embed_texts(texts)` | iterable[str] | Sequential batch, model loaded once |
| `count_tokens(text)` | str | Content tokens from the tokenizer |

All accept `dimensions=`, `strict=`, `request_id=` (except `count_tokens`).

## Optimized recipes (opt-in)

```python
q = model.embed_query("¿Qué causa las auroras?", task="search")
d = model.embed_document("Partículas cargadas del Sol...", title="Auroras", task="search")
c = model.embed_text("queja de facturación", task="clustering")
lbl = model.embed_text("facturación", task="classification")
```

Asymmetric tasks (`search`, `qa`, `fact_check`, `code`) require `role="query"`
or `role="document"` when calling `embed_text`; `embed_query` /
`embed_document` set it for you. Symmetric tasks (`classification`,
`clustering`, `similarity`) apply the same prefix to every text. `task=None`,
`"universal"` and `"none"` are equivalent. Aliases such as
`"sentence similarity"` or `"question answering"` are accepted.

## Results

`EmbeddingResult` fields: `vector` (`np.float32`), `modality` (`text`, `image`,
`audio`, `video`, `mixed`), `task`, `role`, `title`, `dimensions`,
`native_dimensions` (768), `normalized` (True), `usage` (`Usage` with
`text_tokens`, `image_tokens`, `video_tokens`, `audio_tokens`, `total_tokens`,
`estimated`; `total_tokens` is the sequence length: text tokens excluding media
placeholders plus media soft tokens), `latency_ms`, `truncated`, `warnings`, `model`, `variant`,
`adapter`, `request_id`. `to_dict(include_vector=True,
encoding_format="float"|"base64")` produces a stable JSON envelope.

Strict mode (`strict=True` on the model or per call) raises `TruncationError`
when the 8,192-token shared context truncated the input. Non-strict returns the
embedding with `truncated=True` and a warning.

## Dimensions (MRL)

`768` (default), `512`, `256`, `128`. Truncation always keeps leading
dimensions and re-normalizes to unit L2; changing dimension requires
re-indexing or comparing projected vectors, never mix lengths. 128d is intended
for text-only use (multimodal quality drops substantially).

## Zero-shot classification

```python
result = model.classify(
    "Se me cobró dos veces en la tarjeta",
    {"facturación": "cobros y recibos", "soporte": "ayuda técnica"},
    threshold=0.4,
)
result.label, result.score, result.scores, result.ranked(2)
```

Both the item and labels use the symmetric `classification` prefix; media
items enter raw. Scores are **cosine similarities**, not calibrated
probabilities; threshold is optional and only flags `below_threshold`.

## Async

`aembed`, `aembed_text`, `aembed_query`, `aembed_document`, `aembed_image`,
`aembed_audio`, `aembed_video`, `aembed_mixed`, `aembed_texts` run the
synchronous methods in a worker thread. Inference is serialized per model
instance by a lock; ONNX batching (`capabilities.batch`) is currently False.

## Optional media decoding

Core inputs can be PIL images, NumPy audio/frames. With the `[media]` extra you
may pass file paths or bytes for audio (decoded by `soundfile`, downmixed to
mono, linearly resampled to 16 kHz) and video (decoded by `av`, sampled at
1 fps, uniformly capped at 32 frames per `embed_video` call). Image paths/bytes
are decoded by Pillow (part of `[onnx]`).
