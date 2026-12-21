# Examples

Runnable examples for the three surfaces. Models must already be cached; none
of these examples downloads a model. For the shortest path from a fresh
install, start with [Quickstart](QUICKSTART.md).

The repository ships small scripts that exercise the library end to end:

| Script | What it shows |
| --- | --- |
| [`examples/quickstart.py`](https://github.com/gia-uh/embedding-gemma2-toolkit/blob/main/examples/quickstart.py) | Universal embeddings vs the optional `search` task recipe |
| [`examples/multimodal.py`](https://github.com/gia-uh/embedding-gemma2-toolkit/blob/main/examples/multimodal.py) | Image, audio, video, mixed input and MRL truncation |
| [`examples/classify.py`](https://github.com/gia-uh/embedding-gemma2-toolkit/blob/main/examples/classify.py) | Zero-shot classification by cosine and a symmetric recipe |
| [`examples/hybrid_views.py`](https://github.com/gia-uh/embedding-gemma2-toolkit/blob/main/examples/hybrid_views.py) | Universal view plus isolated task-optimized views |
| [`examples/export_search.py`](https://github.com/gia-uh/embedding-gemma2-toolkit/blob/main/examples/export_search.py) | Incremental export and portable index search |

```bash
etk models download embeddinggemma-2 --variant q8
python examples/quickstart.py
python examples/multimodal.py
python examples/classify.py
python examples/hybrid_views.py /tmp/etk-views
python examples/export_search.py                    # temp sample corpus
python examples/export_search.py ./corpus /tmp/etk-index.jsonl
```

The code blocks below cover the same surfaces and are the reference examples
for the library, CLI and REST APIs.

## Library

```python
from embedding_toolkit import EmbeddingModel

with EmbeddingModel("embeddinggemma-2", variant="q8") as model:
    model.warmup()
    # Universal mode (default): raw content, no task prefix, one index.
    result = model.embed("Charged particles excite gases in the upper atmosphere.")
    result.vector.shape          # (768,)
    result.dimensions            # 768
    result.usage.to_dict()       # token breakdown
    result.latency_ms
    result.truncated, result.warnings
```

### Task recipes (text only, opt-in)

```python
with EmbeddingModel("embeddinggemma-2", variant="q8") as model:
    doc = model.embed_document(
        "Charged particles from the Sun excite gases in the upper atmosphere.",
        title="Aurora",
        task="search",
    )
    query = model.embed_query("What causes the northern lights?", task="search")
    score = float(query.vector @ doc.vector)

    # Symmetric tasks use the same prefix on both sides.
    label = model.embed_text("billing complaint", task="classification")
```

The full task table is in [RECIPES.md](RECIPES.md). Without a task prefix the
model still works, but the model card only states qualitatively that precision
drops; measure on your own corpus before choosing an optimized view.

### Dimensions (MRL)

```python
with EmbeddingModel("embeddinggemma-2", variant="q8") as model:
    full = model.embed_text("hola mundo")                  # 768d
    small = model.embed_text("hola mundo", dimensions=256)  # 256d, re-normalized
    assert small.dimensions == 256 and abs(float(small.vector @ small.vector) - 1) < 1e-4
```

Valid dimensions are `768`, `512`, `256` and `128`; truncation always keeps the
leading values and L2-normalizes again. Never mix dimensions in one index.

### Batch and async

```python
with EmbeddingModel("embeddinggemma-2", variant="q8") as model:
    results = model.embed_texts(
        ["Call Maria tomorrow.", "Ana is the marketing lead.", "Launch in September?"],
        task="similarity",
    )

# async wrapper (inside an async function)
result = await model.aembed("Meeting with Acme.", dimensions=256)
```

`embed_texts` and `aembed_texts` load the model once and run sequentially:
`Capabilities.batch` is `False` (the engine has no native ONNX batching yet).

### Media and mixed inputs

```python
import numpy as np
from PIL import Image
from embedding_toolkit import EmbeddingModel

with EmbeddingModel("embeddinggemma-2", variant="q8") as model:
    image = Image.new("RGB", (64, 64), (96, 140, 200))
    img = model.embed_image(image)
    img.usage.image_tokens          # 280 soft tokens by default

    # Decoded inputs need no media extra: mono 16 kHz float32 audio and frames.
    wave = np.zeros(16_000, dtype=np.float32)
    aud = model.embed_audio(wave)
    frames = [Image.new("RGB", (64, 64), (120, 100, 200)) for _ in range(2)]
    vid = model.embed_video(frames)

    # Text + media: put one placeholder per media item, in order.
    mixed = model.embed_mixed(
        "post <|image|> about the northern lights",
        images=[image],
        task="search",
        role="query",
    )
```

File paths or bytes are also accepted: images are decoded by Pillow (`[onnx]`
extra), audio/video files need `[media]` (`soundfile` downmixes to mono and
resamples to 16 kHz; `av` samples video at 1 fps, capped at 32 frames).

### Zero-shot classification

```python
with EmbeddingModel("embeddinggemma-2", variant="q8") as model:
    result = model.classify(
        "Se me cobró dos veces en la tarjeta y quiero un reembolso.",
        {
            "facturación": "cobros, facturas y reembolsos",
            "soporte": "ayuda técnica con la aplicación",
            "ventas": "planes, precios y compras",
        },
        threshold=0.4,
    )
    result.label, result.score, result.below_threshold
    result.ranked(2)
    result.to_dict(top_k=2)
```

Scores are **cosine similarities**, not calibrated probabilities. The item and
labels use the symmetric `classification` recipe; media items enter raw.

## Hybrid views (universal + optimized)

```python
from embedding_toolkit import EmbeddingModel, ViewStore

with EmbeddingModel("embeddinggemma-2", variant="q8") as model:
    store = ViewStore("./store", model)
    store.ingest("doc1", text="hola mundo", title="Doc", metadata={"lang": "es"})
    store.ingest("photo1", images=[image])
    store.add_view("search", task="search")
    store.add_view("clustering", task="clustering")

    hits = store.query("search", text="hola", top_k=5)
    store.query("universal", images=[image], top_k=3)
    store.set_dimensions("search", 256)   # no re-embedding
    store.views()
    store.delete("doc1")
```

Each view has its own manifest, ids and vectors; vectors from different views
are never mixed in one query. Pure-media sources reuse their universal vector
because media never receive text prefixes. See [HYBRID.md](HYBRID.md).

## Exports, retrieval and filters

```python
from embedding_toolkit import (
    EmbeddingIndex,
    EmbeddingModel,
    ExportConfig,
    export_corpus,
    field,
    fuse_rrf,
)

with EmbeddingModel("embeddinggemma-2", variant="q8") as model:
    summary = export_corpus(
        model,
        "./corpus",
        "/tmp/etk-index.jsonl",
        ExportConfig(
            task="universal",
            chunk_size=512,
            chunk_overlap=64,
            modalities=("text", "image", "audio", "video"),
        ),
        incremental=True,
    )

    index = EmbeddingIndex.from_export("/tmp/etk-index.jsonl")
    query = model.embed_text("installation guide", dimensions=index.space.dimensions)
    hits = index.search(
        query.vector,
        top_k=5,
        modality="text",
        filter=field("source").endswith(".md"),
        drop=0.1,
    )
    fused = fuse_rrf([[hit.id for hit in hits], ["doc2#chunk0000"]], k=60)
```

For an export created with an asymmetric task such as `search`, build the query
with `model.embed_query(text, task=index.space.task, dimensions=index.space.dimensions)`
(or use `etk search`, which reads the manifest automatically). Exports whose
space differs in model, variant, dimensions, task recipe or preprocessing are
refused with `SchemaMismatchError`. See [EXPORT.md](EXPORT.md).

## Variants and quantization

`etk models list` shows every catalogued variant, marks the default with `*`
and reports which variants are cached. `etk models variants <id>` shows sizes,
roles and the exact download command.

```bash
etk models list --quant
etk models variants embeddinggemma-2

# install a non-default quantization into the local model cache
etk models download embeddinggemma-2 --variant q4-a8

# select it persistently, or for one call
etk models use embeddinggemma-2 --variant q4-a8
etk embed --model embeddinggemma-2 --variant q4 --text "hola" --json
```

```python
from embedding_toolkit import EmbeddingModel

model = EmbeddingModel("embeddinggemma-2", variant="q4")
```

Downloading is the installation step; there is no separate pip extra per
quantization. Only pinned builds are selectable. Changing variant changes the
weights and therefore the vectors: re-index when switching; never mix variants
in one index. See [VARIANTS.md](VARIANTS.md) and the pinned SHA256 evidence in
[MODELS.md](MODELS.md).

## Threads and CPU performance boundary

`threads="auto"` is the default for the library, CLI and server: it uses one
thread per physical core available to the process, capped at 8. A positive
integer overrides it.

```python
with EmbeddingModel("embeddinggemma-2", variant="q8", threads="auto") as model:
    result = model.embed("hola")
```

```bash
etk config get threads
etk config set threads auto          # or a positive integer, e.g. 4
etk embed --text "hola" --threads 4 --json
etk serve --model embeddinggemma-2 --variant q8 --threads auto --warmup
```

Current state on the audit machine (varies with host load): text ~70 ms,
audio ~0.3 s, image ~3.5 s in a clean run. The working plan keeps the same ONNX
`q8` weights, preprocessing, four modalities and 280 image tokens; the measured
bottleneck is ONNX Runtime's 8-bit `MatMulNBits` kernel. Portable ORT session
options gave no gain; alternative engines and requantization were evaluated and
rejected (they break text parity, trim modalities/tokens, or change the model).
See [BENCH.md](BENCH.md#threads-and-cpu-performance-boundary) for the evidence
and the list of rejected paths.

## REST

```bash
etk serve --model embeddinggemma-2 --variant q8 --warmup --port 8000
```

### OpenAI-compatible

```bash
curl -s http://127.0.0.1:8000/v1/embeddings \
  -H "Content-Type: application/json" \
  -d '{"model":"embeddinggemma-2@q8","input":"hola","dimensions":256}' | jq
```

The standard body has no `task`/`role`; the server always applies
`--default-task` (symmetric `similarity` by default), so indexing and querying
through this endpoint remain coherent. Use `/v1/embed` for asymmetric recipes.

### Native contract (text, media, mixed)

```bash
curl -s http://127.0.0.1:8000/v1/embed \
  -H "Content-Type: application/json" \
  -d '{
    "model": "embeddinggemma-2@q8",
    "text": "consulta",
    "task": "search",
    "role": "query",
    "dimensions": 256
  }' | jq
```

JSON media accepts base64 or data URLs (`images`, `audio`, `video`/`videos`).
Multipart accepts uploaded file fields with the same names:

```bash
curl -s http://127.0.0.1:8000/v1/embed \
  -F model=embeddinggemma-2@q8 \
  -F 'text=post <|image|>' \
  -F images=@photo.jpg | jq
```

### Auth, model per request and operations

```bash
etk serve --model embeddinggemma-2 --variant q8 --warmup \
  --api-key secret --rate-limit 120 --max-concurrent 4

curl -s http://127.0.0.1:8000/v1/embed \
  -H "Authorization: Bearer secret" \
  -H "Content-Type: application/json" \
  -d '{"model":"embeddinggemma-2@q4-a8","text":"hola"}' | jq

curl -s http://127.0.0.1:8000/v1/models | jq
curl -s http://127.0.0.1:8000/ready | jq
curl -s http://127.0.0.1:8000/metrics | head
```

Use the model alias `id@variant` for a specific quantization; there is no
`variant` field in request bodies. `/v1/embeddings` rejects `task`/`role` with a
message pointing to `/v1/embed`. See [REST.md](REST.md) and
[OPERATIONS.md](OPERATIONS.md) for limits, errors, metrics and tracing.

## CLI

```bash
# catalog, cache and variants
etk models list --quant --json
etk models variants embeddinggemma-2
etk models download embeddinggemma-2 --variant q8 --dry-run
etk models use embeddinggemma-2 --variant q8
etk models verify --all --json

# one embedding
etk embed --text "¿Qué causa las auroras?" --json
etk embed --text "consulta" --task search --role query --dimensions 256 --json
etk embed --text "documento" --title "Doc" --task search --role document --json

# media and mixed
etk embed --image photo.jpg --json
etk embed --text "post <|image|>" --image photo.jpg --json
etk embed --audio memo.wav --json
etk embed --video clip.mp4 --json

# batch JSONL
etk embed --input-jsonl embeds.jsonl --output-jsonl vectors.jsonl --dimensions 256

# zero-shot classification
etk classify --text "Se me cobró dos veces" --labels factura,soporte --json
etk classify --image photo.jpg --labels-file labels.yaml --top-k 2 --json

# export and search
etk export --input ./corpus --output index.jsonl --task universal
etk search --index index.jsonl --query "auroras" --top-k 5 --json

# hybrid views
etk views ingest --root ./store --id doc1 --text "hola mundo" --title Doc
etk views add-view --root ./store search --task search
etk views query --root ./store search --text "hola" --top-k 5
etk views list --root ./store

# server and diagnostics
etk serve --model embeddinggemma-2 --variant q8 --warmup
etk config list --json
etk doctor --json
```

Every leaf command accepts `--json`, and `etk --help`, `etk embed --help`,
etc. include runnable examples.

## Exit codes

`0` success · `1` runtime/model failure · `2` usage/invalid input ·
`3` verification failure · `130` interrupted.
