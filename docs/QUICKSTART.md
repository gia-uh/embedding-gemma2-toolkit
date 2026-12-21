# Quickstart

## 1. Install

```bash
pip install "embedding-gemma2-toolkit[onnx,media,server]"
etk doctor --json
```

From a source checkout use `pip install -e ".[onnx,media,server]"` instead.

## 2. Inspect the catalog and download one variant

```bash
etk models variants embeddinggemma-2
etk models download embeddinggemma-2 --variant q8 --dry-run   # plan only
etk models download embeddinggemma-2 --variant q8             # ~850 MB weights + ~32 MB companions
etk models use embeddinggemma-2 --variant q8
etk models verify embeddinggemma-2 --variant q8 --json
```

`q8` is the default CPU recommendation (~850 MB of weights). `q4` is the
smallest (~473 MB), `q4-a8` keeps audio at 8-bit (~624 MB), `fp32` is the
quality baseline (~2.9 GB). Nothing downloads automatically.

## 3. Universal embeddings (default)

```python
from embedding_toolkit import EmbeddingModel

with EmbeddingModel("embeddinggemma-2", variant="q8") as model:
    result = model.embed("¿Qué causa las auroras boreales?")
    print(result.vector.shape, result.usage)
```

## 4. Optimized search recipe (optional)

```python
doc = model.embed_document(
    "Las partículas cargadas del Sol excitan gases de la atmósfera.",
    title="Auroras",
    task="search",
)
query = model.embed_query("¿Qué causa las auroras?", task="search")
score = float(query.vector @ doc.vector)
```

## 5. CLI

```bash
etk embed --text "¿Qué causa las auroras?" --json
etk embed --text "consulta" --task search --role query --dimensions 256 --json
```

## 6. Server

```bash
etk serve --model embeddinggemma-2 --variant q8 --warmup
curl -s http://127.0.0.1:8000/v1/embeddings -H 'Content-Type: application/json' \
  -d '{"model":"embeddinggemma-2@q8","input":"hola"}'
```

See [REST.md](REST.md), [RECIPES.md](RECIPES.md) and [HYBRID.md](HYBRID.md).
