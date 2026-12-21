# Hybrid views (universal + task-optimized collections)

`embedding_toolkit.views.ViewStore` implements the hybrid model:

```text
sources (original content + metadata + id)
   │
   ├── universal view  (raw content: no prefixes; created always)
   ├── search view     (documents formatted title/text; queries formatted)
   ├── clustering view (symmetric clustering prefix on all text)
   └── ...
```

Each view is an independent collection:

```text
<root>/sources.jsonl
<root>/sources/<hash>/...                 # stored media payloads
<root>/views/universal/{manifest.json, ids.json, vectors.npy}
<root>/views/search/{manifest.json, ids.json, vectors.npy}
```

A manifest records format/version, name, task, role, recipe, model, variant,
adapter, effective dimensions, stored dimensions (always 768), normalization,
media preprocessing profile and creation time. Vectors are stored at native
768d so changing a view's effective MRL dimension (`set_dimensions`) only
truncates and re-normalizes at query time — no re-embedding.

## Rules enforced

- The **universal** view always exists and is built from raw content.
- Adding an optimized view (`add_view(name, task=..., role=...)`) re-embeds
  only text and mixed sources; **pure-media sources reuse the universal vector**
  because media never take text prefixes and share the preprocessing profile.
- Requests always target one view. `query(view, ...)` compares only against that
  view's vectors; vectors from two views are never mixed in one computation.
- Asymmetric views (`search`, `qa`, `fact_check`, `code`) index with
  `role="document"`; their queries are automatically formatted with
  `role="query"`. Symmetric views (`classification`, `clustering`,
  `similarity`) use the same prefix on both sides.
- Updating a source recomputes it in every active view; deleting removes it
  from all views. Changing model or variant makes an existing store refuse to
  open (`SchemaMismatchError`); changing task means creating a new view.
- Media are raw in every view: media queries/vectors work without prefixes;
  preprocessing changes (frame budget, sample rate) belong to a shared profile,
  not to a task prefix.

## API

```python
from embedding_toolkit import EmbeddingModel, ViewStore

model = EmbeddingModel("embeddinggemma-2", variant="q8")
store = ViewStore("./store", model)

store.ingest("doc1", text="hola mundo", title="Doc", metadata={"lang": "es"})
store.ingest("photo1", images=["photo.jpg"])
store.add_view("search", task="search")
store.add_view("clustering", task="clustering")
hits = store.query("search", text="hola", top_k=5)
store.set_dimensions("search", 256)         # no re-embedding
store.delete("doc1")
store.views()                               # manifests by name
```

`ViewHit` exposes `id`, `score` (cosine), `modality`, `metadata`, `view`.
`query` accepts `text`, `images`, `audio`, `video`, `top_k` and an optional
`filter` callable/predicate evaluated over `{"id", "modality", **metadata}`.

## Cost

At 768d float32 a vector costs ~3 KB (~1 KB at 256d). Pure media vectors are
computed once and copied/reused across views; only text and mixed sources pay
one additional embedding per view. Measure each proposed view on labelled data
before adding it — there is no public prefix-gain figure.
