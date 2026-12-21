# Versioned exports, incremental updates, retrieval and filters (v0.2)

## Export format

`formats.py` defines `embedding-export` v1. JSONL files start with one header
line, followed by one record per line; `.pkl`/`.pickle` stores a single dict
with the same header + records.

```json
{"format":"embedding-export","version":1,"space":{...}}
{"id":"docs/a.txt#chunk0000","vector":[...],"modality":"text","metadata":{"source":"docs/a.txt","chunk_index":0,...}}
```

Header `space` (`EmbeddingSpace`) contains: `model`, `variant`, `adapter`,
`revision`, `dimensions` (effective), `native_dimensions` (768),
`normalization` ("l2"), `task`, `role`, `recipe` and `media_preprocess`
(chunk sizes, overlap, audio sample rate/segment seconds, video fps/clip
frames/max frames, modalities, soft-token budgets). `space.id` is a SHA256 of
the canonical manifest; two exports with `compatible_with` false must never be
merged or searched together (`load_export(expected_space=...)` raises
`SchemaMismatchError`).

`ExportRecord`: `id`, `vector` (float32, length = space.dimensions),
`modality`, `metadata`. `write_export` validates dimensions/finiteness and writes
atomically; base64 float32 encoding is supported for JSONL.

## Corpus exporter

```python
from embedding_toolkit import ExportConfig, EmbeddingModel, export_corpus

with EmbeddingModel("embeddinggemma-2", variant="q8") as model:
    summary = export_corpus(
        model, "./corpus", "index.jsonl",
        ExportConfig(
            task="universal",          # or "search", "code", "clustering", ...
            dimensions=768,
            chunk_size=512, chunk_overlap=64,
            audio_segment_seconds=60.0,
            video_fps=1.0, video_clip_frames=32, video_max_frames=256,
            modalities=("text", "image", "audio", "video"),
        ),
        incremental=True,
    )
```

- **Text/code** (by extension) is chunked by token count with overlap; ids are
  `<relative>#chunk0000`; metadata carries `source`, `title`, `chunk_index`,
  `mtime_ns`, `size`, `task`. For task exports, text records use
  `embed_document(chunk, title=relative, task=...)`.
- **Images** become one record (`id=<relative>`, metadata width/height if
  Pillow available).
- **Audio** is decoded to mono 16 kHz and split into segments
  (`<relative>#seg0000`, `start_s`/`end_s`).
- **Video** is sampled at `video_fps` and split into clips of
  `video_clip_frames` (`<relative>#clip0000`, `start_s`/`end_s`, `fps`,
  `frames`).
- Hidden files/directories are skipped; unknown extensions ignored; files whose
  modality is not in `modalities` are ignored.
- Text/code files are embedded as raw text, so literal `<|image|>`, `<|video|>`
  or `<|audio|>` markers inside a text-only file are treated as media
  placeholders and rejected unless matching media are supplied; keep such
  snippets out of exported corpora.
- **Incremental**: when `incremental=True` and the output exists with a
  compatible space, records for files with unchanged `mtime_ns` and `size`
  are reused, changed/new files are embedded, deleted files disappear.
  An incompatible existing export raises `SchemaMismatchError` instead of
  mixing; use a new output path or `incremental=False`.
- `ExportSummary` reports counts by modality, `reused`, `embedded`,
  `elapsed_s`, `space`.

## Retrieval helpers

`EmbeddingIndex.from_export(path)` loads an export; `index.search(query_vector,
top_k=10, modality=None, filter=None, drop=None, min_score=None)`:

- checks query length equals `space.dimensions` (`SchemaMismatchError`);
- computes cosine similarity (dot product of normalized vectors) and returns
  `SearchHit(id, score, modality, metadata)` best-first;
- `modality` restricts by record modality; `filter` can be a callable or a
  `Filter` with `.matches(record)`; `drop`/`min_score` apply
  `apply_similarity_drop`.

Standalone functions: `cosine_scores(query, matrix)`,
`rank_by_similarity(query, matrix, top_k=...)`,
`fuse_rrf(rankings, k=60, weights=...)` (RRF over id lists or `(id, score)`
tuples), `apply_similarity_drop(scores, drop=0.15, min_score=None)`.

## Filters

`filters.field("lang").eq("es")`, `.ne()`, `.gt()`, `.gte()`, `.lt()`, `.lte()`,
`.in_([...])`, `.contains(x)`, `.startswith()`, `.endswith()`, `.exists()`,
`.missing()`; compose with `&`, `|`, `~`; dotted paths reach nested dicts.
`to_dict()` emits a JSON representation and `parse_filter(dict)` rebuilds it.
Missing fields evaluate False except `ne` (True) and `missing`/`exists`.

## Search CLI

`etk search --index index.jsonl --query "..." --top-k 5` rebuilds the query
vector using the manifest's recipe and dimensions (universal raw; asymmetric
tasks use `embed_query`; symmetric tasks use their shared prefix). The CLI
accepts `--modality`, `--drop`, `--model`, `--variant`, `--home`.
