# Recipes: universal vs optimized task prefixes

## Two modes, one engine

| Mode | Indexing | Querying | When to use |
|---|---|---|---|
| **Universal** (default) | Raw content (text/media/mixed), no prefix | Raw content | You do not know future uses; one index for search, similarity, clustering; baseline quality |
| **Optimized** (opt-in) | Text with task document/symmetric format; media raw | Text with matching query/symmetric format; media raw | You know the index is for a specific task and measured a gain |

The model card states using the right prefix improves quality and omitting it
still works but reduces precision; **no public number for the delta exists**
(the paper evaluates with the seven task instructions, without a no-prefix
ablation). Measure it with `bench/` or a labelled probe set before adopting an
optimized view.

## Task table (text only; media never prefixed)

| Task | `role="query"` / symmetric | `role="document"` | Type |
|---|---|---|---|
| `search` | `task: search result \| query: {text}` | `title: {title or none} \| text: {text}` | asymmetric |
| `qa` | `task: question answering \| query: {text}` | `title: {title or none} \| text: {text}` | asymmetric |
| `fact_check` | `task: fact checking \| query: {text}` | `title: {title or none} \| text: {text}` | asymmetric |
| `code` | `task: code retrieval \| query: {text}` | `title: {title/filename or none} \| text: {code}` | asymmetric |
| `classification` | `task: classification \| query: {text}` | same | symmetric |
| `clustering` | `task: clustering \| query: {text}` | same | symmetric |
| `similarity` | `task: sentence similarity \| query: {text}` | same | symmetric |
| `universal` / `none` | raw text | raw text | no prefix |

Notes:

- The prefix is literal text prepended before tokenization; it changes the
  vector for that input. It is not a mode, a separate model, or a label stored
  on the vector.
- In the optimized mode, indexing and querying are **coupled**: a `search`
  collection must be queried with the `search` query format; symmetric tasks
  use the same prefix on both sides. Mixing recipes in a collection makes
  cosine scores unreliable.
- Media (image, audio, video) are always raw; in mixed text+media inputs the
  recipe applies only to the text segment.
- `embed_document` defaults to `task="search"`; pass `task="clustering"` etc.
  as needed. `embed_query` defaults to `task="search"`.

## Practical defaults

1. Index with **universal** first; it supports any later query modality/use
   without re-embedding.
2. If you know a collection is only for web/document search and you need the
   trained format, create a separate optimized view (`ViewStore.add_view`) or
   export (`ExportConfig(task="search")`); do not overwrite the universal view.
3. For deduplication/paraphrase use `similarity`; for grouping use
   `clustering`; for zero-shot labels use `classification` (scores are cosine,
   not calibrated).
4. Re-embedding/re-indexing is needed only when model, variant, dimensions
   (unless storing 768d and projecting), preprocessing or task/role recipe
   changes.
