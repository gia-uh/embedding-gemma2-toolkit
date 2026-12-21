# Operations

## Server configuration

`etk serve` flags (all also available as `create_app(...)` keyword arguments):

| Flag | Default | Effect |
|---|---|---|
| `--model`, `--variant`, `--threads` | persisted/default catalog, `q8`, `auto` | Bound/default model and ONNX threads |
| `--max-models` | 2 | Loaded model LRU size (variants coexist) |
| `--max-concurrent` | 4 | Bounded inference gate; extra requests get `503 server_busy` |
| `--timeout` | 120 s | Per-request inference timeout |
| `--rate-limit` / `--rate-window` / `--rate-burst` | 0 (off) / 60 s / rate | Per-key token bucket (API key hash or client IP) → `429` + `Retry-After` |
| `--api-key` | none | Requires `Authorization: Bearer <key>` on non-public routes |
| `--cors-origin` | none | Repeatable allowed origin |
| `--max-body-mb` | 16 | Body limit, including chunked bodies → `413` |
| `--no-metrics` | metrics on | Disable `/metrics` content; `/metrics` returns 400 when disabled |
| `--tracing` | off | Optional OpenTelemetry spans if `opentelemetry-api` installed |
| `--warmup` | off | Warm the default model during lifespan startup |

The concurrency gate and rate limiter are process-local (single-worker runtime;
`--workers`/`--reload` are accepted but run single-process).

## Logging and observability

`embedding_toolkit.observability` emits JSON structured events through the
`embedding_toolkit` logger: `model.load`, `model.warmup`, `model.close`,
`embed.start`, `embed.end`, `embed.error`, `embed.error`, `registry.*` and
HTTP `http.request`. Events never include text, media bytes or vectors — only
model/variant/adapter, modality, token counts, truncated flag, latency, status
and error codes. `--log-format json` renders each record as one JSON line.
Request ids are generated per request (or echoed from `x-request-id`) and bound
via a context variable.

## Metrics

`/metrics` exposes Prometheus text with `etk_http_requests_total`,
`etk_http_request_duration_seconds`, `etk_embeddings_total`,
`etk_embedding_duration_seconds`, `etk_rate_limited_total`,
`etk_inflight_requests`, `etk_inference_inflight` and related families. HTTP
paths are collapsed to route templates. The server attaches `x-request-id` to
every response.

## Model cache operations

- Precedence: explicit `variant=`/`--variant` > persisted `models use` >
  catalog default.
- Changing a variant while a view store or export exists is a schema change:
  create a new store/export rather than mixing vectors.
- `etk models delete` refuses the active variant; switch with `models use`
  first. `verify` exit code 3 signals a hash/session failure.
- The cache lives under the toolkit home (`~/.local/share/embedding-toolkit`
  by default); point `cache_dir` elsewhere with `etk config set cache_dir DIR`.

## Disk and memory notes

Weights total roughly 850 MB (`q8`), 624 MB (`q4-a8`), 473 MB (`q4`) or 2.9 GB
(`fp32`) plus ~32 MB companion files. Loading `fp32` plus activations at long
context requires several GB of RAM; start with `q8`. Media decoding extras
(`soundfile`, `av`) add a few tens of MB.
