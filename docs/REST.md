# REST reference

Optional extra `[server]`: `fastapi`, `uvicorn[standard]`, `python-multipart`.
Run with `etk serve ...`.

## Contracts

### `POST /v1/embeddings` — OpenAI-compatible

Request JSON: `model` (`embeddinggemma-2` or alias `embeddinggemma-2@q8`),
`input` (string or list of up to 256 non-empty strings), optional `dimensions`
(768/512/256/128), optional `encoding_format` (`float` default, or `base64` of
little-endian float32), optional `user` (accepted/ignored). Any other field is
rejected; `task`/`role` get a message pointing to `/v1/embed`.

The standard body has no task/role, so the server always applies
`--default-task` (default `similarity`, symmetric: same prefix on every text).
This makes index and query vectors produced through this endpoint coherent;
use `/v1/embed` for asymmetric search/QA/code recipes. The default must be
symmetric or `universal`; server startup rejects asymmetric defaults.

Response:

```json
{
  "object": "list",
  "data": [{"object": "embedding", "index": 0, "embedding": [0.01, "..."]}],
  "model": "embeddinggemma-2",
  "usage": {"prompt_tokens": 7, "total_tokens": 7},
  "x_embedding_toolkit": {"variant": "q8", "task": "similarity", "dimensions": 768,
                          "normalized": true, "modality": "text",
                          "truncated": false, "warnings": []}
}
```

### `POST /v1/embed` — native contract

JSON body: `model`, `text`, `title`, `task` (default from
`--native-default-task`, default `universal`), `role`, `dimensions`,
`encoding_format`, and optional media as base64 or `data:<mime>;base64,...`
strings: `images`, `audio`, `video`/`videos`. Or `multipart/form-data` with
form fields (`model`, `text`, `title`, `task`, `role`, `dimensions`,
`encoding_format`) and uploaded file fields `images`, `audio`, `video`
(max 16 files, body size limit applies).

At least one of text or media is required. For mixed inputs, put `<|image|>`,
`<|video|>`, `<|audio|>` markers in `text` matching the uploaded media count.
Response contains `data[0].embedding`, `data[0].modality`, `data[0].dimensions`,
`embedding` (alias), `model`, `usage` (token breakdown) and
`x_embedding_toolkit` (`variant`, `task`, `role`, `dimensions`, `normalized`,
`modality`, `truncated`, `warnings`, `latency_ms`).

### Other routes

| Route | Response |
|---|---|
| `GET /health`, `/v1/health` | `{"status":"ok","toolkit":"embedding-toolkit","version":"0.1.1"}` |
| `GET /ready`, `/v1/ready` | 200 when ready, 503 otherwise; model/variant detail |
| `GET /v1/info` | Toolkit/version, defaults, dimensions, tasks, registry state |
| `GET /v1/embedding-models` | Rich catalog with variants, cached flags, capabilities |
| `GET /v1/models`, `/v1/models/{id}` | OpenAI-shaped model list (base + `@variant` aliases) |
| `GET /metrics` | Prometheus text (`etk_http_requests_total`, `etk_embeddings_total`, ...) |
| `/docs`, `/redoc`, `/openapi.json` | FastAPI interactive docs |

## Errors

OpenAI-shaped envelope: `{"error": {"message", "type", "param", "code"}}`.

| Condition | Status | Code |
|---|---|---|
| Malformed JSON/fields, invalid dimensions/task/role, empty input, bad base64, unknown filter/task, truncation (strict) | 400 | specific (`invalid_request`, `invalid_dimensions`, `unsupported_capability`, ...) |
| Invalid/missing API key | 401 | `invalid_api_key` |
| Unknown model/alias/variant | 404 | `model_not_found` |
| Space/schema mismatch | 409 | `schema_mismatch` |
| Request body exceeds limit | 413 | `request_too_large` |
| Rate limit exceeded | 429 + `Retry-After` | `rate_limit_exceeded` |
| Model not downloaded / adapter unavailable | 503 | `model_not_downloaded` / `adapter_not_available` |
| Concurrency gate full or timeout | 503 (+ `Retry-After` for busy) | `server_busy` / `adapter_error` |
| Backend failure, verification failure | 500 | `backend_failure` / `verification_failed` |

All responses carry `x-request-id` (client value echoed if supplied). Logs
record only counts, model identity, status and timing — never input text,
media bytes or vectors.
