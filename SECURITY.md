# Security policy

## Supported versions

The project is pre-release (`0.1.x` repository milestone). Security fixes are
applied to `main`.

## Reporting a vulnerability

Please do **not** open a public issue for a vulnerability. Use GitHub's
**private security advisory** flow for this repository:

1. Security → Advisories → New draft advisory.
2. Include the affected layer (core/REST/CLI), a minimal reproduction and the
   impact.
3. Allow time for a fix before public disclosure.

## Security model

- **Local-first**: no daemon, no telemetry, no network access during inference.
- **Network access** occurs only on an explicit `etk models download` or
  `ModelStore.download`.
- **Supply chain**: catalog variants are pinned to a commit SHA and SHA256 for
  every file, including external `.onnx_data` weights. `etk models verify`
  fails on a mismatch; downloads use a temporary sibling directory and are
  renamed atomically only after verification. Do not run unpinned custom ONNX
  models or imported directories without understanding their provenance.
- **REST auth**: Bearer auth is optional and disabled by default for local use.
  Enable it with `--api-key` for any non-loopback deployment. Built-in per-key
  rate limiting (`--rate-limit`), bounded inference concurrency
  (`--max-concurrent`), body limits (`--max-body-mb`) and CORS origins
  (`--cors-origin`) are available; TLS/WAF still belong in a reverse proxy.
- **Logging**: input text, media bytes and vectors are not logged by default.
  Events and access logs contain model/variant/modality identity, token counts,
  status, duration and request id. `--tracing` is opt-in.
- **Untrusted inputs**: the core validates request shapes, limits, media
  markers and capabilities; Pillow, soundfile, PyAV and ONNX Runtime parse
  media/model files. Only run verified catalog builds or models you trust.
- **Local data**: exports (`embedding-export` JSONL/pickles), view stores and
  the model cache can contain sensitive text, media metadata and vectors. Keep
  them private; media payloads stored by `ViewStore` live under the store root.

## Operational recommendations

- Bind to `127.0.0.1` (the default) unless you need remote access.
- Set an API key and CORS origins explicitly for any shared deployment; set
  `--max-concurrent`, `--rate-limit` and `--max-body-mb` for your traffic.
- The bundled `/v1/embeddings` endpoint defaults to a symmetric task so index
  and query vectors stay coherent; use `/v1/embed` for task recipes.
- Re-run `etk models verify --all` after copying a cache between machines.
- `/metrics` is public by default on the bound interface; restrict it at the
  network layer when exposing the server remotely, or use `--no-metrics`.
- Do not share view stores or exports between different models, variants,
  dimensions or preprocessing profiles; they are refused with
  `SchemaMismatchError` rather than silently mixed.
