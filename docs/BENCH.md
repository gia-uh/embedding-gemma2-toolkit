# Benchmark harness

## `bench/run.py`

Measures latency and parity for cached variants; never downloads or uses the
network.

```bash
# Pre-requisite: download the variants you want to measure (manual).
etk models download embeddinggemma-2 --variant fp32
etk models download embeddinggemma-2 --variant q8

python bench/run.py \
  --variants q8,q4-a8,q4 --baseline fp32 \
  --suite bench/suites/embed_probes.jsonl \
  --repeat 3 --threads 4 \
  --out bench/results/2026-12-21-cpu.json
```

For each variant it warms up, runs the probes, reports per-modality latency
p50/p95/mean and mean tokens, and (when the baseline is cached) cosine parity
against `fp32`: mean, min, fraction ≥ 0.99 and fraction ≥ 0.97. Peak RSS is
reported once for the process.

`bench/suites/embed_probes.jsonl` contains text/code/similarity/clustering
probes plus image/audio/video/mixed probes referencing `assets/probe.*`; pass
`--media-root DIR` or create the assets to include them (missing assets are
recorded as skipped, not fatal).

### Measured on CPU (2026-12-21, 4 threads, `bench/results/2026-12-21-cpu-q8base.json`)

| Variant | Weights | Text p50 | Image p50 | Audio p50 | Video p50 | Parity vs q8 (14 probes, mean/min cosine) |
|---|---:|---:|---:|---:|---:|---|
| `q8` ★ | 849.9 MB | 66.8 ms | 3532 ms | 337 ms | 5882 ms | baseline |
| `q4-a8` | 623.9 MB | 27.9 ms | 3485 ms | 320 ms | 6228 ms | 0.9871 / 0.9760 |
| `q4` | 473.0 MB | 31.0 ms | 4293 ms | 199 ms | 8407 ms | 0.9869 / 0.9741 |
| `fp32` | 2928.7 MB | — | — | — | — | not downloaded (stalled, cancelled) |

Media latencies are single samples (image 64×64 = 256 soft tokens; video 4
frames; audio 1 s) and include preprocessing; treat them as ballpark only.
Parity is cosine similarity of each probe's vector against `q8`, not task
quality. `fp32` verification and parity vs `fp32` remain pending.

The stored table above was recorded with `threads=4`. The toolkit default is
now `threads="auto"` (see below); re-run the harness with
`--threads auto` or omit `--threads` to record a new dated result rather than
overwriting this file.

## Threads and CPU performance boundary

Current proposal (2026-12-21): keep the same pinned ONNX graphs, the same
preprocessing, the four modalities (text, image, audio, video) and the 280
image soft-token budget, and default `threads="auto"`.

- `threads="auto"` picks one thread per physical core available to the process,
  capped at `MAX_AUTO_THREADS = 8` (`embedding_toolkit/threads.py`). Override
  with a positive integer via `EmbeddingModel(..., threads=N)`, CLI
  `--threads N`, server `--threads N` or persisted `etk config set threads N`.
- Clean runs on the audit machine with `auto`: text ~70 ms, audio ~0.3 s, image
  ~3.5 s. Values vary with host load; text-only is dominated by the text graph
  while image/video pay vision encoding.
- The bottleneck is ONNX Runtime's 8-bit `MatMulNBits` kernel with fp32
  activations (`accuracy_level` absent/0), which dequantizes weights per call,
  plus `MultiHeadAttention`.

### Portable optimizations evaluated (same ONNX `q8` graph)

| Attempt | Result | Decision |
|---|---|---|
| ORT session options: `ORT_PARALLEL`, `inter_op=2`, `use_per_session_threads`, `enable_mem_pattern=False`, `enable_cpu_mem_arena=False`, `mlas.use_lut_gemm=1`, `allow_spinning=0` | No improvement over defaults (equal or slower) | Keep defaults |
| `accuracy_level=4` (CompInt8 path) | 1.12× on full image; final cosine 0.99933 vs current | Rejected: changes precision and vectors, not applied |
| OpenVINO on the same ONNX | Vision 1.84–1.99 s vs 2.93 s (~1.48× full image), but text parity cosine **0.811** | Rejected: breaks text parity; host/thread tuning did not bring vision near 0.8 s |
| LiteRT-LM | Image max 140 tokens (not 280), no video in `EmbeddingEngine`, audio only in 740M, different QAT weights | Rejected: trims the multimodal contract |
| CPU-Max / GGUF (`embeddinggemma.c`) | Pre-release C server, different GGUF weights, fast path tuned for AVX-VNNI | Rejected: not a general portable library |
| Requantization / QDQ int8 | Creates a new quantized model with different effective weights, scales and vectors | Rejected: changes the model |

### Conclusion

Under the constraints above, **ONNX Runtime CPU is the ceiling**: no portable
optimization found improves the same `q8` graph and full multimodal contract
significantly. Keep the current state (pinned ONNX `q8`, `threads="auto"`,
unchanged weights/preprocessing/model logic) unless ONNX Runtime ships a better
kernel or the user explicitly authorizes changing engine or
quantization/precision. Do not re-run the rejected experiments without new
upstream evidence or that explicit authorization.

## `bench/load.py`

HTTP load generator against a running `etk serve`:

```bash
python bench/load.py --url http://127.0.0.1:8000 --model embeddinggemma-2@q8 \
  --requests 64 --concurrency 4 --out bench/results/load.json
```

Reports status counts (`200`, `429`, `503`, ...), throughput and latency
p50/p95; exits 1 if any request is not 200 (useful for overload behaviour
checks).

## `tests/test_integration_embeddinggemma2.py`

Opt-in (`pytest -m integration`) smoke test that loads a real cached variant
and checks normalized 768d vectors, text/image embeddings and the universal vs
search cosine agreement. Skipped when no cached variant is present.
