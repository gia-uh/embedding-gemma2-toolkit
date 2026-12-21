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

### Proposed admission thresholds (to calibrate with the first run)

- default/quality variants: mean cosine vs `fp32` ≥ 0.99 and retrieval
  retention ≥ 99 %;
- edge variants: mean cosine ≥ 0.97 and retention ≥ 95 %;
- latency/RSS recorded in `docs/BENCH.md` and the model card.

The upstream model card reports worst-case cosine to fp32 of 0.9997 (`q8`) and
0.975 (`q4`, text 0.988); those are reference figures, not a substitute for
CPU measurements on your hardware.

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
