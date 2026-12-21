# Benchmark harness for embedding-toolkit

`bench/run.py` measures CPU latency and optional parity against the `fp32`
baseline for cached variants of `embeddinggemma-2`:

```bash
# Requires previously downloaded variants (etk models download ...)
python bench/run.py --variants q8,q4-a8,q4 --baseline fp32 \
    --suite bench/suites/embed_probes.jsonl --out bench/results/run.json
```

* No command in `bench/` downloads models or touches the network.
* `repeat` controls latency repetitions after a warmup; p50/p95 are reported
  per variant and peak RSS is measured for the process.
* Parity is the cosine similarity of each probe's vector against the `fp32`
  vector (mean and min) plus the fraction of probes with cosine >= 0.99 / 0.97.
  Media probes are skipped with a note if their local asset is missing.
* `bench/load.py` is an HTTP load generator for a running `etk serve` process
  (rate-limit / concurrency / throughput probes).
