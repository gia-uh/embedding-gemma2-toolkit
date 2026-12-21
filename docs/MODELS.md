# Models and catalog

## Catalog policy

`embedding_toolkit.catalog` contains only the single engine this toolkit runs:
**EmbeddingGemma 2** (`embeddinggemma-2`) from
`onnx-community/embeddinggemma-2-ONNX` at revision
`daa72c51243991dfcaf9f9137d2c573d8f7790c0` (Apache-2.0). Every variant maps
three text/vision/audio graph pairs plus companion configs/tokenizer; all files
and SHA256 hashes are pinned.

Admission/verification pipeline (see `ModelStore.verify` and `bench/run.py`):

1. Revision pinned and SHA256 recorded for every file, including external
   `.onnx_data`.
2. `verify`: all files present and hashes match; the three ONNX sessions open
   and produce named I/O (`verify` currently opens the sessions and reports
   errors; a forward probe is part of the integration/bench flow).
3. Parity vs `fp32` on fixed probes (`bench/suites/embed_probes.jsonl`):
   cosine mean/min and retrieval retention once weights are downloaded.
4. CPU latency p50/p95 and RSS via `bench/run.py`.
5. Model card (`docs/models/embeddinggemma-2.md`) records evidence and
   limitations.

> After the first real downloads (2026-12-21), `q8`, `q4-a8` and `q4` were
> hash/session verified on CPU; `fp32` download stalled on `model.onnx_data` and
> was cancelled, so `fp32` stays unverified and parity vs `fp32` pending.
> `verified_at`, `latency_ms_p50` and `parity` (vs `q8`, 14 probes) are filled
> for the three verified variants from `bench/results/2026-12-21-cpu-q8base.json`.
> `onnxruntime>=1.32` is required (1.22.1 fails on quantized graphs).

## Model identity

- 740M parameters: text backbone 270M + vision encoder 170M + audio encoder
  300M (selective loading is possible in principle; this adapter opens sessions
  lazily per modality).
- Unified 768d space for text/code, images, audio, video and interleaved mixed
  inputs; L2-normalized output; MRL 512/256/128.
- Shared 8,192-token context: image 280 soft tokens default (budget 70–1120,
  3×3 pooling grid), video frame 140 soft tokens default at 1 fps (max 32
  frames per call), audio 25 soft tokens/second (40 ms SSCP steps at 16 kHz
  mono).
- No calibrated classification logits and no `logit_scale`/`logit_bias`:
  classification is zero-shot cosine ranking.

## Download and cache

`etk models download embeddinggemma-2 --variant q8` uses `huggingface_hub`
`snapshot_download` with an allow-list of the variant's files, downloads into a
temporary directory, verifies SHA256 and writes `model.json`
(`models/<id>@<variant>/`). Nothing else in the toolkit touches the network.
