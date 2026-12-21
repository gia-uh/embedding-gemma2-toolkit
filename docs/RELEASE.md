# Release checklist

1. Ensure `pyproject.toml` version, `embedding_toolkit.__version__`,
   `CHANGELOG.md` and model card agree.
2. Run `pytest` (fast suite; no model downloads, no network).
3. On a machine with cached variants run:
   - `etk models verify --all --json` for each variant;
   - `pytest -m integration`;
   - `python bench/run.py --variants q8,q4-a8,q4 --baseline fp32 --out bench/results/<date>.json`;
   - fill `verified_at`, parity and latency in the catalog/model card only when
     measurements actually exist.
4. Check documentation examples (CLI `--help`, library snippets) and
   `THIRD_PARTY_NOTICES.md` licenses.
5. Build distributions: `python -m build` (hatchling configured) and smoke
   install the wheel in a fresh environment with `.[onnx]`.
6. Tag and push; never commit weights, media fixtures or caches.
