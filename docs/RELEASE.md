# Release

The package name is `embedding-gemma2-toolkit`. The first release, **0.1.0**,
was published to TestPyPI and PyPI on 2026-12-21 and verified by clean installs.
The current release, **0.1.1** (metadata/documentation refresh), validates the
OIDC Trusted Publishing pipeline end to end. The GitHub environments `testpypi`
and `pypi` (required reviewer `yudivian`) are already configured; configure the
PyPI/TestPyPI trusted publishers below before pushing a release tag.

The repository uses a `.venv/` and `pip` convention (no `uv.lock`). The build
backend is Hatchling. `twine>=7.0` is required for local checks because
Hatchling emits `Metadata-Version: 2.5` (PEP 639 license expression); older
Twine releases reject that metadata version.

## Pre-release checklist

1. `pyproject.toml` `version`, `embedding_toolkit.__version__`,
   `CHANGELOG.md`, `docs/models/embeddinggemma-2.md` and the release tag must
   agree (current version `0.1.1`).
2. Fast suite and docs tests pass:

   ```bash
   .venv/bin/python -m pytest -q
   .venv/bin/ruff check src tests bench examples
   ```

3. On a machine with cached variants run `etk models verify --all --json`,
   `pytest -m integration`, and the bench harness if the model or engine
   changed. Do not claim unmeasured variants (`fp32` parity is still pending).
4. Documentation builds strictly (`mkdocs build --strict`) and the README has
   only absolute links (PyPI renders it as the project long description).
5. `THIRD_PARTY_NOTICES.md`, `LICENSE` (MIT) and PyPI-safe metadata are current.

## Local build and verification

```bash
.venv/bin/python -m pip install --upgrade "build>=1.2" "twine>=7.0"
rm -rf dist build
.venv/bin/python -m build
.venv/bin/python -m twine check --strict dist/*
```

This builds `embedding_gemma2_toolkit-0.1.1.tar.gz` and
`embedding_gemma2_toolkit-0.1.1-py3-none-any.whl` into `dist/` (ignored by
git; never commit the artifacts).

The wheel must contain:

- `embedding_toolkit/` with `adapters/`, `engine/`, `py.typed`;
- the `etk` console entry point;
- `LICENSE` metadata (`License-Expression: MIT`, `License-File: LICENSE`);
- the README as `Description-Content-Type: text/markdown` and extras `onnx`,
  `media`, `server`, `tracing`.

The sdist additionally includes `docs/`, `examples/`, `bench/`, `tests/`,
`.github/`, governance files and `mkdocs.yml`.

Clean install test (no `PYTHONPATH`, base package resolves its small runtime
from PyPI):

```bash
python3 -m venv /tmp/etk-wheel
/tmp/etk-wheel/bin/python -m pip install --upgrade pip
/tmp/etk-wheel/bin/python -m pip install \
  dist/embedding_gemma2_toolkit-0.1.1-py3-none-any.whl
/tmp/etk-wheel/bin/python -m pip check
/tmp/etk-wheel/bin/etk --version
/tmp/etk-wheel/bin/etk models list --json
/tmp/etk-wheel/bin/etk doctor --json
```

With inference, media and server extras:

```bash
/tmp/etk-wheel/bin/python -m pip install \
  "dist/embedding_gemma2_toolkit-0.1.1-py3-none-any.whl[onnx,media,server,tracing]"
/tmp/etk-wheel/bin/etk models list --json
/tmp/etk-wheel/bin/etk embed --model embeddinggemma-2 --variant q8 --text "hola" --json
/tmp/etk-wheel/bin/etk serve --model embeddinggemma-2 --variant q8 --warmup --port 8016
curl -s http://127.0.0.1:8016/health
```

## Trusted publishing

The repository has two GitHub environments configured:

| Environment | Use |
| --- | --- |
| `testpypi` | TestPyPI publish |
| `pypi` | real PyPI publish; requires manual approval from `yudivian` so a tag cannot publish unreviewed |

For each environment, configure a PyPI trusted publisher from the logged-in
PyPI/TestPyPI web UI (PyPI has no API/CLI for publishing settings) with:

- owner: `gia-uh`
- repository: `embedding-gemma2-toolkit`
- workflow: `release.yml`
- environment: `testpypi` or `pypi`

No long-lived PyPI token is stored in the repository; the workflow uses GitHub
OIDC (`id-token: write`). Create the `testpypi` and `pypi` environments in
GitHub (Settings → Environments) before pushing the first tag.

## Release flow

1. Finalize the version in `pyproject.toml` and `CHANGELOG.md`; commit on `main`
   and ensure CI is green (Python 3.12/3.13 tests, lint, package build and clean
   wheel install).
2. Run the local build and clean-install checks above. Do not reuse a published
   version.
3. Create and push an annotated tag:

   ```bash
   git tag -a v0.1.1 -m "embedding-gemma2-toolkit 0.1.1"
   git push origin v0.1.1
   ```

4. `.github/workflows/release.yml` builds once, publishes to **TestPyPI**,
   verifies a clean install from TestPyPI, then publishes to **PyPI** after
   environment approval, verifies the PyPI install, and creates the GitHub
   Release with the built artifacts.
5. Verify TestPyPI before approval:

   ```bash
   python3 -m venv /tmp/etk-testpypi
   /tmp/etk-testpypi/bin/python -m pip install --upgrade pip
   /tmp/etk-testpypi/bin/python -m pip install \
     --index-url https://test.pypi.org/simple/ \
     --extra-index-url https://pypi.org/simple \
     --index-strategy unsafe-best-match embedding-gemma2-toolkit
   /tmp/etk-testpypi/bin/etk --version
   ```

   The simple indexes may lag behind uploads; if the exact version is not
   visible yet, install the wheel URL from
   `https://test.pypi.org/pypi/embedding-gemma2-toolkit/<version>/json` or
   `https://pypi.org/pypi/embedding-gemma2-toolkit/<version>/json` (the release
   workflow does this automatically).
6. After PyPI approval and publication:

   ```bash
   python3 -m venv /tmp/etk-pypi
   /tmp/etk-pypi/bin/python -m pip install --upgrade pip
   /tmp/etk-pypi/bin/python -m pip install "embedding-gemma2-toolkit[onnx]"
   /tmp/etk-pypi/bin/etk --version
   /tmp/etk-pypi/bin/etk models list --json
   ```

## Manual TestPyPI-only run

From GitHub Actions, run `release` with `target=testpypi`. It builds the
distributions, uploads to TestPyPI and verifies the TestPyPI wheel without
publishing to PyPI or creating a GitHub release.

## Version policy

- Semantic versioning starts at `0.1.0`; breaking changes before `1.0.0` still
  require a minor version bump and a changelog note.
- A published version is immutable: never re-upload or reuse a tag. Use a new
  patch version for fixes.
- Keep model/evidence changes separate from runtime fixes in release notes
  where possible.
- `etk --version` reads `embedding_toolkit.__version__`; keep it in sync with
  `pyproject.toml`.

## Release status

- **0.1.0** (2026-12-21): published and verified on PyPI and TestPyPI:
  <https://pypi.org/project/embedding-gemma2-toolkit/0.1.0/>. It was uploaded
  directly with scoped API tokens because the Trusted Publishers were not yet
  configured; the artifacts were built from commit `e5e3cde` and verified by a
  clean install from both indexes.
- GitHub environments `testpypi` and `pypi` (manual reviewer `yudivian`) are
  configured, and the trusted publishers on PyPI/TestPyPI are configured for
  this repository and workflow `release.yml`.
- **0.1.1** (2026-12-21): metadata/documentation refresh; published and
  verified on TestPyPI and PyPI through the OIDC Trusted Publishing workflow
  (`release.yml`, manual `pypi` approval, no stored tokens) with GitHub Release
  artifacts: <https://pypi.org/project/embedding-gemma2-toolkit/0.1.1/> and
  <https://github.com/gia-uh/embedding-gemma2-toolkit/releases/tag/v0.1.1>.
