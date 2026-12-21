from __future__ import annotations

import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]

REQUIRED_DOCS = [
    "README.md",
    "CHANGELOG.md",
    "THIRD_PARTY_NOTICES.md",
    "LICENSE",
    "docs/index.md",
    "docs/QUICKSTART.md",
    "docs/INSTALLATION.md",
    "docs/CORE.md",
    "docs/LIBRARY.md",
    "docs/CLI.md",
    "docs/REST.md",
    "docs/MODELS.md",
    "docs/VARIANTS.md",
    "docs/RECIPES.md",
    "docs/HYBRID.md",
    "docs/EXPORT.md",
    "docs/OPERATIONS.md",
    "docs/BENCH.md",
    "docs/TROUBLESHOOTING.md",
    "docs/FAQ.md",
    "docs/GLOSSARY.md",
    "docs/RELEASE.md",
    "docs/models/embeddinggemma-2.md",
    "bench/README.md",
]


@pytest.mark.parametrize("relative", REQUIRED_DOCS)
def test_required_doc_exists_and_non_empty(relative: str) -> None:
    path = ROOT / relative
    assert path.is_file(), relative
    assert path.read_text(encoding="utf-8").strip(), relative


def test_docs_index_links_resolve() -> None:
    index = (ROOT / "docs" / "index.md").read_text(encoding="utf-8")
    links = re.findall(r"\]\(([^)#]+)\)", index)
    assert links
    for link in links:
        assert (ROOT / "docs" / link).is_file(), link


def test_model_card_and_notices_cover_contract() -> None:
    card = (ROOT / "docs" / "models" / "embeddinggemma-2.md").read_text(
        encoding="utf-8"
    )
    assert "embeddinggemma-2" in card
    assert "daa72c51243991dfcaf9f9137d2c573d8f7790c0" in card
    assert "Apache-2.0" in card
    assert "q4-a8" in card and "q8" in card
    assert "Not yet measured" in card
    notices = (ROOT / "THIRD_PARTY_NOTICES.md").read_text(encoding="utf-8")
    assert "EmbeddingGemma 2" in notices and "Apache" in notices
    assert "MIT" in notices


def test_examples_are_valid_python() -> None:
    for path in sorted((ROOT / "examples").glob("*.py")):
        compile(path.read_text(encoding="utf-8"), str(path), "exec")


def test_bench_suite_is_valid_jsonl() -> None:
    import json

    lines = [
        line
        for line in (ROOT / "bench" / "suites" / "embed_probes.jsonl")
        .read_text(encoding="utf-8")
        .splitlines()
        if line.strip()
    ]
    assert len(lines) >= 10
    probes = [json.loads(line) for line in lines]
    assert all("id" in probe and "modality" in probe for probe in probes)
