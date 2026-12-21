from __future__ import annotations

import json
import re
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]

REQUIRED_DOCS = [
    "README.md",
    "CHANGELOG.md",
    "CONTRIBUTING.md",
    "SECURITY.md",
    "THIRD_PARTY_NOTICES.md",
    "LICENSE",
    "mkdocs.yml",
    "docs/index.md",
    "docs/QUICKSTART.md",
    "docs/INSTALLATION.md",
    "docs/CORE.md",
    "docs/LIBRARY.md",
    "docs/EXAMPLES.md",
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
    "docs/models/README.md",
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
    links = re.findall(r"\]\(([^)]+)\)", index)
    assert links
    for link in links:
        if link.startswith(("http://", "https://", "mailto:", "#")):
            continue
        assert (ROOT / "docs" / link.split("#", 1)[0]).is_file(), link


def test_local_markdown_links_resolve() -> None:
    pages = [
        ROOT / "README.md",
        ROOT / "CONTRIBUTING.md",
        ROOT / "SECURITY.md",
        *sorted((ROOT / "docs").rglob("*.md")),
    ]
    pattern = re.compile(r"\]\(([^)\s]+)")
    for page in pages:
        text = page.read_text(encoding="utf-8")
        for link in pattern.findall(text):
            if link.startswith(("http://", "https://", "mailto:", "#")):
                continue
            target = link.split("#", 1)[0]
            if not target or not target.endswith((".md", ".py")):
                continue
            assert (page.parent / target).resolve().is_file(), f"{page}: {link}"


def test_mkdocs_nav_files_exist() -> None:
    config = yaml.safe_load((ROOT / "mkdocs.yml").read_text(encoding="utf-8"))
    docs_dir = ROOT / config["docs_dir"]

    def walk(node: object) -> list[str]:
        if isinstance(node, str):
            return [node]
        if isinstance(node, list):
            found: list[str] = []
            for item in node:
                found.extend(walk(item))
            return found
        if isinstance(node, dict):
            found = []
            for value in node.values():
                found.extend(walk(value))
            return found
        return []

    pages = [item for item in walk(config["nav"]) if item.endswith(".md")]
    assert "index.md" in pages and "EXAMPLES.md" in pages
    for page in pages:
        assert (docs_dir / page).is_file(), page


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


def test_examples_guide_matches_shipped_scripts() -> None:
    guide = (ROOT / "docs" / "EXAMPLES.md").read_text(encoding="utf-8")
    scripts = sorted(path.name for path in (ROOT / "examples").glob("*.py"))
    expected = [
        "classify.py",
        "export_search.py",
        "hybrid_views.py",
        "multimodal.py",
        "quickstart.py",
    ]
    assert scripts == expected
    for name in scripts:
        assert name in guide, name


def test_performance_boundary_is_documented() -> None:
    bench = (ROOT / "docs" / "BENCH.md").read_text(encoding="utf-8")
    faq = (ROOT / "docs" / "FAQ.md").read_text(encoding="utf-8")
    for marker in (
        "threads=\"auto\"",
        "MatMulNBits",
        "OpenVINO",
        "accuracy_level=4",
        "LiteRT-LM",
        "CPU-Max",
        "Requantization",
    ):
        assert marker in bench, marker
    assert "ONNX Runtime CPU is the ceiling" in bench
    assert "ONNX Runtime CPU is the ceiling" in faq
    assert "140" in faq and "280" in faq


def test_packaging_metadata_and_pypi_safe_readme() -> None:
    import tomllib

    from embedding_toolkit import __version__

    project = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))[
        "project"
    ]
    assert project["name"] == "embedding-gemma2-toolkit"
    assert project["version"] == __version__ == "0.1.1"
    assert project["license"] == "MIT"
    assert "tokenizers>=0.19,<1" in project["optional-dependencies"]["onnx"]
    assert project["scripts"]["etk"] == "embedding_toolkit.cli:main"
    assert (ROOT / "src" / "embedding_toolkit" / "py.typed").is_file()
    assert (ROOT / ".github" / "workflows" / "release.yml").is_file()
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    links = re.findall(r"\]\(([^)]+)\)", readme)
    relative = [
        link
        for link in links
        if not link.startswith(("http://", "https://", "#", "mailto:"))
    ]
    assert relative == []


def test_bench_suite_is_valid_jsonl() -> None:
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
