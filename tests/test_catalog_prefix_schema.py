from __future__ import annotations

import pytest

from embedding_toolkit import ModelStore, catalog
from embedding_toolkit.errors import ModelNotFoundError
from embedding_toolkit.prefixes import (
    RECIPES,
    TASKS,
    format_text,
    normalize_role,
    normalize_task,
    recipe_payload,
)
from embedding_toolkit.schema import (
    ALLOWED_DIMENSIONS,
    EmbeddingRequest,
    normalize_request,
    validate_dimensions,
)
from embedding_toolkit.errors import InvalidDimensionsError, InvalidRequestError


def test_catalog_has_one_engine_and_four_variants() -> None:
    assert len(catalog.CATALOG) == 1
    model = catalog.get("embeddinggemma-2")
    assert model is not None
    assert model.adapter == "embeddinggemma2"
    assert model.license == "Apache-2.0"
    assert [variant.name for variant in model.variants] == ["q8", "q4-a8", "q4", "fp32"]
    assert model.default_variant is not None and model.default_variant.name == "q8"
    by_name = {variant.name: variant for variant in model.variants}
    assert by_name["q8"].verified_at == "2026-12-21"
    assert by_name["q4-a8"].parity and by_name["q4-a8"].parity["baseline"] == "q8"
    assert by_name["q4"].verified_at == "2026-12-21"
    assert by_name["fp32"].verified_at is None and by_name["fp32"].parity is None
    roles = {variant.name: variant.role for variant in model.variants}
    assert roles == {"q8": "default", "q4-a8": "edge", "q4": "edge", "fp32": "quality"}
    for variant in model.variants:
        assert variant.revision == catalog.REVISION
        assert {"text", "vision", "audio", "tokenizer", "config"} <= set(variant.files)
        assert {"text", "vision", "audio"} <= set(variant.sha256)
        assert len(variant.extra_files) == 3
        assert all(path in variant.extra_sha256 for path in variant.extra_files)
        assert 450 <= variant.size_mb <= 3000
    assert 840 <= model.variants[0].size_mb <= 860
    assert 615 <= model.variants[1].size_mb <= 635
    assert 460 <= model.variants[2].size_mb <= 485
    assert 2900 <= model.variants[3].size_mb <= 2950
    payload = model.info.to_dict()
    assert payload["id"] == "embeddinggemma-2"
    assert payload["default_variant"] == "q8"
    assert payload["capabilities"]["native_dimensions"] == 768
    assert "image" in payload["capabilities"]["modalities"]
    assert "video" in payload["capabilities"]["modalities"]


def test_catalog_alias_and_variant_selection() -> None:
    assert catalog.parse_alias("embeddinggemma-2") == ("embeddinggemma-2", None)
    assert catalog.parse_alias("embeddinggemma-2@q4") == ("embeddinggemma-2", "q4")
    with pytest.raises(ModelNotFoundError):
        catalog.parse_alias("bad@")
    model = catalog.get("embeddinggemma-2@q4-a8")
    assert model is not None and model.id == "embeddinggemma-2"
    assert catalog.select_variant(model, None).name == "q8"
    assert catalog.select_variant(model, "fp32").name == "fp32"
    with pytest.raises(ModelNotFoundError):
        catalog.select_variant(model, "fp16")


def test_prefixes_contract() -> None:
    assert normalize_task(None) == "universal"
    assert normalize_task("none") == "universal"
    assert normalize_task("sentence-similarity") == "similarity"
    with pytest.raises(InvalidRequestError):
        normalize_task("unknown")
    assert format_text("hola") == "hola"
    assert (
        format_text("hola", task="search", role="query")
        == "task: search result | query: hola"
    )
    assert (
        format_text("hola", task="search", role="document", title="Título")
        == "title: Título | text: hola"
    )
    assert (
        format_text("hola", task="search", role="document")
        == "title: none | text: hola"
    )
    assert (
        format_text("code", task="code", role="document", title="a.py")
        == "title: a.py | text: code"
    )
    assert (
        format_text("claim", task="fact_check", role="query")
        == "task: fact checking | query: claim"
    )
    assert (
        format_text("q", task="qa", role="query")
        == "task: question answering | query: q"
    )
    assert format_text("x", task="clustering") == "task: clustering | query: x"
    assert format_text("x", task="classification") == "task: classification | query: x"
    assert format_text("x", task="similarity") == "task: sentence similarity | query: x"
    assert normalize_role("similarity", None) == "element"
    assert normalize_role("search", "DOCUMENT") == "document"
    with pytest.raises(InvalidRequestError):
        normalize_role("search", None)
    with pytest.raises(InvalidRequestError):
        format_text("x", task="search")
    with pytest.raises(InvalidRequestError):
        format_text("   ", task="search", role="query")
    with pytest.raises(InvalidRequestError):
        format_text("x", task="similarity", role="bogus")
    payload = recipe_payload("search", "query")
    assert payload["task"] == "search" and payload["symmetric"] is False
    assert recipe_payload("clustering")["role"] == "element"
    assert TASKS[0] == "universal" and set(TASKS) == set(RECIPES)


def test_schema_dimensions_and_request_modality() -> None:
    assert ALLOWED_DIMENSIONS == (128, 256, 512, 768)
    assert validate_dimensions(None) == 768
    assert validate_dimensions(256) == 256
    for bad in (64, 300, True, "256"):
        with pytest.raises(InvalidDimensionsError):
            validate_dimensions(bad)  # type: ignore[arg-type]
    request = normalize_request(text="hola")
    assert isinstance(request, EmbeddingRequest)
    assert request.modality == "text" and request.has_media is False
    assert request.dimensions == 768
    assert normalize_request(text="hi", images=object()).modality == "mixed"
    assert normalize_request(images=[object(), object()]).modality == "image"
    assert normalize_request(audio=[1, 2, 3]).modality == "audio"
    assert len(normalize_request(audio=[1, 2, 3]).audio) == 1
    assert len(normalize_request(audio=[b"a", b"b"]).audio) == 2
    frames = [object(), object()]
    single_video = normalize_request(video=frames)
    assert single_video.modality == "video" and len(single_video.videos) == 1
    nested = normalize_request(videos=[frames, [object()]])
    assert len(nested.videos) == 2
    with pytest.raises(InvalidRequestError):
        normalize_request()
    with pytest.raises(InvalidRequestError):
        normalize_request(text="")
    with pytest.raises(InvalidRequestError):
        normalize_request(text="x", dimensions=300)


def test_store_creates_config_and_empty_cache(tmp_path) -> None:
    store = ModelStore(home=tmp_path / "h")
    assert (tmp_path / "h" / "config.json").is_file()
    assert store.entries() == []
    assert store.current() is None
    assert store.models_dir == tmp_path / "h" / "models"
    with pytest.raises(ModelNotFoundError):
        store.use("embeddinggemma-2", "nope")
    store.use("embeddinggemma-2", "q4")
    assert store.current() == "embeddinggemma-2"
    assert store.current_variant() == "q4"
    with pytest.raises(ModelNotFoundError):
        store.use("does-not-exist")
