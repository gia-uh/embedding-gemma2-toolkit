from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from embedding_toolkit import EmbeddingModel, SchemaMismatchError, ViewStore
from embedding_toolkit.errors import InvalidRequestError
from tests.conftest import FakeAdapter


def test_universal_ingest_add_view_and_media_sharing(
    tmp_path: Path, fake_model: EmbeddingModel, fake_adapter: FakeAdapter
) -> None:
    store_root = tmp_path / "views-store"
    store = ViewStore(store_root, fake_model)
    assert (store_root / "views" / "universal" / "manifest.json").is_file()
    manifest = store.manifest("universal")
    assert manifest["format"] == "embedding-toolkit-view"
    assert manifest["task"] == "universal" and manifest["role"] is None
    assert manifest["model"] == "embeddinggemma-2" and manifest["variant"] == "q8"
    assert manifest["stored_dimensions"] == 768

    image = Image.new("RGB", (8, 8), (255, 0, 0))
    store.ingest("doc1", text="hola mundo", title="Doc 1", metadata={"kind": "note"})
    store.ingest("img1", images=[image], metadata={"kind": "photo"})
    assert store.ids("universal") == ["doc1", "img1"]
    assert store.source("doc1").modality == "text"
    assert store.source("img1").modality == "image"
    universal_vectors = {
        file.name: file for file in (store_root / "views" / "universal").iterdir()
    }
    assert {"manifest.json", "ids.json", "vectors.npy"} <= set(universal_vectors)
    # Same media vector is reused across views without re-embedding.
    calls_before = len(fake_adapter.requests)
    search_manifest = store.add_view("search", task="search")
    assert search_manifest["task"] == "search" and search_manifest["role"] == "document"
    assert len(fake_adapter.requests) == calls_before + 1  # only doc1 re-embedded
    call = fake_adapter.requests[-1]
    assert call.text == "title: Doc 1 | text: hola mundo"
    ids = store.ids("search")
    assert ids == ["doc1", "img1"]
    universal_matrix = np.load(store_root / "views" / "universal" / "vectors.npy")
    search_matrix = np.load(store_root / "views" / "search" / "vectors.npy")
    assert np.allclose(universal_matrix[1], search_matrix[1])
    assert not np.allclose(universal_matrix[0], search_matrix[0])
    assert search_matrix.shape == (2, 768)

    hits = store.query("search", text="hola", top_k=5)
    assert [hit.id for hit in hits] and hits[0].view == "search"
    assert fake_adapter.requests[-1].text == "task: search result | query: hola"
    assert hits[0].score >= hits[-1].score
    assert hits[0].metadata.get("kind") in {"note", "photo"}
    universal_hits = store.query("universal", text="hola", top_k=5)
    assert fake_adapter.requests[-1].text == "hola"
    assert {hit.id for hit in universal_hits} == {"doc1", "img1"}
    with pytest.raises(SchemaMismatchError):
        store.query("missing", text="hola")
    with pytest.raises(SchemaMismatchError):
        store.add_view("search", task="search")
    with pytest.raises(InvalidRequestError):
        store.add_view("Bad Name", task="clustering")
    with pytest.raises(InvalidRequestError):
        store.add_view("universal", task="clustering")
    with pytest.raises(InvalidRequestError):
        store.add_view("not-universal", task="universal")
    with pytest.raises(InvalidRequestError):
        store.add_view("query-view", task="search", role="query")

    # Symmetric view re-embeds texts and reuses media.
    calls_before = len(fake_adapter.requests)
    clustering = store.add_view("clustering", task="clustering")
    assert clustering["role"] == "element"
    assert len(fake_adapter.requests) == calls_before + 1
    assert fake_adapter.requests[-1].text == "task: clustering | query: hola mundo"
    hits = store.query("clustering", text="hola mundo")
    assert fake_adapter.requests[-1].text == "task: clustering | query: hola mundo"
    assert {hit.id for hit in hits} == {"doc1", "img1"}

    # Query with media is raw in any view and does not require text.
    calls_before = len(fake_adapter.requests)
    media_hits = store.query("search", images=[image], top_k=2)
    assert len(media_hits) == 2
    assert fake_adapter.requests[-1].text is None


def test_update_delete_dimensions_and_persistence(
    tmp_path: Path, fake_model: EmbeddingModel, fake_adapter: FakeAdapter
) -> None:
    store_root = tmp_path / "views-store"
    store = ViewStore(store_root, fake_model)
    store.ingest("doc1", text="hola mundo", metadata={"v": 1})
    store.ingest("doc2", text="texto distinto")
    store.add_view("similarity", task="similarity")
    store.ingest("doc1", text="texto actualizado", metadata={"v": 2})
    assert store.source("doc1").metadata["v"] == 2
    assert store.ids("universal") == ["doc1", "doc2"]
    assert store.ids("similarity") == ["doc1", "doc2"]
    # Updating recomputed doc1 in both views.
    calls = [request.text for request in fake_adapter.requests[-2:]]
    assert "texto actualizado" in calls[0]
    assert "task: sentence similarity | query: texto actualizado" in calls[1]

    after = store.set_dimensions("similarity", 256)
    assert after["dimensions"] == 256
    assert store.manifest("similarity")["dimensions"] == 256
    hits = store.query("similarity", text="texto actualizado", top_k=2)
    assert len(hits) == 2
    with pytest.raises(InvalidRequestError):
        store.set_dimensions("similarity", 300)

    assert store.delete("doc1") is True
    assert store.ids("universal") == ["doc2"]
    assert store.ids("similarity") == ["doc2"]
    assert store.delete("doc1") is False
    assert store.source("doc1") is None
    with pytest.raises(InvalidRequestError):
        store.ingest("", text="x")

    # Filter by metadata in queries
    hits = store.query(
        "universal", text="texto", filter=lambda record: record.get("id") == "doc2"
    )
    assert [hit.id for hit in hits] == ["doc2"]

    # Reload persistence
    reloaded = ViewStore(store_root, fake_model)
    assert reloaded.ids("universal") == ["doc2"]
    assert reloaded.ids("similarity") == ["doc2"]
    assert reloaded.manifest("similarity")["dimensions"] == 256
    assert reloaded.query("universal", text="texto")[0].id == "doc2"

    # Incompatible variant cannot open the same store.
    other = EmbeddingModel(
        "embeddinggemma-2", adapter=FakeAdapter(), variant="q4", home=tmp_path / "home2"
    )
    with pytest.raises(SchemaMismatchError):
        ViewStore(store_root, other)


def test_media_source_persistence_and_mixed_source(
    tmp_path: Path, fake_model: EmbeddingModel, fake_adapter: FakeAdapter
) -> None:
    store_root = tmp_path / "views-media"
    store = ViewStore(store_root, fake_model)
    image = Image.new("RGB", (8, 8), (0, 255, 0))
    wave = np.zeros(160, dtype=np.float32)
    store.ingest("img", images=[image], metadata={"w": 8})
    store.ingest("aud", audio=[wave])
    store.ingest("mixed", text="hola <|image|>", images=[image])
    assert store.source("img").is_media_only is True
    assert store.source("mixed").is_media_only is False
    reloaded = ViewStore(store_root, fake_model)
    assert reloaded.ids("universal") == ["img", "aud", "mixed"]
    assert reloaded.source("img").modality == "image"
    assert reloaded.source("aud").modality == "audio"
    assert reloaded.source("mixed").modality == "mixed"
    calls_before = len(fake_adapter.requests)
    reloaded.add_view("search", task="search")
    assert len(fake_adapter.requests) == calls_before + 1  # only mixed re-embedded
    assert np.allclose(
        np.load(store_root / "views" / "universal" / "vectors.npy")[0],
        np.load(store_root / "views" / "search" / "vectors.npy")[0],
    )
    assert reloaded.source("mixed").text == "hola <|image|>"
