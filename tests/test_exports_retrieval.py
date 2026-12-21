from __future__ import annotations

import json
import wave
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from embedding_toolkit import (
    EmbeddingIndex,
    EmbeddingSpace,
    ExportConfig,
    ExportRecord,
    InvalidDimensionsError,
    InvalidRequestError,
    SchemaMismatchError,
    apply_similarity_drop,
    cosine_scores,
    export_corpus,
    field,
    fuse_rrf,
    load_export,
    parse_filter,
    rank_by_similarity,
    write_export,
)


def _space(**overrides) -> EmbeddingSpace:
    values = {
        "model": "embeddinggemma-2",
        "variant": "q8",
        "dimensions": 768,
        "task": "universal",
        "role": None,
        "media_preprocess": {"audio_sample_rate": 16000},
    }
    values.update(overrides)
    return EmbeddingSpace(**values)


def _record(
    identifier: str, seed: int, *, modality: str = "text", metadata=None
) -> ExportRecord:
    rng = np.random.default_rng(seed)
    vector = rng.standard_normal(768).astype(np.float32)
    vector /= np.linalg.norm(vector)
    return ExportRecord(
        id=identifier, vector=vector, modality=modality, metadata=metadata or {}
    )


def test_space_identity_compatibility_and_validation() -> None:
    space = _space(task="search", role="document", media_preprocess={"a": 1})
    assert space.task == "search" and space.role == "document"
    assert (
        space.id == _space(task="search", role="document", media_preprocess={"a": 1}).id
    )
    assert (
        space.id
        != _space(
            variant="q4", task="search", role="document", media_preprocess={"a": 1}
        ).id
    )
    assert space.compatible_with(EmbeddingSpace.from_dict(space.to_dict()))
    for change in (
        {"variant": "q4"},
        {"dimensions": 256},
        {"task": "clustering"},
        {"media_preprocess": {"a": 2}},
        {"model": "other"},
    ):
        if change.get("task") == "clustering":
            other = _space(role=None, **change)
        else:
            other = _space(**{"role": "document", **change})
        assert not space.compatible_with(other)
    assert _space(task="clustering").role == "element"
    assert _space(task="universal", role="query").role is None
    with pytest.raises(InvalidDimensionsError):
        _space(dimensions=300)
    payload = space.to_dict()
    assert payload["recipe"]["task"] == "search"
    assert payload["dimensions"] == 768


def test_export_roundtrip_jsonl_and_pickle(tmp_path: Path) -> None:
    space = _space(dimensions=256)
    rng = np.random.default_rng(0)
    vector = rng.standard_normal(256).astype(np.float32)
    vector /= np.linalg.norm(vector)
    records = [
        ExportRecord(
            id="a", vector=vector, modality="text", metadata={"source": "a.txt"}
        ),
        ExportRecord(
            id="b", vector=vector * -1, modality="image", metadata={"source": "b.png"}
        ),
    ]
    jsonl_path = write_export(tmp_path / "out.jsonl", space, records)
    lines = jsonl_path.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 3
    header = json.loads(lines[0])
    assert header["format"] == "embedding-export" and header["version"] == 1
    loaded_space, loaded_records = load_export(jsonl_path, expected_space=space)
    assert loaded_space == space
    assert [item.id for item in loaded_records] == ["a", "b"]
    assert np.allclose(loaded_records[0].vector, vector)
    assert loaded_records[0].metadata == {"source": "a.txt"}
    assert loaded_records[1].modality == "image"

    pkl_path = write_export(tmp_path / "out.pkl", space, records)
    pkl_space, pkl_records = load_export(pkl_path)
    assert pkl_space == space and [item.id for item in pkl_records] == ["a", "b"]
    base64_path = write_export(
        tmp_path / "b64.jsonl", space, records, encoding_format="base64"
    )
    _, b64_records = load_export(base64_path)
    assert np.allclose(b64_records[0].vector, vector)
    encoded = records[0].to_dict(encoding_format="base64")
    assert isinstance(encoded["vector"], str)
    assert np.allclose(ExportRecord.from_dict(encoded, dimensions=256).vector, vector)

    with pytest.raises(SchemaMismatchError):
        load_export(jsonl_path, expected_space=_space(dimensions=256, variant="q4"))
    with pytest.raises(InvalidDimensionsError):
        write_export(tmp_path / "bad.jsonl", _space(dimensions=128), records)
    bad = ExportRecord(id="nan", vector=np.full(256, np.nan, dtype=np.float32))
    with pytest.raises(InvalidRequestError):
        write_export(tmp_path / "bad2.jsonl", space, [bad])
    (tmp_path / "empty.jsonl").write_text("", encoding="utf-8")
    with pytest.raises(SchemaMismatchError):
        load_export(tmp_path / "empty.jsonl")
    (tmp_path / "wrong.jsonl").write_text(
        json.dumps({"format": "other", "version": 1}) + "\n", encoding="utf-8"
    )
    with pytest.raises(SchemaMismatchError):
        load_export(tmp_path / "wrong.jsonl")
    with pytest.raises(InvalidRequestError):
        load_export(tmp_path / "missing.jsonl")


def test_retrieval_math_and_index(tmp_path: Path) -> None:
    vectors = np.array(
        [[1.0, 0.0, 0.0], [0.8, 0.6, 0.0], [0.0, 1.0, 0.0]], dtype=np.float32
    )
    query = np.array([1.0, 0.0, 0.0], dtype=np.float32)
    scores = cosine_scores(query, vectors)
    assert np.allclose(scores, [1.0, 0.8, 0.0], atol=1e-6)
    ranked = rank_by_similarity(query, vectors, top_k=2)
    assert [index for index, _ in ranked] == [0, 1]
    assert rank_by_similarity(query, vectors)[-1][0] == 2
    with pytest.raises(InvalidRequestError):
        cosine_scores(query, np.ones((2, 2), dtype=np.float32))

    fused = fuse_rrf([["a", "b", "c"], ["b", "a"]], k=60)
    assert {item[0] for item in fused} == {"a", "b", "c"}
    assert fused[0][0] in {"a", "b"}
    fused_weighted = fuse_rrf([["a", "b"], ["b", "a"]], weights=[0.0, 1.0])
    assert fused_weighted[0][0] == "b"
    with pytest.raises(InvalidRequestError):
        fuse_rrf([["a"]], weights=[1, 2])
    pairs = [("a", 0.9), ("b", 0.8), ("c", 0.5), ("d", 0.1)]
    assert [item[0] for item in apply_similarity_drop(pairs, drop=0.15)] == ["a", "b"]
    assert [
        item[0] for item in apply_similarity_drop(pairs, drop=None, min_score=0.5)
    ] == ["a", "b", "c"]
    assert apply_similarity_drop([]) == []

    space = _space(dimensions=128)

    def v128(*head: float) -> np.ndarray:
        array = np.zeros(128, dtype=np.float32)
        array[: len(head)] = head
        return array

    records = [
        ExportRecord(
            id="d1",
            vector=v128(1.0, 0.0, 0.0),
            modality="text",
            metadata={"lang": "es", "year": 2024},
        ),
        ExportRecord(
            id="i1",
            vector=v128(0.9, 0.1, 0.0),
            modality="image",
            metadata={"lang": "en", "year": 2020},
        ),
        ExportRecord(
            id="d2",
            vector=v128(0.0, 1.0, 0.0),
            modality="text",
            metadata={"lang": "es", "year": 2019},
        ),
    ]
    path = write_export(tmp_path / "index.jsonl", space, records)
    index = EmbeddingIndex.from_export(path, expected_space=space)
    query128 = v128(1.0, 0.0, 0.0)
    hits = index.search(query128, top_k=3)
    assert [hit.id for hit in hits] == ["d1", "i1", "d2"]
    assert index.search(query128, modality="image")[0].id == "i1"
    filter_obj = field("lang").eq("es") & field("year").gte(2020)
    assert [hit.id for hit in index.search(query128, filter=filter_obj)] == ["d1"]
    assert [hit.id for hit in index.search(query128, drop=0.05, top_k=5)] == [
        "d1",
        "i1",
    ]
    with pytest.raises(SchemaMismatchError):
        index.search(np.ones(4, dtype=np.float32))
    assert index.search(query128, modality="audio") == []


def test_filters_and_serialization_roundtrip() -> None:
    record = {
        "modality": "image",
        "lang": "es",
        "score": 0.8,
        "meta": {"author": "ana"},
        "tags": ["a", "b"],
    }
    cases = [
        (field("modality").eq("image"), True),
        (field("modality").eq("text"), False),
        (field("modality").ne("text"), True),
        (field("score").gt(0.5), True),
        (field("score").gte(0.8), True),
        (field("score").lt(0.8), False),
        (field("score").lte(0.8), True),
        (field("lang").in_(["es", "en"]), True),
        (field("tags").contains("a"), True),
        (field("tags").contains("z"), False),
        (field("meta.author").startswith("an"), True),
        (field("meta.author").endswith("na"), True),
        (field("meta.author").eq("ana"), True),
        (field("missing").exists(), False),
        (field("missing").missing(), True),
        (~field("modality").eq("image"), False),
        (field("modality").eq("image") & field("lang").eq("es"), True),
        (field("modality").eq("text") | field("lang").eq("es"), True),
        (field("modality").eq("text") | field("lang").eq("en"), False),
        (field("missing").ne("x"), True),
        (field("score").gt("not-a-number"), False),
    ]
    for predicate, expected in cases:
        assert predicate.matches(record) is expected, predicate.to_dict()
        assert parse_filter(predicate.to_dict()).matches(record) is expected
    with pytest.raises(InvalidRequestError):
        parse_filter({"op": "unknown"})
    with pytest.raises(InvalidRequestError):
        parse_filter({"op": "and", "filters": []})
    with pytest.raises(InvalidRequestError):
        parse_filter({"op": "eq"})
    with pytest.raises(InvalidRequestError):
        parse_filter({"op": "bogus", "field": "x"})
    with pytest.raises(InvalidRequestError):
        field("x").eq("y") & "not-a-filter"  # type: ignore[operator]


def _write_wav(path: Path, seconds: float = 1.0, sample_rate: int = 16000) -> None:
    samples = int(seconds * sample_rate)
    data = np.zeros(samples, dtype=np.int16)
    with wave.open(str(path), "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(sample_rate)
        handle.writeframes(data.tobytes())


def _make_corpus(root: Path) -> None:
    (root / "docs").mkdir(parents=True)
    (root / "docs" / "a.txt").write_text(
        "uno dos tres cuatro cinco seis", encoding="utf-8"
    )
    (root / "docs" / "b.md").write_text("texto corto", encoding="utf-8")
    Image.new("RGB", (12, 12), (10, 20, 30)).save(root / "image.png")
    _write_wav(root / "audio.wav", seconds=1.0)
    (root / "fake.mp4").write_bytes(b"not-a-real-video")
    (root / "ignored.bin").write_bytes(b"\x00\x01")


def test_export_incremental_and_incompatible_space(tmp_path: Path, fake_model) -> None:
    root = tmp_path / "corpus"
    _make_corpus(root)
    output = tmp_path / "export.jsonl"
    config = ExportConfig(
        task="universal",
        dimensions=256,
        chunk_size=3,
        chunk_overlap=1,
        audio_segment_seconds=0.4,
        video_clip_frames=2,
        modalities=("text", "image", "audio", "video"),
    )
    with pytest.raises(InvalidRequestError):
        ExportConfig(chunk_size=0)
    with pytest.raises(InvalidRequestError):
        ExportConfig(chunk_overlap=5, chunk_size=5)
    with pytest.raises(InvalidRequestError):
        ExportConfig(audio_segment_seconds=0)
    with pytest.raises(InvalidRequestError):
        ExportConfig(video_fps=0)
    with pytest.raises(InvalidRequestError):
        ExportConfig(modalities=("text", "bogus"))
    with pytest.raises(InvalidRequestError):
        ExportConfig(task="search", role="query")

    # Mock video decoding so the test does not need a codec.
    import embedding_toolkit.exporter as exporter_module

    frames = [np.zeros((8, 8, 3), dtype=np.uint8) for _ in range(5)]
    original_normalize = exporter_module.normalize_video_item
    exporter_module.normalize_video_item = lambda path, fps=1.0, max_frames=32: list(
        frames
    )  # type: ignore[assignment]
    try:
        progress_calls: list[tuple[int, int]] = []
        summary = export_corpus(
            fake_model,
            root,
            output,
            config,
            incremental=False,
            progress=lambda done, total: progress_calls.append((done, total)),
        )
    finally:
        exporter_module.normalize_video_item = original_normalize  # type: ignore[assignment]
    assert (
        summary.count > 0 and summary.embedded == summary.count and summary.reused == 0
    )
    assert summary.counts_by_modality["text"] >= 4
    assert summary.counts_by_modality["image"] == 1
    assert summary.counts_by_modality["audio"] == 3
    assert summary.counts_by_modality["video"] == 3
    assert progress_calls and progress_calls[-1] == (5, 5)
    space, records = load_export(output)
    assert space.model == "embeddinggemma-2" and space.variant == "q8"
    assert space.task == "universal" and space.role is None
    assert space.dimensions == 256 and space.native_dimensions == 768
    assert space.media_preprocess["chunk_size_tokens"] == 3
    assert all(record.vector.shape == (256,) for record in records)
    assert all(record.metadata["source"] for record in records)
    text_records = [
        record
        for record in records
        if record.modality == "text" and record.metadata["source"] == "docs/a.txt"
    ]
    assert len(text_records) >= 2
    assert [record.metadata["chunk_index"] for record in text_records] == list(
        range(len(text_records))
    )
    assert all(len(record.id.split("#chunk")[0]) > 0 for record in text_records)
    image_record = next(record for record in records if record.modality == "image")
    assert image_record.id == "image.png" and image_record.metadata["width"] == 12
    audio_records = [record for record in records if record.modality == "audio"]
    assert [record.id for record in audio_records] == [
        "audio.wav#seg0000",
        "audio.wav#seg0001",
        "audio.wav#seg0002",
    ]
    assert (
        audio_records[0].metadata["start_s"] == 0.0
        and audio_records[-1].metadata["end_s"] == 1.0
    )
    video_records = [record for record in records if record.modality == "video"]
    assert [record.id for record in video_records] == [
        "fake.mp4#clip0000",
        "fake.mp4#clip0001",
        "fake.mp4#clip0002",
    ]
    assert [record.metadata["frames"] for record in video_records] == [2, 2, 1]

    # Incremental re-export reuses everything when nothing changed.
    exporter_module.normalize_video_item = lambda path, fps=1.0, max_frames=32: list(
        frames
    )  # type: ignore[assignment]
    try:
        again = export_corpus(fake_model, root, output, config, incremental=True)
    finally:
        exporter_module.normalize_video_item = original_normalize  # type: ignore[assignment]
    assert (
        again.reused == again.count
        and again.embedded == 0
        and again.count == summary.count
    )

    # Modify, delete and add files.
    (root / "docs" / "a.txt").write_text(
        "uno dos tres cuatro cinco seis siete ocho", encoding="utf-8"
    )
    (root / "docs" / "b.md").unlink()
    (root / "new.md").write_text("archivo nuevo", encoding="utf-8")
    exporter_module.normalize_video_item = lambda path, fps=1.0, max_frames=32: list(
        frames
    )  # type: ignore[assignment]
    try:
        changed = export_corpus(fake_model, root, output, config, incremental=True)
    finally:
        exporter_module.normalize_video_item = original_normalize  # type: ignore[assignment]
    _, changed_records = load_export(output)
    sources = {record.metadata["source"] for record in changed_records}
    assert "docs/b.md" not in sources and "new.md" in sources
    assert changed.embedded > 0 and changed.reused > 0
    assert not any(
        record.metadata["source"] == "docs/b.md" for record in changed_records
    )
    a_records = [
        record
        for record in changed_records
        if record.metadata["source"] == "docs/a.txt"
    ]
    assert len(a_records) >= len(text_records)

    # Incompatible incremental space is refused, never mixed.
    search_config = ExportConfig(
        task="search",
        dimensions=256,
        chunk_size=3,
        chunk_overlap=1,
        audio_segment_seconds=0.4,
        video_clip_frames=2,
        modalities=("text",),
    )
    with pytest.raises(SchemaMismatchError):
        export_corpus(fake_model, root, output, search_config, incremental=True)
    fresh = export_corpus(fake_model, root, output, search_config, incremental=False)
    fresh_space, fresh_records = load_export(output)
    assert fresh.space.task == "search" and fresh.space.role == "document"
    assert fresh_space == fresh.space
    assert all(record.modality == "text" for record in fresh_records)
    assert (
        any(
            formatted and formatted.startswith("title: docs/a.txt | text: ")
            for formatted in fake_model._adapter.formatted_texts
        )
        if getattr(fake_model, "_adapter", None)
        else True
    )

    with pytest.raises(InvalidRequestError):
        export_corpus(fake_model, tmp_path / "missing", output)
