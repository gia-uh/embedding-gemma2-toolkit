from __future__ import annotations

import asyncio
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from embedding_toolkit import (
    AdapterNotAvailableError,
    Capabilities,
    EmbeddingModel,
    ModelNotDownloadedError,
    ModelNotFoundError,
    TruncationError,
    UnsupportedCapabilityError,
)
from embedding_toolkit.errors import InvalidRequestError
from tests.conftest import FakeAdapter


def test_universal_default_and_explicit_recipes(
    fake_model: EmbeddingModel, fake_adapter: FakeAdapter
) -> None:
    assert fake_model.is_loaded is False
    result = fake_model.embed("hola mundo")
    assert fake_model.is_loaded is True
    request = fake_adapter.requests[-1]
    assert request.text == "hola mundo"
    assert request.task is None and request.role is None
    assert result.task == "universal" and result.role is None
    assert result.dimensions == 768 and result.vector.shape == (768,)
    assert np.isclose(np.linalg.norm(result.vector), 1.0, atol=1e-6)
    assert result.modality == "text"
    assert result.model == "embeddinggemma-2" and result.variant == "q8"
    assert result.adapter == "fake"
    assert result.usage.text_tokens == 2
    assert result.latency_ms is not None and result.request_id
    payload = result.to_dict(include_vector=False)
    assert payload["dimensions"] == 768 and "vector" not in payload
    base64_payload = result.to_dict(encoding_format="base64")
    assert isinstance(base64_payload["embedding"], str)

    query = fake_model.embed_query("hola")
    assert query.task == "search" and query.role == "query"
    assert fake_adapter.formatted_texts[-1] == "task: search result | query: hola"
    document = fake_model.embed_document("hola", title="Doc 1")
    assert document.role == "document"
    assert fake_adapter.formatted_texts[-1] == "title: Doc 1 | text: hola"
    clustering = fake_model.embed_text("hola", task="clustering")
    assert clustering.task == "clustering" and clustering.role is None
    assert fake_adapter.formatted_texts[-1] == "task: clustering | query: hola"
    similarity = fake_model.embed_text("hola", task="sentence similarity")
    assert similarity.task == "similarity"
    universal_with_title = fake_model.embed_text("hola", title="Ignored")
    assert fake_adapter.formatted_texts[-1] == "hola"
    assert universal_with_title.task == "universal"


def test_dimensions_and_mrl_renormalization(tmp_path: Path) -> None:
    adapter = FakeAdapter()
    model = EmbeddingModel(
        "embeddinggemma-2",
        adapter=adapter,
        variant="q8",
        home=tmp_path / "h",
        dimensions=256,
    )
    result = model.embed_text("hola")
    assert result.dimensions == 256 and result.vector.shape == (256,)
    assert adapter.requests[-1].dimensions == 256
    assert np.isclose(np.linalg.norm(result.vector), 1.0, atol=1e-6)
    override = model.embed_text("hola", dimensions=128)
    assert override.dimensions == 128 and override.vector.shape == (128,)
    assert np.isclose(np.linalg.norm(override.vector), 1.0, atol=1e-6)
    with pytest.raises(InvalidRequestError):
        model.embed_text("hola", dimensions=300)


def test_validation_happens_before_loading(
    fake_model: EmbeddingModel, fake_adapter: FakeAdapter
) -> None:
    with pytest.raises(InvalidRequestError):
        fake_model.embed_text("hola", task="search")  # asymmetric task needs role
    assert fake_adapter.requests == []
    with pytest.raises(InvalidRequestError):
        fake_model.embed_text("hola", task="does-not-exist")
    with pytest.raises(InvalidRequestError):
        fake_model.embed_text("")
    with pytest.raises(InvalidRequestError):
        fake_model.embed_text("hola", task="similarity", role="bogus")
    assert fake_adapter.requests == []
    with pytest.raises(InvalidRequestError):
        fake_model.embed(None)  # type: ignore[arg-type]


def test_capabilities_enforced(tmp_path: Path) -> None:
    adapter = FakeAdapter(
        capabilities=Capabilities(
            modalities=("text",),
            tasks=("universal",),
            dimensions=(768,),
        )
    )
    model = EmbeddingModel(
        "embeddinggemma-2", adapter=adapter, variant="q8", home=tmp_path / "h"
    )
    assert model.capabilities.modalities == ("text",)
    assert model.embed("hola").dimensions == 768
    with pytest.raises(UnsupportedCapabilityError):
        model.embed_image(Image.new("RGB", (8, 8)))
    with pytest.raises(UnsupportedCapabilityError):
        model.embed_text("hola", task="search", role="query")
    with pytest.raises(UnsupportedCapabilityError):
        model.embed_text("hola", dimensions=128)
    assert adapter.requests and adapter.requests[-1].task is None


def test_truncation_and_strict_mode(fake_model: EmbeddingModel) -> None:
    result = fake_model.embed_text("[TRUNCATE] texto")
    assert result.truncated is True
    assert "fake truncation" in result.warnings
    with pytest.raises(TruncationError):
        fake_model.embed_text("[TRUNCATE] texto", strict=True)
    with pytest.raises(TruncationError):
        fake_model.embed_text("[TRUNCATE] texto", strict=True, request_id="rid-1")


def test_multimodal_methods_and_dict_embed(
    tmp_path: Path, fake_model: EmbeddingModel, fake_adapter: FakeAdapter
) -> None:
    image = Image.new("RGB", (16, 16), (0, 0, 0))
    image_result = fake_model.embed_image(image)
    assert image_result.modality == "image" and image_result.usage.image_tokens == 1
    assert fake_adapter.requests[-1].images == (image,)
    audio = np.zeros(160, dtype=np.float32)
    audio_result = fake_model.embed_audio(audio)
    assert audio_result.modality == "audio" and audio_result.usage.audio_tokens == 1
    video_result = fake_model.embed_video([image, image])
    assert video_result.modality == "video" and video_result.usage.video_tokens == 1
    mixed = fake_model.embed_mixed(
        "post <|image|> y audio <|audio|>",
        images=[image],
        audio=[audio],
    )
    assert mixed.modality == "mixed"
    assert mixed.usage.image_tokens == 1 and mixed.usage.audio_tokens == 1
    assert fake_adapter.formatted_texts[-1] == "post <|image|> y audio <|audio|>"
    mixed_task = fake_model.embed_mixed(
        "post <|image|>",
        images=[image],
        task="search",
        role="query",
    )
    assert mixed_task.task == "search" and mixed_task.role == "query"
    assert (
        fake_adapter.formatted_texts[-1]
        == "task: search result | query: post <|image|>"
    )

    by_text = fake_model.embed("hola")
    by_image = fake_model.embed(image)
    assert by_text.modality == "text" and by_image.modality == "image"
    by_dict = fake_model.embed(
        {"text": "post <|image|>", "images": [image], "title": "T"}
    )
    assert by_dict.modality == "mixed"
    with pytest.raises(InvalidRequestError):
        fake_model.embed({"images": [image], "task": "search", "role": "bad"})
    with pytest.raises(InvalidRequestError):
        fake_model.embed("")


def test_batch_and_async(fake_model: EmbeddingModel, fake_adapter: FakeAdapter) -> None:
    results = fake_model.embed_texts(["uno", "dos", "tres"], task="similarity")
    assert len(results) == 3
    assert all(item.task == "similarity" and item.dimensions == 768 for item in results)
    assert [req.text for req in fake_adapter.requests[-3:]] == ["uno", "dos", "tres"]
    with pytest.raises(InvalidRequestError):
        fake_model.embed_texts("uno")  # type: ignore[arg-type]
    with pytest.raises(InvalidRequestError):
        fake_model.embed_texts(["ok", ""])

    async_result = asyncio.run(fake_model.aembed_text("hola"))
    assert async_result.modality == "text"
    async_query = asyncio.run(fake_model.aembed_query("hola"))
    assert async_query.role == "query"
    async_batch = asyncio.run(fake_model.aembed_texts(["a", "b"]))
    assert len(async_batch) == 2
    assert asyncio.run(fake_model.aembed_document("doc", title="t")).role == "document"
    image = Image.new("RGB", (8, 8))
    assert asyncio.run(fake_model.aembed_image(image)).modality == "image"
    assert (
        asyncio.run(fake_model.aembed_audio(np.zeros(10, dtype=np.float32))).modality
        == "audio"
    )
    assert asyncio.run(fake_model.aembed_video([image])).modality == "video"
    assert asyncio.run(fake_model.aembed_mixed("x", images=[image])).modality == "mixed"
    assert asyncio.run(fake_model.aembed("hola")).modality == "text"


def test_zero_shot_classify(
    fake_model: EmbeddingModel, fake_adapter: FakeAdapter
) -> None:
    result = fake_model.classify("hola", ["gato", "perro"])
    assert set(result.scores) == {"gato", "perro"}
    assert result.label in result.scores
    assert result.score == max(result.scores.values())
    assert any("cosine" in warning for warning in result.warnings)
    assert result.task == "classification"
    assert result.below_threshold is False and result.threshold is None
    assert fake_adapter.formatted_texts[-3] == "task: classification | query: hola"
    assert fake_adapter.formatted_texts[-2] == "task: classification | query: gato"
    assert fake_adapter.formatted_texts[-1] == "task: classification | query: perro"
    assert result.usage.text_tokens >= 3
    payload = result.to_dict(top_k=2)
    assert (
        len(payload["ranking"]) == 2 and payload["scores_kind"] == "cosine_similarity"
    )

    mapping_result = fake_model.classify(
        "hola", {"factura": "cobro o recibo", "soporte": "ayuda técnica"}, threshold=2.0
    )
    assert mapping_result.below_threshold is True and mapping_result.threshold == 2.0
    assert (
        fake_adapter.formatted_texts[-2]
        == "task: classification | query: cobro o recibo"
    )
    image_result = fake_model.classify(Image.new("RGB", (8, 8)), {"a": "a", "b": "b"})
    assert set(image_result.scores) == {"a", "b"}
    with pytest.raises(InvalidRequestError):
        fake_model.classify("hola", [])
    with pytest.raises(InvalidRequestError):
        fake_model.classify("hola", ["a", "a"])


def test_count_tokens_and_lifecycle(tmp_path: Path) -> None:
    adapter = FakeAdapter()
    model = EmbeddingModel(
        "embeddinggemma-2", adapter=adapter, variant="q8", home=tmp_path / "h"
    )
    assert model.count_tokens("uno dos tres") == 3
    assert adapter.count_calls == 1
    model.warmup()
    assert adapter.warmed is True
    assert model.is_loaded is True
    model.close()
    assert model.is_loaded is False
    model.close()
    with EmbeddingModel(
        "embeddinggemma-2", adapter=FakeAdapter(), variant="q8", home=tmp_path / "h"
    ) as ctx:
        assert ctx.embed("hola").modality == "text"
    assert ctx.is_loaded is False


def test_model_not_downloaded_and_catalog_resolution(tmp_path: Path) -> None:
    home = tmp_path / "home"
    model = EmbeddingModel("embeddinggemma-2", variant="q4", home=home)
    assert model.identifier == "embeddinggemma-2"
    assert model.variant == "q4"
    info = model.model_info()
    assert info.id == "embeddinggemma-2" and info.default_variant.name == "q8"
    with pytest.raises(ModelNotDownloadedError) as excinfo:
        model.embed_text("hola")
    assert "etk models download embeddinggemma-2 --variant q4" in str(excinfo.value)

    alias_model = EmbeddingModel("embeddinggemma-2@fp32", home=home)
    assert alias_model.variant == "fp32"
    with pytest.raises(ModelNotDownloadedError):
        alias_model.embed_text("hola")

    default_model = EmbeddingModel("embeddinggemma-2", home=home)
    assert default_model.variant == "q8"
    with pytest.raises(ModelNotDownloadedError):
        default_model.embed_text("hola")

    nothing = EmbeddingModel(home=home)
    with pytest.raises(ModelNotFoundError):
        nothing.embed_text("hola")
    with pytest.raises(ModelNotFoundError):
        EmbeddingModel("unknown-model", home=home).embed_text("hola")

    with pytest.raises(AdapterNotAvailableError):
        EmbeddingModel.from_onnx(tmp_path / "missing", files={"text": "x"})
    target = tmp_path / "dir"
    target.mkdir()
    with pytest.raises(AdapterNotAvailableError):
        EmbeddingModel.from_onnx(target)
