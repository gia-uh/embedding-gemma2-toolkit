from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from embedding_toolkit.adapters.embeddinggemma2 import EmbeddingGemma2Adapter
from embedding_toolkit.adapters.processor import (
    LocalProcessor,
    build_mel_filter_bank,
    compute_sscp_tokens,
    get_aspect_ratio_preserving_size,
)
from embedding_toolkit.errors import InvalidRequestError
from embedding_toolkit.schema import normalize_request
from tests.conftest import FakeEngine


def _make_local_processor(tmp_path: Path, **overrides) -> tuple[LocalProcessor, dict]:
    from tokenizers import Tokenizer, models, pre_tokenizers, processors

    vocab = {
        "<pad>": 0,
        "<eos>": 1,
        "<bos>": 2,
        "<unk>": 3,
        "hola": 4,
        "mundo": 5,
        "texto": 6,
        "task": 7,
        "search": 8,
        "result": 9,
        "query": 10,
        "title": 11,
        "none": 12,
        "text": 13,
        "|": 14,
        ":": 15,
    }
    tokenizer = Tokenizer(models.WordLevel(vocab=vocab, unk_token="<unk>"))
    tokenizer.pre_tokenizer = pre_tokenizers.Whitespace()
    tokenizer.add_special_tokens(
        [
            "<|image|>",
            "<|video|>",
            "<|audio|>",
            "<|image>",
            "<image|>",
            "<|audio>",
            "<audio|>",
        ]
    )
    tokenizer.post_processor = processors.TemplateProcessing(
        single="<bos> $A <eos>",
        special_tokens=[
            ("<bos>", tokenizer.token_to_id("<bos>")),
            ("<eos>", tokenizer.token_to_id("<eos>")),
        ],
    )
    tokenizer_path = tmp_path / "tokenizer.json"
    tokenizer.save(str(tokenizer_path))
    config = {
        "image_token_id": tokenizer.token_to_id("<|image|>"),
        "video_token_id": tokenizer.token_to_id("<|video|>"),
        "audio_token_id": tokenizer.token_to_id("<|audio|>"),
        "vision_soft_tokens_per_image": 280,
    }
    tokenizer_config = {
        "boi_token": "<|image>",
        "eoi_token": "<image|>",
        "boa_token": "<|audio>",
        "eoa_token": "<audio|>",
    }
    preprocessor_config = {
        "sampling_rate": 16000,
        "frame_length": 320,
        "hop_length": 160,
        "fft_length": 512,
        "feature_size": 128,
        "mel_floor": 0.001,
        "min_frequency": 0.0,
        "max_frequency": 8000.0,
        "dither": 0.0,
    }
    processor_config = {
        "image_processor": {
            "max_soft_tokens": 280,
            "patch_size": 16,
            "pooling_kernel_size": 3,
        },
        "video_processor": {"max_soft_tokens": 140, "fps": 1, "max_frames": 32},
        "feature_extractor": preprocessor_config,
    }
    values = {
        "tokenizer_path": tokenizer_path,
        "config": config,
        "tokenizer_config": tokenizer_config,
        "preprocessor_config": preprocessor_config,
        "processor_config": processor_config,
    }
    values.update(overrides)
    processor = LocalProcessor(**values)
    return processor, tokenizer


def test_aspect_ratio_size_and_sscp_helpers() -> None:
    target_h, target_w = get_aspect_ratio_preserving_size(64, 64, 16, 280 * 9, 3)
    assert (target_h, target_w) == (768, 768)
    target_h, target_w = get_aspect_ratio_preserving_size(100, 200, 16, 280 * 9, 3)
    assert target_h % 48 == 0 and target_w % 48 == 0
    assert target_h * target_w <= 280 * 9 * 16 * 16
    assert compute_sscp_tokens(99) == 25
    assert compute_sscp_tokens(128) == 32
    assert compute_sscp_tokens(1) == 1
    filters = build_mel_filter_bank(257, 128, 0.0, 8000.0, 16000)
    assert filters.shape == (257, 128)
    assert float(filters.sum()) > 0


def test_processor_text_tokens_and_special_tokens(tmp_path: Path) -> None:
    processor, tokenizer = _make_local_processor(tmp_path)
    ids = processor.tokenizer.encode("hola mundo", add_special_tokens=True).ids
    assert ids[0] == processor.bos_id and ids[-1] == processor.eos_id
    assert 4 in ids and 5 in ids
    assert processor.count_tokens("hola mundo") == 2
    prepared = processor.prepare_inputs(text="hola mundo")
    assert prepared.input_ids.shape == (1, 4)
    assert prepared.attention_mask.tolist() == [[1, 1, 1, 1]]
    assert prepared.token_counts == {"image": 0, "video": 0, "audio": 0}
    with pytest.raises(InvalidRequestError):
        processor.prepare_inputs()


def test_processor_image_expansion_and_patches(tmp_path: Path) -> None:
    processor, _ = _make_local_processor(tmp_path)
    image = Image.new("RGB", (64, 64), (200, 100, 50))
    prep_images = processor.prepare_images([image])
    assert prep_images["pixel_values"].shape == (1, 280 * 9, 16 * 16 * 3)
    assert prep_images["pixel_position_ids"].shape == (1, 280 * 9, 2)
    assert prep_images["num_soft_tokens"] == [256]
    positions = prep_images["pixel_position_ids"][0]
    assert positions[0].tolist() == [0, 0]
    assert positions[2303].tolist() == [47, 47]
    assert (positions[2304:] == -1).all()
    assert np.all(prep_images["pixel_values"][0, 2304:] == 0)

    prepared = processor.prepare_inputs(text="hola <|image|>", images=[image])
    assert prepared.token_counts["image"] == 256
    assert prepared.image_pixel_values.shape[0] == 1
    ids = prepared.input_ids[0].tolist()
    assert ids.count(processor.image_token_id) == 256
    boi = processor.tokenizer.token_to_id("<|image>")
    eoi = processor.tokenizer.token_to_id("<image|>")
    assert boi in ids and eoi in ids
    with pytest.raises(InvalidRequestError):
        processor.prepare_inputs(text="hola", images=[image])
    with pytest.raises(InvalidRequestError):
        processor.prepare_inputs(text="hola <|image|>")
    # Media-only builds default placeholders.
    prepared_media = processor.prepare_inputs(images=[image])
    assert prepared_media.token_counts["image"] == 256


def test_processor_video_and_audio(tmp_path: Path) -> None:
    processor, _ = _make_local_processor(tmp_path)
    frames = [Image.new("RGB", (64, 64), (i * 30, 0, 0)) for i in range(2)]
    prep_videos = processor.prepare_videos([frames])
    assert prep_videos["videos"] == [{"num_frames": 2, "soft_tokens_per_frame": 121}]
    assert prep_videos["pixel_values"].shape[0] == 2
    prepared = processor.prepare_inputs(text="<|video|>", videos=[frames])
    assert prepared.token_counts["video"] == 242
    assert prepared.video_pixel_values.shape[0] == 2

    t = np.arange(16000, dtype=np.float32) / 16000.0
    wave = np.sin(2 * np.pi * 440.0 * t).astype(np.float32)
    prep_audio = processor.prepare_audio([wave])
    assert prep_audio["input_features"].shape[0] == 1
    assert prep_audio["input_features"].shape[2] == 128
    assert prep_audio["input_features_mask"].dtype == bool
    assert prep_audio["num_audio_tokens"] == [25]
    assert prep_audio["warnings"] == []
    prepared_audio = processor.prepare_inputs(text="<|audio|>", audio=[wave])
    assert prepared_audio.token_counts["audio"] == 25
    assert prepared_audio.audio_input_features_mask.shape[0] == 1
    # Long audio is truncated with a warning (default 30s).
    long_wave = np.zeros(16000 * 31, dtype=np.float32)
    long_prep = processor.prepare_audio([long_wave])
    assert long_prep["warnings"]
    # Missing marker / bad waveform
    with pytest.raises(InvalidRequestError):
        processor.prepare_inputs(text="hola", audio=[wave])
    with pytest.raises(InvalidRequestError):
        processor.prepare_audio([np.array([], dtype=np.float32)])


def test_processor_truncation_warning(tmp_path: Path) -> None:
    processor, _ = _make_local_processor(tmp_path)
    prepared = processor.prepare_inputs(text="hola mundo texto hola", max_tokens=3)
    assert prepared.truncated is True
    assert prepared.input_ids.shape == (1, 3)
    assert any("truncated" in warning for warning in prepared.warnings)


def _text_handler(feeds: dict[str, np.ndarray]) -> np.ndarray:
    vector = np.linspace(1.0, 768.0, 768, dtype=np.float32).reshape(1, 768)
    return vector


def test_adapter_text_only_uses_only_text_session(tmp_path: Path) -> None:
    processor, _ = _make_local_processor(tmp_path)
    adapter = EmbeddingGemma2Adapter(processor=processor)
    engine = FakeEngine()
    engine.add("text", _text_handler)
    request = normalize_request(
        text="hola", task="search", role="query", dimensions=256
    )
    encoded = adapter.encode(engine, request)
    assert engine.session_calls == ["text"]
    feeds = engine.feeds["text"][0]
    assert set(feeds) == {
        "input_ids",
        "attention_mask",
        "image_features",
        "video_features",
        "audio_features",
    }
    assert feeds["image_features"].shape == (0, 512)
    assert encoded.vector.shape == (256,)
    assert np.isclose(np.linalg.norm(encoded.vector), 1.0, atol=1e-6)
    assert encoded.modality == "text"
    assert encoded.task == "search" and encoded.role == "query"
    assert encoded.usage.text_tokens == feeds["input_ids"].shape[1]
    assert encoded.usage.image_tokens == 0
    assert adapter.count_tokens(engine, "hola mundo") == 2


def test_adapter_image_only_runs_vision_once_and_slices_features(
    tmp_path: Path,
) -> None:
    processor, _ = _make_local_processor(tmp_path)
    adapter = EmbeddingGemma2Adapter(processor=processor)
    features = np.arange(1000 * 512, dtype=np.float32).reshape(1000, 512)

    def vision_handler(feeds: dict[str, np.ndarray]) -> np.ndarray:
        return features

    engine = FakeEngine()
    engine.add("vision", vision_handler)
    engine.add("text", _text_handler)
    image = Image.new("RGB", (64, 64), (10, 20, 30))
    request = normalize_request(images=(image,))
    encoded = adapter.encode(engine, request)
    assert engine.session_calls == ["vision", "text"]
    vision_feed = engine.feeds["vision"][0]
    assert vision_feed["pixel_values"].shape == (1, 280 * 9, 768)
    assert vision_feed["pixel_position_ids"].dtype == np.int64
    text_feed = engine.feeds["text"][0]
    assert text_feed["image_features"].shape == (256, 512)
    assert np.array_equal(text_feed["image_features"][0], features[0])
    assert text_feed["image_features"][-1, 0] == features[255, 0]
    assert encoded.usage.image_tokens == 256
    assert (
        encoded.usage.text_tokens + encoded.usage.image_tokens
        == text_feed["input_ids"].shape[1]
    )
    assert encoded.usage.text_tokens < encoded.usage.image_tokens
    assert encoded.modality == "image"


def test_adapter_mixed_and_truncation_feature_alignment(tmp_path: Path) -> None:
    processor, _ = _make_local_processor(tmp_path)
    adapter = EmbeddingGemma2Adapter(processor=processor, max_tokens=40)
    features = np.ones((5000, 512), dtype=np.float32) * 2.0
    engine = FakeEngine()
    engine.add("vision", lambda feeds: features)
    engine.add("text", _text_handler)
    image = Image.new("RGB", (64, 64), (1, 2, 3))
    request = normalize_request(text="hola <|image|>", images=(image,))
    encoded = adapter.encode(engine, request)
    text_feed = engine.feeds["text"][0]
    assert text_feed["image_features"].shape[0] == encoded.usage.image_tokens
    assert 0 < encoded.usage.image_tokens <= 256
    assert (
        encoded.usage.text_tokens + encoded.usage.image_tokens
        == text_feed["input_ids"].shape[1]
    )
    assert encoded.truncated is True
    assert encoded.warnings
    assert encoded.modality == "mixed"
    # Missing media marker raises before sessions.
    engine2 = FakeEngine()
    engine2.add("vision", lambda feeds: features)
    engine2.add("text", _text_handler)
    with pytest.raises(InvalidRequestError):
        adapter.encode(engine2, normalize_request(text="hola", images=(image,)))


def test_adapter_warmup_opens_all_sessions(tmp_path: Path) -> None:
    processor, _ = _make_local_processor(tmp_path)
    adapter = EmbeddingGemma2Adapter(processor=processor)
    engine = FakeEngine()
    features = np.ones((10, 512), dtype=np.float32)
    engine.add("vision", lambda feeds: features)
    engine.add("text", _text_handler)
    engine.add("audio", lambda feeds: features)
    adapter.warmup(engine)
    assert engine.session_calls == ["text", "vision", "audio"]
