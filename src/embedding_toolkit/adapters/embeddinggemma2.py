"""Adapter for EmbeddingGemma 2's three-graph ONNX conversion.

Contract implemented here (all other layers stay model-agnostic):

1. Text task prefixes (optional; text only; media never prefixed).
2. Multimodal input assembly through :class:`LocalProcessor`.
3. Vision encoder for images and video frames; audio encoder for audio.
4. Text graph forward with ``input_ids``, ``attention_mask`` and the three
   feature matrices; output ``sentence_embedding`` (768d, L2-normalized).
5. Matryoshka truncation (768/512/256/128) with mandatory re-normalization.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from ..catalog import Capabilities
from ..errors import BackendFailureError, InvalidRequestError
from ..media import decode_audio, normalize_video_item
from ..prefixes import RECIPES, format_text, normalize_role, normalize_task
from ..results import Usage
from ..schema import NATIVE_DIMENSIONS, EmbeddingRequest
from .base import EncodedEmbedding, truncate_and_normalize
from .processor import LocalProcessor, PreparedInputs

_FEATURE_DIM = 512


def _output_names(session: Any) -> list[str]:
    getter = getattr(session, "get_outputs", None)
    if not callable(getter):
        return []
    try:
        return [str(getattr(item, "name", item)) for item in getter()]
    except Exception:  # noqa: BLE001
        return []


def _run_session(
    session: Any, feeds: dict[str, np.ndarray], preferred: str
) -> np.ndarray:
    names = _output_names(session)
    output_names: list[str] | None = None
    if not names:
        output_names = [preferred]
    elif preferred in names:
        output_names = [preferred]
    try:
        result = session.run(output_names, feeds)
    except Exception as error:  # noqa: BLE001
        raise BackendFailureError(
            f"ONNX Runtime failed running {preferred!r}: {error}"
        ) from error
    if isinstance(result, dict):
        if preferred in result:
            return np.asarray(result[preferred])
        if result:
            return np.asarray(next(iter(result.values())))
        raise BackendFailureError("ONNX Runtime returned no outputs")
    if not result:
        raise BackendFailureError("ONNX Runtime returned no outputs")
    return np.asarray(result[0])


class EmbeddingGemma2Adapter:
    """Concrete adapter registered as ``embeddinggemma2``."""

    name = "embeddinggemma2"
    required_roles = frozenset({"text", "vision", "audio", "tokenizer", "config"})
    capabilities = Capabilities()

    def __init__(
        self,
        *,
        processor: Any | None = None,
        max_tokens: int = 8192,
    ) -> None:
        self._injected_processor = processor
        self._processor: Any | None = processor
        self._processor_engine_id: int | None = None
        self.max_tokens = int(max_tokens)

    # ------------------------------------------------------------ lifecycle
    def _get_processor(self, engine: Any) -> Any:
        if self._injected_processor is not None:
            return self._injected_processor
        if self._processor is None or self._processor_engine_id != id(engine):
            self._processor = LocalProcessor.from_engine(engine)
            self._processor_engine_id = id(engine)
        return self._processor

    def warmup(self, engine: Any) -> None:
        self._get_processor(engine)
        for role in ("text", "vision", "audio"):
            engine.session(role)

    def count_tokens(self, engine: Any, text: str) -> int:
        processor = self._get_processor(engine)
        counter = getattr(processor, "count_tokens", None)
        if callable(counter):
            return int(counter(text))
        return len(str(text).split())

    # --------------------------------------------------------------- encode
    def _task_metadata(self, request: EmbeddingRequest) -> tuple[str, str | None]:
        task = normalize_task(request.task)
        if task == "universal":
            return task, None
        if request.text is not None:
            role = normalize_role(task, request.role)
            return task, None if role == "element" and RECIPES[task].get(
                "symmetric"
            ) else role
        if request.role is not None:
            role = normalize_role(task, request.role)
            return task, None if role == "element" else role
        return task, None

    def _prepare_media(
        self,
        request: EmbeddingRequest,
        processor: Any,
    ) -> tuple[list[Any] | None, list[list[Any]] | None, list[Any] | None]:
        images = list(request.images) if request.images else None
        videos = None
        if request.videos:
            fps = float(getattr(processor, "video_fps", 1.0) or 1.0)
            max_frames = int(getattr(processor, "video_max_frames", 32) or 32)
            videos = [
                normalize_video_item(video, fps=fps, max_frames=max_frames)
                for video in request.videos
            ]
        audio = None
        if request.audio:
            audio = [decode_audio(item, sample_rate=16000) for item in request.audio]
        return images, videos, audio

    def encode(self, engine: Any, request: EmbeddingRequest) -> EncodedEmbedding:
        if request is None:
            raise InvalidRequestError("an EmbeddingRequest is required")
        modality = request.modality
        if modality == "none":
            raise InvalidRequestError("provide text or at least one media item")
        task, role = self._task_metadata(request)
        formatted_text: str | None = None
        if request.text is not None:
            formatted_text = format_text(
                request.text,
                task=task,
                role=request.role,
                title=request.title,
            )
        processor = self._get_processor(engine)
        images, videos, audio = self._prepare_media(request, processor)
        prepared = processor.prepare_inputs(
            text=formatted_text,
            images=images,
            videos=videos,
            audio=audio,
            max_tokens=self.max_tokens,
        )
        if not isinstance(prepared, PreparedInputs) and not hasattr(
            prepared, "input_ids"
        ):
            raise BackendFailureError("processor returned an unexpected input object")

        needed_image = int(prepared.token_counts.get("image", 0))
        needed_video = int(prepared.token_counts.get("video", 0))
        needed_audio = int(prepared.token_counts.get("audio", 0))

        image_features = np.zeros((0, _FEATURE_DIM), dtype=np.float32)
        if needed_image and prepared.image_pixel_values is not None:
            raw = _run_session(
                engine.session("vision"),
                {
                    "pixel_values": np.ascontiguousarray(
                        prepared.image_pixel_values, dtype=np.float32
                    ),
                    "pixel_position_ids": np.ascontiguousarray(
                        prepared.image_pixel_position_ids, dtype=np.int64
                    ),
                },
                "image_features",
            )
            image_features = raw.reshape(-1, _FEATURE_DIM).astype(
                np.float32, copy=False
            )
            if image_features.shape[0] < needed_image:
                raise BackendFailureError(
                    f"vision encoder returned {image_features.shape[0]} feature rows for "
                    f"{needed_image} image placeholder tokens"
                )
            image_features = np.ascontiguousarray(image_features[:needed_image])

        video_features = np.zeros((0, _FEATURE_DIM), dtype=np.float32)
        if needed_video and prepared.video_pixel_values is not None:
            raw = _run_session(
                engine.session("vision"),
                {
                    "pixel_values": np.ascontiguousarray(
                        prepared.video_pixel_values, dtype=np.float32
                    ),
                    "pixel_position_ids": np.ascontiguousarray(
                        prepared.video_pixel_position_ids, dtype=np.int64
                    ),
                },
                "image_features",
            )
            video_features = raw.reshape(-1, _FEATURE_DIM).astype(
                np.float32, copy=False
            )
            if video_features.shape[0] < needed_video:
                raise BackendFailureError(
                    f"vision encoder returned {video_features.shape[0]} feature rows for "
                    f"{needed_video} video placeholder tokens"
                )
            video_features = np.ascontiguousarray(video_features[:needed_video])

        audio_features = np.zeros((0, _FEATURE_DIM), dtype=np.float32)
        if needed_audio and prepared.audio_input_features is not None:
            raw = _run_session(
                engine.session("audio"),
                {
                    "input_features": np.ascontiguousarray(
                        prepared.audio_input_features, dtype=np.float32
                    ),
                    "input_features_mask": np.ascontiguousarray(
                        prepared.audio_input_features_mask, dtype=bool
                    ),
                },
                "audio_features",
            )
            audio_features = raw.reshape(-1, _FEATURE_DIM).astype(
                np.float32, copy=False
            )
            if audio_features.shape[0] < needed_audio:
                raise BackendFailureError(
                    f"audio encoder returned {audio_features.shape[0]} feature rows for "
                    f"{needed_audio} audio placeholder tokens"
                )
            audio_features = np.ascontiguousarray(audio_features[:needed_audio])

        raw_vector = _run_session(
            engine.session("text"),
            {
                "input_ids": np.ascontiguousarray(prepared.input_ids, dtype=np.int64),
                "attention_mask": np.ascontiguousarray(
                    prepared.attention_mask, dtype=np.int64
                ),
                "image_features": image_features,
                "video_features": video_features,
                "audio_features": audio_features,
            },
            "sentence_embedding",
        )
        vector = np.asarray(raw_vector, dtype=np.float32).reshape(-1)
        if vector.size < NATIVE_DIMENSIONS:
            raise BackendFailureError(
                f"text graph returned a {vector.size}-dim vector; expected {NATIVE_DIMENSIONS}"
            )
        vector = vector[:NATIVE_DIMENSIONS]
        if not np.all(np.isfinite(vector)):
            raise BackendFailureError("text graph returned non-finite embedding values")
        final = truncate_and_normalize(vector, request.dimensions)
        media_tokens = needed_image + needed_video + needed_audio
        usage = Usage(
            text_tokens=max(0, int(prepared.text_tokens) - media_tokens),
            image_tokens=needed_image,
            video_tokens=needed_video,
            audio_tokens=needed_audio,
            estimated=False,
        )
        return EncodedEmbedding(
            vector=final,
            modality=modality,
            task=task,
            role=role,
            usage=usage,
            native_dimensions=NATIVE_DIMENSIONS,
            truncated=bool(prepared.truncated),
            warnings=tuple(prepared.warnings),
        )


__all__ = ["EmbeddingGemma2Adapter"]
