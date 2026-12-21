"""`embedding_toolkit.schema` — request shapes and input validation.

The core keeps a small, transport-agnostic request object. CLI and REST adapters
normalize their own inputs into :class:`EmbeddingRequest` and call the same
:class:`~embedding_toolkit.embedding_model.EmbeddingModel` methods.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from .errors import InvalidDimensionsError, InvalidRequestError

ALLOWED_DIMENSIONS: tuple[int, ...] = (128, 256, 512, 768)
NATIVE_DIMENSIONS = 768
MAX_CONTEXT_TOKENS = 8192


def validate_dimensions(dimensions: int | None) -> int:
    """Validate a Matryoshka dimension; ``None`` selects the native 768d."""
    if dimensions is None:
        return NATIVE_DIMENSIONS
    if isinstance(dimensions, bool) or not isinstance(dimensions, int):
        raise InvalidDimensionsError(
            f"dimensions must be one of {ALLOWED_DIMENSIONS}, got {dimensions!r}"
        )
    if dimensions not in ALLOWED_DIMENSIONS:
        raise InvalidDimensionsError(
            f"unsupported dimensions {dimensions}; choose one of {ALLOWED_DIMENSIONS}"
        )
    return dimensions


def _media_tuple(
    value: Any, *, name: str, nested_video: bool = False
) -> tuple[Any, ...]:
    """Normalize a single media item or a sequence of items to a tuple."""
    if value is None:
        return ()
    if isinstance(value, tuple):
        return value
    if isinstance(value, list):
        if name == "images":
            return tuple(value)
        if name == "audio":
            # A list of numbers is one waveform; a list of arrays is a batch.
            if value and all(isinstance(item, (int, float)) for item in value):
                return (value,)
            return tuple(value)
        if name == "video":
            if not value:
                return ()
            first = value[0]
            if isinstance(first, (int, float)):
                return (value,)
            if isinstance(first, dict):
                return tuple(value)
            if nested_video:
                # List of videos: each element is a frame sequence or dict.
                if isinstance(first, (list, tuple)):
                    return tuple(value)
            return (value,)
    return (value,)


@dataclass(frozen=True)
class EmbeddingRequest:
    """One multimodal embedding request (text, media or a mixture)."""

    text: str | None = None
    images: tuple[Any, ...] = ()
    audio: tuple[Any, ...] = ()
    videos: tuple[Any, ...] = ()
    task: str | None = None
    role: str | None = None
    title: str | None = None
    dimensions: int | None = None

    @property
    def modality(self) -> str:
        present = []
        if self.text is not None:
            present.append("text")
        if self.images:
            present.append("image")
        if self.audio:
            present.append("audio")
        if self.videos:
            present.append("video")
        if not present:
            return "none"
        if len(present) == 1:
            return present[0]
        return "mixed"

    @property
    def has_media(self) -> bool:
        return bool(self.images or self.audio or self.videos)


def normalize_request(
    *,
    text: str | None = None,
    images: Any = None,
    audio: Any = None,
    video: Any = None,
    videos: Any = None,
    task: str | None = None,
    role: str | None = None,
    title: str | None = None,
    dimensions: int | None = None,
) -> EmbeddingRequest:
    """Validate and normalize raw arguments into an :class:`EmbeddingRequest`."""
    if text is not None and not isinstance(text, str):
        raise InvalidRequestError(f"text must be a string, got {type(text).__name__}")
    if text is not None and not text.strip():
        raise InvalidRequestError("text cannot be empty")
    if title is not None and not isinstance(title, str):
        raise InvalidRequestError(f"title must be a string, got {type(title).__name__}")
    video_input = videos if videos is not None else video
    if video is not None and videos is not None:
        raise InvalidRequestError("pass either video= or videos=, not both")
    image_items = _media_tuple(images, name="images")
    audio_items = _media_tuple(audio, name="audio")
    video_items = _media_tuple(video_input, name="video", nested_video=True)
    if text is None and not (image_items or audio_items or video_items):
        raise InvalidRequestError(
            "provide text, image, audio, video or a mixture of them"
        )
    dims = validate_dimensions(dimensions)
    return EmbeddingRequest(
        text=text,
        images=image_items,
        audio=audio_items,
        videos=video_items,
        task=task,
        role=role,
        title=title,
        dimensions=dims,
    )


def coerce_texts(texts: Sequence[str]) -> tuple[str, ...]:
    if isinstance(texts, (str, bytes)):
        raise InvalidRequestError(
            "texts must be a sequence of strings, not a single string"
        )
    values = tuple(texts)
    for index, value in enumerate(values):
        if not isinstance(value, str) or not value.strip():
            raise InvalidRequestError(f"texts[{index}] must be a non-empty string")
    return values


__all__ = [
    "ALLOWED_DIMENSIONS",
    "MAX_CONTEXT_TOKENS",
    "NATIVE_DIMENSIONS",
    "EmbeddingRequest",
    "coerce_texts",
    "normalize_request",
    "validate_dimensions",
]
