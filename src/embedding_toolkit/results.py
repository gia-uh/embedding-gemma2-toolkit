"""`embedding_toolkit.results` — typed result views.

The core returns :class:`EmbeddingResult` for every embedding and
:class:`Classification` for zero-shot label ranking. Raw numpy vectors stay
availble as ``result.vector``; ``to_dict()`` produces a stable JSON-friendly
envelope for the CLI and REST layers.
"""

from __future__ import annotations

import base64
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

import numpy as np


@dataclass(frozen=True)
class Usage:
    """Token accounting for one embedding.

    Text tokens are exact tokenizer counts (including special tokens). Media
    token counts are the soft-token budget consumed (image/frame/audio tokens).
    ``estimated`` is true only when a fallback estimate had to be used.
    """

    text_tokens: int = 0
    image_tokens: int = 0
    video_tokens: int = 0
    audio_tokens: int = 0
    estimated: bool = False

    def __post_init__(self) -> None:
        for name in ("text_tokens", "image_tokens", "video_tokens", "audio_tokens"):
            value = getattr(self, name)
            if not isinstance(value, int) or value < 0:
                raise ValueError(
                    f"{name} must be a non-negative integer, got {value!r}"
                )

    @property
    def total_tokens(self) -> int:
        return (
            self.text_tokens + self.image_tokens + self.video_tokens + self.audio_tokens
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "text_tokens": self.text_tokens,
            "image_tokens": self.image_tokens,
            "video_tokens": self.video_tokens,
            "audio_tokens": self.audio_tokens,
            "total_tokens": self.total_tokens,
            "estimated": self.estimated,
        }


def encode_vector(
    vector: np.ndarray, encoding_format: str = "float"
) -> list[float] | str:
    """Encode a float32 vector as a JSON list or OpenAI-style base64 float32."""
    array = np.asarray(vector, dtype=np.float32).reshape(-1)
    if encoding_format == "float":
        return [float(value) for value in array.tolist()]
    if encoding_format == "base64":
        return base64.b64encode(array.astype("<f4").tobytes()).decode("ascii")
    raise ValueError(
        f"encoding_format must be 'float' or 'base64', got {encoding_format!r}"
    )


@dataclass(frozen=True)
class EmbeddingResult:
    """One embedding vector plus identity, task metadata, usage and latency."""

    vector: np.ndarray
    modality: str = "text"
    task: str = "universal"
    role: str | None = None
    title: str | None = None
    dimensions: int | None = None
    native_dimensions: int = 768
    normalized: bool = True
    usage: Usage = field(default_factory=Usage)
    latency_ms: float | None = None
    truncated: bool = False
    warnings: tuple[str, ...] = ()
    model: str | None = None
    variant: str | None = None
    adapter: str | None = None
    request_id: str | None = None

    def __post_init__(self) -> None:
        vector = np.asarray(self.vector, dtype=np.float32).reshape(-1)
        object.__setattr__(self, "vector", vector)
        if self.dimensions is None:
            object.__setattr__(self, "dimensions", int(vector.shape[0]))

    @property
    def dimension(self) -> int:
        return int(self.vector.shape[0])

    def to_dict(
        self,
        *,
        include_vector: bool = True,
        encoding_format: str = "float",
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "model": self.model,
            "variant": self.variant,
            "adapter": self.adapter,
            "modality": self.modality,
            "task": self.task,
            "role": self.role,
            "title": self.title,
            "dimensions": self.dimensions,
            "native_dimensions": self.native_dimensions,
            "normalized": self.normalized,
            "usage": self.usage.to_dict(),
            "latency_ms": self.latency_ms,
            "truncated": self.truncated,
            "warnings": list(self.warnings),
            "request_id": self.request_id,
        }
        if include_vector:
            payload["vector" if encoding_format == "float" else "embedding"] = (
                encode_vector(self.vector, encoding_format)
            )
        return payload


@dataclass(frozen=True)
class Classification:
    """Zero-shot classification result using cosine similarity.

    These scores are **cosine similarities**, not calibrated probabilities.
    """

    label: str
    score: float
    scores: Mapping[str, float]
    below_threshold: bool = False
    threshold: float | None = None
    task: str = "classification"
    model: str | None = None
    variant: str | None = None
    usage: Usage = field(default_factory=Usage)
    latency_ms: float | None = None
    warnings: tuple[str, ...] = ()
    request_id: str | None = None

    def ranked(self, top_k: int | None = None) -> list[tuple[str, float]]:
        ordered = sorted(self.scores.items(), key=lambda item: item[1], reverse=True)
        return ordered[:top_k] if top_k is not None else ordered

    def to_dict(self, top_k: int | None = None) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "label": self.label,
            "score": self.score,
            "below_threshold": self.below_threshold,
            "threshold": self.threshold,
            "scores": dict(self.scores),
            "scores_kind": "cosine_similarity",
            "task": self.task,
            "model": self.model,
            "variant": self.variant,
            "usage": self.usage.to_dict(),
            "latency_ms": self.latency_ms,
            "warnings": list(self.warnings),
            "request_id": self.request_id,
        }
        if top_k is not None:
            payload["ranking"] = [
                {"label": label, "score": score} for label, score in self.ranked(top_k)
            ]
        return payload


__all__ = ["Classification", "EmbeddingResult", "Usage", "encode_vector"]
