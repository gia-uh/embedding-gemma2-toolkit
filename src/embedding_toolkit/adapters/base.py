"""`embedding_toolkit.adapters.base` — the adapter contract and shared math."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Protocol, runtime_checkable

import numpy as np

from ..errors import InvalidDimensionsError, InvalidRequestError
from ..results import Usage
from ..schema import ALLOWED_DIMENSIONS, NATIVE_DIMENSIONS


@dataclass(frozen=True)
class EncodedEmbedding:
    """What an adapter returns to :class:`~embedding_toolkit.embedding_model.EmbeddingModel`."""

    vector: np.ndarray
    modality: str
    task: str
    role: str | None
    usage: Usage
    native_dimensions: int = NATIVE_DIMENSIONS
    truncated: bool = False
    warnings: tuple[str, ...] = ()


@runtime_checkable
class Adapter(Protocol):
    """An adapter turns one normalized request into one embedding."""

    name: str

    def encode(self, engine: Any, request: Any) -> EncodedEmbedding: ...


def l2_normalize(vector: np.ndarray) -> np.ndarray:
    """Return a float32 L2-normalized copy of ``vector`` (1-D)."""
    array = np.asarray(vector, dtype=np.float32).reshape(-1)
    norm = float(np.linalg.norm(array))
    if not np.isfinite(norm) or norm <= 0.0:
        raise InvalidRequestError("cannot normalize a zero or non-finite vector")
    result = array / norm
    return result.astype(np.float32, copy=False)


def truncate_and_normalize(vector: np.ndarray, dimensions: int | None) -> np.ndarray:
    """Apply Matryoshka truncation to ``dimensions`` and re-normalize L2.

    The model outputs 768d L2-normalized vectors. Slicing does not preserve unit
    norm, so the result is always re-normalized (even at 768d, harmless).
    """
    array = np.asarray(vector, dtype=np.float32).reshape(-1)
    if array.shape[0] < NATIVE_DIMENSIONS:
        raise InvalidRequestError(
            f"native vector has {array.shape[0]} dimensions; expected {NATIVE_DIMENSIONS}"
        )
    target = NATIVE_DIMENSIONS if dimensions is None else int(dimensions)
    if target not in ALLOWED_DIMENSIONS:
        raise InvalidDimensionsError(
            f"unsupported dimensions {target}; choose one of {ALLOWED_DIMENSIONS}"
        )
    return l2_normalize(array[:target])


def cosine_similarity(left: np.ndarray, right: np.ndarray) -> float:
    """Cosine similarity for one pair (safe for non-normalized vectors)."""
    a = np.asarray(left, dtype=np.float32).reshape(-1)
    b = np.asarray(right, dtype=np.float32).reshape(-1)
    if a.shape != b.shape:
        raise InvalidRequestError(
            f"vector dimensions differ: {a.shape[0]} vs {b.shape[0]}"
        )
    denom = float(np.linalg.norm(a) * np.linalg.norm(b))
    if denom <= 0.0:
        return 0.0
    return float(np.dot(a, b) / denom)


__all__ = [
    "Adapter",
    "EncodedEmbedding",
    "cosine_similarity",
    "l2_normalize",
    "truncate_and_normalize",
]
