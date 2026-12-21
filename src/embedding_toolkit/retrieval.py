"""Storage-agnostic retrieval utilities and a lightweight in-memory index."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from .errors import InvalidRequestError, SchemaMismatchError
from .formats import EmbeddingSpace, ExportRecord, load_export


def cosine_scores(query: np.ndarray, vectors: np.ndarray) -> np.ndarray:
    """Cosine similarity between one query (d,) and a matrix (n, d)."""
    q = np.asarray(query, dtype=np.float32).reshape(-1)
    matrix = np.asarray(vectors, dtype=np.float32)
    if matrix.ndim != 2:
        raise InvalidRequestError(f"vectors must be 2-D, got shape {matrix.shape}")
    if matrix.shape[1] != q.shape[0]:
        raise InvalidRequestError(
            f"dimension mismatch: query has {q.shape[0]} dims, vectors have {matrix.shape[1]}"
        )
    q_norm = float(np.linalg.norm(q))
    if q_norm == 0.0:
        return np.zeros(matrix.shape[0], dtype=np.float32)
    row_norms = np.linalg.norm(matrix, axis=1)
    safe = np.where(row_norms == 0.0, 1.0, row_norms)
    return ((matrix / safe[:, None]) @ (q / q_norm)).astype(np.float32)


def rank_by_similarity(
    query: np.ndarray,
    vectors: np.ndarray,
    *,
    top_k: int | None = None,
) -> list[tuple[int, float]]:
    """Return ``(row_index, cosine)`` sorted best-first."""
    scores = cosine_scores(query, vectors)
    order = np.argsort(-scores, kind="stable")
    if top_k is not None:
        order = order[: max(0, int(top_k))]
    return [(int(index), float(scores[index])) for index in order]


def fuse_rrf(
    rankings: Sequence[Sequence[Any]],
    *,
    k: int = 60,
    weights: Sequence[float] | None = None,
) -> list[tuple[str, float]]:
    """Reciprocal-rank fusion over multiple ranked id lists.

    Each ranking is a sequence of ids (strings) or ``(id, score)`` pairs.
    """
    if weights is not None and len(weights) != len(rankings):
        raise InvalidRequestError("weights must match the number of rankings")
    fused: dict[str, float] = {}
    for index, ranking in enumerate(rankings):
        weight = 1.0 if weights is None else float(weights[index])
        seen: set[str] = set()
        for rank, item in enumerate(ranking, start=1):
            identifier = item[0] if isinstance(item, (tuple, list)) else item
            identifier = str(identifier)
            if identifier in seen:
                continue
            seen.add(identifier)
            fused[identifier] = fused.get(identifier, 0.0) + weight / (float(k) + rank)
    return sorted(fused.items(), key=lambda item: (-item[1], item[0]))


def apply_similarity_drop(
    scores: Sequence[tuple[Any, float]],
    *,
    drop: float | None = 0.15,
    min_score: float | None = None,
) -> list[tuple[Any, float]]:
    """Keep scores within ``drop`` of the best score and above ``min_score``."""
    items = [(identifier, float(score)) for identifier, score in scores]
    if not items:
        return []
    best = max(score for _, score in items)
    cutoff = -float("inf") if drop is None else best - float(drop)
    if min_score is not None:
        cutoff = max(cutoff, float(min_score))
    return [(identifier, score) for identifier, score in items if score >= cutoff]


@dataclass(frozen=True)
class SearchHit:
    id: str
    score: float
    modality: str
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "score": float(self.score),
            "modality": self.modality,
            "metadata": dict(self.metadata),
        }


class EmbeddingIndex:
    """In-memory cosine index built from export records."""

    def __init__(self, space: EmbeddingSpace, records: Sequence[ExportRecord]) -> None:
        self.space = space
        self.records = list(records)
        self.ids = [record.id for record in self.records]
        if self.records:
            self.vectors = np.stack(
                [record.vector for record in self.records], axis=0
            ).astype(np.float32)
        else:
            self.vectors = np.zeros((0, space.dimensions), dtype=np.float32)

    @classmethod
    def from_export(
        cls,
        path: str | Path,
        *,
        expected_space: EmbeddingSpace | None = None,
    ) -> "EmbeddingIndex":
        space, records = load_export(path, expected_space=expected_space)
        return cls(space, records)

    def search(
        self,
        query_vector: np.ndarray,
        *,
        top_k: int = 10,
        modality: str | None = None,
        filter: Any = None,
        drop: float | None = None,
        min_score: float | None = None,
    ) -> list[SearchHit]:
        q = np.asarray(query_vector, dtype=np.float32).reshape(-1)
        if q.shape[0] != self.space.dimensions:
            raise SchemaMismatchError(
                f"query vector has {q.shape[0]} dims but index space expects {self.space.dimensions}"
            )
        if not self.records:
            return []
        scores = cosine_scores(q, self.vectors)
        predicate = None
        if filter is not None:
            predicate = filter if callable(filter) else getattr(filter, "matches", None)
        candidates: list[tuple[str, float, ExportRecord]] = []
        for index, record in enumerate(self.records):
            if modality is not None and record.modality != modality:
                continue
            if predicate is not None:
                probe = {
                    "id": record.id,
                    "modality": record.modality,
                    **dict(record.metadata),
                }
                if not predicate(probe):
                    continue
            candidates.append((record.id, float(scores[index]), record))
        candidates.sort(key=lambda item: (-item[1], item[0]))
        if drop is not None or min_score is not None:
            filtered = apply_similarity_drop(
                [(item[0], item[1]) for item in candidates],
                drop=drop,
                min_score=min_score,
            )
            allowed = {identifier for identifier, _ in filtered}
            candidates = [item for item in candidates if item[0] in allowed]
        return [
            SearchHit(
                id=record.id,
                score=score,
                modality=record.modality,
                metadata=dict(record.metadata),
            )
            for _, score, record in candidates[: max(0, int(top_k))]
        ]


__all__ = [
    "EmbeddingIndex",
    "SearchHit",
    "apply_similarity_drop",
    "cosine_scores",
    "fuse_rrf",
    "rank_by_similarity",
]
