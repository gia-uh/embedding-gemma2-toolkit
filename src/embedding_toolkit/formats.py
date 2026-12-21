"""Versioned portable embedding exports (v0.2).

An export is a **header + records** file (JSONL or pickle). The header carries
an :class:`EmbeddingSpace` manifest with everything required for two vectors to
be comparable: model, variant, dimensions, normalization, task/role recipe and
media preprocessing. Two exports with different spaces must never be mixed.
"""

from __future__ import annotations

import base64
import hashlib
import json
import os
import pickle
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from .errors import InvalidDimensionsError, InvalidRequestError, SchemaMismatchError
from .prefixes import normalize_role, normalize_task, recipe_payload
from .schema import NATIVE_DIMENSIONS, validate_dimensions

FORMAT_NAME = "embedding-export"
FORMAT_VERSION = 1


@dataclass(frozen=True)
class EmbeddingSpace:
    """Manifest that identifies the embedding space of an export/index."""

    model: str
    variant: str | None
    dimensions: int = NATIVE_DIMENSIONS
    native_dimensions: int = NATIVE_DIMENSIONS
    normalization: str = "l2"
    task: str = "universal"
    role: str | None = None
    adapter: str | None = None
    revision: str | None = None
    media_preprocess: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        validate_dimensions(self.dimensions)
        task = normalize_task(self.task)
        object.__setattr__(self, "task", task)
        if task == "universal":
            role = None
        else:
            try:
                role = normalize_role(task, self.role)
            except InvalidRequestError:
                # Symmetric exports may omit role; asymmetric require one.
                role = (
                    None
                    if task not in ("search", "qa", "fact_check", "code")
                    else self.role
                )
        object.__setattr__(self, "role", role)

    @property
    def recipe(self) -> dict[str, Any]:
        if self.task == "universal":
            return recipe_payload("universal")
        # Symmetric tasks accept role=None; asymmetric always have a role.
        try:
            return recipe_payload(self.task, self.role)
        except InvalidRequestError:
            return {"task": self.task, "role": self.role}

    def to_dict(self) -> dict[str, Any]:
        return {
            "model": self.model,
            "variant": self.variant,
            "adapter": self.adapter,
            "revision": self.revision,
            "dimensions": int(self.dimensions),
            "native_dimensions": int(self.native_dimensions),
            "normalization": self.normalization,
            "task": self.task,
            "role": self.role,
            "recipe": self.recipe,
            "media_preprocess": dict(self.media_preprocess),
        }

    @property
    def id(self) -> str:
        payload = json.dumps(
            self.to_dict(), sort_keys=True, ensure_ascii=False, default=str
        )
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()

    def compatible_with(self, other: "EmbeddingSpace") -> bool:
        """True only when vectors from both spaces are directly comparable."""
        return self.to_dict() == other.to_dict()

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "EmbeddingSpace":
        return cls(
            model=str(data["model"]),
            variant=data.get("variant"),
            dimensions=int(data.get("dimensions", NATIVE_DIMENSIONS)),
            native_dimensions=int(data.get("native_dimensions", NATIVE_DIMENSIONS)),
            normalization=str(data.get("normalization", "l2")),
            task=str(data.get("task", "universal")),
            role=data.get("role"),
            adapter=data.get("adapter"),
            revision=data.get("revision"),
            media_preprocess=dict(data.get("media_preprocess") or {}),
        )


@dataclass(frozen=True)
class ExportRecord:
    id: str
    vector: np.ndarray
    modality: str = "text"
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        vector = np.asarray(self.vector, dtype=np.float32).reshape(-1)
        object.__setattr__(self, "vector", vector)

    def to_dict(self, *, encoding_format: str = "float") -> dict[str, Any]:
        if encoding_format == "base64":
            vector_value: Any = base64.b64encode(
                self.vector.astype("<f4").tobytes()
            ).decode("ascii")
        else:
            vector_value = [float(value) for value in self.vector.tolist()]
        return {
            "id": self.id,
            "vector": vector_value,
            "modality": self.modality,
            "metadata": dict(self.metadata),
        }

    @classmethod
    def from_dict(
        cls, data: Mapping[str, Any], *, dimensions: int | None = None
    ) -> "ExportRecord":
        raw = data.get("vector")
        if isinstance(raw, str):
            array = np.frombuffer(base64.b64decode(raw), dtype="<f4").astype(np.float32)
        else:
            array = np.asarray(raw, dtype=np.float32).reshape(-1)
        if dimensions is not None and array.shape[0] != dimensions:
            raise InvalidDimensionsError(
                f"record {data.get('id')!r} has {array.shape[0]} dims but space declares {dimensions}"
            )
        if not np.all(np.isfinite(array)):
            raise InvalidRequestError(
                f"record {data.get('id')!r} has non-finite values"
            )
        return cls(
            id=str(data["id"]),
            vector=array,
            modality=str(data.get("modality", "text")),
            metadata=dict(data.get("metadata") or {}),
        )


def _path(value: str | Path) -> Path:
    return Path(value).expanduser()


def write_export(
    path: str | Path,
    space: EmbeddingSpace,
    records: Iterable[ExportRecord],
    *,
    encoding_format: str = "float",
) -> Path:
    """Write an export atomically (JSONL for non-.pkl, pickle for .pkl)."""
    target = _path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    record_list = list(records)
    for record in record_list:
        if record.vector.shape[0] != space.dimensions:
            raise InvalidDimensionsError(
                f"record {record.id!r} has {record.vector.shape[0]} dims; space expects {space.dimensions}"
            )
        if not np.all(np.isfinite(record.vector)):
            raise InvalidRequestError(f"record {record.id!r} has non-finite values")
    temporary = target.with_name(f".{target.name}.tmp")
    if target.suffix.lower() in (".pkl", ".pickle"):
        with temporary.open("wb") as handle:
            pickle.dump(
                {
                    "format": FORMAT_NAME,
                    "version": FORMAT_VERSION,
                    "space": space.to_dict(),
                    "records": [record.to_dict() for record in record_list],
                },
                handle,
                protocol=pickle.HIGHEST_PROTOCOL,
            )
    else:
        header = {
            "format": FORMAT_NAME,
            "version": FORMAT_VERSION,
            "space": space.to_dict(),
        }
        with temporary.open("w", encoding="utf-8") as handle:
            handle.write(json.dumps(header, ensure_ascii=False) + "\n")
            for record in record_list:
                handle.write(
                    json.dumps(
                        record.to_dict(encoding_format=encoding_format),
                        ensure_ascii=False,
                    )
                    + "\n"
                )
    os.replace(temporary, target)
    return target


def _header_to_space(header: Mapping[str, Any]) -> EmbeddingSpace:
    if header.get("format") != FORMAT_NAME:
        raise SchemaMismatchError(
            f"not an {FORMAT_NAME!r} export (got {header.get('format')!r})"
        )
    if header.get("version") != FORMAT_VERSION:
        raise SchemaMismatchError(
            f"unsupported export version {header.get('version')!r}; expected {FORMAT_VERSION}"
        )
    space_data = header.get("space")
    if not isinstance(space_data, Mapping):
        raise SchemaMismatchError("export header is missing its space manifest")
    return EmbeddingSpace.from_dict(space_data)


def load_export(
    path: str | Path,
    *,
    expected_space: EmbeddingSpace | None = None,
) -> tuple[EmbeddingSpace, list[ExportRecord]]:
    """Load and validate an export; refuses spaces incompatible with ``expected_space``."""
    source = _path(path)
    if not source.is_file():
        raise InvalidRequestError(f"export file not found: {source}")
    if source.suffix.lower() in (".pkl", ".pickle"):
        with source.open("rb") as handle:
            payload = pickle.load(handle)
        if not isinstance(payload, Mapping):
            raise SchemaMismatchError("invalid pickle export payload")
        space = _header_to_space(payload)
        records = [
            ExportRecord.from_dict(item, dimensions=space.dimensions)
            for item in payload.get("records", [])
        ]
    else:
        with source.open("r", encoding="utf-8") as handle:
            first = handle.readline()
            if not first:
                raise SchemaMismatchError("export file is empty")
            try:
                header = json.loads(first)
            except json.JSONDecodeError as error:
                raise SchemaMismatchError(f"invalid export header: {error}") from error
            space = _header_to_space(header)
            records = []
            for line_number, line in enumerate(handle, start=2):
                if not line.strip():
                    continue
                try:
                    payload = json.loads(line)
                except json.JSONDecodeError as error:
                    raise SchemaMismatchError(
                        f"invalid record at line {line_number}: {error}"
                    ) from error
                records.append(
                    ExportRecord.from_dict(payload, dimensions=space.dimensions)
                )
    if expected_space is not None and not space.compatible_with(expected_space):
        raise SchemaMismatchError(
            "export space does not match the expected space "
            f"(export={space.id[:12]}, expected={expected_space.id[:12]}); re-export instead of mixing"
        )
    return space, records


__all__ = [
    "FORMAT_NAME",
    "FORMAT_VERSION",
    "EmbeddingSpace",
    "ExportRecord",
    "load_export",
    "write_export",
]
