"""Hybrid views: one universal collection + optional task-optimized views.

A *view* is an isolated embedding collection derived from the same source
records. Every view has its own manifest, vector matrix and id list::

    <root>/sources.jsonl
    <root>/views/universal/{manifest.json, ids.json, vectors.npy}
    <root>/views/search/{manifest.json, ids.json, vectors.npy}
    <root>/views/clustering/{manifest.json, ids.json, vectors.npy}

Rules enforced here:

* the **universal** view is always created first and stores raw (unprefixed)
  vectors for every source;
* optimized views are explicit and own one task recipe; vectors from two views
  are never compared or mixed in one query;
* pure-media sources (no text) carry the same vector in every view because
  media never receive text prefixes; only text and mixed sources are re-embedded
  when a new view is added;
* vectors are stored at native 768d; changing the view's effective dimension
  (MRL) truncates and re-normalizes on the fly without re-embedding;
* changing model/variant is a schema mismatch: a new store is required.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
from collections.abc import Mapping
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np

from .adapters.base import truncate_and_normalize
from .errors import InvalidRequestError, SchemaMismatchError
from .prefixes import format_text, normalize_role, normalize_task, recipe_payload
from .schema import ALLOWED_DIMENSIONS, NATIVE_DIMENSIONS, validate_dimensions

FORMAT = "embedding-toolkit-views"
VERSION = 1
_VIEW_NAME_RE = re.compile(r"^[a-z0-9][a-z0-9_-]{0,63}$")


@dataclass
class SourceRecord:
    """One original source element; vectors in views are derived from it."""

    id: str
    text: str | None = None
    title: str | None = None
    images: tuple[Any, ...] = ()
    audio: tuple[Any, ...] = ()
    videos: tuple[Any, ...] = ()
    metadata: Mapping[str, Any] = field(default_factory=dict)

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
        return present[0] if len(present) == 1 else "mixed"

    @property
    def is_media_only(self) -> bool:
        return self.text is None and bool(self.images or self.audio or self.videos)


@dataclass(frozen=True)
class ViewHit:
    id: str
    score: float
    modality: str
    metadata: Mapping[str, Any]
    view: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "score": float(self.score),
            "modality": self.modality,
            "metadata": dict(self.metadata),
            "view": self.view,
        }


def _safe_dir(source_id: str) -> str:
    return hashlib.sha256(source_id.encode("utf-8")).hexdigest()[:24]


def _save_media(value: Any, directory: Path, counter: list[int]) -> dict[str, Any]:
    from PIL import Image

    if isinstance(value, (str, Path)):
        return {"kind": "path", "path": str(Path(value).expanduser().resolve())}
    if isinstance(value, (bytes, bytearray, memoryview)):
        directory.mkdir(parents=True, exist_ok=True)
        name = f"blob_{counter[0]}.bin"
        counter[0] += 1
        (directory / name).write_bytes(bytes(value))
        return {"kind": "file", "file": name}
    if isinstance(value, Image.Image):
        directory.mkdir(parents=True, exist_ok=True)
        name = f"frame_{counter[0]}.npy"
        counter[0] += 1
        np.save(directory / name, np.asarray(value.convert("RGB"), dtype=np.uint8))
        return {"kind": "array", "file": name}
    if isinstance(value, np.ndarray):
        directory.mkdir(parents=True, exist_ok=True)
        name = f"array_{counter[0]}.npy"
        counter[0] += 1
        np.save(directory / name, value)
        return {"kind": "array", "file": name}
    if isinstance(value, Mapping):
        return {
            "kind": "dict",
            "items": {
                str(k): _save_media(v, directory, counter) for k, v in value.items()
            },
        }
    if isinstance(value, (list, tuple)):
        return {
            "kind": "list",
            "items": [_save_media(item, directory, counter) for item in value],
        }
    return {"kind": "json", "value": value}


def _load_media(spec: Mapping[str, Any], directory: Path) -> Any:
    kind = spec.get("kind")
    if kind == "path":
        return spec["path"]
    if kind == "file":
        return (directory / spec["file"]).read_bytes()
    if kind == "array":
        array = np.load(directory / spec["file"])
        # Images come back as arrays (accepted by the processor); frames too.
        return array
    if kind == "dict":
        return {
            key: _load_media(value, directory) for key, value in spec["items"].items()
        }
    if kind == "list":
        return [_load_media(item, directory) for item in spec["items"]]
    if kind == "json":
        return spec.get("value")
    raise SchemaMismatchError(f"unknown stored media kind: {kind!r}")


class ViewStore:
    """Persistent hybrid view store backed by NumPy vector files."""

    def __init__(self, root: str | Path, model: Any) -> None:
        self.root = Path(root).expanduser().resolve()
        self.model = model
        self.root.mkdir(parents=True, exist_ok=True)
        self.views_dir = self.root / "views"
        self.views_dir.mkdir(parents=True, exist_ok=True)
        self._model_id = str(getattr(model, "identifier", "custom"))
        self._variant = getattr(model, "variant", None)
        self._sources: dict[str, SourceRecord] = {}
        self._order: list[str] = []
        self._manifests: dict[str, dict[str, Any]] = {}
        self._ids: dict[str, list[str]] = {}
        self._vectors: dict[str, np.ndarray] = {}
        self._load_sources()
        self._load_views()
        if "universal" not in self._manifests:
            self._create_manifest(
                "universal",
                task="universal",
                role=None,
                dimensions=getattr(model, "_dimensions", None) or NATIVE_DIMENSIONS,
            )
            self._ids["universal"] = []
            self._vectors["universal"] = np.zeros(
                (0, NATIVE_DIMENSIONS), dtype=np.float32
            )
            self._save_view("universal")

    # -------------------------------------------------------------- loading
    @property
    def sources_path(self) -> Path:
        return self.root / "sources.jsonl"

    def _source_media_dir(self, source_id: str) -> Path:
        return self.root / "sources" / _safe_dir(source_id)

    def _load_sources(self) -> None:
        if not self.sources_path.is_file():
            return
        for line in self.sources_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            data = json.loads(line)
            source_id = str(data["id"])
            directory = self._source_media_dir(source_id)
            record = SourceRecord(
                id=source_id,
                text=data.get("text"),
                title=data.get("title"),
                images=tuple(
                    _load_media(item, directory) for item in data.get("images", [])
                ),
                audio=tuple(
                    _load_media(item, directory) for item in data.get("audio", [])
                ),
                videos=tuple(
                    _load_media(item, directory) for item in data.get("videos", [])
                ),
                metadata=dict(data.get("metadata") or {}),
            )
            self._sources[source_id] = record
            self._order.append(source_id)

    def _save_sources(self) -> None:
        lines: list[str] = []
        for source_id in self._order:
            record = self._sources[source_id]
            directory = self._source_media_dir(source_id)
            if directory.exists():
                shutil.rmtree(directory)
            counter = [0]
            payload = {
                "id": record.id,
                "text": record.text,
                "title": record.title,
                "images": [
                    _save_media(item, directory, counter) for item in record.images
                ],
                "audio": [
                    _save_media(item, directory, counter) for item in record.audio
                ],
                "videos": [
                    _save_media(item, directory, counter) for item in record.videos
                ],
                "metadata": dict(record.metadata),
            }
            lines.append(json.dumps(payload, ensure_ascii=False, default=str))
        temporary = self.sources_path.with_name(f".{self.sources_path.name}.tmp")
        temporary.write_text(
            "\n".join(lines) + ("\n" if lines else ""), encoding="utf-8"
        )
        os.replace(temporary, self.sources_path)

    def _load_views(self) -> None:
        if not self.views_dir.is_dir():
            return
        for directory in sorted(self.views_dir.iterdir()):
            if not directory.is_dir() or directory.name.startswith("."):
                continue
            manifest_path = directory / "manifest.json"
            if not manifest_path.is_file():
                continue
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            if (
                manifest.get("format") != "embedding-toolkit-view"
                or manifest.get("version") != VERSION
            ):
                raise SchemaMismatchError(f"unsupported view format in {manifest_path}")
            if (
                manifest.get("model") != self._model_id
                or manifest.get("variant") != self._variant
            ):
                raise SchemaMismatchError(
                    f"view {directory.name!r} was built with {manifest.get('model')}@"
                    f"{manifest.get('variant')}, not {self._model_id}@{self._variant}; "
                    "changing model/variant requires rebuilding the store"
                )
            ids_path = directory / "ids.json"
            vectors_path = directory / "vectors.npy"
            ids = (
                json.loads(ids_path.read_text(encoding="utf-8"))
                if ids_path.is_file()
                else []
            )
            if vectors_path.is_file():
                vectors = np.load(vectors_path).astype(np.float32)
                if vectors.ndim == 1:
                    vectors = vectors.reshape(1, -1)
            else:
                vectors = np.zeros((0, NATIVE_DIMENSIONS), dtype=np.float32)
            if vectors.shape[0] != len(ids):
                raise SchemaMismatchError(
                    f"view {directory.name!r} has {len(ids)} ids but {vectors.shape[0]} vectors"
                )
            self._manifests[directory.name] = manifest
            self._ids[directory.name] = [str(item) for item in ids]
            self._vectors[directory.name] = vectors

    # -------------------------------------------------------------- storage
    def _create_manifest(
        self,
        name: str,
        *,
        task: str,
        role: str | None,
        dimensions: int | None,
    ) -> None:
        task = normalize_task(task)
        if task == "universal":
            effective_role = None
        elif task in ("search", "qa", "fact_check", "code"):
            effective_role = normalize_role(task, role or "document")
            if effective_role != "document":
                raise InvalidRequestError(
                    f"optimized asymmetric view {name!r} indexes documents; role must be 'document'"
                )
        else:
            effective_role = normalize_role(
                task, role if role is not None else "element"
            )
        recipe = recipe_payload(task, effective_role)
        dims = validate_dimensions(dimensions)
        self._manifests[name] = {
            "format": "embedding-toolkit-view",
            "version": VERSION,
            "name": name,
            "task": task,
            "role": effective_role,
            "recipe": recipe,
            "model": self._model_id,
            "variant": self._variant,
            "adapter": getattr(self.model, "adapter_name", None),
            "dimensions": dims,
            "stored_dimensions": NATIVE_DIMENSIONS,
            "normalization": "l2",
            "media_preprocess": {
                "image_soft_tokens": 280,
                "video_fps": 1,
                "video_max_frames": 32,
                "audio_sample_rate": 16000,
                "note": "media are always raw; the preprocessing profile is shared across views",
            },
            "created_at": datetime.now(UTC).isoformat(timespec="seconds"),
        }

    def _save_view(self, name: str) -> None:
        directory = self.views_dir / name
        directory.mkdir(parents=True, exist_ok=True)
        manifest_tmp = directory / ".manifest.json.tmp"
        manifest_tmp.write_text(
            json.dumps(self._manifests[name], indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        os.replace(manifest_tmp, directory / "manifest.json")
        ids_tmp = directory / ".ids.json.tmp"
        ids_tmp.write_text(
            json.dumps(self._ids[name], ensure_ascii=False) + "\n", encoding="utf-8"
        )
        os.replace(ids_tmp, directory / "ids.json")
        vectors = np.asarray(self._vectors[name], dtype=np.float32)
        npy_tmp = directory / ".vectors.npy.tmp"
        with npy_tmp.open("wb") as handle:
            np.save(handle, vectors)
        os.replace(npy_tmp, directory / "vectors.npy")

    # ------------------------------------------------------------- embedding
    def _embed_source_universal(self, record: SourceRecord) -> np.ndarray:
        if record.text is None:
            if record.images or record.audio or record.videos:
                result = self.model.embed_mixed(
                    None,
                    images=list(record.images) or None,
                    audio=list(record.audio) or None,
                    videos=list(record.videos) or None,
                    dimensions=NATIVE_DIMENSIONS,
                )
                return result.vector
            raise InvalidRequestError(
                f"source {record.id!r} has neither text nor media"
            )
        if record.images or record.audio or record.videos:
            result = self.model.embed_mixed(
                record.text,
                images=list(record.images) or None,
                audio=list(record.audio) or None,
                videos=list(record.videos) or None,
                dimensions=NATIVE_DIMENSIONS,
            )
            return result.vector
        return self.model.embed_text(record.text, dimensions=NATIVE_DIMENSIONS).vector

    def _embed_source_view(
        self, record: SourceRecord, manifest: Mapping[str, Any]
    ) -> np.ndarray:
        task = str(manifest["task"])
        if task == "universal" or record.is_media_only:
            return self._embed_source_universal(record)
        assert record.text is not None
        role = manifest.get("role")
        formatted = format_text(record.text, task=task, role=role, title=record.title)
        if record.images or record.audio or record.videos:
            result = self.model.embed_mixed(
                formatted,
                images=list(record.images) or None,
                audio=list(record.audio) or None,
                videos=list(record.videos) or None,
                dimensions=NATIVE_DIMENSIONS,
            )
            return result.vector
        return self.model.embed_text(formatted, dimensions=NATIVE_DIMENSIONS).vector

    # ------------------------------------------------------------- ingestion
    def _coerce_source(
        self,
        source_id: str,
        *,
        text: str | None,
        title: str | None,
        images: Any,
        audio: Any,
        video: Any,
        metadata: Mapping[str, Any] | None,
    ) -> SourceRecord:
        if not isinstance(source_id, str) or not source_id.strip():
            raise InvalidRequestError("source_id must be a non-empty string")
        if text is not None and (not isinstance(text, str) or not text.strip()):
            raise InvalidRequestError("source text must be a non-empty string or None")

        def tuple_of(value: Any) -> tuple[Any, ...]:
            if value is None:
                return ()
            if isinstance(value, (list, tuple)) and not isinstance(value, (str, bytes)):
                return tuple(value)
            return (value,)

        images_t = tuple_of(images)
        audio_t = tuple_of(audio)
        if video is None:
            videos_t: tuple[Any, ...] = ()
        elif isinstance(video, dict):
            videos_t = (video,)
        elif isinstance(video, (list, tuple)):
            if not video:
                videos_t = ()
            elif isinstance(video[0], (list, tuple)):
                # A list of videos (each a frame sequence).
                videos_t = tuple(video)
            else:
                # A single video given as a list of frames.
                videos_t = (list(video),)
        else:
            videos_t = (video,)
        if text is None and not (images_t or audio_t or videos_t):
            raise InvalidRequestError("a source needs text or at least one media item")
        return SourceRecord(
            id=source_id,
            text=text,
            title=title,
            images=images_t,
            audio=audio_t,
            videos=videos_t,
            metadata=dict(metadata or {}),
        )

    def ingest(
        self,
        source_id: str,
        *,
        text: str | None = None,
        title: str | None = None,
        images: Any = None,
        audio: Any = None,
        video: Any = None,
        metadata: Mapping[str, Any] | None = None,
    ) -> SourceRecord:
        """Add or replace one source and compute its vector in every active view."""
        record = self._coerce_source(
            source_id,
            text=text,
            title=title,
            images=images,
            audio=audio,
            video=video,
            metadata=metadata,
        )
        universal_vector = self._embed_source_universal(record)
        new_vectors: dict[str, np.ndarray] = {"universal": universal_vector}
        for name, manifest in self._manifests.items():
            if name == "universal":
                continue
            if record.is_media_only:
                new_vectors[name] = universal_vector
            else:
                new_vectors[name] = self._embed_source_view(record, manifest)

        existed = source_id in self._sources
        if not existed:
            self._order.append(source_id)
        self._sources[source_id] = record
        for name, vector in new_vectors.items():
            ids = self._ids[name]
            vectors = self._vectors[name]
            if existed and source_id in ids:
                index = ids.index(source_id)
                vectors[index] = vector
            else:
                ids.append(source_id)
                vectors = (
                    np.vstack([vectors, vector.reshape(1, -1)])
                    if vectors.size
                    else vector.reshape(1, -1)
                )
                self._vectors[name] = vectors
        self._save_sources()
        for name in self._manifests:
            self._save_view(name)
        return record

    def delete(self, source_id: str) -> bool:
        """Remove a source id from the source list and from every view."""
        if source_id not in self._sources:
            return False
        del self._sources[source_id]
        self._order = [item for item in self._order if item != source_id]
        for name in list(self._manifests):
            ids = self._ids[name]
            if source_id in ids:
                index = ids.index(source_id)
                ids.pop(index)
                self._vectors[name] = np.delete(self._vectors[name], index, axis=0)
            self._save_view(name)
        self._save_sources()
        directory = self._source_media_dir(source_id)
        if directory.exists():
            shutil.rmtree(directory)
        return True

    # ---------------------------------------------------------------- views
    def add_view(
        self,
        name: str,
        *,
        task: str,
        role: str | None = None,
        dimensions: int | None = None,
    ) -> dict[str, Any]:
        """Create an isolated optimized view, re-embedding only text/mixed sources."""
        if not isinstance(name, str) or not _VIEW_NAME_RE.match(name):
            raise InvalidRequestError(
                "view name must match ^[a-z0-9][a-z0-9_-]{0,63}$ (lowercase letters, digits, _ and -)"
            )
        if name == "universal":
            raise InvalidRequestError("the universal view already exists")
        if name in self._manifests:
            raise SchemaMismatchError(f"view {name!r} already exists")
        normalized = normalize_task(task)
        if normalized == "universal":
            raise InvalidRequestError(
                "optimized views need a task other than 'universal'"
            )
        self._create_manifest(name, task=normalized, role=role, dimensions=dimensions)
        manifest = self._manifests[name]
        ids: list[str] = []
        vectors: list[np.ndarray] = []
        for source_id in self._order:
            record = self._sources[source_id]
            universal_ids = self._ids["universal"]
            if record.is_media_only and source_id in universal_ids:
                vector = self._vectors["universal"][universal_ids.index(source_id)]
            else:
                vector = self._embed_source_view(record, manifest)
            ids.append(source_id)
            vectors.append(vector.astype(np.float32))
        self._ids[name] = ids
        self._vectors[name] = (
            np.stack(vectors, axis=0).astype(np.float32)
            if vectors
            else np.zeros((0, NATIVE_DIMENSIONS), dtype=np.float32)
        )
        self._save_view(name)
        return manifest

    def set_dimensions(self, view: str, dimensions: int) -> dict[str, Any]:
        """Change the effective MRL dimension without re-embedding (vectors are stored 768d)."""
        if view not in self._manifests:
            raise SchemaMismatchError(f"unknown view {view!r}")
        dims = validate_dimensions(dimensions)
        self._manifests[view]["dimensions"] = dims
        self._save_view(view)
        return self._manifests[view]

    def views(self) -> dict[str, dict[str, Any]]:
        return {
            name: json.loads(json.dumps(manifest))
            for name, manifest in self._manifests.items()
        }

    def manifest(self, view: str) -> dict[str, Any]:
        if view not in self._manifests:
            raise SchemaMismatchError(
                f"unknown view {view!r}; available: {sorted(self._manifests)}"
            )
        return json.loads(json.dumps(self._manifests[view]))

    def ids(self, view: str) -> list[str]:
        if view not in self._ids:
            raise SchemaMismatchError(f"unknown view {view!r}")
        return list(self._ids[view])

    def source(self, source_id: str) -> SourceRecord | None:
        return self._sources.get(source_id)

    # -------------------------------------------------------------- queries
    def _query_native_vector(
        self,
        view: str,
        *,
        text: str | None,
        images: Any,
        audio: Any,
        video: Any,
    ) -> np.ndarray:
        manifest = self.manifest(view)
        task = str(manifest["task"])
        formatted: str | None = None
        if text is not None:
            if not isinstance(text, str) or not text.strip():
                raise InvalidRequestError("query text must be a non-empty string")
            if view == "universal" or task == "universal":
                formatted = text
            elif manifest["recipe"].get("symmetric"):
                formatted = format_text(text, task=task, role=None)
            else:
                formatted = format_text(text, task=task, role="query")
        if images is not None or audio is not None or video is not None:
            result = self.model.embed_mixed(
                formatted,
                images=images,
                audio=audio,
                video=video,
                dimensions=NATIVE_DIMENSIONS,
            )
        elif formatted is not None:
            result = self.model.embed_text(formatted, dimensions=NATIVE_DIMENSIONS)
        else:
            raise InvalidRequestError("a query needs text or media")
        return np.asarray(result.vector, dtype=np.float32)

    def query(
        self,
        view: str,
        *,
        text: str | None = None,
        images: Any = None,
        audio: Any = None,
        video: Any = None,
        top_k: int = 10,
        filter: Any = None,
    ) -> list[ViewHit]:
        """Query one view only. Vectors from different views are never mixed."""
        if view not in self._manifests:
            raise SchemaMismatchError(
                f"unknown view {view!r}; available: {sorted(self._manifests)}"
            )
        if top_k <= 0:
            return []
        manifest = self._manifests[view]
        dims = int(manifest.get("dimensions") or NATIVE_DIMENSIONS)
        if dims not in ALLOWED_DIMENSIONS:
            raise SchemaMismatchError(f"view {view!r} has invalid dimensions {dims}")
        query_vector = self._query_native_vector(
            view, text=text, images=images, audio=audio, video=video
        )
        projected_query = truncate_and_normalize(query_vector, dims)
        ids = self._ids[view]
        if not ids:
            return []
        matrix = self._vectors[view][:, :dims].astype(np.float32)
        norms = np.linalg.norm(matrix, axis=1, keepdims=True)
        norms[norms == 0.0] = 1.0
        projected = matrix / norms
        scores = projected @ projected_query
        candidates = []
        predicate = None
        if filter is not None:
            predicate = filter if callable(filter) else None
            if predicate is None and hasattr(filter, "matches"):
                predicate = filter.matches
        for index, source_id in enumerate(ids):
            record = self._sources.get(source_id)
            metadata = dict(record.metadata) if record is not None else {}
            if predicate is not None:
                probe = {
                    "id": source_id,
                    "modality": record.modality if record else "unknown",
                    **metadata,
                }
                if not predicate(probe):
                    continue
            candidates.append(
                (
                    float(scores[index]),
                    source_id,
                    record.modality if record is not None else "unknown",
                    metadata,
                )
            )
        candidates.sort(key=lambda item: (-item[0], item[1]))
        return [
            ViewHit(
                id=source_id,
                score=score,
                modality=modality,
                metadata=metadata,
                view=view,
            )
            for score, source_id, modality, metadata in candidates[: int(top_k)]
        ]


__all__ = ["FORMAT", "VERSION", "SourceRecord", "ViewHit", "ViewStore"]
