"""Incremental corpus exporter to a portable :mod:`formats` file (v0.2).

Text and code files are split into token-budgeted chunks with overlap; images
become one record; audio is decoded to mono 16 kHz and split into segments;
video is sampled at 1 fps and split into clips. Every record keeps its source
path and offsets in metadata. The export manifest (:class:`EmbeddingSpace`)
includes model, variant, dimension, task recipe and media/chunking config so two
exports with different contracts are never mixed.
"""

from __future__ import annotations

import re
import time
from collections import Counter
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


from .errors import InvalidRequestError, SchemaMismatchError
from .formats import EmbeddingSpace, ExportRecord, load_export, write_export
from .media import decode_audio, normalize_video_item
from .prefixes import normalize_role, normalize_task
from .schema import validate_dimensions

TEXT_EXTENSIONS = {
    ".txt",
    ".md",
    ".rst",
    ".py",
    ".js",
    ".ts",
    ".tsx",
    ".jsx",
    ".json",
    ".yaml",
    ".yml",
    ".toml",
    ".ini",
    ".cfg",
    ".csv",
    ".html",
    ".htm",
    ".xml",
    ".sql",
    ".sh",
    ".c",
    ".h",
    ".cpp",
    ".hpp",
    ".java",
    ".go",
    ".rs",
    ".rb",
    ".php",
    ".css",
    ".tex",
    ".log",
    ".srt",
    ".vtt",
}
IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".gif", ".tif", ".tiff"}
AUDIO_EXTENSIONS = {".wav", ".mp3", ".flac", ".ogg", ".m4a", ".aac", ".opus"}
VIDEO_EXTENSIONS = {".mp4", ".mov", ".mkv", ".webm", ".avi", ".m4v"}


@dataclass
class ExportConfig:
    task: str = "universal"
    role: str | None = None
    dimensions: int = 768
    chunk_size: int = 512
    chunk_overlap: int = 64
    audio_segment_seconds: float = 60.0
    video_fps: float = 1.0
    video_clip_frames: int = 32
    video_max_frames: int = 256
    modalities: tuple[str, ...] = ("text", "image", "audio", "video")

    def __post_init__(self) -> None:
        self.task = normalize_task(self.task)
        self.dimensions = validate_dimensions(self.dimensions)
        if self.chunk_size <= 0:
            raise InvalidRequestError("chunk_size must be positive")
        if self.chunk_overlap < 0 or self.chunk_overlap >= self.chunk_size:
            raise InvalidRequestError("chunk_overlap must be >= 0 and < chunk_size")
        if self.audio_segment_seconds <= 0:
            raise InvalidRequestError("audio_segment_seconds must be positive")
        if self.video_fps <= 0:
            raise InvalidRequestError("video_fps must be positive")
        if self.video_clip_frames <= 0:
            raise InvalidRequestError("video_clip_frames must be positive")
        unknown = set(self.modalities) - {"text", "image", "audio", "video"}
        if unknown:
            raise InvalidRequestError(f"unknown modalities: {sorted(unknown)}")
        self.modalities = tuple(self.modalities)
        self.resolved_role()

    def resolved_role(self) -> str | None:
        if self.task == "universal":
            return None
        if self.task in ("search", "qa", "fact_check", "code"):
            role = normalize_role(self.task, self.role or "document")
            if role != "document":
                raise InvalidRequestError(
                    f"task {self.task!r} exports corpus documents; role must be 'document'"
                )
            return role
        return normalize_role(
            self.task, self.role if self.role is not None else "element"
        )

    def space(self, model: Any) -> EmbeddingSpace:
        task = self.task
        role = self.resolved_role()
        revision = None
        try:
            resolved = model.resolved
            if resolved.variant is not None:
                revision = resolved.variant.revision
        except Exception:  # noqa: BLE001 - custom model may not expose resolved
            revision = None
        preprocess = {
            "chunk_size_tokens": int(self.chunk_size),
            "chunk_overlap_tokens": int(self.chunk_overlap),
            "audio_sample_rate": 16000,
            "audio_segment_seconds": float(self.audio_segment_seconds),
            "video_fps": float(self.video_fps),
            "video_clip_frames": int(self.video_clip_frames),
            "video_max_frames": int(self.video_max_frames),
            "image_soft_tokens": 280,
            "video_soft_tokens_per_frame": 140,
            "modalities": list(self.modalities),
        }
        return EmbeddingSpace(
            model=str(model.identifier),
            variant=getattr(model, "variant", None),
            dimensions=self.dimensions,
            native_dimensions=768,
            normalization="l2",
            task=task,
            role=role,
            adapter=getattr(model, "adapter_name", None),
            revision=revision,
            media_preprocess=preprocess,
        )


@dataclass
class ExportSummary:
    output: str
    space: EmbeddingSpace
    count: int
    counts_by_modality: Mapping[str, int] = field(default_factory=dict)
    reused: int = 0
    embedded: int = 0
    elapsed_s: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "output": self.output,
            "space": self.space.to_dict(),
            "space_id": self.space.id,
            "count": self.count,
            "counts_by_modality": dict(self.counts_by_modality),
            "reused": self.reused,
            "embedded": self.embedded,
            "elapsed_s": self.elapsed_s,
        }


def _classify(path: Path) -> str | None:
    suffix = path.suffix.lower()
    if suffix in TEXT_EXTENSIONS:
        return "text"
    if suffix in IMAGE_EXTENSIONS:
        return "image"
    if suffix in AUDIO_EXTENSIONS:
        return "audio"
    if suffix in VIDEO_EXTENSIONS:
        return "video"
    return None


def _count_tokens(model: Any, text: str) -> int:
    counter = getattr(model, "count_tokens", None)
    if callable(counter):
        try:
            return max(1, int(counter(text)))
        except Exception:  # noqa: BLE001 - fall back to whitespace estimate
            pass
    return max(1, int(round(len(text) / 4.0)))


def chunk_text(
    model: Any,
    text: str,
    *,
    chunk_size: int,
    chunk_overlap: int,
) -> list[str]:
    """Split text into chunks of at most ``chunk_size`` tokens with overlap."""
    words = re.findall(r"\S+\s*", text)
    if not words:
        return []
    if _count_tokens(model, text) <= chunk_size:
        return [text]
    chunks: list[str] = []
    start = 0
    total = len(words)
    while start < total:
        if _count_tokens(model, "".join(words[start:])) <= chunk_size:
            end = total
        else:
            low, high = start + 1, total
            best = start + 1
            while low <= high:
                middle = (low + high) // 2
                candidate = "".join(words[start:middle])
                if _count_tokens(model, candidate) <= chunk_size:
                    best = middle
                    low = middle + 1
                else:
                    high = middle - 1
            end = best
        chunk = "".join(words[start:end]).strip()
        if chunk:
            chunks.append(chunk)
        if end >= total:
            break
        overlap_words = int(round((end - start) * (chunk_overlap / float(chunk_size))))
        overlap_words = max(0, min(overlap_words, end - start - 1))
        start = end - overlap_words
    return chunks


def _embed_text_chunk(
    model: Any, chunk: str, source: str, config: ExportConfig, index: int
) -> Any:
    if config.task == "universal":
        return model.embed_text(chunk, dimensions=config.dimensions)
    # All export text records are corpus documents (role document for asymmetric
    # tasks, same prefix for symmetric tasks).
    return model.embed_document(
        chunk, title=source, task=config.task, dimensions=config.dimensions
    )


def _records_for_file(
    model: Any,
    path: Path,
    relative: str,
    modality: str,
    config: ExportConfig,
    stats: Mapping[str, int],
) -> list[ExportRecord]:
    base_meta = {
        "modality": modality,
        "source": relative,
        "mtime_ns": int(stats["mtime_ns"]),
        "size": int(stats["size"]),
    }
    if modality == "text":
        text = path.read_text(encoding="utf-8", errors="replace")
        records: list[ExportRecord] = []
        for index, chunk in enumerate(
            chunk_text(
                model,
                text,
                chunk_size=config.chunk_size,
                chunk_overlap=config.chunk_overlap,
            )
        ):
            result = _embed_text_chunk(model, chunk, relative, config, index)
            metadata = {
                **base_meta,
                "title": relative,
                "chunk_index": index,
                "task": config.task,
            }
            records.append(
                ExportRecord(
                    id=f"{relative}#chunk{index:04d}",
                    vector=result.vector,
                    modality="text",
                    metadata=metadata,
                )
            )
        return records
    if modality == "image":
        result = model.embed_image(str(path), dimensions=config.dimensions)
        metadata = {**base_meta, "title": path.name}
        try:
            from PIL import Image

            with Image.open(path) as image:
                metadata["width"], metadata["height"] = image.size
        except Exception:  # noqa: BLE001 - optional metadata
            pass
        return [
            ExportRecord(
                id=relative, vector=result.vector, modality="image", metadata=metadata
            )
        ]
    if modality == "audio":
        waveform = decode_audio(str(path), sample_rate=16000)
        segment_samples = max(1, int(round(config.audio_segment_seconds * 16000)))
        records = []
        for index, start in enumerate(range(0, waveform.size, segment_samples)):
            end = min(waveform.size, start + segment_samples)
            segment = waveform[start:end]
            if segment.size == 0:
                continue
            result = model.embed_audio(segment, dimensions=config.dimensions)
            metadata = {
                **base_meta,
                "segment_index": index,
                "start_s": start / 16000.0,
                "end_s": end / 16000.0,
            }
            records.append(
                ExportRecord(
                    id=f"{relative}#seg{index:04d}",
                    vector=result.vector,
                    modality="audio",
                    metadata=metadata,
                )
            )
        return records
    if modality == "video":
        frames = normalize_video_item(
            str(path), fps=config.video_fps, max_frames=config.video_max_frames
        )
        records = []
        clip_size = config.video_clip_frames
        for index, start in enumerate(range(0, len(frames), clip_size)):
            clip = frames[start : start + clip_size]
            if not clip:
                continue
            result = model.embed_video(clip, dimensions=config.dimensions)
            metadata = {
                **base_meta,
                "clip_index": index,
                "start_s": start / config.video_fps,
                "end_s": (start + len(clip)) / config.video_fps,
                "fps": config.video_fps,
                "frames": len(clip),
            }
            records.append(
                ExportRecord(
                    id=f"{relative}#clip{index:04d}",
                    vector=result.vector,
                    modality="video",
                    metadata=metadata,
                )
            )
        return records
    raise InvalidRequestError(f"unsupported modality {modality!r}")


def export_corpus(
    model: Any,
    root: str | Path,
    output: str | Path,
    config: ExportConfig | None = None,
    *,
    incremental: bool = True,
    progress: Callable[[int, int], None] | None = None,
) -> ExportSummary:
    """Embed a directory tree into a versioned export file.

    With ``incremental=True`` and an existing compatible export, unchanged files
    (same mtime_ns and size) reuse their previous records; new/changed files are
    embedded; deleted files disappear from the new export. An incompatible
    existing export raises :class:`SchemaMismatchError` and is never mixed.
    """
    started = time.perf_counter()
    config = config or ExportConfig()
    root_path = Path(root).expanduser().resolve()
    if not root_path.is_dir():
        raise InvalidRequestError(f"corpus directory not found: {root_path}")
    output_path = Path(output).expanduser()
    space = config.space(model)

    files: list[tuple[Path, str, str, dict[str, int]]] = []
    for path in sorted(root_path.rglob("*")):
        if not path.is_file():
            continue
        relative = path.relative_to(root_path).as_posix()
        if any(part.startswith(".") for part in Path(relative).parts):
            continue
        modality = _classify(path)
        if modality is None or modality not in config.modalities:
            continue
        stat = path.stat()
        files.append(
            (
                path,
                relative,
                modality,
                {"mtime_ns": stat.st_mtime_ns, "size": stat.st_size},
            )
        )

    reused_by_source: dict[str, list[ExportRecord]] = {}
    reused = 0
    if incremental and output_path.is_file():
        previous_space, previous_records = load_export(output_path)
        if not previous_space.compatible_with(space):
            raise SchemaMismatchError(
                "existing export belongs to an incompatible space "
                f"(existing={previous_space.id[:12]}, current={space.id[:12]}); "
                "use incremental=False or a different output path"
            )
        for record in previous_records:
            source = record.metadata.get("source")
            if source:
                reused_by_source.setdefault(str(source), []).append(record)

    all_records: list[ExportRecord] = []
    embedded = 0
    total_files = len(files)
    for processed, (path, relative, modality, stats) in enumerate(files, start=1):
        existing = reused_by_source.get(relative)
        can_reuse = bool(
            incremental
            and existing
            and all(
                int(record.metadata.get("mtime_ns", -1)) == stats["mtime_ns"]
                and int(record.metadata.get("size", -1)) == stats["size"]
                and record.metadata.get("modality", modality) == modality
                for record in existing
            )
        )
        if can_reuse:
            records = list(existing)
            reused += len(records)
        else:
            records = _records_for_file(model, path, relative, modality, config, stats)
            embedded += len(records)
        all_records.extend(records)
        if progress is not None:
            progress(processed, total_files)

    write_export(output_path, space, all_records)
    counts = Counter(record.modality for record in all_records)
    return ExportSummary(
        output=str(output_path),
        space=space,
        count=len(all_records),
        counts_by_modality=dict(counts),
        reused=reused,
        embedded=embedded,
        elapsed_s=time.perf_counter() - started,
    )


__all__ = [
    "AUDIO_EXTENSIONS",
    "ExportConfig",
    "ExportSummary",
    "IMAGE_EXTENSIONS",
    "TEXT_EXTENSIONS",
    "VIDEO_EXTENSIONS",
    "chunk_text",
    "export_corpus",
]
