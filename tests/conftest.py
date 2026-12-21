from __future__ import annotations

import hashlib
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

from embedding_toolkit import (
    Capabilities,
    EmbeddingModel,
    EncodedEmbedding,
    Usage,
)
from embedding_toolkit.adapters.base import truncate_and_normalize
from embedding_toolkit.prefixes import format_text, normalize_role, normalize_task


def media_fingerprint(value: Any) -> str:
    if isinstance(value, (str, Path)):
        return f"path:{value}"
    if isinstance(value, (bytes, bytearray, memoryview)):
        return f"bytes:{hashlib.sha256(bytes(value)).hexdigest()}"
    if isinstance(value, np.ndarray):
        return f"array:{value.shape}:{value.dtype}:{hashlib.sha256(np.ascontiguousarray(value).tobytes()).hexdigest()}"
    if isinstance(value, dict):
        return "dict:" + ",".join(
            f"{key}={media_fingerprint(val)}" for key, val in sorted(value.items())
        )
    if isinstance(value, (list, tuple)):
        return "list:" + ",".join(media_fingerprint(item) for item in value)
    if hasattr(value, "convert") and hasattr(value, "size"):
        array = np.asarray(value.convert("RGB"), dtype=np.uint8)
        return "pil:" + media_fingerprint(array)
    return f"{type(value).__name__}:{value!r}"


def deterministic_vector(key: str, dimensions: int = 768) -> np.ndarray:
    seed = int.from_bytes(hashlib.sha256(key.encode("utf-8")).digest()[:8], "little")
    rng = np.random.default_rng(seed)
    vector = rng.standard_normal(768).astype(np.float32)
    return truncate_and_normalize(vector, dimensions)


class FakeAdapter:
    """Deterministic in-process adapter used across non-integration tests."""

    name = "fake"

    def __init__(self, capabilities: Capabilities | None = None) -> None:
        self.capabilities = capabilities or Capabilities()
        self.requests: list[Any] = []
        self.formatted_texts: list[str | None] = []
        self.warmed = False
        self.count_calls = 0

    def warmup(self, engine: Any) -> None:
        self.warmed = True

    def count_tokens(self, engine: Any, text: str) -> int:
        self.count_calls += 1
        return max(1, len(str(text).split()))

    def encode(self, engine: Any, request: Any) -> EncodedEmbedding:
        self.requests.append(request)
        task = normalize_task(request.task)
        role: str | None = None
        formatted: str | None = None
        if request.text is not None:
            formatted = format_text(
                request.text, task=task, role=request.role, title=request.title
            )
            if task != "universal":
                role = normalize_role(task, request.role)
                if role == "element":
                    role = None
        elif task != "universal" and request.role is not None:
            role = normalize_role(task, request.role)
            if role == "element":
                role = None
        self.formatted_texts.append(formatted)
        parts = [
            f"text={formatted!r}",
            f"images={[media_fingerprint(item) for item in request.images]}",
            f"audio={[media_fingerprint(item) for item in request.audio]}",
            f"video={[media_fingerprint(item) for item in request.videos]}",
        ]
        vector = deterministic_vector("|".join(parts), request.dimensions or 768)
        truncated = bool(formatted and "[TRUNCATE]" in formatted)
        warnings = ("fake truncation",) if truncated else ()
        return EncodedEmbedding(
            vector=vector,
            modality=request.modality,
            task=task,
            role=role,
            usage=Usage(
                text_tokens=len(formatted.split()) if formatted else 0,
                image_tokens=len(request.images),
                video_tokens=len(request.videos),
                audio_tokens=len(request.audio),
                estimated=False,
            ),
            native_dimensions=768,
            truncated=truncated,
            warnings=warnings,
        )


class FakeSession:
    def __init__(self, role: str, output_name: str, handler: Any) -> None:
        self.role = role
        self.output_name = output_name
        self.handler = handler
        self.calls: list[dict[str, np.ndarray]] = []

    def get_outputs(self) -> list[Any]:
        return [SimpleNamespace(name=self.output_name)]

    def run(self, output_names: Any, feeds: dict[str, np.ndarray]) -> list[np.ndarray]:
        self.calls.append(
            {key: np.array(value, copy=True) for key, value in feeds.items()}
        )
        return [self.handler(feeds)]


class FakeEngine:
    """Minimal ONNX engine stub recording sessions and feeds."""

    def __init__(self) -> None:
        self.session_calls: list[str] = []
        self.sessions: dict[str, FakeSession] = {}
        self.feeds: dict[str, list[dict[str, np.ndarray]]] = {}

    def add(
        self,
        role: str,
        handler: Any,
        *,
        output_name: str | None = None,
    ) -> None:
        names = {
            "text": "sentence_embedding",
            "vision": "image_features",
            "audio": "audio_features",
        }
        session = FakeSession(
            role, output_name or names.get(role, f"{role}_out"), handler
        )
        self.sessions[role] = session
        self.feeds[role] = session.calls

    def session(self, role: str) -> FakeSession:
        self.session_calls.append(role)
        if role not in self.sessions:
            raise AssertionError(f"unexpected session request {role!r}")
        return self.sessions[role]


@pytest.fixture
def fake_adapter() -> FakeAdapter:
    return FakeAdapter()


@pytest.fixture
def fake_model(tmp_path: Path, fake_adapter: FakeAdapter) -> EmbeddingModel:
    return EmbeddingModel(
        "embeddinggemma-2",
        adapter=fake_adapter,
        variant="q8",
        home=tmp_path / "home",
    )
