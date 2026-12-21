"""`embedding_toolkit.embedding_model` — the public, library-first API.

``EmbeddingModel`` resolves a curated model variant (or a custom ONNX
directory), loads the one CPU ONNX engine, and returns L2-normalized
embeddings for text, images, audio, video and mixtures.

**Universal mode by default.** ``embed(...)`` / ``embed_text(...)`` send raw
content through the model with no task prefix: one vector per element, one
index, useful for any later operation. Optimal task recipes are explicit:
``embed_query(text, task="search")``, ``embed_document(text, title=...)``,
or ``embed_text(text, task="clustering")``. Media are always embedded raw.
"""

from __future__ import annotations

import asyncio
import logging
import threading
import time
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from types import TracebackType
from typing import Any, Self

import numpy as np

from .adapters import Adapter, create_adapter, validate_adapter_files
from .catalog import Capabilities, ModelInfo
from .catalog import get as get_catalog_model
from .catalog import parse_alias
from .engine import OnnxEngine
from .errors import (
    AdapterNotAvailableError,
    InvalidRequestError,
    ModelNotDownloadedError,
    TruncationError,
    UnsupportedCapabilityError,
)
from .models import ModelStore, ResolvedModel
from .observability import ensure_request_id, log_event
from .prefixes import format_text, normalize_role, normalize_task
from .results import Classification, EmbeddingResult, Usage
from .schema import (
    EmbeddingRequest,
    coerce_texts,
    normalize_request,
    validate_dimensions,
)
from .threads import AUTO_THREADS, resolve_threads

logger = logging.getLogger(__name__)


class EmbeddingModel:
    """A local EmbeddingGemma 2 ONNX model, loaded lazily on first use.

    Parameters
    ----------
    identifier:
        Catalog id (``embeddinggemma-2``), alias (``embeddinggemma-2@q8``), a
        cached variant, a local directory or a hub repo. When omitted, the
        model in use from ``config.json`` is used.
    adapter:
        Adapter name or a ready-made adapter instance (tests/custom runtimes).
    variant:
        Quantization variant (``q8``, ``q4-a8``, ``q4``, ``fp32``).
    files:
        Role -> path mapping for custom local models.
    home / threads:
        Toolkit home override and ONNX Runtime thread count.
    strict:
        When true, a truncated input raises :class:`TruncationError` instead of
        returning a result with ``truncated=True``.
    """

    def __init__(
        self,
        identifier: str | None = None,
        *,
        adapter: Adapter | str | None = None,
        adapter_options: Mapping[str, Any] | None = None,
        variant: str | None = None,
        files: Mapping[str, str] | None = None,
        home: str | Path | None = None,
        threads: int | str = AUTO_THREADS,
        strict: bool = False,
        dimensions: int | None = None,
    ) -> None:
        self._identifier = identifier
        self._store = ModelStore(home=home)
        self._variant = variant
        self._files_override = dict(files or {})
        self._injected_adapter: Adapter | None = (
            adapter if adapter is not None and not isinstance(adapter, str) else None
        )
        self._adapter: Adapter | None = None
        self._adapter_name: str | None = adapter if isinstance(adapter, str) else None
        self._adapter_options = dict(adapter_options or {})
        self._threads = resolve_threads(threads)
        self._strict = bool(strict)
        self._dimensions = (
            validate_dimensions(dimensions) if dimensions is not None else None
        )
        self._resolved: ResolvedModel | None = None
        self._engine: OnnxEngine | None = None
        self._lock = threading.RLock()

    # ------------------------------------------------------------------ info
    @property
    def identifier(self) -> str:
        return self._identifier or self._store.current() or "(none)"

    @property
    def variant(self) -> str | None:
        if self._resolved is not None and self._resolved.variant is not None:
            return self._resolved.variant.name
        if self._variant is not None:
            return self._variant
        if self._identifier is not None:
            try:
                base_identifier, alias_variant = parse_alias(self._identifier)
                if alias_variant is not None:
                    return alias_variant
                model_identifier = base_identifier
            except Exception:  # noqa: BLE001
                model_identifier = self._identifier
        if self._identifier is None:
            selected = self._store.current_variant()
            if selected is not None:
                return selected
            model = get_catalog_model(self._store.current() or "")
        else:
            if (
                self._identifier == self._store.current()
                and self._store.current_variant() is not None
            ):
                return self._store.current_variant()
            model = get_catalog_model(model_identifier)
        if model is not None and model.default_variant is not None:
            return model.default_variant.name
        return None

    @property
    def adapter_name(self) -> str:
        if self._injected_adapter is not None:
            return getattr(
                self._injected_adapter, "name", type(self._injected_adapter).__name__
            )
        if self._adapter_name:
            return self._adapter_name
        resolved = self._resolve()
        if resolved.catalog is not None:
            return resolved.catalog.adapter
        if resolved.adapter:
            return resolved.adapter
        raise AdapterNotAvailableError(
            f"cannot infer an adapter for {self.identifier!r}; pass adapter=<name>"
        )

    @property
    def resolved(self) -> ResolvedModel:
        return self._resolve()

    @property
    def is_loaded(self) -> bool:
        return self._adapter is not None

    def _safe_adapter_name(self) -> str | None:
        try:
            return self.adapter_name
        except Exception:  # noqa: BLE001
            if self._injected_adapter is not None:
                return getattr(
                    self._injected_adapter,
                    "name",
                    type(self._injected_adapter).__name__,
                )
            return self._adapter_name

    @property
    def capabilities(self) -> Capabilities:
        adapter = self._injected_adapter or self._adapter
        if adapter is not None:
            declared = getattr(adapter, "capabilities", None)
            if isinstance(declared, Capabilities):
                return declared
            if isinstance(declared, Mapping):
                try:
                    return Capabilities(**dict(declared))
                except TypeError:
                    return Capabilities()
            return Capabilities()
        resolved = self._resolve()
        if resolved.catalog is not None and self._adapter_name is None:
            return resolved.catalog.capabilities
        return Capabilities()

    def model_info(self) -> ModelInfo:
        if self._identifier is not None or self._store.current() is not None:
            try:
                resolved = self._resolve()
            except Exception:  # noqa: BLE001
                resolved = None
            if resolved is not None and resolved.catalog is not None:
                return resolved.catalog.info
        return ModelInfo(
            id=self.identifier,
            name=self.identifier,
            adapter=self._safe_adapter_name() or "custom",
            license="custom",
            params="",
            architecture="custom ONNX",
            languages="unknown",
            status="custom",
            capabilities=self.capabilities,
        )

    # ------------------------------------------------------------- lifecycle
    def _resolve(self) -> ResolvedModel:
        with self._lock:
            if self._resolved is None:
                variant = self._variant
                if self._identifier is None and variant is None:
                    variant = self._store.current_variant()
                self._resolved = self._store.resolve(self._identifier, variant)
            return self._resolved

    def _ensure(self) -> tuple[OnnxEngine | None, Adapter]:
        with self._lock:
            if self._adapter is not None:
                return self._engine, self._adapter
            if self._injected_adapter is not None:
                adapter = self._injected_adapter
                if (
                    self._engine is None
                    and self._identifier is not None
                    and self._files_override
                ):
                    resolved = self._resolve()
                    if resolved.path is not None:
                        name = self._adapter_name or getattr(adapter, "name", "custom")
                        validate_adapter_files(name, self._files_override)
                        self._engine = OnnxEngine(
                            resolved.path, self._files_override, threads=self._threads
                        )
                self._adapter = adapter
                log_event(
                    logger,
                    "model.load",
                    model=self.identifier,
                    variant=self.variant,
                    adapter=getattr(adapter, "name", type(adapter).__name__),
                    origin="injected",
                )
                return self._engine, adapter

            resolved = self._resolve()
            name = self._adapter_name or resolved.adapter
            if name is None and resolved.catalog is not None:
                name = resolved.catalog.adapter
            if name is None:
                raise AdapterNotAvailableError(
                    f"cannot infer an adapter for {self.identifier!r}; pass adapter=<name>"
                )
            files = self._files_override or dict(resolved.files)
            if resolved.path is None:
                if resolved.origin == "catalog":
                    variant = resolved.variant
                    hint = f"etk models download {resolved.identifier}"
                    if variant is not None:
                        hint += f" --variant {variant.name}"
                    raise ModelNotDownloadedError(
                        f"{resolved.identifier!r} is not downloaded yet; run `{hint}`"
                    )
                raise AdapterNotAvailableError(
                    "custom ONNX models need a local directory plus adapter and files="
                )
            if not files:
                raise AdapterNotAvailableError(
                    "the model does not declare its files; pass files={'text': ..., 'vision': ..., "
                    "'audio': ..., 'tokenizer': ..., 'config': ...}"
                )
            validate_adapter_files(name, files)
            if self._engine is None:
                self._engine = OnnxEngine(resolved.path, files, threads=self._threads)
            try:
                self._adapter = create_adapter(name, **self._adapter_options)
            except Exception:
                if self._engine is not None:
                    self._engine.close()
                    self._engine = None
                raise
            log_event(
                logger,
                "model.load",
                model=self.identifier,
                variant=self.variant,
                adapter=name,
                origin=resolved.origin,
            )
            return self._engine, self._adapter

    def warmup(self) -> EmbeddingModel:
        """Load the adapter/processor and open the ONNX sessions ahead of use."""
        started = time.perf_counter()
        with self._lock:
            engine, adapter = self._ensure()
            warmup = getattr(adapter, "warmup", None)
            if callable(warmup):
                warmup(engine)
        log_event(
            logger,
            "model.warmup",
            model=self.identifier,
            variant=self.variant,
            adapter=self.adapter_name,
            load_ms=round((time.perf_counter() - started) * 1000.0, 3),
        )
        return self

    def close(self) -> None:
        """Release ONNX sessions and the loaded adapter. Idempotent."""
        with self._lock:
            if self._engine is not None:
                self._engine.close()
                self._engine = None
            self._adapter = None
        log_event(logger, "model.close", model=self.identifier, variant=self.variant)

    def __enter__(self) -> Self:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        self.close()

    # ------------------------------------------------------------ validation
    def _validate_request(
        self, request: EmbeddingRequest, capabilities: Capabilities
    ) -> None:
        modality = request.modality
        if modality == "none":
            raise InvalidRequestError("provide text or at least one media item")
        if not capabilities.supports_modality(modality):
            raise UnsupportedCapabilityError(
                f"model {self.identifier!r} does not support modality {modality!r}; "
                f"supported: {list(capabilities.modalities)}"
            )
        task = normalize_task(request.task)
        if task not in capabilities.tasks:
            raise UnsupportedCapabilityError(
                f"model {self.identifier!r} does not support task {task!r}; "
                f"supported: {list(capabilities.tasks)}"
            )
        if request.text is not None:
            # Validate role/title early (before loading the model).
            format_text(request.text, task=task, role=request.role, title=request.title)
        elif task != "universal" and request.role is not None:
            normalize_role(task, request.role)
        dimensions = validate_dimensions(request.dimensions)
        if dimensions not in capabilities.dimensions:
            raise UnsupportedCapabilityError(
                f"model {self.identifier!r} does not support {dimensions}d; "
                f"supported: {list(capabilities.dimensions)}"
            )

    def _dimensions_for(self, dimensions: int | None) -> int:
        return validate_dimensions(
            dimensions if dimensions is not None else self._dimensions
        )

    # ------------------------------------------------------------ inference
    def _embed(
        self,
        request: EmbeddingRequest,
        *,
        strict: bool | None = None,
        request_id: str | None = None,
    ) -> EmbeddingResult:
        started = time.perf_counter()
        rid = ensure_request_id(request_id)
        strict_mode = self._strict if strict is None else bool(strict)
        dimensions = validate_dimensions(request.dimensions)
        capabilities = self.capabilities
        try:
            self._validate_request(request, capabilities)
            log_event(
                logger,
                "embed.start",
                request_id=rid,
                model=self.identifier,
                variant=self.variant,
                adapter=self._safe_adapter_name(),
                modality=request.modality,
                task=normalize_task(request.task),
                dimensions=dimensions,
            )
            with self._lock:
                engine, adapter = self._ensure()
                encoded = adapter.encode(engine, request)
                latency_ms = (time.perf_counter() - started) * 1000.0
                result = EmbeddingResult(
                    vector=encoded.vector,
                    modality=encoded.modality,
                    task=encoded.task,
                    role=encoded.role,
                    title=request.title,
                    dimensions=int(encoded.vector.shape[0]),
                    native_dimensions=encoded.native_dimensions,
                    normalized=True,
                    usage=encoded.usage,
                    latency_ms=latency_ms,
                    truncated=encoded.truncated,
                    warnings=tuple(encoded.warnings),
                    model=self.identifier,
                    variant=self.variant,
                    adapter=self.adapter_name,
                    request_id=rid,
                )
                if strict_mode and result.truncated:
                    raise TruncationError(
                        f"{self.identifier!r} truncated the input; "
                        + (
                            "; ".join(result.warnings)
                            if result.warnings
                            else "no details available"
                        )
                    )
            log_event(
                logger,
                "embed.end",
                request_id=rid,
                model=self.identifier,
                variant=self.variant,
                adapter=self._safe_adapter_name(),
                modality=result.modality,
                task=result.task,
                dimensions=result.dimensions,
                text_tokens=result.usage.text_tokens,
                image_tokens=result.usage.image_tokens,
                video_tokens=result.usage.video_tokens,
                audio_tokens=result.usage.audio_tokens,
                truncated=result.truncated,
                latency_ms=round(latency_ms, 3),
            )
            return result
        except BaseException as error:
            log_event(
                logger,
                "embed.error",
                level=logging.ERROR,
                request_id=rid,
                model=self.identifier,
                variant=self.variant,
                adapter=self._safe_adapter_name(),
                error_code=getattr(error, "code", type(error).__name__),
                error=type(error).__name__,
                latency_ms=round((time.perf_counter() - started) * 1000.0, 3),
            )
            raise

    # --------------------------------------------------- universal helpers
    def embed(
        self,
        content: Any,
        *,
        dimensions: int | None = None,
        task: str | None = None,
        role: str | None = None,
        title: str | None = None,
        strict: bool | None = None,
        request_id: str | None = None,
    ) -> EmbeddingResult:
        """Embed a string, a PIL image, or a multimodal dict.

        The default mode is **universal** (no task prefix). A dict may carry
        ``text``, ``title``, ``images``, ``audio``, ``video``/``videos``, and
        optionally ``task``/``role`` to use an optimized recipe.
        """
        if isinstance(content, str):
            return self.embed_text(
                content,
                task=task,
                role=role,
                title=title,
                dimensions=dimensions,
                strict=strict,
                request_id=request_id,
            )
        if isinstance(content, Mapping):
            data = dict(content)
            resolved_dims = (
                dimensions
                if dimensions is not None
                else data.get("dimensions", self._dimensions_for(None))
            )
            resolved_task = data.get("task", task)
            resolved_role = data.get("role", role)
            resolved_title = data.get("title", title)
            return self.embed_mixed(
                data.get("text"),
                images=data.get("images"),
                audio=data.get("audio"),
                video=data.get("video"),
                videos=data.get("videos"),
                title=resolved_title,
                task=resolved_task,
                role=resolved_role,
                dimensions=resolved_dims,
                strict=strict,
                request_id=request_id,
            )
        if hasattr(content, "convert") and hasattr(content, "size"):
            return self.embed_image(
                content, dimensions=dimensions, strict=strict, request_id=request_id
            )
        raise InvalidRequestError(
            "embed() accepts a string, a PIL image or a multimodal dict; for numpy arrays use "
            "embed_image/embed_audio/embed_video explicitly"
        )

    def embed_text(
        self,
        text: str,
        *,
        task: str | None = None,
        role: str | None = None,
        title: str | None = None,
        dimensions: int | None = None,
        strict: bool | None = None,
        request_id: str | None = None,
    ) -> EmbeddingResult:
        """Embed text. With no ``task`` this is the universal (raw) vector."""
        request = normalize_request(
            text=text,
            task=task,
            role=role,
            title=title,
            dimensions=self._dimensions_for(dimensions),
        )
        return self._embed(request, strict=strict, request_id=request_id)

    def embed_query(
        self,
        text: str,
        *,
        task: str = "search",
        dimensions: int | None = None,
        strict: bool | None = None,
        request_id: str | None = None,
    ) -> EmbeddingResult:
        """Embed a query with the task's query format (default task: search)."""
        request = normalize_request(
            text=text,
            task=task,
            role="query",
            dimensions=self._dimensions_for(dimensions),
        )
        return self._embed(request, strict=strict, request_id=request_id)

    def embed_document(
        self,
        text: str,
        *,
        title: str | None = None,
        task: str = "search",
        dimensions: int | None = None,
        strict: bool | None = None,
        request_id: str | None = None,
    ) -> EmbeddingResult:
        """Embed a document with the task's document format (default task: search)."""
        request = normalize_request(
            text=text,
            task=task,
            role="document",
            title=title,
            dimensions=self._dimensions_for(dimensions),
        )
        return self._embed(request, strict=strict, request_id=request_id)

    def embed_image(
        self,
        image: Any,
        *,
        dimensions: int | None = None,
        strict: bool | None = None,
        request_id: str | None = None,
    ) -> EmbeddingResult:
        request = normalize_request(
            images=(image,), dimensions=self._dimensions_for(dimensions)
        )
        return self._embed(request, strict=strict, request_id=request_id)

    def embed_audio(
        self,
        audio: Any,
        *,
        dimensions: int | None = None,
        strict: bool | None = None,
        request_id: str | None = None,
    ) -> EmbeddingResult:
        request = normalize_request(
            audio=audio, dimensions=self._dimensions_for(dimensions)
        )
        return self._embed(request, strict=strict, request_id=request_id)

    def embed_video(
        self,
        video: Any,
        *,
        dimensions: int | None = None,
        strict: bool | None = None,
        request_id: str | None = None,
    ) -> EmbeddingResult:
        request = normalize_request(
            video=video, dimensions=self._dimensions_for(dimensions)
        )
        return self._embed(request, strict=strict, request_id=request_id)

    def embed_mixed(
        self,
        text: str | None = None,
        *,
        images: Any = None,
        audio: Any = None,
        video: Any = None,
        videos: Any = None,
        title: str | None = None,
        task: str | None = None,
        role: str | None = None,
        dimensions: int | None = None,
        strict: bool | None = None,
        request_id: str | None = None,
    ) -> EmbeddingResult:
        """Embed an interleaved mixture; ``text`` marks media with placeholders.

        ``<|image|>``, ``<|video|>`` and ``<|audio|>`` in ``text`` are filled in
        order by the provided media lists. When ``text`` is omitted, a default
        sequence with all media is built. Task prefixes apply only to ``text``;
        media are always raw.
        """
        request = normalize_request(
            text=text,
            images=images,
            audio=audio,
            video=video,
            videos=videos,
            task=task,
            role=role,
            title=title,
            dimensions=self._dimensions_for(dimensions),
        )
        return self._embed(request, strict=strict, request_id=request_id)

    def embed_texts(
        self,
        texts: Iterable[str],
        *,
        task: str | None = None,
        role: str | None = None,
        title: str | None = None,
        dimensions: int | None = None,
        strict: bool | None = None,
        request_id: str | None = None,
    ) -> list[EmbeddingResult]:
        """Embed many texts sequentially, loading the model once."""
        if isinstance(texts, (str, bytes)):
            raise InvalidRequestError(
                "texts must be an iterable of strings, not a single string"
            )
        values = coerce_texts(list(texts))
        rid = ensure_request_id(request_id)
        return [
            self.embed_text(
                value,
                task=task,
                role=role,
                title=title,
                dimensions=dimensions,
                strict=strict,
                request_id=f"{rid}:{index}",
            )
            for index, value in enumerate(values)
        ]

    # --------------------------------------------------------- classification
    def classify(
        self,
        content: Any,
        labels: Mapping[str, str] | Sequence[str],
        *,
        threshold: float | None = None,
        dimensions: int | None = None,
        request_id: str | None = None,
    ) -> Classification:
        """Zero-shot label ranking with cosine similarity (not calibrated probabilities)."""
        if isinstance(labels, Mapping):
            label_items = [
                (str(label), str(description)) for label, description in labels.items()
            ]
        else:
            label_items = [(str(label), str(label)) for label in labels]
        if not label_items:
            raise InvalidRequestError("classify needs at least one label")
        if len({label for label, _ in label_items}) != len(label_items):
            raise InvalidRequestError("classify label names must be unique")
        started = time.perf_counter()
        rid = ensure_request_id(request_id)
        dimensions = validate_dimensions(
            dimensions if dimensions is not None else self._dimensions
        )
        if isinstance(content, str):
            item = self.embed_text(
                content,
                task="classification",
                role=None,
                dimensions=dimensions,
                request_id=f"{rid}:item",
            )
        elif isinstance(content, Mapping):
            data = dict(content)
            item = self.embed_mixed(
                data.get("text"),
                images=data.get("images"),
                audio=data.get("audio"),
                video=data.get("video"),
                videos=data.get("videos"),
                title=data.get("title"),
                task="classification",
                role=None,
                dimensions=dimensions,
                request_id=f"{rid}:item",
            )
        elif hasattr(content, "convert") and hasattr(content, "size"):
            item = self.embed_image(
                content, dimensions=dimensions, request_id=f"{rid}:item"
            )
        else:
            raise InvalidRequestError(
                "classify accepts a string, a PIL image or a multimodal dict"
            )
        scores: dict[str, float] = {}
        text_tokens = item.usage.text_tokens
        image_tokens = item.usage.image_tokens
        video_tokens = item.usage.video_tokens
        audio_tokens = item.usage.audio_tokens
        warnings: list[str] = list(item.warnings)
        for index, (label, description) in enumerate(label_items):
            label_text = description.strip() or label
            label_result = self.embed_text(
                label_text,
                task="classification",
                role=None,
                dimensions=dimensions,
                request_id=f"{rid}:label:{index}",
            )
            scores[label] = float(np.dot(item.vector, label_result.vector))
            text_tokens += label_result.usage.text_tokens
            warnings.extend(label_result.warnings)
        ordered = sorted(scores.items(), key=lambda entry: entry[1], reverse=True)
        best_label, best_score = ordered[0]
        below = threshold is not None and best_score < float(threshold)
        warnings.append("scores are cosine similarities, not calibrated probabilities")
        return Classification(
            label=best_label,
            score=float(best_score),
            scores=scores,
            below_threshold=below,
            threshold=None if threshold is None else float(threshold),
            task="classification",
            model=self.identifier,
            variant=self.variant,
            usage=Usage(
                text_tokens=text_tokens,
                image_tokens=image_tokens,
                video_tokens=video_tokens,
                audio_tokens=audio_tokens,
                estimated=item.usage.estimated,
            ),
            latency_ms=(time.perf_counter() - started) * 1000.0,
            warnings=tuple(dict.fromkeys(warnings)),
            request_id=rid,
        )

    # ------------------------------------------------------------- counting
    def count_tokens(self, text: str) -> int:
        """Count content tokens (without BOS/EOS) using the model tokenizer."""
        if not isinstance(text, str):
            raise InvalidRequestError("text must be a string")
        with self._lock:
            engine, adapter = self._ensure()
            counter = getattr(adapter, "count_tokens", None)
            if callable(counter):
                return int(counter(engine, text))
        return len(text.split())

    # ---------------------------------------------------------------- async
    async def aembed(self, content: Any, **kwargs: Any) -> EmbeddingResult:
        return await asyncio.to_thread(self.embed, content, **kwargs)

    async def aembed_text(self, text: str, **kwargs: Any) -> EmbeddingResult:
        return await asyncio.to_thread(self.embed_text, text, **kwargs)

    async def aembed_query(self, text: str, **kwargs: Any) -> EmbeddingResult:
        return await asyncio.to_thread(self.embed_query, text, **kwargs)

    async def aembed_document(self, text: str, **kwargs: Any) -> EmbeddingResult:
        return await asyncio.to_thread(self.embed_document, text, **kwargs)

    async def aembed_image(self, image: Any, **kwargs: Any) -> EmbeddingResult:
        return await asyncio.to_thread(self.embed_image, image, **kwargs)

    async def aembed_audio(self, audio: Any, **kwargs: Any) -> EmbeddingResult:
        return await asyncio.to_thread(self.embed_audio, audio, **kwargs)

    async def aembed_video(self, video: Any, **kwargs: Any) -> EmbeddingResult:
        return await asyncio.to_thread(self.embed_video, video, **kwargs)

    async def aembed_mixed(
        self, text: str | None = None, **kwargs: Any
    ) -> EmbeddingResult:
        return await asyncio.to_thread(self.embed_mixed, text, **kwargs)

    async def aembed_texts(
        self, texts: Iterable[str], **kwargs: Any
    ) -> list[EmbeddingResult]:
        return await asyncio.to_thread(self.embed_texts, texts, **kwargs)

    # ---------------------------------------------------------- custom models
    @classmethod
    def from_onnx(
        cls,
        path: str | Path,
        *,
        adapter: Adapter | str = "embeddinggemma2",
        files: Mapping[str, str] | None = None,
        **kwargs: Any,
    ) -> EmbeddingModel:
        target = Path(path).expanduser()
        if not target.is_dir():
            raise AdapterNotAvailableError(
                f"custom ONNX model directory not found: {target}"
            )
        if not files:
            raise AdapterNotAvailableError(
                "from_onnx needs files={'text': '...', 'vision': '...', 'audio': '...', "
                "'tokenizer': '...', 'config': '...'}"
            )
        return cls(str(target), adapter=adapter, files=files, **kwargs)


__all__ = ["EmbeddingModel"]
