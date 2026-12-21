"""`embedding_toolkit.server` — optional REST projection (extra ``[server]``).

Two embedding contracts over the same core:

* ``POST /v1/embeddings`` — OpenAI-compatible shape (``model`` alias in the
  body, ``input`` string or list of strings, optional ``dimensions`` and
  ``encoding_format``). The standard body has no task/role, so the server uses
  its symmetric ``--default-task`` (``similarity`` by default) on both index
  and query sides.
* ``POST /v1/embed`` — native contract with full fidelity: ``task``, ``role``,
  ``title``, ``dimensions``, text and/or media as JSON (base64/data URLs) or
  multipart files (``images``, ``audio``, ``video``).

Plus ``GET /v1/models``, ``/v1/models/{id}``, ``/v1/embedding-models``,
``/v1/info``, ``/health``, ``/ready`` and ``/metrics``. The core stays the
superset; this module only adds transport semantics (auth, request ids, body
limits, CORS, timeouts, concurrency gate and rate limit).
"""

from __future__ import annotations

import asyncio
import base64
import binascii
import hashlib
import hmac
import json
import logging
import time
from collections.abc import Sequence
from contextlib import asynccontextmanager
from typing import Any

from . import __version__, catalog
from .errors import (
    AdapterError,
    AdapterNotAvailableError,
    AdapterNotImplementedError,
    EmbeddingToolkitError,
    InvalidRequestError,
    ModelNotDownloadedError,
    ModelNotFoundError,
    SchemaMismatchError,
    ServerBusyError,
    TruncationError,
    UnsupportedCapabilityError,
    VerificationError,
)
from .limits import ConcurrencyGate, RateLimiter
from .metrics import Metrics, metric_path
from .models import ModelStore
from .observability import (
    configure_logging,
    log_event,
    new_request_id,
    request_context,
)
from .prefixes import normalize_task
from .registry import ModelRegistry
from .results import encode_vector
from .schema import ALLOWED_DIMENSIONS, validate_dimensions
from .threads import AUTO_THREADS
from .tracing import configure_tracing, tracing_span

try:
    from fastapi import Request as _FastAPIRequest
except ImportError:  # pragma: no cover - optional extra
    _FastAPIRequest = Any  # type: ignore[misc, assignment]

Request = _FastAPIRequest

logger = logging.getLogger(__name__)
access_logger = logging.getLogger("embedding_toolkit.server.access")

_MAX_BATCH = 256
_MAX_FILES = 16
_PUBLIC_PATHS = {
    "/health",
    "/v1/health",
    "/ready",
    "/v1/ready",
    "/metrics",
    "/docs",
    "/redoc",
    "/openapi.json",
}


class _BodyTooLarge(BaseException):
    """Internal signal for the ASGI body limiter (not caught by generic handlers)."""


class _RequestMiddleware:
    """Request id, auth, access log, rate limit, metrics and body-size limit."""

    def __init__(
        self,
        app: Any,
        *,
        max_body_bytes: int,
        logger_: logging.Logger,
        api_key: str | None = None,
        rate_limiter: RateLimiter | None = None,
        metrics: Metrics | None = None,
        tracer: Any | None = None,
    ) -> None:
        self.app = app
        self.max_body_bytes = max(1, int(max_body_bytes))
        self.logger = logger_
        self.api_key = api_key
        self.rate_limiter = rate_limiter
        self.metrics = metrics
        self.tracer = tracer

    @staticmethod
    def _request_id(scope: dict[str, Any]) -> str:
        for key, value in scope.get("headers", []):
            if key.lower() == b"x-request-id":
                candidate = value.decode("latin-1", errors="replace").strip()
                if candidate and len(candidate) <= 128:
                    return candidate
        return new_request_id()

    def _rate_key(self, scope: dict[str, Any]) -> str:
        for key, value in scope.get("headers", []):
            if key.lower() == b"authorization" and value:
                return "auth:" + hashlib.sha256(value).hexdigest()
        client = scope.get("client") or ("unknown", 0)
        return "ip:" + str(client[0])

    def _authorized(self, scope: dict[str, Any]) -> bool:
        if not self.api_key:
            return True
        expected = f"Bearer {self.api_key}".encode("utf-8")
        for key, value in scope.get("headers", []):
            if key.lower() == b"authorization":
                return hmac.compare_digest(value, expected)
        return False

    async def _send_json(
        self,
        send: Any,
        status: int,
        payload: dict[str, Any],
        request_id: str,
        *,
        extra_headers: Sequence[tuple[bytes, bytes]] = (),
    ) -> None:
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        headers = [
            (b"content-type", b"application/json"),
            (b"content-length", str(len(body)).encode("ascii")),
            (b"x-request-id", request_id.encode("ascii", errors="replace")),
            *extra_headers,
        ]
        await send(
            {"type": "http.response.start", "status": status, "headers": headers}
        )
        await send({"type": "http.response.body", "body": body})

    async def __call__(self, scope: dict[str, Any], receive: Any, send: Any) -> None:
        if scope.get("type") != "http":
            await self.app(scope, receive, send)
            return
        request_id = self._request_id(scope)
        path = str(scope.get("path") or "")
        method = str(scope.get("method") or "")
        started = time.perf_counter()
        status = 500
        response_started = False
        total_body = 0
        if self.metrics is not None:
            self.metrics.add_gauge("etk_inflight_requests", value=1)

        async def send_wrapper(message: dict[str, Any]) -> None:
            nonlocal status, response_started
            if message.get("type") == "http.response.start":
                response_started = True
                status = int(message.get("status", 500))
                headers = list(message.get("headers", []))
                if not any(key.lower() == b"x-request-id" for key, _ in headers):
                    headers.append(
                        (b"x-request-id", request_id.encode("ascii", errors="replace"))
                    )
                message["headers"] = headers
            await send(message)

        async def receive_wrapper() -> dict[str, Any]:
            nonlocal total_body
            message = await receive()
            if message.get("type") == "http.request":
                total_body += len(message.get("body", b""))
                if total_body > self.max_body_bytes:
                    raise _BodyTooLarge
            return message

        content_length = 0
        for key, value in scope.get("headers", []):
            if key.lower() == b"content-length":
                try:
                    content_length = int(value)
                except ValueError:
                    content_length = 0
                break

        try:
            if (
                self.api_key
                and path not in _PUBLIC_PATHS
                and not self._authorized(scope)
            ):
                await self._send_json(
                    send,
                    401,
                    _error_payload(
                        "invalid or missing API key",
                        error_type="authentication_error",
                        code="invalid_api_key",
                    ),
                    request_id,
                    extra_headers=[(b"www-authenticate", b"Bearer")],
                )
                status = 401
                return

            if content_length > self.max_body_bytes:
                await self._send_json(
                    send,
                    413,
                    _error_payload(
                        f"request body exceeds {self.max_body_bytes} bytes",
                        code="request_too_large",
                    ),
                    request_id,
                )
                status = 413
                return

            if (
                self.rate_limiter is not None
                and self.rate_limiter.enabled
                and path.startswith("/v1/")
                and path not in _PUBLIC_PATHS
            ):
                allowed, retry_after = self.rate_limiter.allow(self._rate_key(scope))
                if not allowed:
                    if self.metrics is not None:
                        self.metrics.inc(
                            "etk_rate_limited_total", {"path": metric_path(path)}
                        )
                    await self._send_json(
                        send,
                        429,
                        _error_payload(
                            "rate limit exceeded",
                            error_type="rate_limit_error",
                            code="rate_limit_exceeded",
                        ),
                        request_id,
                        extra_headers=[
                            (
                                b"retry-after",
                                str(max(1, int(retry_after + 0.999))).encode(),
                            )
                        ],
                    )
                    status = 429
                    return

            try:
                with (
                    request_context(request_id),
                    tracing_span(
                        self.tracer,
                        "etk.http.request",
                        method=method,
                        path=metric_path(path),
                    ),
                ):
                    await self.app(scope, receive_wrapper, send_wrapper)
            except _BodyTooLarge:
                if not response_started:
                    await self._send_json(
                        send,
                        413,
                        _error_payload(
                            f"request body exceeds {self.max_body_bytes} bytes",
                            code="request_too_large",
                        ),
                        request_id,
                    )
                    status = 413
        finally:
            if self.metrics is not None:
                self.metrics.add_gauge("etk_inflight_requests", value=-1)
            self._log_access(scope, request_id, status, started, total_body)

    def _log_access(
        self,
        scope: dict[str, Any],
        request_id: str,
        status: int,
        started: float,
        body_bytes: int = 0,
    ) -> None:
        duration = time.perf_counter() - started
        path = str(scope.get("path") or "")
        method = str(scope.get("method") or "")
        if self.metrics is not None and path != "/metrics":
            normalized = metric_path(path)
            self.metrics.inc(
                "etk_http_requests_total",
                {"method": method, "path": normalized, "status": str(status)},
            )
            self.metrics.observe(
                "etk_http_request_duration_seconds",
                {"method": method, "path": normalized},
                duration,
            )
        log_event(
            self.logger,
            "http.request",
            request_id=request_id,
            method=method or None,
            path=path,
            status=status,
            duration_ms=round(duration * 1000.0, 3),
            body_bytes=body_bytes or None,
        )


def _error_payload(
    message: str,
    *,
    error_type: str = "invalid_request_error",
    code: str | None = None,
    param: str | None = None,
) -> dict[str, Any]:
    return {
        "error": {"message": message, "type": error_type, "param": param, "code": code}
    }


def _status_for(error: EmbeddingToolkitError) -> int:
    if isinstance(error, ModelNotFoundError):
        return 404
    if isinstance(error, ModelNotDownloadedError):
        return 503
    if isinstance(error, AdapterNotImplementedError):
        return 501
    if isinstance(error, AdapterNotAvailableError):
        return 503
    if isinstance(error, ServerBusyError):
        return 503
    if isinstance(error, SchemaMismatchError):
        return 409
    if isinstance(
        error, (InvalidRequestError, TruncationError, UnsupportedCapabilityError)
    ):
        return 400
    if isinstance(error, VerificationError):
        return 500
    if isinstance(error, AdapterError):
        return 500
    return 500


def _error_type(status: int) -> str:
    if status == 401:
        return "authentication_error"
    if status == 404:
        return "not_found_error"
    if status == 429:
        return "rate_limit_error"
    if status == 409:
        return "conflict_error"
    if status >= 500:
        return (
            "service_unavailable_error" if status in {501, 503, 504} else "server_error"
        )
    return "invalid_request_error"


def _variant_payload(
    variant: catalog.Variant, cached: set[tuple[str, str]], model_id: str
) -> dict[str, Any]:
    return {
        "name": variant.name,
        "alias": f"{model_id}@{variant.name}",
        "quant": variant.quant,
        "size_mb": variant.size_mb,
        "role": variant.role,
        "repo": variant.repo,
        "revision": variant.revision,
        "files": dict(variant.files),
        "extra_files": list(variant.extra_files),
        "notes": variant.notes,
        "verified_at": variant.verified_at,
        "latency_ms_p50": variant.latency_ms_p50,
        "parity": dict(variant.parity) if variant.parity else None,
        "sha256": dict(variant.sha256),
        "extra_sha256": dict(variant.extra_sha256),
        "cached": (model_id, variant.name) in cached,
    }


def _model_catalog_payload(
    model: catalog.CatalogModel,
    store: ModelStore,
    *,
    current: str | None,
    current_variant: str | None,
) -> dict[str, Any]:
    cached = {(entry.identifier, entry.variant) for entry in store.entries()}
    payload = model.info.to_dict()
    payload["variants"] = [
        _variant_payload(variant, cached, model.id) for variant in model.variants
    ]
    payload["cached_variants"] = [
        variant.name for variant in model.variants if (model.id, variant.name) in cached
    ]
    payload["current"] = model.id == current
    payload["current_variant"] = current_variant if model.id == current else None
    return payload


def _openai_model_objects() -> list[dict[str, Any]]:
    data: list[dict[str, Any]] = []
    for model in catalog.CATALOG:
        data.append(
            {
                "id": model.id,
                "object": "model",
                "created": 0,
                "owned_by": "embedding-toolkit",
                "root": model.id,
                "metadata": {
                    "adapter": model.adapter,
                    "license": model.license,
                    "default_variant": model.default_variant.name
                    if model.default_variant
                    else None,
                },
            }
        )
        for variant in model.variants:
            data.append(
                {
                    "id": f"{model.id}@{variant.name}",
                    "object": "model",
                    "created": 0,
                    "owned_by": "embedding-toolkit",
                    "root": model.id,
                    "metadata": {
                        "variant": variant.name,
                        "quant": variant.quant,
                        "role": variant.role,
                        "size_mb": variant.size_mb,
                    },
                }
            )
    return data


def _find_openai_model(model_id: str) -> dict[str, Any] | None:
    for item in _openai_model_objects():
        if item["id"] == model_id:
            return item
    return None


async def _read_json(request: Any) -> dict[str, Any]:
    try:
        payload = await request.json()
    except Exception as error:  # noqa: BLE001
        raise InvalidRequestError(
            f"request body must be valid JSON: {error}"
        ) from error
    if not isinstance(payload, dict):
        raise InvalidRequestError("request body must be a JSON object")
    return payload


def _decode_json_media(value: Any, *, name: str) -> list[bytes]:
    if value is None:
        return []
    if isinstance(value, (str, bytes, bytearray)):
        items = [value]
    elif isinstance(value, list):
        items = value
    else:
        raise InvalidRequestError(f"{name} must be a base64 string or a list of them")
    decoded: list[bytes] = []
    for item in items:
        if not isinstance(item, str):
            raise InvalidRequestError(f"{name} items must be base64/data-URL strings")
        raw = item
        if raw.startswith("data:"):
            _, separator, rest = raw.partition(",")
            if not separator:
                raise InvalidRequestError(f"{name} contains an invalid data URL")
            raw = rest
        try:
            decoded.append(base64.b64decode(raw, validate=True))
        except (binascii.Error, ValueError) as error:
            raise InvalidRequestError(
                f"{name} contains invalid base64: {error}"
            ) from error
    return decoded


def _as_int(value: Any, *, name: str) -> int | None:
    if value is None or value == "":
        return None
    if isinstance(value, bool):
        raise InvalidRequestError(f"{name} must be an integer")
    try:
        return int(value)
    except (TypeError, ValueError) as error:
        raise InvalidRequestError(f"{name} must be an integer") from error


def _as_optional_str(value: Any, *, name: str) -> str | None:
    if value is None:
        return None
    if not isinstance(value, str):
        raise InvalidRequestError(f"{name} must be a string")
    return value


def create_app(
    *,
    model: Any | None = None,
    registry: ModelRegistry | None = None,
    model_id: str | None = None,
    variant: str | None = None,
    home: str | None = None,
    threads: int | str = AUTO_THREADS,
    max_loaded: int = 2,
    api_key: str | None = None,
    cors_origins: Sequence[str] = (),
    max_body_bytes: int = 16 * 1024 * 1024,
    rate_limit: int = 0,
    rate_window: float = 60.0,
    rate_burst: int | None = None,
    max_concurrent: int = 4,
    timeout_s: float = 120.0,
    metrics_enabled: bool = True,
    warmup: bool = False,
    tracing: bool = False,
    default_task: str = "similarity",
    native_default_task: str = "universal",
    log_level: str = "INFO",
    log_format: str = "text",
) -> Any:
    """Build the FastAPI application."""
    try:
        from fastapi import FastAPI
        from fastapi.middleware.cors import CORSMiddleware
        from fastapi.responses import JSONResponse, PlainTextResponse
    except ImportError as error:  # pragma: no cover - optional extra
        raise AdapterNotAvailableError(
            'the REST server needs FastAPI/uvicorn: pip install "embedding-gemma2-toolkit[server]"'
        ) from error

    normalized_default = normalize_task(default_task)
    if normalized_default != "universal":
        from .prefixes import RECIPES

        if not RECIPES[normalized_default].get("symmetric"):
            raise InvalidRequestError(
                "/v1/embeddings needs a symmetric or universal default task; "
                f"got asymmetric {normalized_default!r}"
            )
    native_default = normalize_task(native_default_task)

    configure_logging(log_level, log_format)
    registry = registry or ModelRegistry(
        model=model,
        model_id=model_id,
        variant=variant,
        home=home,
        threads=threads,
        max_loaded=max_loaded,
    )
    metrics = Metrics() if metrics_enabled else None
    gate = ConcurrencyGate(max_concurrent=max_concurrent)
    limiter = (
        RateLimiter(rate=rate_limit, window=rate_window, burst=rate_burst)
        if rate_limit > 0
        else None
    )
    tracer = configure_tracing(tracing)

    @asynccontextmanager
    async def lifespan(app: Any):  # noqa: ARG001
        if warmup:
            await asyncio.to_thread(registry.warmup_default)
        yield
        registry.close()

    app = FastAPI(
        title="embedding-toolkit",
        version=__version__,
        description="Local EmbeddingGemma 2 ONNX CPU embeddings: universal by default, task prefixes opt-in.",
        lifespan=lifespan,
    )
    app.state.registry = registry
    app.state.metrics = metrics
    app.state.gate = gate
    app.state.default_task = normalized_default
    app.state.native_default_task = native_default
    app.state.api_key = api_key

    if cors_origins:
        app.add_middleware(
            CORSMiddleware,
            allow_origins=list(cors_origins),
            allow_methods=["*"],
            allow_headers=["*"],
        )
    app.add_middleware(
        _RequestMiddleware,
        max_body_bytes=max_body_bytes,
        logger_=access_logger,
        api_key=api_key,
        rate_limiter=limiter,
        metrics=metrics,
        tracer=tracer,
    )

    @app.exception_handler(EmbeddingToolkitError)
    async def toolkit_error_handler(request: Any, error: EmbeddingToolkitError) -> Any:  # noqa: ARG001
        status = _status_for(error)
        headers = {}
        if isinstance(error, ServerBusyError):
            headers["Retry-After"] = str(max(1, int(error.retry_after + 0.999)))
        return JSONResponse(
            status_code=status,
            content=_error_payload(
                str(error),
                error_type=_error_type(status),
                code=getattr(error, "code", "embedding_toolkit_error"),
            ),
            headers=headers,
        )

    async def run_with_gate(function: Any) -> Any:
        if not await gate.try_acquire():
            raise ServerBusyError(retry_after=1.0)
        if metrics is not None:
            metrics.add_gauge("etk_inference_inflight", value=1)
        try:
            if timeout_s and timeout_s > 0:
                return await asyncio.wait_for(
                    asyncio.to_thread(function), timeout=timeout_s
                )
            return await asyncio.to_thread(function)
        except TimeoutError as error:
            raise AdapterError(f"request timed out after {timeout_s:g}s") from error
        finally:
            if metrics is not None:
                metrics.add_gauge("etk_inference_inflight", value=-1)
            await gate.release()

    # ---------------------------------------------------------------- health
    @app.get("/health")
    @app.get("/v1/health")
    async def health() -> dict[str, Any]:
        return {"status": "ok", "toolkit": "embedding-toolkit", "version": __version__}

    @app.get("/ready")
    @app.get("/v1/ready")
    async def ready() -> Any:
        ok, detail = registry.is_ready()
        if ok:
            return {"ready": True, **detail}
        return JSONResponse(status_code=503, content={"ready": False, **detail})

    @app.get("/metrics")
    async def metrics_endpoint() -> Any:
        if metrics is None:
            raise InvalidRequestError("metrics are disabled")
        return PlainTextResponse(
            metrics.render(), media_type="text/plain; version=0.0.4; charset=utf-8"
        )

    @app.get("/v1/info")
    async def info() -> dict[str, Any]:
        return {
            "toolkit": "embedding-toolkit",
            "version": __version__,
            "default_task": default_task,
            "native_default_task": native_default_task,
            "dimensions": list(ALLOWED_DIMENSIONS),
            "tasks": list(catalog.Capabilities().tasks),
            "registry": registry.describe(),
            "catalog_models": len(catalog.CATALOG),
            "model": model_id or (model.identifier if model is not None else None),
            "variant": variant
            or (getattr(model, "variant", None) if model is not None else None),
        }

    @app.get("/v1/embedding-models")
    async def embedding_models() -> dict[str, Any]:
        store = registry.store
        current = store.current()
        current_variant = store.current_variant()
        data = [
            _model_catalog_payload(
                item, store, current=current, current_variant=current_variant
            )
            for item in catalog.CATALOG
        ]
        return {
            "object": "list",
            "data": data,
            "current": current,
            "current_variant": current_variant,
            "cached_variants": [
                f"{entry.identifier}@{entry.variant}" for entry in store.entries()
            ],
        }

    @app.get("/v1/models")
    async def list_models() -> dict[str, Any]:
        return {"object": "list", "data": _openai_model_objects()}

    @app.get("/v1/models/{model_id}")
    async def get_model(model_id: str) -> dict[str, Any]:
        found = _find_openai_model(model_id)
        if found is None:
            raise ModelNotFoundError(f"unknown model {model_id!r}")
        return found

    # ------------------------------------------------------------ embeddings
    @app.post("/v1/embeddings")
    async def embeddings(request: Request) -> dict[str, Any]:
        body = await _read_json(request)
        allowed = {"model", "input", "dimensions", "encoding_format", "user"}
        extra = set(body) - allowed
        if extra:
            if "task" in extra or "role" in extra:
                raise InvalidRequestError(
                    "the OpenAI-compatible /v1/embeddings has no task/role fields; "
                    "use POST /v1/embed for task prefixes"
                )
            raise InvalidRequestError(f"unsupported field(s): {sorted(extra)}")
        if "input" not in body:
            raise InvalidRequestError("missing required field 'input'")
        raw_input = body["input"]
        if isinstance(raw_input, str):
            inputs = [raw_input]
        elif isinstance(raw_input, list):
            if not raw_input:
                raise InvalidRequestError("input list cannot be empty")
            if not all(isinstance(item, str) for item in raw_input):
                raise InvalidRequestError("input items must be strings")
            inputs = list(raw_input)
        else:
            raise InvalidRequestError("input must be a string or a list of strings")
        if len(inputs) > _MAX_BATCH:
            raise InvalidRequestError(
                f"too many inputs ({len(inputs)}); max {_MAX_BATCH}"
            )
        for item in inputs:
            if not item.strip():
                raise InvalidRequestError("input strings cannot be empty")
        model_field = body.get("model")
        if model_field is not None and not isinstance(model_field, str):
            raise InvalidRequestError("model must be a string")
        dimensions = _as_int(body.get("dimensions"), name="dimensions")
        if dimensions is not None:
            validate_dimensions(dimensions)
        encoding_format = body.get("encoding_format", "float")
        if encoding_format not in ("float", "base64"):
            raise InvalidRequestError("encoding_format must be 'float' or 'base64'")
        task = normalized_default
        dimensions = validate_dimensions(dimensions) if dimensions is not None else None

        def work() -> dict[str, Any]:
            with registry.acquire(model_id=model_field, variant=None) as active:
                results = []
                for index, text in enumerate(inputs):
                    if task == "universal":
                        result = active.embed_text(text, dimensions=dimensions)
                    else:
                        result = active.embed_text(
                            text, task=task, role=None, dimensions=dimensions
                        )
                    results.append(result)
                data = [
                    {
                        "object": "embedding",
                        "index": index,
                        "embedding": encode_vector(result.vector, encoding_format),
                    }
                    for index, result in enumerate(results)
                ]
                prompt_tokens = sum(result.usage.total_tokens for result in results)
                return {
                    "object": "list",
                    "data": data,
                    "model": active.identifier,
                    "usage": {
                        "prompt_tokens": prompt_tokens,
                        "total_tokens": prompt_tokens,
                    },
                    "x_embedding_toolkit": {
                        "variant": active.variant,
                        "task": task,
                        "dimensions": results[0].dimensions
                        if results
                        else dimensions or 768,
                        "normalized": True,
                        "modality": "text",
                        "truncated": any(result.truncated for result in results),
                        "warnings": list(
                            dict.fromkeys(
                                warning
                                for result in results
                                for warning in result.warnings
                            )
                        ),
                    },
                }

        started = time.perf_counter()
        payload = await run_with_gate(work)
        if metrics is not None:
            metrics.inc(
                "etk_embeddings_total",
                {
                    "model": str(payload["model"]),
                    "variant": str(payload["x_embedding_toolkit"]["variant"]),
                    "modality": "text",
                    "status": "ok",
                },
            )
            metrics.observe(
                "etk_embedding_duration_seconds",
                {"modality": "text"},
                time.perf_counter() - started,
            )
        return payload

    # ----------------------------------------------------------------- native
    @app.post("/v1/embed")
    async def embed_native(request: Request) -> dict[str, Any]:
        content_type = str(request.headers.get("content-type", "")).lower()
        fields: dict[str, Any] = {}
        images: list[bytes] = []
        audio: list[bytes] = []
        videos: list[bytes] = []
        if content_type.startswith("multipart/form-data"):
            try:
                form = await request.form()
            except Exception as error:  # noqa: BLE001
                raise InvalidRequestError(
                    f"cannot parse multipart body: {error}"
                ) from error
            for key, value in form.multi_items():
                if hasattr(value, "read"):
                    if key in ("images", "image"):
                        images.append(await value.read())
                    elif key == "audio":
                        audio.append(await value.read())
                    elif key in ("video", "videos"):
                        videos.append(await value.read())
                    else:
                        raise InvalidRequestError(f"unexpected uploaded field {key!r}")
                else:
                    if key in fields:
                        # repeated scalar fields: keep the last (standard forms)
                        fields[key] = value
                    else:
                        fields[key] = value
            if len(images) + len(audio) + len(videos) > _MAX_FILES:
                raise InvalidRequestError(f"too many media files; max {_MAX_FILES}")
        else:
            fields = await _read_json(request)
            allowed = {
                "model",
                "text",
                "title",
                "task",
                "role",
                "dimensions",
                "encoding_format",
                "images",
                "audio",
                "video",
                "videos",
                "user",
            }
            extra = set(fields) - allowed
            if extra:
                raise InvalidRequestError(f"unsupported field(s): {sorted(extra)}")
            images = _decode_json_media(fields.get("images"), name="images")
            audio = _decode_json_media(fields.get("audio"), name="audio")
            raw_video = fields.get("video")
            if raw_video is None:
                raw_video = fields.get("videos")
            videos = _decode_json_media(raw_video, name="video")
        if len(images) + len(audio) + len(videos) > _MAX_FILES:
            raise InvalidRequestError(f"too many media files; max {_MAX_FILES}")
        text = _as_optional_str(fields.get("text"), name="text")
        title = _as_optional_str(fields.get("title"), name="title")
        task_raw = _as_optional_str(fields.get("task"), name="task")
        role = _as_optional_str(fields.get("role"), name="role")
        model_field = _as_optional_str(fields.get("model"), name="model")
        task = normalize_task(task_raw if task_raw is not None else native_default)
        dimensions = _as_int(fields.get("dimensions"), name="dimensions")
        if dimensions is not None:
            validate_dimensions(dimensions)
        encoding_format = fields.get("encoding_format") or "float"
        if encoding_format not in ("float", "base64"):
            raise InvalidRequestError("encoding_format must be 'float' or 'base64'")
        if text is None and not (images or audio or videos):
            raise InvalidRequestError("provide text, images, audio, video or a mixture")

        def work() -> tuple[str, Any]:
            with registry.acquire(model_id=model_field, variant=None) as active:
                if text is not None and not (images or audio or videos):
                    result = active.embed_text(
                        text, task=task, role=role, title=title, dimensions=dimensions
                    )
                else:
                    result = active.embed_mixed(
                        text,
                        images=images or None,
                        audio=audio or None,
                        videos=videos or None,
                        title=title,
                        task=task,
                        role=role,
                        dimensions=dimensions,
                    )
                vector = encode_vector(result.vector, encoding_format)
                payload = {
                    "object": "embedding",
                    "model": active.identifier,
                    "data": [
                        {
                            "object": "embedding",
                            "index": 0,
                            "embedding": vector,
                            "modality": result.modality,
                            "dimensions": result.dimensions,
                        }
                    ],
                    "embedding": vector,
                    "usage": result.usage.to_dict(),
                    "x_embedding_toolkit": {
                        "variant": active.variant,
                        "task": result.task,
                        "role": result.role,
                        "dimensions": result.dimensions,
                        "normalized": result.normalized,
                        "modality": result.modality,
                        "truncated": result.truncated,
                        "warnings": list(result.warnings),
                        "latency_ms": result.latency_ms,
                    },
                }
                return active.identifier, payload

        started = time.perf_counter()
        model_name, payload = await run_with_gate(work)
        if metrics is not None:
            metrics.inc(
                "etk_embeddings_total",
                {
                    "model": model_name,
                    "variant": str(payload["x_embedding_toolkit"]["variant"]),
                    "modality": str(payload["x_embedding_toolkit"]["modality"]),
                    "status": "ok",
                },
            )
            metrics.observe(
                "etk_embedding_duration_seconds",
                {"modality": str(payload["x_embedding_toolkit"]["modality"])},
                time.perf_counter() - started,
            )
        return payload

    return app


__all__ = ["create_app"]
