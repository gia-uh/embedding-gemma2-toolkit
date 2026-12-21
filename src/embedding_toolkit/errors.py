"""`embedding_toolkit.errors` — the toolkit's error hierarchy.

Every intentional failure derives from :class:`EmbeddingToolkitError` and has a
stable snake_case ``code`` plus a JSON-friendly envelope. The hierarchy lets
the CLI map failures to exit codes and the REST layer map them to HTTP status
without inspecting error strings.
"""

from __future__ import annotations

from typing import Any


class EmbeddingToolkitError(Exception):
    """Base class for every error the toolkit raises on purpose."""

    code = "embedding_toolkit_error"

    def to_dict(self) -> dict[str, Any]:
        return {
            "type": type(self).__name__,
            "code": self.code,
            "message": str(self),
        }


class ModelNotFoundError(EmbeddingToolkitError):
    """An identifier is neither in the catalog, nor the cache, nor a local path."""

    code = "model_not_found"


class AdapterNotAvailableError(EmbeddingToolkitError):
    """The adapter for a model is not available, or its runtime is missing."""

    code = "adapter_not_available"


class ModelNotDownloadedError(AdapterNotAvailableError):
    """A catalog model is known, but its selected variant is not in the cache."""

    code = "model_not_downloaded"


class AdapterNotImplementedError(AdapterNotAvailableError):
    """A catalogued adapter has not been written yet."""

    code = "adapter_not_implemented"


class InvalidRequestError(EmbeddingToolkitError, ValueError):
    """A request is malformed or violates the model contract."""

    code = "invalid_request"


class InvalidDimensionsError(InvalidRequestError):
    """The requested Matryoshka dimension is not supported."""

    code = "invalid_dimensions"


class MediaDecodeError(InvalidRequestError):
    """An image, audio or video payload could not be decoded."""

    code = "media_decode_error"


class UnsupportedCapabilityError(EmbeddingToolkitError):
    """The selected model does not support the requested modality, task or option."""

    code = "unsupported_capability"


class TruncationError(EmbeddingToolkitError):
    """Strict mode was requested and the model had to truncate its input."""

    code = "truncated_input"


class AdapterError(EmbeddingToolkitError):
    """The inference adapter failed."""

    code = "adapter_error"


class BackendFailureError(AdapterError):
    """The runtime (ONNX Runtime, tokenizer, processor...) failed while executing."""

    code = "backend_failure"


class SchemaMismatchError(EmbeddingToolkitError):
    """Two embedding spaces/views are not compatible and must not be mixed."""

    code = "schema_mismatch"


class VerificationError(EmbeddingToolkitError):
    """A cached model failed verification (missing files, bad hashes, graph...)."""

    code = "verification_failed"


class ServerBusyError(EmbeddingToolkitError):
    """The server concurrency gate is full; the caller should retry later."""

    code = "server_busy"

    def __init__(
        self, message: str = "server is at capacity", retry_after: float = 1.0
    ) -> None:
        super().__init__(message)
        self.retry_after = max(0.0, float(retry_after))


__all__ = [
    "AdapterError",
    "AdapterNotAvailableError",
    "AdapterNotImplementedError",
    "BackendFailureError",
    "EmbeddingToolkitError",
    "InvalidDimensionsError",
    "InvalidRequestError",
    "MediaDecodeError",
    "ModelNotDownloadedError",
    "ModelNotFoundError",
    "SchemaMismatchError",
    "ServerBusyError",
    "TruncationError",
    "UnsupportedCapabilityError",
    "VerificationError",
]
