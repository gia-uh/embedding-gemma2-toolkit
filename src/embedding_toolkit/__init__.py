"""embedding-toolkit — local-first EmbeddingGemma 2 ONNX CPU embeddings.

One engine and one curated model family: ``embeddinggemma-2`` with four
quantization variants (``q8`` default, ``q4-a8``, ``q4``, ``fp32``), four
modalities (text/code, image, audio, video) and mixed interleaved inputs in a
single 768-dimensional space.

**Universal mode by default.** ``EmbeddingModel.embed(...)`` returns raw
vectors with no task prefix; one index works for any later operation. Task
prefixes are optional explicit recipes (``embed_query`` / ``embed_document`` /
``embed_text(task=...)``). Pure media are always raw and shared across views.

Also included (v0.2): versioned exports, hybrid view stores, retrieval helpers,
serializable metadata filters and zero-shot classification by cosine.
"""

from __future__ import annotations

__version__ = "0.1.1"

from .adapters import (
    ADAPTERS,
    Adapter,
    EncodedEmbedding,
    create_adapter,
    register_adapter,
    unregister_adapter,
)
from .catalog import (
    CATALOG,
    Capabilities,
    CatalogModel,
    ModelInfo,
    Variant,
    get,
    select_variant,
)
from .config import Config, load_config, save_config, update_config
from .embedding_model import EmbeddingModel
from .engine import OnnxEngine
from .errors import (
    AdapterError,
    AdapterNotAvailableError,
    AdapterNotImplementedError,
    BackendFailureError,
    EmbeddingToolkitError,
    InvalidDimensionsError,
    InvalidRequestError,
    MediaDecodeError,
    ModelNotDownloadedError,
    ModelNotFoundError,
    SchemaMismatchError,
    ServerBusyError,
    TruncationError,
    UnsupportedCapabilityError,
    VerificationError,
)
from .exporter import ExportConfig, ExportSummary, chunk_text, export_corpus
from .filters import Filter, Field, FieldFilter, field, parse_filter
from .formats import EmbeddingSpace, ExportRecord, load_export, write_export
from .limits import ConcurrencyGate, RateLimiter
from .models import ModelEntry, ModelStore, ResolvedModel
from .observability import (
    configure_logging,
    ensure_request_id,
    get_request_id,
    request_context,
)
from .prefixes import (
    RECIPES,
    TASKS,
    format_text,
    normalize_role,
    normalize_task,
    recipe_payload,
)
from .registry import ModelRegistry
from .results import Classification, EmbeddingResult, Usage, encode_vector
from .retrieval import (
    EmbeddingIndex,
    SearchHit,
    apply_similarity_drop,
    cosine_scores,
    fuse_rrf,
    rank_by_similarity,
)
from .schema import (
    ALLOWED_DIMENSIONS,
    NATIVE_DIMENSIONS,
    EmbeddingRequest,
    normalize_request,
    validate_dimensions,
)
from .views import SourceRecord, ViewHit, ViewStore

__all__ = [
    "ADAPTERS",
    "ALLOWED_DIMENSIONS",
    "CATALOG",
    "NATIVE_DIMENSIONS",
    "RECIPES",
    "TASKS",
    "Adapter",
    "AdapterError",
    "AdapterNotAvailableError",
    "AdapterNotImplementedError",
    "BackendFailureError",
    "Capabilities",
    "CatalogModel",
    "Classification",
    "ConcurrencyGate",
    "Config",
    "EmbeddingIndex",
    "EmbeddingModel",
    "EmbeddingRequest",
    "EmbeddingResult",
    "EmbeddingSpace",
    "EmbeddingToolkitError",
    "EncodedEmbedding",
    "ExportConfig",
    "ExportRecord",
    "ExportSummary",
    "Field",
    "FieldFilter",
    "Filter",
    "InvalidDimensionsError",
    "InvalidRequestError",
    "MediaDecodeError",
    "ModelEntry",
    "ModelInfo",
    "ModelNotDownloadedError",
    "ModelNotFoundError",
    "ModelRegistry",
    "ModelStore",
    "OnnxEngine",
    "RateLimiter",
    "ResolvedModel",
    "SchemaMismatchError",
    "SearchHit",
    "ServerBusyError",
    "SourceRecord",
    "TruncationError",
    "UnsupportedCapabilityError",
    "Usage",
    "Variant",
    "VerificationError",
    "ViewHit",
    "ViewStore",
    "__version__",
    "apply_similarity_drop",
    "chunk_text",
    "configure_logging",
    "cosine_scores",
    "create_adapter",
    "encode_vector",
    "ensure_request_id",
    "export_corpus",
    "field",
    "format_text",
    "fuse_rrf",
    "get",
    "get_request_id",
    "load_config",
    "load_export",
    "normalize_request",
    "normalize_role",
    "normalize_task",
    "parse_filter",
    "rank_by_similarity",
    "recipe_payload",
    "register_adapter",
    "request_context",
    "save_config",
    "select_variant",
    "unregister_adapter",
    "update_config",
    "validate_dimensions",
    "write_export",
]
