"""`embedding_toolkit.catalog` — the curated model catalog.

One engine and one model family: **EmbeddingGemma 2** (740M, Apache-2.0) in its
``onnx-community/embeddinggemma-2-ONNX`` conversion pinned at a single revision.
The catalog lists only variants that are stored as real files upstream and are
mapped role-by-role to the three ONNX graphs of the same model:

* ``text``   — backbone + multimodal merge + pooling/projection/L2 norm
* ``vision`` — image and video-frame encoder
* ``audio``  — audio encoder

Two WebGPU/GPU-oriented builds (``fp16`` and ``q4f16``) exist upstream but are
deliberately **not** catalogued for CPU until measured on CPUExecutionProvider.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

from .errors import ModelNotFoundError

REPO = "onnx-community/embeddinggemma-2-ONNX"
REVISION = "daa72c51243991dfcaf9f9137d2c573d8f7790c0"

# SHA256 of the pinned upstream files (LFS oid for weights/tokenizer; computed
# for the small git-tracked configs). Used by ModelStore.download/verify.
_SHA256: dict[str, str] = {
    "config.json": "8d011bfe08b5e345bbe0b81e5c6fd02c381920b345b986047bc2a33ce7b90d1d",
    "config_sentence_transformers.json": "031e56a498d33c349ab489a21885bcfe25b4fcba841149dc99e1e90d4a7c28f5",
    "preprocessor_config.json": "9344893f8d0573a46ebb2ca54c03f56d044cea194c8dcfb1f4d652240ac21daa",
    "processor_config.json": "168f6a08522f3ce5dea596d94d003af2fd691742d4f41fe1f9d8cce76bfbf69c",
    "tokenizer.json": "4d777ef5bdc1aa36227abdfb77c3e49e7b9c892d16e1b6bda41c393504828be4",
    "tokenizer_config.json": "17bd5d6e9364ca49a534e1502076593317c298d4a663623091ed45388f004874",
    "onnx/model_quantized.onnx": "d06edd601f851c633a2519304cbeb8dc6170d7ceb61b436625c17fb9b6e74953",
    "onnx/model_quantized.onnx_data": "278a7ff1248c3618e4bd11a607fc54f7bdc7778854230f3956d3f86bd9db4f3b",
    "onnx/vision_encoder_quantized.onnx": "bb0de2df53a2448a32dc7908a187c168c8afd514d4d6f674f7f46024875fa4e3",
    "onnx/vision_encoder_quantized.onnx_data": "3dabd69c0a36e9a8771ad82030dde74daa5a0e02b7047a5d3f3382b1137bab89",
    "onnx/audio_encoder_quantized.onnx": "04a9a9094ba76fb169e4c69be45a4b621580188654d6be59eab860eadcd42d3c",
    "onnx/audio_encoder_quantized.onnx_data": "aa6361d898e1f1d6303f8dd2b5fabf4fd3629e15fd709e9cb06ac5cb9416a030",
    "onnx/model_q4.onnx": "f9eeba97acddf139b8ee2ddf04bc30dceafa88de93fadf74d7644e0d61a477a9",
    "onnx/model_q4.onnx_data": "c3975f2d1ab7a1878ae31a7d7a9b7804a827aff3800b60dfceafce21cac3df49",
    "onnx/vision_encoder_q4.onnx": "7ea284226d4938f0ad921ab091f1d80a9ca699aa802984ef5cd5eec4f4761d96",
    "onnx/vision_encoder_q4.onnx_data": "0a9d6c927334f152a33dd90874f65d6ea5228999abe6a450d3f7813677fa704c",
    "onnx/audio_encoder_q4.onnx": "c4cce3370e72262280d00293cac038896050a03a8e9a27e10b061ca97510296e",
    "onnx/audio_encoder_q4.onnx_data": "ba9328e6341360974083085b44b2bba265003bda564740f7c4c23ed9928f17e2",
    "onnx/model.onnx": "bc47de15f81208a5c99e5ab10f746d5e33b51ea228b7dc0bef9c133a94f1c1c3",
    "onnx/model.onnx_data": "9fd452bfc6916e5a92f080f8dada35598ca4512b21c65897d4c5974d5f9630a2",
    "onnx/vision_encoder.onnx": "a3fb44f8b5b152cfee6afe16e2cd69e774b7e1d3b822d1db1190ddf7b08b575e",
    "onnx/vision_encoder.onnx_data": "ca8d28c99feb8129618f141978a27adae25090e0dadb68a30c235e191c01e37e",
    "onnx/audio_encoder.onnx": "e0a62590c49949fe0b1410f5dc52c92a185abb4c4e69e2c50a4e316103fdbc09",
    "onnx/audio_encoder.onnx_data": "6943b910d1d1e9b5dffd4ccad63f61aa308ad10b70ed128bb61886b119da1e3a",
}

# (role, path) companions downloaded with every variant.
_COMMON_FILES: dict[str, str] = {
    "tokenizer": "tokenizer.json",
    "tokenizer_config": "tokenizer_config.json",
    "config": "config.json",
    "processor_config": "processor_config.json",
    "preprocessor_config": "preprocessor_config.json",
    "sentence_config": "config_sentence_transformers.json",
}

# Role -> file names for each build of the same engine.
_WEIGHT_FILES: dict[str, dict[str, tuple[str, str]]] = {
    "q8": {
        "text": ("onnx/model_quantized.onnx", "onnx/model_quantized.onnx_data"),
        "vision": (
            "onnx/vision_encoder_quantized.onnx",
            "onnx/vision_encoder_quantized.onnx_data",
        ),
        "audio": (
            "onnx/audio_encoder_quantized.onnx",
            "onnx/audio_encoder_quantized.onnx_data",
        ),
    },
    "q4-a8": {
        "text": ("onnx/model_q4.onnx", "onnx/model_q4.onnx_data"),
        "vision": ("onnx/vision_encoder_q4.onnx", "onnx/vision_encoder_q4.onnx_data"),
        "audio": (
            "onnx/audio_encoder_quantized.onnx",
            "onnx/audio_encoder_quantized.onnx_data",
        ),
    },
    "q4": {
        "text": ("onnx/model_q4.onnx", "onnx/model_q4.onnx_data"),
        "vision": ("onnx/vision_encoder_q4.onnx", "onnx/vision_encoder_q4.onnx_data"),
        "audio": ("onnx/audio_encoder_q4.onnx", "onnx/audio_encoder_q4.onnx_data"),
    },
    "fp32": {
        "text": ("onnx/model.onnx", "onnx/model.onnx_data"),
        "vision": ("onnx/vision_encoder.onnx", "onnx/vision_encoder.onnx_data"),
        "audio": ("onnx/audio_encoder.onnx", "onnx/audio_encoder.onnx_data"),
    },
}


_SIZES: dict[str, int] = {
    "onnx/model_quantized.onnx": 495165,
    "onnx/model_quantized.onnx_data": 313724928,
    "onnx/vision_encoder_quantized.onnx": 162495,
    "onnx/vision_encoder_quantized.onnx_data": 195228672,
    "onnx/audio_encoder_quantized.onnx": 249330,
    "onnx/audio_encoder_quantized.onnx_data": 340058624,
    "onnx/model_q4.onnx": 490742,
    "onnx/model_q4.onnx_data": 174028800,
    "onnx/vision_encoder_q4.onnx": 159400,
    "onnx/vision_encoder_q4.onnx_data": 108957696,
    "onnx/audio_encoder_q4.onnx": 245543,
    "onnx/audio_encoder_q4.onnx_data": 189075968,
    "onnx/model.onnx": 421421,
    "onnx/model.onnx_data": 1084170240,
    "onnx/vision_encoder.onnx": 121253,
    "onnx/vision_encoder.onnx_data": 671026176,
    "onnx/audio_encoder.onnx": 204577,
    "onnx/audio_encoder.onnx_data": 1172750848,
}


@dataclass(frozen=True)
class Capabilities:
    """Semantic capabilities of the engine, independent of any wire contract."""

    modalities: tuple[str, ...] = ("text", "image", "audio", "video", "mixed")
    tasks: tuple[str, ...] = (
        "universal",
        "search",
        "qa",
        "fact_check",
        "code",
        "classification",
        "clustering",
        "similarity",
    )
    dimensions: tuple[int, ...] = (128, 256, 512, 768)
    native_dimensions: int = 768
    max_context_tokens: int = 8192
    normalized: bool = True
    multimodal: bool = True
    batch: bool = False
    usage: bool = True
    zero_shot_classification: bool = True
    supports_prefixes: bool = True
    media: Mapping[str, Any] = field(
        default_factory=lambda: {
            "image_soft_tokens": (70, 140, 280, 560, 1120),
            "image_soft_tokens_default": 280,
            "video_soft_tokens_default": 140,
            "video_fps": 1,
            "video_max_frames": 32,
            "audio_sample_rate": 16000,
            "audio_channels": 1,
            "audio_tokens_per_second": 25,
        }
    )

    def supports_modality(self, modality: str) -> bool:
        if modality == "text":
            return "text" in self.modalities
        if modality == "image":
            return "image" in self.modalities
        if modality == "audio":
            return "audio" in self.modalities
        if modality == "video":
            return "video" in self.modalities
        if modality == "mixed":
            return "mixed" in self.modalities
        return False

    def to_dict(self) -> dict[str, Any]:
        return {
            "modalities": list(self.modalities),
            "tasks": list(self.tasks),
            "dimensions": list(self.dimensions),
            "native_dimensions": self.native_dimensions,
            "max_context_tokens": self.max_context_tokens,
            "normalized": self.normalized,
            "multimodal": self.multimodal,
            "batch": self.batch,
            "usage": self.usage,
            "zero_shot_classification": self.zero_shot_classification,
            "supports_prefixes": self.supports_prefixes,
            "media": {
                key: list(value) if isinstance(value, tuple) else value
                for key, value in self.media.items()
            },
        }


@dataclass(frozen=True)
class Variant:
    """One downloadable build (quantization mapping) of the model."""

    name: str
    repo: str
    files: Mapping[str, str]
    quant: str
    size_mb: float
    role: str = "default"
    revision: str | None = None
    extra_files: tuple[str, ...] = ()
    notes: str = ""
    verified_at: str | None = None
    latency_ms_p50: float | None = None
    parity: Mapping[str, Any] | None = None
    sha256: Mapping[str, str] = field(default_factory=dict)
    extra_sha256: Mapping[str, str] = field(default_factory=dict)


@dataclass(frozen=True)
class CatalogModel:
    """One runnable model with its real downloadable variants."""

    id: str
    name: str
    adapter: str
    license: str
    params: str
    architecture: str
    languages: str = "100+"
    status: str = "m0"
    variants: tuple[Variant, ...] = ()
    capability_set: Capabilities = field(default_factory=Capabilities)
    notes: str = ""
    repo: str = REPO
    revision: str = REVISION

    @property
    def capabilities(self) -> Capabilities:
        return self.capability_set

    @property
    def default_variant(self) -> Variant | None:
        for variant in self.variants:
            if variant.role == "default":
                return variant
        return self.variants[0] if self.variants else None

    @property
    def info(self) -> "ModelInfo":
        return ModelInfo(
            id=self.id,
            name=self.name,
            adapter=self.adapter,
            license=self.license,
            params=self.params,
            architecture=self.architecture,
            languages=self.languages,
            status="available",
            capabilities=self.capabilities,
            variants=self.variants,
            notes=self.notes,
            repo=self.repo,
            revision=self.revision,
        )


@dataclass(frozen=True)
class ModelInfo:
    """Public model metadata: identity, provenance, capabilities and variants."""

    id: str
    name: str
    adapter: str
    license: str
    params: str
    architecture: str
    languages: str
    status: str
    capabilities: Capabilities
    variants: tuple[Variant, ...] = ()
    notes: str = ""
    repo: str | None = None
    revision: str | None = None

    @property
    def default_variant(self) -> Variant | None:
        for variant in self.variants:
            if variant.role == "default":
                return variant
        return self.variants[0] if self.variants else None

    def to_dict(self) -> dict[str, Any]:
        default = self.default_variant
        return {
            "id": self.id,
            "name": self.name,
            "adapter": self.adapter,
            "license": self.license,
            "params": self.params,
            "architecture": self.architecture,
            "languages": self.languages,
            "status": self.status,
            "repo": self.repo,
            "revision": self.revision,
            "default_variant": default.name if default else None,
            "variants": [
                {
                    "name": variant.name,
                    "quant": variant.quant,
                    "size_mb": variant.size_mb,
                    "role": variant.role,
                    "verified_at": variant.verified_at,
                    "notes": variant.notes,
                }
                for variant in self.variants
            ],
            "capabilities": self.capabilities.to_dict(),
            "notes": self.notes,
        }


def _build_variant(
    name: str,
    *,
    role: str,
    quant: str,
    notes: str,
    verified_at: str | None = None,
    latency_ms_p50: float | None = None,
    parity: dict[str, object] | None = None,
) -> Variant:
    weights = _WEIGHT_FILES[name]
    files: dict[str, str] = {}
    extra: list[str] = []
    sha256: dict[str, str] = {}
    extra_sha256: dict[str, str] = {}
    weights_bytes = 0
    for weight_role, (onnx_path, data_path) in weights.items():
        files[weight_role] = onnx_path
        sha256[weight_role] = _SHA256[onnx_path]
        extra.append(data_path)
        extra_sha256[data_path] = _SHA256[data_path]
        weights_bytes += _SIZES[onnx_path] + _SIZES[data_path]
    files.update(_COMMON_FILES)
    for role_name, relative in _COMMON_FILES.items():
        sha256[role_name] = _SHA256[relative]
    return Variant(
        name=name,
        repo=REPO,
        files=files,
        quant=quant,
        size_mb=round(weights_bytes / 1_000_000, 1),
        role=role,
        revision=REVISION,
        extra_files=tuple(extra),
        notes=notes,
        verified_at=verified_at,
        latency_ms_p50=latency_ms_p50,
        parity=parity,
        sha256=sha256,
        extra_sha256=extra_sha256,
    )


VARIANTS: tuple[Variant, ...] = (
    _build_variant(
        "q8",
        role="default",
        quant="text=q8,vision=q8,audio=q8",
        notes=(
            "Recommended CPU default (~850 MB weights). Verified on CPU (hashes + sessions); "
            "text p50 66.8 ms/embed on the probe suite; baseline for parity measurements."
        ),
        verified_at="2026-12-21",
        latency_ms_p50=66.757,
    ),
    _build_variant(
        "q4-a8",
        role="edge",
        quant="text=q4,vision=q4,audio=q8",
        notes=(
            "Balanced edge build: 4-bit text/vision, 8-bit audio. Verified on CPU; "
            "measured vs q8: mean cosine 0.9871 (min 0.9760, 14 probes); text p50 27.9 ms."
        ),
        verified_at="2026-12-21",
        latency_ms_p50=27.851,
        parity={
            "baseline": "q8",
            "probes": 14,
            "cosine_mean": 0.987053,
            "cosine_min": 0.976021,
            "fraction_ge_0.99": 0.4286,
            "fraction_ge_0.97": 1.0,
            "source": "bench/results/2026-12-21-cpu-q8base.json",
        },
    ),
    _build_variant(
        "q4",
        role="edge",
        quant="text=q4,vision=q4,audio=q4",
        notes=(
            "Smallest CPU build (~472 MB weights). Verified on CPU; measured vs q8: "
            "mean cosine 0.9869 (min 0.9741, 14 probes); text p50 31.0 ms."
        ),
        verified_at="2026-12-21",
        latency_ms_p50=30.995,
        parity={
            "baseline": "q8",
            "probes": 14,
            "cosine_mean": 0.986914,
            "cosine_min": 0.974079,
            "fraction_ge_0.99": 0.4286,
            "fraction_ge_0.97": 1.0,
            "source": "bench/results/2026-12-21-cpu-q8base.json",
        },
    ),
    _build_variant(
        "fp32",
        role="quality",
        quant="text=fp32,vision=fp32,audio=fp32",
        notes=(
            "Full-precision reference (~2.9 GB weights). Not yet verified in the cache: "
            "the first download stalled on model.onnx_data and was cancelled; parity vs fp32 pending."
        ),
    ),
)

EMBEDDINGGEMMA2 = CatalogModel(
    id="embeddinggemma-2",
    name="EmbeddingGemma 2",
    adapter="embeddinggemma2",
    license="Apache-2.0",
    params="740M (text 270M + vision 170M + audio 300M)",
    architecture=(
        "Unified multimodal embeddings: 24-layer transformer backbone (768d output, "
        "8,192-token shared context, MRL 768/512/256/128) with vision and audio encoders"
    ),
    languages="100+ languages and code",
    status="m0",
    variants=VARIANTS,
    capability_set=Capabilities(),
    notes=(
        "Single ONNX engine on CPUExecutionProvider. Universal mode without prefixes is the "
        "default; task prefixes are opt-in text-only recipes. Weight files and SHA256 are pinned "
        "to the upstream revision. q8, q4-a8 and q4 were downloaded and verified on CPU "
        "(2026-12-21) and smoke-tested; parity vs fp32 is still pending (fp32 download stalled "
        "and was cancelled) — see docs/models/embeddinggemma-2.md and docs/BENCH.md."
    ),
    repo=REPO,
    revision=REVISION,
)

CATALOG: tuple[CatalogModel, ...] = (EMBEDDINGGEMMA2,)
IMPLEMENTED_ADAPTERS: frozenset[str] = frozenset({"embeddinggemma2"})


def get(model_id: str) -> CatalogModel | None:
    """Look up a catalog model by bare id (or alias ``id@variant``)."""
    base, _ = parse_alias(model_id)
    for model in CATALOG:
        if model.id == base:
            return model
    return None


def parse_alias(model_id: str) -> tuple[str, str | None]:
    """Split ``id@variant`` into ``(id, variant)``; bare ids keep ``None``."""
    if "@" not in model_id:
        return model_id, None
    base, _, variant = model_id.rpartition("@")
    if not base or not variant:
        raise ModelNotFoundError(
            f"invalid model alias {model_id!r}; expected <model>@<variant>"
        )
    return base, variant


def select_variant(model: CatalogModel, name: str | None = None) -> Variant:
    """Return the requested variant or the catalog default."""
    if name is None:
        default = model.default_variant
        if default is None:  # pragma: no cover - catalog invariants
            raise ModelNotFoundError(f"model {model.id!r} has no variants")
        return default
    for variant in model.variants:
        if variant.name == name:
            return variant
    available = ", ".join(variant.name for variant in model.variants)
    raise ModelNotFoundError(
        f"unknown variant {name!r} for {model.id!r}; available variants: {available}"
    )


def list_models() -> tuple[CatalogModel, ...]:
    return CATALOG


__all__ = [
    "CATALOG",
    "EMBEDDINGGEMMA2",
    "IMPLEMENTED_ADAPTERS",
    "REPO",
    "REVISION",
    "Capabilities",
    "CatalogModel",
    "ModelInfo",
    "Variant",
    "get",
    "list_models",
    "parse_alias",
    "select_variant",
]
