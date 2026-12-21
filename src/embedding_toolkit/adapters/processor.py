"""Self-contained preprocessor for the EmbeddingGemma 2 ONNX conversion.

This module ports the preprocessing contract needed by the three ONNX graphs
without importing ``torch`` or requiring ``transformers>=5.18``:

* text: Gemma tokenizer (``tokenizers``) with ``<bos>``/``<eos>`` and explicit
  expansion of ``<|image|>``, ``<|video|>``, ``<|audio|>`` placeholders into
  ``<|image> ... <image|>`` / ``<|audio> ... <audio|>`` blocks;
* images: aspect-ratio-preserving resize to the vision token budget, patchify
  (16x16), 2-D position ids, padding to ``max_soft_tokens * 3^2`` patches;
* video: sampled frames (default 1 fps, max 32 frames) processed as images with
  a 140-soft-token budget per frame, wrapped with ``<|image>`` / ``<|video|>``
  / ``<image|>`` placeholders;
* audio: mono 16 kHz log-mel (128 bins, 20 ms frames, 10 ms hop, 512-point FFT,
  semicausal padding), SSCP token count (two stride-2 subsampling layers),
  right padding to batch length.

All numbers are read from the model's ``config.json``, ``preprocessor_config``
and ``processor_config`` when present, with defaults matching the pinned
upstream revision. The implementation follows HuggingFace Transformers'
Gemma4/EmbeddingGemma2 processors (Apache-2.0); see THIRD_PARTY_NOTICES.md.
"""

from __future__ import annotations

import io
import math
import re
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from ..errors import (
    AdapterNotAvailableError,
    AdapterError,
    InvalidRequestError,
    MediaDecodeError,
)

SUPPORTED_SOFT_TOKENS = (70, 140, 280, 560, 1120)
DEFAULT_MAX_TOKENS = 8192
DEFAULT_AUDIO_MAX_SECONDS = (
    30.0  # 480,000 samples: HF Gemma4AudioFeatureExtractor default
)
_MARKER_RE = re.compile(r"<\|(image|video|audio)\|>")


def get_aspect_ratio_preserving_size(
    height: int,
    width: int,
    patch_size: int,
    max_patches: int,
    pooling_kernel_size: int,
) -> tuple[int, int]:
    """Largest H,W preserving aspect ratio, divisible by pooling*patch, <= max_patches."""
    total_px = height * width
    target_px = max_patches * (patch_size**2)
    factor = math.sqrt(target_px / total_px)
    ideal_height = factor * height
    ideal_width = factor * width
    side_mult = pooling_kernel_size * patch_size
    target_height = int(math.floor(ideal_height / side_mult)) * side_mult
    target_width = int(math.floor(ideal_width / side_mult)) * side_mult
    if target_height == 0 and target_width == 0:
        raise InvalidRequestError(
            "image is too small to fit the pooling grid "
            f"({pooling_kernel_size * patch_size}px side); resize it first"
        )
    max_side_length = (max_patches // pooling_kernel_size**2) * side_mult
    if target_height == 0:
        target_height = side_mult
        target_width = min(int(math.floor(width / height)) * side_mult, max_side_length)
    elif target_width == 0:
        target_width = side_mult
        target_height = min(
            int(math.floor(height / width)) * side_mult, max_side_length
        )
    if target_height * target_width > target_px:
        raise InvalidRequestError(
            f"resizing {height}x{width} to {target_height}x{target_width} exceeds {max_patches} patches"
        )
    return target_height, target_width


def compute_sscp_tokens(mask_or_length: Any) -> int:
    """Number of audio soft tokens after two stride-2 conv layers (kernel 3, pad 1)."""
    if isinstance(mask_or_length, (int, np.integer)):
        n = int(mask_or_length)
        for _ in range(2):
            n = (n + 2 * 1 - 3) // 2 + 1
        return max(0, n)
    arr = np.asarray(mask_or_length)
    if arr.ndim != 1:
        arr = arr.reshape(-1)
    for _ in range(2):
        original_length = len(arr)
        out_length = (original_length + 2 * 1 - 3) // 2 + 1
        arr = arr[::2][: max(0, out_length)]
    return int(np.asarray(arr, dtype=bool).sum())


def _hz_to_mel_htk(frequency: float | np.ndarray) -> float | np.ndarray:
    return 2595.0 * np.log10(1.0 + np.asarray(frequency, dtype=np.float64) / 700.0)


def _mel_to_hz_htk(mel: float | np.ndarray) -> float | np.ndarray:
    return 700.0 * (10.0 ** (np.asarray(mel, dtype=np.float64) / 2595.0) - 1.0)


def build_mel_filter_bank(
    num_frequency_bins: int,
    num_mel_filters: int,
    min_frequency: float,
    max_frequency: float,
    sampling_rate: int,
) -> np.ndarray:
    """HTK mel triangular filter bank without normalization (shape [freq, mels])."""
    frequencies = np.linspace(
        0.0, sampling_rate / 2.0, num_frequency_bins, dtype=np.float64
    )
    mel_min = float(_hz_to_mel_htk(min_frequency))
    mel_max = float(_hz_to_mel_htk(max_frequency))
    mel_points = np.linspace(mel_min, mel_max, num_mel_filters + 2, dtype=np.float64)
    hz_points = np.asarray(_mel_to_hz_htk(mel_points), dtype=np.float64)
    filters = np.zeros((num_frequency_bins, num_mel_filters), dtype=np.float64)
    for index in range(num_mel_filters):
        lower, center, upper = hz_points[index : index + 3]
        if center <= lower or upper <= center:
            continue
        rising = (frequencies - lower) / (center - lower)
        falling = (upper - frequencies) / (upper - center)
        weights = np.minimum(rising, falling)
        filters[:, index] = np.maximum(0.0, weights)
    return filters


@dataclass
class PreparedInputs:
    """NumPy arrays and accounting for one text/media/mixed forward pass."""

    input_ids: np.ndarray
    attention_mask: np.ndarray
    text_tokens: int
    token_counts: dict[str, int] = field(default_factory=dict)
    image_counts: tuple[int, ...] = ()
    video_meta: tuple[dict[str, int], ...] = ()
    audio_token_counts: tuple[int, ...] = ()
    image_pixel_values: np.ndarray | None = None
    image_pixel_position_ids: np.ndarray | None = None
    video_pixel_values: np.ndarray | None = None
    video_pixel_position_ids: np.ndarray | None = None
    audio_input_features: np.ndarray | None = None
    audio_input_features_mask: np.ndarray | None = None
    truncated: bool = False
    warnings: tuple[str, ...] = ()


class LocalProcessor:
    """Loads tokenizer/config from a model variant and builds ONNX inputs."""

    def __init__(
        self,
        *,
        tokenizer_path: str | Path,
        config: dict[str, Any],
        tokenizer_config: dict[str, Any] | None = None,
        preprocessor_config: dict[str, Any] | None = None,
        processor_config: dict[str, Any] | None = None,
    ) -> None:
        try:
            from tokenizers import Tokenizer
        except ImportError as error:  # pragma: no cover - depends on environment
            raise AdapterNotAvailableError(
                'the embeddinggemma2 adapter needs tokenizers: pip install "embedding-gemma2-toolkit[onnx]"'
            ) from error
        self.tokenizer_path = Path(tokenizer_path)
        self.config = dict(config)
        self.tokenizer_config = dict(tokenizer_config or {})
        self.preprocessor_config = dict(preprocessor_config or {})
        self.processor_config = dict(processor_config or {})
        try:
            self.tokenizer = Tokenizer.from_file(str(self.tokenizer_path))
        except Exception as error:  # noqa: BLE001
            raise AdapterError(
                f"cannot load tokenizer {self.tokenizer_path}: {error}"
            ) from error

        self.bos_id = self.tokenizer.token_to_id("<bos>") or 2
        self.eos_id = self.tokenizer.token_to_id("<eos>") or 1
        self.image_token_id = int(
            self.config.get("image_token_id")
            or self.tokenizer.token_to_id("<|image|>")
            or 258880
        )
        self.video_token_id = int(
            self.config.get("video_token_id")
            or self.tokenizer.token_to_id("<|video|>")
            or 258884
        )
        self.audio_token_id = int(
            self.config.get("audio_token_id")
            or self.tokenizer.token_to_id("<|audio|>")
            or 258881
        )
        self.boi_token = str(self.tokenizer_config.get("boi_token") or "<|image>")
        self.eoi_token = str(self.tokenizer_config.get("eoi_token") or "<image|>")
        self.boa_token = str(self.tokenizer_config.get("boa_token") or "<|audio>")
        self.eoa_token = str(self.tokenizer_config.get("eoa_token") or "<audio|>")

        image_cfg = self.processor_config.get("image_processor") or {}
        video_cfg = self.processor_config.get("video_processor") or {}
        self.image_token_budget = int(
            image_cfg.get("max_soft_tokens")
            or self.config.get("vision_soft_tokens_per_image")
            or self.processor_config.get("image_seq_length")
            or 280
        )
        self.video_token_budget = int(video_cfg.get("max_soft_tokens") or 140)
        self.video_fps = float(video_cfg.get("fps") or 1.0)
        self.video_max_frames = int(video_cfg.get("max_frames") or 32)
        self.patch_size = int(image_cfg.get("patch_size") or 16)
        self.pooling_kernel_size = int(image_cfg.get("pooling_kernel_size") or 3)
        self.max_tokens = DEFAULT_MAX_TOKENS

        # Audio feature extractor parameters (Gemma4AudioFeatureExtractor defaults).
        pre = self.preprocessor_config
        audio_cfg = self.processor_config.get("feature_extractor") or pre
        self.audio_sampling_rate = int(audio_cfg.get("sampling_rate") or 16000)
        self.audio_frame_length = int(
            audio_cfg.get("frame_length")
            or round(self.audio_sampling_rate * 20.0 / 1000.0)
        )
        self.audio_hop_length = int(
            audio_cfg.get("hop_length")
            or round(self.audio_sampling_rate * 10.0 / 1000.0)
        )
        self.audio_fft_length = int(audio_cfg.get("fft_length") or 512)
        self.audio_feature_size = int(audio_cfg.get("feature_size") or 128)
        self.audio_mel_floor = float(audio_cfg.get("mel_floor") or 1e-3)
        self.audio_min_frequency = float(audio_cfg.get("min_frequency") or 0.0)
        self.audio_max_frequency = float(audio_cfg.get("max_frequency") or 8000.0)
        self.audio_max_seconds = DEFAULT_AUDIO_MAX_SECONDS
        self.audio_max_samples = int(self.audio_sampling_rate * self.audio_max_seconds)
        self.audio_pad_multiple = 128
        self._audio_window = (
            0.5
            - 0.5
            * np.cos(
                2.0
                * np.pi
                * np.arange(self.audio_frame_length)
                / self.audio_frame_length
            )
        ).astype(np.float64)
        self._mel_filters = build_mel_filter_bank(
            num_frequency_bins=self.audio_fft_length // 2 + 1,
            num_mel_filters=self.audio_feature_size,
            min_frequency=self.audio_min_frequency,
            max_frequency=self.audio_max_frequency,
            sampling_rate=self.audio_sampling_rate,
        ).astype(np.float32)

    # ------------------------------------------------------------- loading
    @classmethod
    def from_engine(cls, engine: Any) -> "LocalProcessor":
        """Build from an :class:`~embedding_toolkit.engine.OnnxEngine` (or duck type)."""

        def optional_json(role: str) -> dict[str, Any] | None:
            try:
                if hasattr(engine, "exists") and not engine.exists(role):
                    return None
                return engine.read_json(role)
            except Exception:  # noqa: BLE001 - optional configs may be absent
                return None

        return cls(
            tokenizer_path=engine.path("tokenizer"),
            config=engine.read_json("config"),
            tokenizer_config=optional_json("tokenizer_config"),
            preprocessor_config=optional_json("preprocessor_config"),
            processor_config=optional_json("processor_config"),
        )

    # --------------------------------------------------------------- text
    def count_tokens(self, text: str, *, add_special_tokens: bool = False) -> int:
        if not isinstance(text, str):
            raise InvalidRequestError("text must be a string")
        encoding = self.tokenizer.encode(text, add_special_tokens=add_special_tokens)
        return len(encoding.ids)

    def _encode_ids(self, text: str) -> list[int]:
        encoding = self.tokenizer.encode(text, add_special_tokens=True)
        return [int(token) for token in encoding.ids]

    # ------------------------------------------------------------- images
    @staticmethod
    def _to_pil_rgb(image: Any) -> Any:
        try:
            from PIL import Image
        except ImportError as error:  # pragma: no cover
            raise AdapterNotAvailableError(
                'image support needs Pillow: pip install "embedding-gemma2-toolkit[onnx]"'
            ) from error
        try:
            if isinstance(image, Image.Image):
                return image.convert("RGB")
            if isinstance(image, np.ndarray):
                array = image
                if array.ndim == 2:
                    array = np.stack([array] * 3, axis=-1)
                if array.ndim != 3 or array.shape[-1] not in (3, 4):
                    raise ValueError(
                        f"expected HxWx3 or HxWx4 array, got shape {array.shape}"
                    )
                if array.shape[-1] == 4:
                    array = array[..., :3]
                if array.dtype != np.uint8:
                    array = np.asarray(array, dtype=np.float32)
                    if array.size and float(np.nanmax(array)) <= 1.0:
                        array = array * 255.0
                    array = np.clip(array, 0, 255).astype(np.uint8)
                return Image.fromarray(array, mode="RGB")
            if isinstance(image, (bytes, bytearray, memoryview)):
                with Image.open(io.BytesIO(bytes(image))) as opened:
                    return opened.convert("RGB")
            if isinstance(image, (str, Path)):
                with Image.open(Path(image).expanduser()) as opened:
                    return opened.convert("RGB")
            if hasattr(image, "convert") and hasattr(image, "size"):
                return image.convert("RGB")
            raise TypeError(f"unsupported image input type: {type(image).__name__}")
        except MediaDecodeError:
            raise
        except Exception as error:  # noqa: BLE001
            raise MediaDecodeError(f"cannot decode image: {error}") from error

    def _frame_to_patches(
        self, image: Any, *, token_budget: int
    ) -> tuple[np.ndarray, np.ndarray, int]:
        from PIL import Image

        if token_budget not in SUPPORTED_SOFT_TOKENS:
            raise InvalidRequestError(
                f"vision token budget must be one of {SUPPORTED_SOFT_TOKENS}, got {token_budget}"
            )
        pil = self._to_pil_rgb(image)
        width, height = pil.size
        max_patches = token_budget * self.pooling_kernel_size**2
        target_height, target_width = get_aspect_ratio_preserving_size(
            height=height,
            width=width,
            patch_size=self.patch_size,
            max_patches=max_patches,
            pooling_kernel_size=self.pooling_kernel_size,
        )
        if (target_height, target_width) != (height, width):
            pil = pil.resize((target_width, target_height), Image.Resampling.BICUBIC)
        array = np.asarray(pil, dtype=np.float32) / 255.0
        patch_rows = target_height // self.patch_size
        patch_cols = target_width // self.patch_size
        patches = (
            array.reshape(patch_rows, self.patch_size, patch_cols, self.patch_size, 3)
            .transpose(0, 2, 1, 3, 4)
            .reshape(patch_rows * patch_cols, self.patch_size * self.patch_size * 3)
            .astype(np.float32)
        )
        grid_x, grid_y = np.meshgrid(
            np.arange(patch_cols), np.arange(patch_rows), indexing="xy"
        )
        positions = (
            np.stack([grid_x, grid_y], axis=-1)
            .reshape(patch_rows * patch_cols, 2)
            .astype(np.int64)
        )
        actual_patches = patches.shape[0]
        soft_tokens = actual_patches // (self.pooling_kernel_size**2)
        if soft_tokens <= 0:
            raise InvalidRequestError("image produced zero soft tokens")
        padded = np.zeros((max_patches, patches.shape[1]), dtype=np.float32)
        padded[:actual_patches] = patches
        padded_positions = np.full((max_patches, 2), -1, dtype=np.int64)
        padded_positions[:actual_patches] = positions
        return padded, padded_positions, int(soft_tokens)

    def prepare_images(
        self, images: Sequence[Any], *, token_budget: int | None = None
    ) -> dict[str, Any]:
        budget = int(token_budget or self.image_token_budget)
        frames = [
            self._frame_to_patches(image, token_budget=budget) for image in images
        ]
        return {
            "pixel_values": np.stack([item[0] for item in frames], axis=0).astype(
                np.float32
            ),
            "pixel_position_ids": np.stack([item[1] for item in frames], axis=0).astype(
                np.int64
            ),
            "num_soft_tokens": [item[2] for item in frames],
        }

    # -------------------------------------------------------------- video
    def prepare_videos(
        self,
        videos: Sequence[Sequence[Any]],
        *,
        token_budget: int | None = None,
        max_frames: int | None = None,
    ) -> dict[str, Any]:
        budget = int(token_budget or self.video_token_budget)
        frame_cap = int(max_frames or self.video_max_frames)
        all_pixels: list[np.ndarray] = []
        all_positions: list[np.ndarray] = []
        meta: list[dict[str, int]] = []
        for frames in videos:
            frame_list = list(frames)
            if not frame_list:
                raise InvalidRequestError("a video needs at least one frame")
            if len(frame_list) > frame_cap:
                indices = np.linspace(0, len(frame_list) - 1, frame_cap, dtype=int)
                frame_list = [frame_list[int(index)] for index in indices]
            soft_counts: list[int] = []
            for frame in frame_list:
                pixels, positions, soft = self._frame_to_patches(
                    frame, token_budget=budget
                )
                all_pixels.append(pixels)
                all_positions.append(positions)
                soft_counts.append(soft)
            if len(set(soft_counts)) != 1:
                raise InvalidRequestError(
                    "all sampled frames of a video must share aspect ratio so they produce the same soft-token count"
                )
            meta.append(
                {"num_frames": len(frame_list), "soft_tokens_per_frame": soft_counts[0]}
            )
        return {
            "pixel_values": np.stack(all_pixels, axis=0).astype(np.float32),
            "pixel_position_ids": np.stack(all_positions, axis=0).astype(np.int64),
            "videos": meta,
        }

    # -------------------------------------------------------------- audio
    def _extract_log_mel(
        self, waveform: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, bool]:
        """Return (log_mel [frames, 128], frame_mask [frames], was_truncated)."""
        wave = np.asarray(waveform, dtype=np.float32).reshape(-1)
        if wave.size == 0:
            raise InvalidRequestError("audio waveform is empty")
        if not np.all(np.isfinite(wave)):
            raise InvalidRequestError("audio waveform contains NaN or infinite samples")
        truncated = False
        if wave.size > self.audio_max_samples:
            wave = wave[: self.audio_max_samples]
            truncated = True
        original_length = wave.size
        pad_right = (-original_length) % self.audio_pad_multiple
        if pad_right:
            wave = np.pad(wave, (0, pad_right), mode="constant")
        attention = np.zeros(wave.size, dtype=np.float32)
        attention[:original_length] = 1.0

        pad_left = self.audio_frame_length // 2
        wave = np.pad(wave, (pad_left, 0), mode="constant")
        attention = np.pad(attention, (pad_left, 0), mode="constant")
        frame_size = self.audio_frame_length + 1
        if wave.size < frame_size:
            return (
                np.zeros((0, self.audio_feature_size), dtype=np.float32),
                np.zeros((0,), dtype=bool),
                truncated,
            )
        frames = np.lib.stride_tricks.sliding_window_view(wave, frame_size)[
            :: self.audio_hop_length
        ][:, :-1]
        # No pre-emphasis by default (Gemma4 config preemphasis=0.0).
        frames = frames.astype(np.float64) * self._audio_window
        spectrum = np.fft.rfft(frames, n=self.audio_fft_length, axis=-1)
        magnitude = np.abs(spectrum).astype(np.float32)
        mel = magnitude @ self._mel_filters
        log_mel = np.log(mel + self.audio_mel_floor).astype(np.float32)
        num_frames = log_mel.shape[0]
        frame_end_indices = (
            np.arange(num_frames) * self.audio_hop_length + frame_size - 1
        )
        mask = attention[frame_end_indices].astype(bool)
        log_mel = log_mel * mask[:, None].astype(np.float32)
        return log_mel, mask, truncated

    def prepare_audio(self, audios: Sequence[Any]) -> dict[str, Any]:
        extracted: list[tuple[np.ndarray, np.ndarray]] = []
        warnings: list[str] = []
        for index, audio in enumerate(audios):
            features, mask, truncated = self._extract_log_mel(audio)
            if truncated:
                warnings.append(
                    f"audio[{index}] truncated to {self.audio_max_seconds:g}s "
                    f"({self.audio_max_samples} samples)"
                )
            extracted.append((features, mask))
        max_frames = max((features.shape[0] for features, _ in extracted), default=0)
        batch = len(extracted)
        features_batch = np.zeros(
            (batch, max_frames, self.audio_feature_size), dtype=np.float32
        )
        mask_batch = np.zeros((batch, max_frames), dtype=bool)
        token_counts: list[int] = []
        for index, (features, mask) in enumerate(extracted):
            count = features.shape[0]
            if count:
                features_batch[index, :count] = features
                mask_batch[index, :count] = mask
            token_counts.append(compute_sscp_tokens(mask))
        return {
            "input_features": features_batch,
            "input_features_mask": mask_batch,
            "num_audio_tokens": token_counts,
            "warnings": warnings,
        }

    # ----------------------------------------------------------- combined
    def _expand_prompt(
        self,
        text: str | None,
        image_counts: Sequence[int],
        video_meta: Sequence[dict[str, int]],
        audio_counts: Sequence[int],
    ) -> str:
        if text is None:
            parts: list[str] = []
            parts.extend(["<|image|>"] * len(image_counts))
            parts.extend(["<|video|>"] * len(video_meta))
            parts.extend(["<|audio|>"] * len(audio_counts))
            if not parts:
                raise InvalidRequestError("provide text or media")
            text = " ".join(parts)
        expected = {
            "image": len(image_counts),
            "video": len(video_meta),
            "audio": len(audio_counts),
        }
        actual = {
            "image": text.count("<|image|>"),
            "video": text.count("<|video|>"),
            "audio": text.count("<|audio|>"),
        }
        for kind in ("image", "video", "audio"):
            if actual[kind] != expected[kind]:
                raise InvalidRequestError(
                    f"text contains {actual[kind]} <|{kind}|> marker(s) but {expected[kind]} "
                    f"{kind} item(s) were provided"
                )
        counters = {"image": 0, "video": 0, "audio": 0}
        video_marker = "<|video|>"

        def replace(match: re.Match[str]) -> str:
            kind = match.group(1)
            index = counters[kind]
            counters[kind] += 1
            if kind == "image":
                return (
                    f"{self.boi_token}"
                    f"{'<|image|>' * image_counts[index]}"
                    f"{self.eoi_token}"
                )
            if kind == "video":
                meta = video_meta[index]
                frame = (
                    f"{self.boi_token}"
                    f"{video_marker * meta['soft_tokens_per_frame']}"
                    f"{self.eoi_token}"
                )
                return frame * meta["num_frames"]
            return (
                f"{self.boa_token}{'<|audio|>' * audio_counts[index]}{self.eoa_token}"
            )

        return _MARKER_RE.sub(replace, text)

    def prepare_inputs(
        self,
        *,
        text: str | None = None,
        images: Sequence[Any] | None = None,
        videos: Sequence[Sequence[Any]] | None = None,
        audio: Sequence[Any] | None = None,
        vision_tokens: int | None = None,
        video_tokens: int | None = None,
        max_tokens: int | None = None,
    ) -> PreparedInputs:
        image_list = list(images or [])
        video_list = list(videos or [])
        audio_list = list(audio or [])
        if text is None and not (image_list or video_list or audio_list):
            raise InvalidRequestError("provide text or at least one media item")
        prep_images = (
            self.prepare_images(image_list, token_budget=vision_tokens)
            if image_list
            else None
        )
        prep_videos = (
            self.prepare_videos(video_list, token_budget=video_tokens)
            if video_list
            else None
        )
        prep_audio = self.prepare_audio(audio_list) if audio_list else None
        image_counts = prep_images["num_soft_tokens"] if prep_images else []
        video_meta = prep_videos["videos"] if prep_videos else []
        audio_counts = prep_audio["num_audio_tokens"] if prep_audio else []
        expanded = self._expand_prompt(text, image_counts, video_meta, audio_counts)
        ids = self._encode_ids(expanded)
        limit = int(max_tokens or self.max_tokens)
        warnings = list(prep_audio["warnings"]) if prep_audio else []
        truncated = False
        if len(ids) > limit:
            truncated = True
            warnings.append(f"input truncated from {len(ids)} to {limit} tokens")
            ids = ids[:limit]
        input_ids = np.asarray([ids], dtype=np.int64)
        attention_mask = np.ones_like(input_ids, dtype=np.int64)
        token_counts = {
            "image": int(int(np.sum(input_ids == self.image_token_id))),
            "video": int(int(np.sum(input_ids == self.video_token_id))),
            "audio": int(int(np.sum(input_ids == self.audio_token_id))),
        }
        return PreparedInputs(
            input_ids=input_ids,
            attention_mask=attention_mask,
            text_tokens=len(ids),
            token_counts=token_counts,
            image_counts=tuple(int(count) for count in image_counts),
            video_meta=tuple(video_meta),
            audio_token_counts=tuple(int(count) for count in audio_counts),
            image_pixel_values=prep_images["pixel_values"] if prep_images else None,
            image_pixel_position_ids=prep_images["pixel_position_ids"]
            if prep_images
            else None,
            video_pixel_values=prep_videos["pixel_values"] if prep_videos else None,
            video_pixel_position_ids=prep_videos["pixel_position_ids"]
            if prep_videos
            else None,
            audio_input_features=prep_audio["input_features"] if prep_audio else None,
            audio_input_features_mask=prep_audio["input_features_mask"]
            if prep_audio
            else None,
            truncated=truncated,
            warnings=tuple(warnings),
        )


__all__ = [
    "DEFAULT_MAX_TOKENS",
    "PreparedInputs",
    "LocalProcessor",
    "SUPPORTED_SOFT_TOKENS",
    "build_mel_filter_bank",
    "compute_sscp_tokens",
    "get_aspect_ratio_preserving_size",
]
