"""Media decoding helpers for CLI/REST/exporter paths.

The core accepts decoded arrays (`PIL` images, mono 16 kHz float32 audio,
frame lists). Optional decoding from files/bytes lives here behind the
``[media]`` extra (``soundfile`` for audio, ``av`` for video). Audio is always
downmixed to mono and resampled to 16 kHz; video is sampled at 1 fps (up to 32
frames uniformly when longer) before being handed to the processor.
"""

from __future__ import annotations

import io
from pathlib import Path
from typing import Any

import numpy as np

from .errors import MediaDecodeError

TARGET_SAMPLE_RATE = 16000


def _resample_linear(
    samples: np.ndarray, source_rate: int, target_rate: int
) -> np.ndarray:
    if source_rate == target_rate or samples.size == 0:
        return samples.astype(np.float32, copy=False)
    duration = samples.size / float(source_rate)
    target_length = max(1, int(round(duration * target_rate)))
    source_positions = np.arange(samples.size, dtype=np.float64)
    target_positions = np.linspace(
        0.0, samples.size - 1, target_length, dtype=np.float64
    )
    return np.interp(target_positions, source_positions, samples).astype(np.float32)


def decode_audio(value: Any, *, sample_rate: int = TARGET_SAMPLE_RATE) -> np.ndarray:
    """Return a 1-D float32 mono waveform at ``sample_rate``.

    Accepts a numpy array (assumed already at 16 kHz), bytes, or a local path.
    """
    if isinstance(value, np.ndarray):
        array = np.asarray(value, dtype=np.float32)
        if array.ndim > 1:
            if array.ndim == 2 and 1 in array.shape:
                array = array.reshape(-1)
            elif array.ndim == 2 and array.shape[0] <= 8:
                array = array.mean(axis=0)
            else:
                array = array.reshape(-1)
        if array.size == 0:
            raise MediaDecodeError("audio array is empty")
        return array.astype(np.float32, copy=False)
    if isinstance(value, (list, tuple)):
        array = np.asarray(value, dtype=np.float32).reshape(-1)
        if array.size == 0:
            raise MediaDecodeError("audio payload is empty")
        return array
    if isinstance(value, (bytes, bytearray, memoryview)):
        source: Any = io.BytesIO(bytes(value))
    elif isinstance(value, (str, Path)):
        path = Path(value).expanduser()
        if not path.is_file():
            raise MediaDecodeError(f"audio file not found: {path}")
        source = str(path)
    else:
        raise MediaDecodeError(f"unsupported audio input type: {type(value).__name__}")
    try:
        import soundfile as sf
    except ImportError as error:  # pragma: no cover - depends on environment
        raise MediaDecodeError(
            'decoding audio files needs soundfile: pip install "embedding-gemma2-toolkit[media]"'
        ) from error
    try:
        data, rate = sf.read(source, dtype="float32", always_2d=True)
    except Exception as error:  # noqa: BLE001
        raise MediaDecodeError(f"cannot decode audio: {error}") from error
    if data.size == 0:
        raise MediaDecodeError("decoded audio is empty")
    mono = data.mean(axis=1).astype(np.float32)
    return _resample_linear(mono, int(rate), int(sample_rate))


def normalize_video_item(
    value: Any,
    *,
    fps: float = 1.0,
    max_frames: int = 32,
) -> list[Any]:
    """Return a list of frames (PIL images or arrays) for one video item.

    * lists/tuples or 4-D arrays are taken as already-decoded frames;
    * dicts may carry ``frames`` (and optional ``fps``/``duration``);
    * paths/bytes are decoded with PyAV (``av``) and sampled at ``fps`` with a
      uniform cap of ``max_frames``.
    """
    if isinstance(value, dict):
        frames = value.get("frames")
        if frames is None:
            raise MediaDecodeError("video dict input needs a 'frames' key")
        return normalize_video_item(frames, fps=fps, max_frames=max_frames)
    if isinstance(value, np.ndarray):
        if value.ndim == 4:
            return [value[index] for index in range(value.shape[0])]
        if value.ndim == 3:
            return [value]
        raise MediaDecodeError(f"unsupported video array shape {value.shape}")
    if isinstance(value, (list, tuple)):
        frames = list(value)
        if not frames:
            raise MediaDecodeError("video has no frames")
        return frames
    if isinstance(value, (bytes, bytearray, memoryview)):
        source: Any = io.BytesIO(bytes(value))
    elif isinstance(value, (str, Path)):
        path = Path(value).expanduser()
        if not path.is_file():
            raise MediaDecodeError(f"video file not found: {path}")
        source = str(path)
    else:
        raise MediaDecodeError(f"unsupported video input type: {type(value).__name__}")
    try:
        import av
    except ImportError as error:  # pragma: no cover - depends on environment
        raise MediaDecodeError(
            'decoding video files needs av: pip install "embedding-gemma2-toolkit[media]"'
        ) from error

    try:
        container = av.open(source)
    except Exception as error:  # noqa: BLE001
        raise MediaDecodeError(f"cannot open video: {error}") from error
    try:
        if not container.streams.video:
            raise MediaDecodeError("the file has no video stream")
        stream = container.streams.video[0]
        duration: float | None = None
        if container.duration is not None:
            duration = float(container.duration) / 1_000_000.0
        elif stream.duration is not None and stream.time_base is not None:
            duration = float(stream.duration * stream.time_base)
        source_fps = float(stream.average_rate) if stream.average_rate else 30.0
        if duration is not None and duration > 0:
            total_sampled = max(1, int(duration * float(fps)))
            if total_sampled > max_frames:
                indices = np.linspace(0, total_sampled - 1, max_frames, dtype=int)
                wanted_times = [float(index) / float(fps) for index in indices]
            else:
                wanted_times = [index / float(fps) for index in range(total_sampled)]
        else:
            wanted_times = [index / float(fps) for index in range(max_frames)]
        frames: list[Any] = []
        wanted_index = 0
        frame_index = 0
        for frame in container.decode(video=0):
            if frame.pts is not None and stream.time_base is not None:
                timestamp = float(frame.pts * stream.time_base)
            else:
                timestamp = frame_index / source_fps
            frame_index += 1
            while (
                wanted_index < len(wanted_times)
                and timestamp + 1e-6 >= wanted_times[wanted_index]
            ):
                frames.append(frame.to_image().convert("RGB"))
                wanted_index += 1
            if wanted_index >= len(wanted_times):
                break
        if not frames:
            raise MediaDecodeError("no video frames could be decoded")
        return frames
    except MediaDecodeError:
        raise
    except Exception as error:  # noqa: BLE001
        raise MediaDecodeError(f"cannot decode video: {error}") from error
    finally:
        container.close()


__all__ = ["TARGET_SAMPLE_RATE", "decode_audio", "normalize_video_item"]
