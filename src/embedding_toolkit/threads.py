"""Thread-count settings for the local ONNX Runtime engine.

``threads`` is either a positive integer or ``"auto"``. Auto picks one thread
per physical core available to the process, capped at ``MAX_AUTO_THREADS``;
ONNX Runtime's CPU kernels stop scaling well before large core counts.
"""

from __future__ import annotations

import os
from pathlib import Path

AUTO_THREADS = "auto"
MAX_AUTO_THREADS = 8


def parse_threads(value: int | str) -> int | str:
    """Normalize a configured thread value to a positive int or ``"auto"``."""
    if isinstance(value, bool):
        raise ValueError("threads must be 'auto' or an integer >= 1")
    if isinstance(value, int):
        if value < 1:
            raise ValueError("threads must be >= 1")
        return value
    if isinstance(value, str):
        text = value.strip().lower()
        if text == AUTO_THREADS:
            return AUTO_THREADS
        try:
            parsed = int(text)
        except ValueError as error:
            raise ValueError("threads must be 'auto' or an integer >= 1") from error
        if parsed < 1:
            raise ValueError("threads must be >= 1")
        return parsed
    raise ValueError("threads must be 'auto' or an integer >= 1")


def _available_cpus() -> list[int]:
    if hasattr(os, "sched_getaffinity"):
        try:
            return sorted(os.sched_getaffinity(0))
        except OSError:
            pass
    count = os.cpu_count() or 1
    return list(range(count))


def _physical_cores(cpus: list[int]) -> int:
    pairs: set[tuple[str, str]] = set()
    root = Path("/sys/devices/system/cpu")
    for cpu in cpus:
        topology = root / f"cpu{cpu}" / "topology"
        try:
            core = (topology / "core_id").read_text(encoding="utf-8").strip()
            package = (topology / "physical_package_id").read_text(
                encoding="utf-8"
            ).strip()
        except OSError:
            return max(1, len(cpus))
        if not core or not package:
            return max(1, len(cpus))
        pairs.add((package, core))
    return max(1, len(pairs))


def auto_threads() -> int:
    """Threads chosen by auto: physical cores visible, capped at 8."""
    cpus = _available_cpus()
    return max(1, min(MAX_AUTO_THREADS, _physical_cores(cpus)))


def resolve_threads(value: int | str) -> int:
    """Resolve ``"auto"`` or a positive integer to concrete thread count."""
    parsed = parse_threads(value)
    if parsed == AUTO_THREADS:
        return auto_threads()
    return int(parsed)


__all__ = [
    "AUTO_THREADS",
    "MAX_AUTO_THREADS",
    "auto_threads",
    "parse_threads",
    "resolve_threads",
]
