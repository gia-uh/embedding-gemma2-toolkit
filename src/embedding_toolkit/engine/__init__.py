"""`embedding_toolkit.engine` — the one ONNX Runtime engine (CPU).

The engine owns what is common to every ONNX graph: opening
``onnxruntime.InferenceSession`` instances with ``CPUExecutionProvider`` and
exposing model files by role. It knows nothing about prompts, task prefixes,
media preprocessing or embedding semantics — those belong to the adapter.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from ..errors import AdapterError, AdapterNotAvailableError
from ..threads import AUTO_THREADS, resolve_threads


class OnnxEngine:
    """Lazy CPU ONNX sessions + model files for one downloaded variant."""

    def __init__(
        self,
        model_dir: str | Path,
        files: Mapping[str, str],
        *,
        threads: int | str = AUTO_THREADS,
        providers: tuple[str, ...] = ("CPUExecutionProvider",),
    ) -> None:
        self.model_dir = Path(model_dir)
        self.files = dict(files)
        self.threads = resolve_threads(threads)
        self.providers = tuple(providers)
        self._sessions: dict[str, Any] = {}

    # ------------------------------------------------------------------ files
    def path(self, role: str) -> Path:
        """The local path of the file declared for ``role``."""
        relative = self.files.get(role)
        if not relative:
            raise AdapterError(f"the variant does not declare a {role!r} file")
        path = self.model_dir / relative
        if not path.is_file():
            raise AdapterError(f"file for {role!r} is missing: {path}")
        return path

    def exists(self, role: str) -> bool:
        relative = self.files.get(role)
        return bool(relative) and (self.model_dir / relative).is_file()

    def read_json(self, role: str) -> dict[str, Any]:
        path = self.path(role)
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as error:
            raise AdapterError(
                f"cannot read JSON for {role!r} ({path}): {error}"
            ) from error

    # --------------------------------------------------------------- runtime
    def session(self, role: str) -> Any:
        """Open (once, lazily) the ONNX Runtime session for ``role``."""
        if role not in self._sessions:
            self._sessions[role] = open_session(
                self.path(role),
                self.threads,
                providers=self.providers,
            )
        return self._sessions[role]

    def input_names(self, role: str) -> tuple[str, ...]:
        return tuple(item.name for item in self.session(role).get_inputs())

    def output_names(self, role: str) -> tuple[str, ...]:
        return tuple(item.name for item in self.session(role).get_outputs())

    @property
    def loaded_roles(self) -> tuple[str, ...]:
        return tuple(sorted(self._sessions))

    def close(self) -> None:
        self._sessions.clear()


def open_session(
    path: str | Path,
    threads: int | str = AUTO_THREADS,
    *,
    providers: tuple[str, ...] = ("CPUExecutionProvider",),
) -> Any:
    """Open one ONNX Runtime session on CPU (lazy import)."""
    try:
        import onnxruntime as ort
    except ImportError as error:  # pragma: no cover - depends on environment
        raise AdapterNotAvailableError(
            'the ONNX engine needs onnxruntime: pip install "embedding-gemma2-toolkit[onnx]"'
        ) from error

    options = ort.SessionOptions()
    options.log_severity_level = 3
    options.intra_op_num_threads = resolve_threads(threads)
    options.inter_op_num_threads = 1
    options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    try:
        return ort.InferenceSession(
            str(path),
            sess_options=options,
            providers=list(providers) or ["CPUExecutionProvider"],
        )
    except Exception as error:  # noqa: BLE001 - wrap runtime failure with context
        raise AdapterError(f"failed to open ONNX session {path}: {error}") from error


__all__ = ["OnnxEngine", "open_session"]
