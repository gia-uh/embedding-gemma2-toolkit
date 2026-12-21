"""Optional OpenTelemetry tracing (no hard dependency)."""

from __future__ import annotations

import logging
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any

logger = logging.getLogger(__name__)


def configure_tracing(enabled: bool = False) -> Any | None:
    if not enabled:
        return None
    try:
        from opentelemetry import trace
    except ImportError:
        logger.warning(
            "tracing requested but opentelemetry-api is not installed; "
            "install embedding-gemma2-toolkit[tracing]"
        )
        return None
    return trace.get_tracer("embedding_toolkit")


@contextmanager
def tracing_span(
    tracer: Any | None, name: str, **attributes: Any
) -> Iterator[Any | None]:
    if tracer is None:
        yield None
        return
    with tracer.start_as_current_span(name, attributes=attributes) as span:
        yield span


__all__ = ["configure_tracing", "tracing_span"]
