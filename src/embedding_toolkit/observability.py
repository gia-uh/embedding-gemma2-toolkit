"""`embedding_toolkit.observability` — request correlation and structured events.

The library emits events; it never configures handlers. Events deliberately do
not include input text, media bytes or vectors: only counts, model identity,
timings, token counts and error codes.
"""

from __future__ import annotations

import json
import logging
import sys
import uuid
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from typing import Any

_request_id: ContextVar[str | None] = ContextVar(
    "embedding_toolkit_request_id", default=None
)


class JsonLogFormatter(logging.Formatter):
    """Render each record as one JSON object."""

    def format(self, record: logging.LogRecord) -> str:
        payload: dict[str, Any] = {
            "ts": self.formatTime(record, "%Y-%m-%dT%H:%M:%S%z"),
            "level": record.levelname,
            "logger": record.name,
        }
        message = record.getMessage()
        try:
            parsed = json.loads(message)
        except (TypeError, ValueError):
            parsed = None
        if isinstance(parsed, dict):
            payload.update(parsed)
        else:
            payload["message"] = message
        if record.exc_info:
            payload["exception"] = self.formatException(record.exc_info)
        return json.dumps(payload, default=str, ensure_ascii=False, sort_keys=True)


def new_request_id() -> str:
    return uuid.uuid4().hex


def get_request_id() -> str | None:
    return _request_id.get()


def ensure_request_id(request_id: str | None = None) -> str:
    if request_id:
        return str(request_id)
    current = get_request_id()
    return current if current else new_request_id()


@contextmanager
def request_context(request_id: str | None = None) -> Iterator[str]:
    value = ensure_request_id(request_id)
    token = _request_id.set(value)
    try:
        yield value
    finally:
        _request_id.reset(token)


def log_event(
    logger: logging.Logger,
    event: str,
    *,
    level: int = logging.INFO,
    **fields: Any,
) -> None:
    if not logger.isEnabledFor(level):
        return
    payload: dict[str, Any] = {"event": event, "request_id": get_request_id()}
    payload.update({key: value for key, value in fields.items() if value is not None})
    logger.log(
        level,
        "%s",
        json.dumps(payload, default=str, sort_keys=True, ensure_ascii=False),
    )


def configure_logging(
    level: str | int = "INFO",
    log_format: str = "text",
    *,
    logger_name: str = "embedding_toolkit",
) -> logging.Logger:
    logger = logging.getLogger(logger_name)
    logger.setLevel(level)
    formatter = (
        JsonLogFormatter()
        if log_format == "json"
        else logging.Formatter("%(asctime)s %(levelname)s %(name)s %(message)s")
    )
    handler = next(
        (
            candidate
            for candidate in logger.handlers
            if getattr(candidate, "_etk_handler", False)
        ),
        None,
    )
    if handler is None:
        handler = logging.StreamHandler(sys.stderr)
        handler._etk_handler = True  # type: ignore[attr-defined]
        logger.addHandler(handler)
    handler.setFormatter(formatter)
    logger.propagate = False
    return logger


__all__ = [
    "JsonLogFormatter",
    "configure_logging",
    "ensure_request_id",
    "get_request_id",
    "log_event",
    "new_request_id",
    "request_context",
]
