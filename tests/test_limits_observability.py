from __future__ import annotations

import asyncio
import logging

from embedding_toolkit import ConcurrencyGate, RateLimiter
from embedding_toolkit.observability import (
    JsonLogFormatter,
    ensure_request_id,
    get_request_id,
    log_event,
    request_context,
)


def test_rate_limiter_token_bucket() -> None:
    limiter = RateLimiter(rate=2, window=10.0, burst=2)
    assert limiter.enabled is True
    assert limiter.allow("a", now=0.0) == (True, 0.0)
    assert limiter.allow("a", now=0.1)[0] is True
    allowed, retry = limiter.allow("a", now=0.2)
    assert allowed is False and retry > 0
    # Refill: 2 requests per 10s => 0.2 tokens/s; after 5s one token refills.
    assert limiter.allow("a", now=5.3)[0] is True
    assert limiter.allow("other", now=0.2)[0] is True
    assert RateLimiter(rate=0).allow("a") == (True, 0.0)
    assert RateLimiter(rate=0).enabled is False


def test_concurrency_gate() -> None:
    async def scenario() -> None:
        gate = ConcurrencyGate(max_concurrent=1)
        assert gate.enabled is True
        assert await gate.try_acquire() is True
        assert gate.active == 1
        assert await gate.try_acquire() is False
        await gate.release()
        assert gate.active == 0
        assert await gate.try_acquire() is True
        await gate.release()
        unlimited = ConcurrencyGate(max_concurrent=0)
        assert unlimited.enabled is False
        assert await unlimited.try_acquire() is True
        await unlimited.release()

    asyncio.run(scenario())


def test_request_context_and_json_logging(caplog) -> None:
    assert get_request_id() is None
    generated = ensure_request_id()
    assert len(generated) == 32
    with request_context("req-123") as rid:
        assert rid == "req-123"
        assert get_request_id() == "req-123"
        assert ensure_request_id() == "req-123"
        logger = logging.getLogger("embedding_toolkit.test")
        with caplog.at_level(logging.INFO, logger="embedding_toolkit.test"):
            log_event(logger, "embed.start", count=3)
        assert "embed.start" in caplog.text
        record = caplog.records[-1]
        assert '"event": "embed.start"' in record.getMessage()
        assert '"count": 3' in record.getMessage()
    assert get_request_id() is None
    formatter = JsonLogFormatter()
    record = logging.LogRecord(
        "x", logging.INFO, __file__, 1, '{"event":"x"}', (), None
    )
    rendered = formatter.format(record)
    assert '"event": "x"' in rendered
