#!/usr/bin/env python3
"""HTTP load generator for a running ``etk serve`` process."""

from __future__ import annotations

import argparse
import json
import statistics
import time
from concurrent.futures import ThreadPoolExecutor
from typing import Any

import httpx


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:8000")
    parser.add_argument("--model", default="embeddinggemma-2@q8")
    parser.add_argument("--requests", type=int, default=32)
    parser.add_argument("--concurrency", type=int, default=4)
    parser.add_argument("--text", default="consulta de prueba")
    parser.add_argument("--api-key", default=None)
    parser.add_argument(
        "--endpoint", choices=("embeddings", "embed"), default="embeddings"
    )
    parser.add_argument("--out", default=None)
    args = parser.parse_args(argv)

    headers = {"authorization": f"Bearer {args.api_key}"} if args.api_key else {}
    if args.endpoint == "embeddings":
        url = args.url.rstrip("/") + "/v1/embeddings"
        body: dict[str, Any] = {"model": args.model, "input": args.text}
    else:
        url = args.url.rstrip("/") + "/v1/embed"
        body = {"model": args.model, "text": args.text}

    client = httpx.Client(timeout=120.0, headers=headers)

    def one(_: int) -> dict[str, Any]:
        started = time.perf_counter()
        try:
            response = client.post(url, json=body)
            return {
                "status": response.status_code,
                "latency_ms": (time.perf_counter() - started) * 1000.0,
            }
        except Exception as error:  # noqa: BLE001
            return {
                "status": -1,
                "error": f"{type(error).__name__}: {error}",
                "latency_ms": (time.perf_counter() - started) * 1000.0,
            }

    # Warm up one request (not counted).
    one(-1)
    started = time.perf_counter()
    with ThreadPoolExecutor(max_workers=max(1, args.concurrency)) as pool:
        results = list(pool.map(one, range(args.requests)))
    elapsed = time.perf_counter() - started
    client.close()
    statuses: dict[str, int] = {}
    for item in results:
        key = str(item["status"])
        statuses[key] = statuses.get(key, 0) + 1
    latencies = sorted(item["latency_ms"] for item in results if item["status"] == 200)
    report = {
        "url": url,
        "requests": args.requests,
        "concurrency": args.concurrency,
        "elapsed_s": round(elapsed, 3),
        "throughput_rps": round(args.requests / elapsed, 3) if elapsed > 0 else 0.0,
        "statuses": statuses,
        "latency_ms": {
            "p50": round(statistics.median(latencies), 3) if latencies else None,
            "p95": round(
                latencies[
                    min(len(latencies) - 1, int(round(0.95 * (len(latencies) - 1))))
                ],
                3,
            )
            if latencies
            else None,
            "mean": round(statistics.fmean(latencies), 3) if latencies else None,
        },
    }
    text = json.dumps(report, indent=2) + "\n"
    if args.out:
        with open(args.out, "w", encoding="utf-8") as handle:
            handle.write(text)
        print(f"wrote {args.out}")
    else:
        print(text, end="")
    return 0 if all(item["status"] == 200 for item in results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
