#!/usr/bin/env python3
"""Measure CPU latency and parity vs a baseline variant on cached models.

Never downloads models or touches the network. See bench/README.md.
"""

from __future__ import annotations

import argparse
import json
import platform
import resource
import statistics
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np

# Allow running directly from a checkout without installation.
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from embedding_toolkit import EmbeddingModel, __version__  # noqa: E402
from embedding_toolkit.threads import parse_threads, resolve_threads  # noqa: E402


def _embed_probe(
    model: EmbeddingModel,
    probe: dict[str, Any],
    suite_dir: Path,
    media_root: Path | None,
):
    modality = probe.get("modality", "text")
    text = probe.get("text")
    task = probe.get("task")
    role = probe.get("role")
    title = probe.get("title")
    dimensions = probe.get("dimensions")
    if modality == "text":
        if task and task != "universal":
            return model.embed_text(
                text, task=task, role=role, title=title, dimensions=dimensions
            )
        return model.embed_text(text, dimensions=dimensions)
    if modality == "image":
        path = _resolve_media(probe["image"], suite_dir, media_root)
        if path is None:
            return None, f"missing media asset {probe['image']!r}"
        return model.embed_image(str(path), dimensions=dimensions)
    if modality == "audio":
        path = _resolve_media(probe["audio"], suite_dir, media_root)
        if path is None:
            return None, f"missing media asset {probe['audio']!r}"
        return model.embed_audio(str(path), dimensions=dimensions)
    if modality == "video":
        path = _resolve_media(probe["video"], suite_dir, media_root)
        if path is None:
            return None, f"missing media asset {probe['video']!r}"
        return model.embed_video(str(path), dimensions=dimensions)
    if modality == "mixed":
        path = (
            _resolve_media(probe["image"], suite_dir, media_root)
            if probe.get("image")
            else None
        )
        if probe.get("image") and path is None:
            return None, f"missing media asset {probe['image']!r}"
        return model.embed_mixed(
            text,
            title=title,
            task=task,
            role=role,
            images=[str(path)] if path else None,
            dimensions=dimensions,
        )
    raise ValueError(f"unsupported probe modality: {modality!r}")


def _resolve_media(value: str, suite_dir: Path, media_root: Path | None) -> Path | None:
    candidates = []
    path = Path(value).expanduser()
    if path.is_absolute():
        candidates.append(path)
    else:
        candidates.append(suite_dir / path)
        if media_root is not None:
            candidates.append(media_root / path)
        candidates.append(media_root / path.name if media_root is not None else path)
    for candidate in candidates:
        if candidate.is_file():
            return candidate.resolve()
    return None


def _p95(values: list[float]) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    index = min(len(ordered) - 1, int(round(0.95 * (len(ordered) - 1))))
    return float(ordered[index])


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--suite", default=str(ROOT / "bench" / "suites" / "embed_probes.jsonl")
    )
    parser.add_argument("--model", default="embeddinggemma-2")
    parser.add_argument("--variants", default="q8,q4-a8,q4")
    parser.add_argument(
        "--baseline",
        default="fp32",
        help="Variant used as fp32 reference for parity; empty to skip.",
    )
    parser.add_argument("--home", default=None)
    parser.add_argument(
        "--threads",
        type=parse_threads,
        default="auto",
        help="ONNX Runtime threads: auto (default) or a positive integer.",
    )
    parser.add_argument("--repeat", type=int, default=3)
    parser.add_argument("--media-root", default=None)
    parser.add_argument("--out", default=None)
    args = parser.parse_args(argv)

    suite_path = Path(args.suite).expanduser().resolve()
    probes = [
        json.loads(line)
        for line in suite_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    variants = [item.strip() for item in args.variants.split(",") if item.strip()]
    baseline = args.baseline.strip() if args.baseline else None
    media_root = (
        Path(args.media_root).expanduser().resolve() if args.media_root else None
    )

    models: dict[str, EmbeddingModel] = {}
    for variant in variants:
        model = EmbeddingModel(
            args.model, variant=variant, home=args.home, threads=args.threads
        )
        model.warmup()
        models[variant] = model
    baseline_model = None
    if baseline:
        baseline_model = EmbeddingModel(
            args.model, variant=baseline, home=args.home, threads=args.threads
        )
        baseline_model.warmup()

    report: dict[str, Any] = {
        "toolkit": __version__,
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "platform": platform.platform(),
        "processor": platform.processor(),
        "python": platform.python_version(),
        "model": args.model,
        "suite": str(suite_path),
        "threads": resolve_threads(args.threads),
        "repeat": args.repeat,
        "variants": {},
        "baseline": baseline,
    }

    for variant, model in models.items():
        latencies: dict[str, list[float]] = defaultdict(list)
        usage_tokens: dict[str, list[int]] = defaultdict(list)
        errors: list[dict[str, str]] = []
        vectors: dict[str, np.ndarray] = {}
        modalities: dict[str, str] = {}
        for probe in probes:
            probe_id = probe["id"]
            modality = probe.get("modality", "text")
            try:
                result = _embed_probe(model, probe, suite_path.parent, media_root)
                if isinstance(result, tuple):
                    result, reason = result
                    if result is None:
                        errors.append({"id": probe_id, "reason": reason})
                        continue
            except Exception as error:  # noqa: BLE001 - report probe failures
                errors.append(
                    {"id": probe_id, "reason": f"{type(error).__name__}: {error}"}
                )
                continue
            vectors[probe_id] = np.asarray(result.vector, dtype=np.float32)
            modalities[probe_id] = result.modality
            usage_tokens[result.modality].append(result.usage.total_tokens)
            # timed repetitions (first call already happened above; warm)
            timings = []
            for _ in range(max(1, args.repeat)):
                started = time.perf_counter()
                _embed_probe(model, probe, suite_path.parent, media_root)
                timings.append((time.perf_counter() - started) * 1000.0)
            latencies[modality].extend(timings)
        variant_report: dict[str, Any] = {
            "probes_ok": len(vectors),
            "errors": errors,
            "latency_ms": {
                modality: {
                    "p50": round(statistics.median(values), 3),
                    "p95": round(_p95(values), 3),
                    "mean": round(statistics.fmean(values), 3),
                    "samples": len(values),
                }
                for modality, values in sorted(latencies.items())
            },
            "mean_tokens": {
                modality: round(statistics.fmean(values), 1)
                for modality, values in sorted(usage_tokens.items())
                if values
            },
        }
        if baseline_model is not None and baseline != variant:
            cosines: list[float] = []
            for probe in probes:
                probe_id = probe["id"]
                if probe_id not in vectors:
                    continue
                try:
                    base_result = _embed_probe(
                        baseline_model, probe, suite_path.parent, media_root
                    )
                    if isinstance(base_result, tuple) and base_result[0] is None:
                        continue
                except Exception:  # noqa: BLE001
                    continue
                base_vector = np.asarray(base_result.vector, dtype=np.float32)
                if base_vector.shape != vectors[probe_id].shape:
                    continue
                cosines.append(float(np.dot(base_vector, vectors[probe_id])))
            if cosines:
                variant_report["parity_vs_" + baseline] = {
                    "probes": len(cosines),
                    "cosine_mean": round(float(np.mean(cosines)), 6),
                    "cosine_min": round(float(np.min(cosines)), 6),
                    "fraction_ge_0.99": round(
                        sum(value >= 0.99 for value in cosines) / len(cosines), 4
                    ),
                    "fraction_ge_0.97": round(
                        sum(value >= 0.97 for value in cosines) / len(cosines), 4
                    ),
                }
        report["variants"][variant] = variant_report

    report["peak_rss_mb"] = round(
        resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0, 1
    )
    text = json.dumps(report, indent=2, ensure_ascii=False) + "\n"
    if args.out:
        output_path = Path(args.out).expanduser()
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(text, encoding="utf-8")
        print(f"wrote {output_path}")
    else:
        print(text, end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
