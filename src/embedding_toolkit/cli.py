"""Command-line interface: ``etk models|embed|classify|export|search|views|serve|config|doctor``.

Exit codes: ``0`` success, ``1`` runtime/model failure, ``2`` usage/invalid
input, ``3`` verification failure.
"""

from __future__ import annotations

import argparse
import json
import sys
import traceback
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import yaml

from . import __version__, catalog
from .adapters import ADAPTERS
from .config import save_config
from .embedding_model import EmbeddingModel
from .errors import (
    EmbeddingToolkitError,
    InvalidRequestError,
    ModelNotFoundError,
    VerificationError,
)
from .exporter import ExportConfig, export_corpus
from .formats import load_export
from .models import ModelEntry, ModelStore
from .observability import configure_logging
from .retrieval import EmbeddingIndex
from .threads import AUTO_THREADS, parse_threads
from .views import ViewStore

PROG = "etk"
EXIT_OK = 0
EXIT_RUNTIME = 1
EXIT_USAGE = 2
EXIT_VERIFICATION = 3


# --------------------------------------------------------------------- parser
def _add_json(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--json",
        action="store_true",
        dest="as_json",
        default=argparse.SUPPRESS,
        help="Print machine-readable JSON.",
    )


def _with_examples(
    parser: argparse.ArgumentParser, *examples: str
) -> argparse.ArgumentParser:
    parser.formatter_class = argparse.RawDescriptionHelpFormatter
    parser.epilog = "examples:\n" + "\n".join(f"  {example}" for example in examples)
    return parser


def _threads_arg(value: str) -> int | str:
    try:
        return parse_threads(value)
    except ValueError as error:
        raise argparse.ArgumentTypeError(str(error)) from error


def _add_model_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--model",
        help="Catalog id, alias id@variant, cached variant or local path (default: model in use).",
    )
    parser.add_argument(
        "--variant", metavar="NAME", help="q8 (default), q4-a8, q4 or fp32."
    )
    parser.add_argument(
        "--threads",
        type=_threads_arg,
        default=AUTO_THREADS,
        metavar="N|auto",
        help="ONNX Runtime threads: auto (default) or a positive integer.",
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog=PROG,
        description=(
            "embedding-toolkit: local EmbeddingGemma 2 embeddings on ONNX Runtime CPU. "
            "Universal raw embeddings by default; task prefixes opt-in."
        ),
    )
    parser.add_argument(
        "--version", action="version", version=f"%(prog)s {__version__}"
    )
    parser.add_argument(
        "--home",
        metavar="DIR",
        help="Toolkit home (models cache + config). Default: ~/.local/share/embedding-toolkit.",
    )
    verbosity = parser.add_mutually_exclusive_group()
    verbosity.add_argument(
        "-q", "--quiet", action="store_true", help="Suppress informational output."
    )
    verbosity.add_argument(
        "-v", "--verbose", action="store_true", help="Show debug logs and tracebacks."
    )
    parser.add_argument(
        "--log-level",
        dest="cli_log_level",
        choices=("DEBUG", "INFO", "WARNING", "ERROR"),
        help="Toolkit log level (default WARNING; --verbose raises it to DEBUG).",
    )
    parser.add_argument(
        "--log-format",
        dest="cli_log_format",
        choices=("text", "json"),
        default="text",
        help="Log format for CLI diagnostics (default text).",
    )
    parser.add_argument("--no-color", action="store_true", help="Accepted for scripts.")
    sub = parser.add_subparsers(dest="command", required=True)
    _with_examples(
        parser,
        "etk models list --json",
        "etk models variants embeddinggemma-2",
        'etk embed --text "¿Qué causa las auroras?" --json',
        'etk embed --text "query" --task search --role query --variant q8 --json',
        "etk serve --model embeddinggemma-2 --variant q8 --warmup",
        "etk export --input ./corpus --output idx.jsonl --task search",
    )

    # ----------------------------------------------------------------- models
    models = _with_examples(
        sub.add_parser("models", help="Model cache and model catalog."),
        "etk models list",
        "etk models variants embeddinggemma-2",
    )
    _add_json(models)
    models_sub = models.add_subparsers(dest="models_command", required=True)
    models_list = _with_examples(
        models_sub.add_parser(
            "list", help="Catalog variants, default and cache state."
        ),
        "etk models list --json",
        "etk models list --quant",
    )
    _add_json(models_list)
    models_list.add_argument("--quant", action="store_true", dest="show_quant")
    models_list.add_argument("--license", action="store_true", dest="show_license")
    models_list.add_argument("--adapter", action="store_true", dest="show_adapter")

    models_variants = _with_examples(
        models_sub.add_parser(
            "variants", help="Every variant, with size, role and files."
        ),
        "etk models variants embeddinggemma-2 --json",
    )
    models_variants.add_argument("model")
    _add_json(models_variants)

    models_download = _with_examples(
        models_sub.add_parser(
            "download", help="Download one variant (the only network command)."
        ),
        "etk models download embeddinggemma-2 --variant q4-a8",
        "etk models download embeddinggemma-2 --dry-run",
    )
    models_download.add_argument("model")
    models_download.add_argument("--variant", metavar="NAME")
    models_download.add_argument("--revision")
    models_download.add_argument("--force", action="store_true")
    models_download.add_argument("--dry-run", action="store_true")
    _add_json(models_download)

    models_use = _with_examples(
        models_sub.add_parser("use", help="Set the model and optional variant in use."),
        "etk models use embeddinggemma-2 --variant q8",
    )
    models_use.add_argument("model")
    models_use.add_argument("--variant", metavar="NAME")
    _add_json(models_use)

    models_current = _with_examples(
        models_sub.add_parser("current", help="Show the model in use."),
        "etk models current --json",
    )
    _add_json(models_current)

    models_delete = _with_examples(
        models_sub.add_parser("delete", help="Delete cached variant(s)."),
        "etk models delete embeddinggemma-2 --variant q4",
        "etk models delete embeddinggemma-2 --all-variants --yes",
    )
    models_delete.add_argument("model")
    models_delete.add_argument("--variant", metavar="NAME")
    models_delete.add_argument("--all-variants", action="store_true")
    models_delete.add_argument("--yes", action="store_true")
    _add_json(models_delete)

    models_verify = _with_examples(
        models_sub.add_parser("verify", help="Check files, SHA256 and ONNX sessions."),
        "etk models verify embeddinggemma-2 --variant q8",
        "etk models verify --all --json",
    )
    models_verify.add_argument("model", nargs="?")
    models_verify.add_argument("--variant", metavar="NAME")
    models_verify.add_argument("--all", action="store_true", dest="verify_all")
    _add_json(models_verify)

    models_import = _with_examples(
        models_sub.add_parser(
            "import", help="Copy a local model directory into the cache."
        ),
        "etk models import ./my-model --name my-model --adapter embeddinggemma2 "
        "--files text=onnx/model_quantized.onnx --files tokenizer=tokenizer.json",
    )
    models_import.add_argument("path")
    models_import.add_argument("--name")
    models_import.add_argument("--adapter")
    models_import.add_argument(
        "--files", action="append", default=[], metavar="ROLE=PATH"
    )
    _add_json(models_import)

    # ------------------------------------------------------------------ embed
    embed = _with_examples(
        sub.add_parser("embed", help="Embed text, images, audio, video or a mixture."),
        'etk embed --text "hola" --json',
        'etk embed --text "consulta" --task search --role query --dimensions 256 --json',
        'etk embed --text "query" --title doc --task search --role document --json',
        "etk embed --image foto.jpg --json",
        'etk embed --text "post <|image|>" --image foto.jpg --json',
        "etk embed --input-jsonl in.jsonl --output-jsonl out.jsonl --batch-size 16",
    )
    _add_model_args(embed)
    embed_input = embed.add_mutually_exclusive_group()
    embed_input.add_argument("-t", "--text", help="Text to embed.")
    embed_input.add_argument(
        "--text-file", help="Read text from a file ('-' for stdin)."
    )
    embed_input.add_argument(
        "--input-jsonl", metavar="FILE", help="Batch: one JSON object/string per line."
    )
    embed.add_argument("--title", help="Document title for document task formats.")
    embed.add_argument(
        "--image", action="append", default=[], help="Image path (repeatable)."
    )
    embed.add_argument(
        "--audio", action="append", default=[], help="Audio path (repeatable)."
    )
    embed.add_argument(
        "--video", action="append", default=[], help="Video path (repeatable)."
    )
    embed.add_argument(
        "--task",
        help="universal (default), search, qa, fact_check, code, classification, clustering, similarity.",
    )
    embed.add_argument("--role", help="query or document for asymmetric tasks.")
    embed.add_argument(
        "--dimensions", type=int, help="MRL dimensions: 768 (default), 512, 256, 128."
    )
    embed.add_argument(
        "--strict",
        action="store_true",
        help="Fail instead of returning truncated embeddings.",
    )
    embed.add_argument(
        "--output-jsonl", metavar="FILE", help="Batch output ('-' for stdout)."
    )
    embed.add_argument(
        "--batch-size",
        type=int,
        default=32,
        help="Accepted for parity (sequential engine).",
    )
    embed.add_argument("--pretty", action="store_true", help="Indent JSON output.")
    _add_json(embed)

    # --------------------------------------------------------------- classify
    classify = _with_examples(
        sub.add_parser(
            "classify",
            help="Zero-shot classification by cosine similarity (not calibrated).",
        ),
        'etk classify --text "Se me cobró dos veces" --labels facturación,soporte --json',
    )
    _add_model_args(classify)
    cls_input = classify.add_mutually_exclusive_group(required=True)
    cls_input.add_argument("-t", "--text")
    cls_input.add_argument("--text-file")
    cls_input.add_argument("--image", help="Image file to classify instead of text.")
    classify.add_argument("--labels", help="Comma-separated labels: a,b,c")
    classify.add_argument(
        "--labels-file", help="JSON/YAML mapping {label: description} or list."
    )
    classify.add_argument("--dimensions", type=int)
    classify.add_argument("--threshold", type=float, default=None)
    classify.add_argument("--top-k", type=int, default=3)
    _add_json(classify)

    # ----------------------------------------------------------------- export
    export = _with_examples(
        sub.add_parser(
            "export", help="Export a corpus directory to a versioned embedding file."
        ),
        "etk export --input ./docs --output index.jsonl --task search",
        "etk export --input ./docs --output index.jsonl --task universal --no-incremental",
    )
    _add_model_args(export)
    export.add_argument("--input", required=True, help="Corpus directory.")
    export.add_argument("--output", required=True, help="Output .jsonl or .pkl.")
    export.add_argument(
        "--task",
        default="universal",
        help="Task recipe for the export (default universal).",
    )
    export.add_argument(
        "--role", help="Only 'document' is valid for asymmetric exports."
    )
    export.add_argument("--dimensions", type=int, default=768)
    export.add_argument("--chunk-size", type=int, default=512)
    export.add_argument("--chunk-overlap", type=int, default=64)
    export.add_argument("--audio-segment-seconds", type=float, default=60.0)
    export.add_argument("--video-fps", type=float, default=1.0)
    export.add_argument("--video-clip-frames", type=int, default=32)
    export.add_argument("--modalities", default="text,image,audio,video")
    export.add_argument("--no-incremental", action="store_true")
    _add_json(export)

    # ----------------------------------------------------------------- search
    search = _with_examples(
        sub.add_parser("search", help="Search a versioned export with a text query."),
        'etk search --index index.jsonl --query "auroras" --top-k 5 --json',
    )
    _add_model_args(search)
    search.add_argument("--index", required=True)
    search.add_argument("--query", required=True)
    search.add_argument("--top-k", type=int, default=10)
    search.add_argument("--modality", choices=("text", "image", "audio", "video"))
    search.add_argument("--drop", type=float, default=None)
    _add_json(search)

    # ------------------------------------------------------------------ views
    views = sub.add_parser(
        "views", help="Hybrid views: universal + isolated task-optimized collections."
    )
    _add_json(views)
    views_sub = views.add_subparsers(dest="views_command", required=True)
    views_list = views_sub.add_parser(
        "list", help="List source count and view manifests."
    )
    _add_model_args(views_list)
    views_list.add_argument("--root", required=True)
    _add_json(views_list)
    views_ingest = views_sub.add_parser(
        "ingest", help="Add/replace a source in a view store."
    )
    _add_model_args(views_ingest)
    views_ingest.add_argument("--root", required=True)
    views_ingest.add_argument("--id", required=True, dest="source_id")
    views_ingest.add_argument("--text")
    views_ingest.add_argument("--text-file")
    views_ingest.add_argument("--title")
    views_ingest.add_argument("--image", action="append", default=[])
    views_ingest.add_argument("--audio", action="append", default=[])
    views_ingest.add_argument("--video", action="append", default=[])
    views_ingest.add_argument("--metadata", help="JSON object with metadata.")
    _add_json(views_ingest)
    views_add = views_sub.add_parser(
        "add-view", help="Derive a new optimized view from stored sources."
    )
    _add_model_args(views_add)
    views_add.add_argument("--root", required=True)
    views_add.add_argument("name")
    views_add.add_argument("--task", required=True)
    views_add.add_argument("--role")
    views_add.add_argument("--dimensions", type=int)
    _add_json(views_add)
    views_query = views_sub.add_parser("query", help="Query one view only.")
    _add_model_args(views_query)
    views_query.add_argument("--root", required=True)
    views_query.add_argument("view")
    views_query.add_argument("--text")
    views_query.add_argument("--image")
    views_query.add_argument("--top-k", type=int, default=10)
    _add_json(views_query)
    views_delete = views_sub.add_parser(
        "delete", help="Delete a source from all views."
    )
    _add_model_args(views_delete)
    views_delete.add_argument("--root", required=True)
    views_delete.add_argument("--id", required=True, dest="source_id")
    _add_json(views_delete)

    # ------------------------------------------------------------------ serve
    serve = _with_examples(
        sub.add_parser("serve", help="Run the REST server (needs the [server] extra)."),
        "etk serve --model embeddinggemma-2 --variant q8 --warmup",
        "etk serve --model embeddinggemma-2 --api-key secret --max-concurrent 4 --rate-limit 120",
    )
    _add_model_args(serve)
    serve.add_argument("--host", default="127.0.0.1")
    serve.add_argument("--port", type=int, default=8000)
    serve.add_argument("--workers", type=int, default=1)
    serve.add_argument("--reload", action="store_true")
    serve.add_argument("--api-key")
    serve.add_argument("--cors-origin", action="append", default=[])
    serve.add_argument("--max-body-mb", type=float, default=16.0)
    serve.add_argument("--timeout", type=float, default=120.0)
    serve.add_argument("--max-models", type=int, default=2)
    serve.add_argument("--max-concurrent", type=int, default=4)
    serve.add_argument("--rate-limit", type=int, default=0)
    serve.add_argument("--rate-window", type=float, default=60.0)
    serve.add_argument("--rate-burst", type=int)
    serve.add_argument("--no-metrics", action="store_true")
    serve.add_argument("--tracing", action="store_true")
    serve.add_argument("--warmup", action="store_true")
    serve.add_argument(
        "--default-task",
        default="similarity",
        help="Symmetric default task for /v1/embeddings.",
    )
    serve.add_argument(
        "--native-default-task", default="universal", help="Default task for /v1/embed."
    )
    serve.add_argument("--log-level", default=argparse.SUPPRESS)
    serve.add_argument(
        "--log-format", choices=("text", "json"), default=argparse.SUPPRESS
    )
    _add_json(serve)

    # ----------------------------------------------------------------- config
    config = _with_examples(
        sub.add_parser("config", help="Read and write toolkit configuration."),
        "etk config list --json",
        "etk config set threads 8",
    )
    config_sub = config.add_subparsers(dest="config_command", required=True)
    config_list = config_sub.add_parser("list", help="Show all configuration values.")
    _add_json(config_list)
    config_get = config_sub.add_parser("get", help="Show one configuration value.")
    config_get.add_argument("key")
    _add_json(config_get)
    config_set = config_sub.add_parser("set", help="Set one configuration value.")
    config_set.add_argument("key")
    config_set.add_argument("value")
    _add_json(config_set)

    # ------------------------------------------------------------------- misc
    doctor = _with_examples(
        sub.add_parser("doctor", help="Environment and cache diagnostics."),
        "etk doctor --json",
    )
    _add_json(doctor)
    version = sub.add_parser("version", help="Print the toolkit version.")
    _add_json(version)
    completion = sub.add_parser(
        "completion", help="Print shell completion for bash/zsh/fish."
    )
    completion.add_argument("shell", choices=("bash", "zsh", "fish"))
    return parser


# --------------------------------------------------------------------- helpers
def _as_json(args: argparse.Namespace) -> bool:
    return bool(getattr(args, "as_json", False))


def _json_out(payload: Any, *, pretty: bool = False) -> None:
    print(
        json.dumps(
            payload,
            indent=2 if pretty else None,
            ensure_ascii=False,
            default=_json_default,
        )
    )


def _json_default(value: Any) -> Any:
    if hasattr(value, "tolist"):
        return value.tolist()
    return str(value)


def _info(args: argparse.Namespace, message: str) -> None:
    if getattr(args, "quiet", False):
        return
    print(message, file=sys.stderr if _as_json(args) else sys.stdout)


def _configure_cli_logging(args: argparse.Namespace) -> None:
    if not (
        args.verbose
        or args.quiet
        or args.cli_log_level
        or args.cli_log_format != "text"
    ):
        return
    level = (
        "DEBUG"
        if args.verbose
        else "ERROR"
        if args.quiet
        else args.cli_log_level or "WARNING"
    )
    configure_logging(level, args.cli_log_format)


def _read_text(source: str | None, *, flag: str) -> str:
    if source is None:
        raise InvalidRequestError("provide --text or --text-file")
    if source == "-":
        return sys.stdin.read()
    path = Path(source).expanduser()
    if not path.is_file():
        raise InvalidRequestError(f"{flag} file not found: {path}")
    return path.read_text(encoding="utf-8")


def _build_model(args: argparse.Namespace) -> EmbeddingModel:
    return EmbeddingModel(
        getattr(args, "model", None),
        variant=getattr(args, "variant", None),
        home=args.home,
        threads=getattr(args, "threads", AUTO_THREADS),
        strict=bool(getattr(args, "strict", False)),
    )


def _print_table(headers: Sequence[str], rows: Sequence[Sequence[Any]]) -> None:
    text_rows = [[str(cell) for cell in row] for row in rows]
    if sys.stdout.isatty():
        widths = [len(header) for header in headers]
        for row in text_rows:
            for index, cell in enumerate(row):
                widths[index] = max(widths[index], len(cell))
        print(
            "  ".join(
                header.ljust(widths[index]) for index, header in enumerate(headers)
            )
        )
        for row in text_rows:
            print(
                "  ".join(cell.ljust(widths[index]) for index, cell in enumerate(row))
            )
    else:
        print("\t".join(headers))
        for row in text_rows:
            print("\t".join(row))


def _human_bytes(size: int) -> str:
    value = float(size)
    for unit in ("B", "KB", "MB", "GB"):
        if abs(value) < 1000.0 or unit == "GB":
            return f"{value:.1f} {unit}" if unit != "B" else f"{int(value)} B"
        value /= 1000.0
    return f"{value:.1f} GB"


def _entry_payload(entry: ModelEntry) -> dict[str, Any]:
    return {
        "identifier": entry.identifier,
        "variant": entry.variant,
        "path": str(entry.path),
        "repo": entry.repo,
        "origin": entry.origin,
        "source": entry.source,
        "created_at": entry.created_at,
        "size_bytes": entry.size_bytes,
        "adapter": entry.adapter,
        "files": dict(entry.files),
        "extra_files": list(entry.extra_files),
        "sha256": dict(entry.sha256),
        "extra_sha256": dict(entry.extra_sha256),
        "revision": entry.revision,
    }


def _variant_payload(
    variant: catalog.Variant, cached: set[tuple[str, str]], model_id: str
) -> dict[str, Any]:
    return {
        "name": variant.name,
        "alias": f"{model_id}@{variant.name}",
        "quant": variant.quant,
        "size_mb": variant.size_mb,
        "role": variant.role,
        "repo": variant.repo,
        "revision": variant.revision,
        "files": dict(variant.files),
        "extra_files": list(variant.extra_files),
        "notes": variant.notes,
        "verified_at": variant.verified_at,
        "latency_ms_p50": variant.latency_ms_p50,
        "parity": dict(variant.parity) if variant.parity else None,
        "sha256": dict(variant.sha256),
        "extra_sha256": dict(variant.extra_sha256),
        "cached": (model_id, variant.name) in cached,
    }


def _parse_files(items: Sequence[str]) -> dict[str, str]:
    files: dict[str, str] = {}
    for item in items:
        role, separator, path = item.partition("=")
        if not separator or not role.strip() or not path.strip():
            raise InvalidRequestError(f"--files needs ROLE=PATH, got {item!r}")
        files[role.strip()] = path.strip()
    return files


# --------------------------------------------------------------------- models
def _cmd_models(args: argparse.Namespace) -> int:
    store = ModelStore(home=args.home)
    command = args.models_command
    entries = store.entries()
    cached = {(entry.identifier, entry.variant) for entry in entries}

    if command == "list":
        payload: list[dict[str, Any]] = []
        rows = []
        for model in catalog.CATALOG:
            info = model.info.to_dict()
            info["cached_variants"] = [
                variant.name
                for variant in model.variants
                if (model.id, variant.name) in cached
            ]
            info["current"] = model.id == store.current()
            info["current_variant"] = (
                store.current_variant() if info["current"] else None
            )
            info["variants"] = [
                _variant_payload(variant, cached, model.id)
                for variant in model.variants
            ]
            payload.append(info)
            default = model.default_variant.name if model.default_variant else "-"
            rows.append(
                [
                    model.id,
                    default,
                    ", ".join(info["cached_variants"]) or "-",
                    "yes" if info["current"] else "",
                    model.license,
                    model.adapter,
                ]
            )
        if _as_json(args):
            _json_out(
                {
                    "models": payload,
                    "cached": [_entry_payload(entry) for entry in entries],
                }
            )
        else:
            _print_table(
                ["model", "default", "cached", "current", "license", "adapter"], rows
            )
            for entry in entries:
                print(
                    f"cached: {entry.identifier}@{entry.variant} ({_human_bytes(entry.size_bytes)})"
                )
        return EXIT_OK

    if command == "variants":
        model = catalog.get(args.model)
        if model is None:
            raise ModelNotFoundError(f"{args.model!r} is not a catalog model")
        payload = [
            _variant_payload(variant, cached, model.id) for variant in model.variants
        ]
        if _as_json(args):
            _json_out({"model": model.id, "variants": payload})
        else:
            rows = [
                [
                    item["name"] + (" *" if item["role"] == "default" else ""),
                    item["role"],
                    f"{item['size_mb']:.1f} MB",
                    "cached" if item["cached"] else "",
                    item["quant"],
                ]
                for item in payload
            ]
            _print_table(["variant", "role", "weights", "cache", "quant"], rows)
        return EXIT_OK

    if command == "download":
        if "@" in args.model and args.variant is None:
            base, alias = catalog.parse_alias(args.model)
            requested_model, requested_variant = base, alias
        else:
            requested_model, requested_variant = args.model, args.variant
        model = catalog.get(requested_model)
        if model is None:
            raise ModelNotFoundError(f"{requested_model!r} is not a catalog model")
        chosen = catalog.select_variant(model, requested_variant)
        companion_mb = 32.2
        plan = {
            "model": model.id,
            "variant": chosen.name,
            "quant": chosen.quant,
            "repo": chosen.repo,
            "revision": args.revision or chosen.revision,
            "weights_mb": chosen.size_mb,
            "total_download_mb": round(chosen.size_mb + companion_mb, 1),
            "files": dict(chosen.files),
            "extra_files": list(chosen.extra_files),
            "dry_run": bool(args.dry_run),
        }
        if args.dry_run:
            if _as_json(args):
                _json_out(plan)
            else:
                print(
                    f"would download {model.id}@{chosen.name} from {chosen.repo}@{plan['revision']}"
                )
                print(
                    f"  weights: {chosen.size_mb:.1f} MB + companions ~{companion_mb:.1f} MB"
                )
                for relative in list(chosen.files.values()) + list(chosen.extra_files):
                    print(f"  {relative}")
            return EXIT_OK
        entry = store.download(
            requested_model, chosen.name, revision=args.revision, force=args.force
        )
        payload = _entry_payload(entry)
        if _as_json(args):
            _json_out(payload)
        else:
            print(
                f"downloaded {entry.identifier}@{entry.variant} into {entry.path} ({_human_bytes(entry.size_bytes)})"
            )
        return EXIT_OK

    if command == "use":
        store.use(args.model, args.variant)
        payload = {
            "current": store.current(),
            "current_variant": store.current_variant(),
        }
        if _as_json(args):
            _json_out(payload)
        else:
            variant = (
                f"@{payload['current_variant']}" if payload["current_variant"] else ""
            )
            print(f"model in use: {payload['current']}{variant}")
        return EXIT_OK

    if command == "current":
        payload = {
            "current": store.current(),
            "current_variant": store.current_variant(),
        }
        if _as_json(args):
            _json_out(payload)
        else:
            print(
                payload["current"]
                + (
                    f"@{payload['current_variant']}"
                    if payload["current_variant"]
                    else ""
                )
                if payload["current"]
                else "(none)"
            )
        return EXIT_OK

    if command == "delete":
        targets = [
            entry
            for entry in entries
            if entry.identifier == args.model
            and (
                args.all_variants
                or args.variant is None
                or entry.variant == args.variant
            )
        ]
        if not targets:
            raise ModelNotFoundError(f"no cached variant matches {args.model!r}")
        if args.all_variants and len(targets) > 1 and not args.yes:
            if not sys.stdin.isatty():
                raise InvalidRequestError(
                    "refusing to delete all variants without --yes"
                )
            answer = input(
                f"Delete {len(targets)} cached variants of {args.model}? [y/N] "
            )
            if answer.strip().lower() not in ("y", "yes"):
                _info(args, "cancelled")
                return EXIT_OK
        deleted = []
        for entry in targets:
            store.delete(entry.identifier, entry.variant)
            deleted.append(f"{entry.identifier}@{entry.variant}")
        payload = {"deleted": deleted}
        if _as_json(args):
            _json_out(payload)
        else:
            print("deleted: " + ", ".join(deleted))
        return EXIT_OK

    if command == "verify":
        if args.verify_all:
            target_entries = entries
            if not target_entries:
                raise ModelNotFoundError("no cached models to verify")
        else:
            model_name = args.model
            variant = args.variant
            if model_name is None:
                raise InvalidRequestError("provide a model id or --all")
            if "@" in model_name and variant is None:
                model_name, variant = catalog.parse_alias(model_name)
            entry = store.get(model_name, variant)
            if entry is None:
                raise ModelNotFoundError(f"{model_name!r} is not in the toolkit cache")
            target_entries = [entry]
        reports = [
            store.verify(entry.identifier, entry.variant) for entry in target_entries
        ]
        ok = all(report.get("ok") for report in reports)
        payload = {"ok": ok, "reports": reports}
        if _as_json(args):
            _json_out(payload)
        else:
            for report in reports:
                state = "ok" if report.get("ok") else "FAILED"
                print(f"{report['identifier']}@{report['variant']}: {state}")
                if report.get("missing"):
                    print("  missing: " + ", ".join(report["missing"]))
                for role, session in (report.get("sessions") or {}).items():
                    print(f"  session {role}: {session}")
        if not ok:
            raise VerificationError("one or more cached variants failed verification")
        return EXIT_OK

    if command == "import":
        files = _parse_files(args.files)
        entry = store.import_model(
            args.path, name=args.name, adapter=args.adapter, files=files or None
        )
        payload = _entry_payload(entry)
        if _as_json(args):
            _json_out(payload)
        else:
            print(f"imported {entry.identifier}@{entry.variant} into {entry.path}")
        return EXIT_OK

    raise InvalidRequestError(f"unknown models command: {command}")  # pragma: no cover


# ---------------------------------------------------------------------- embed
def _resolve_single_input(args: argparse.Namespace) -> dict[str, Any]:
    text = args.text
    if args.text_file is not None:
        text = _read_text(args.text_file, flag="--text-file")
    return {
        "text": text,
        "title": args.title,
        "images": list(args.image or []) or None,
        "audio": list(args.audio or []) or None,
        "video": list(args.video or []) or None,
        "task": args.task,
        "role": args.role,
        "dimensions": args.dimensions,
    }


def _normalize_cli_record(
    record: Mapping[str, Any], args: argparse.Namespace
) -> dict[str, Any]:
    data = dict(record)
    if "image" in data and "images" not in data:
        data["images"] = data.pop("image")
    if "videos" in data and "video" not in data:
        data["video"] = data.pop("videos")
    if args.task is not None and "task" not in data:
        data["task"] = args.task
    if args.role is not None and "role" not in data:
        data["role"] = args.role
    if args.dimensions is not None and "dimensions" not in data:
        data["dimensions"] = args.dimensions
    if args.title is not None and "title" not in data:
        data["title"] = args.title
    return data


def _result_for_cli(model: EmbeddingModel, args: argparse.Namespace) -> Any:
    payload = _resolve_single_input(args)
    has_media = bool(payload["images"] or payload["audio"] or payload["video"])
    if payload["text"] is None and not has_media:
        raise InvalidRequestError(
            "provide --text/--text-file or at least one media file"
        )
    if has_media:
        return model.embed_mixed(
            payload["text"],
            images=payload["images"],
            audio=payload["audio"],
            video=payload["video"],
            title=payload["title"],
            task=payload["task"],
            role=payload["role"],
            dimensions=payload["dimensions"],
        )
    return model.embed_text(
        payload["text"],
        title=payload["title"],
        task=payload["task"],
        role=payload["role"],
        dimensions=payload["dimensions"],
    )


def _batch_embed(model: EmbeddingModel, args: argparse.Namespace) -> int:
    source = args.input_jsonl
    if source == "-":
        lines = sys.stdin
        close_input = False
    else:
        path = Path(source).expanduser()
        if not path.is_file():
            raise InvalidRequestError(f"--input-jsonl file not found: {path}")
        lines = path.open("r", encoding="utf-8")
        close_input = True
    output = args.output_jsonl or "-"
    out_handle = sys.stdout
    close_output = False
    if output != "-":
        out_path = Path(output).expanduser()
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_handle = out_path.open("w", encoding="utf-8")
        close_output = True
    count = 0
    try:
        for line_number, line in enumerate(lines, start=1):
            if not line.strip():
                continue
            try:
                raw = json.loads(line)
            except json.JSONDecodeError as error:
                raise InvalidRequestError(
                    f"{source}:{line_number}: invalid JSON: {error}"
                ) from error
            if isinstance(raw, str):
                result = model.embed_text(
                    raw,
                    task=args.task,
                    role=args.role,
                    title=args.title,
                    dimensions=args.dimensions,
                )
            elif isinstance(raw, Mapping):
                data = _normalize_cli_record(raw, args)
                result = model.embed(data)
            else:
                raise InvalidRequestError(
                    f"{source}:{line_number}: expected a string or object"
                )
            out_handle.write(
                json.dumps(result.to_dict(), ensure_ascii=False, default=_json_default)
                + "\n"
            )
            count += 1
    finally:
        if close_input:
            lines.close()
        if close_output:
            out_handle.close()
    if output != "-":
        _info(args, f"embedded {count} item(s) -> {output}")
    return EXIT_OK


def _cmd_embed(args: argparse.Namespace) -> int:
    model = _build_model(args)
    if args.input_jsonl:
        return _batch_embed(model, args)
    result = _result_for_cli(model, args)
    payload = result.to_dict()
    if _as_json(args):
        _json_out(payload, pretty=bool(args.pretty))
    else:
        print(
            f"model: {result.model}@{result.variant}  modality: {result.modality}  task: {result.task}"
        )
        if result.role:
            print(f"role: {result.role}")
        print(
            f"dimensions: {result.dimensions}  tokens: {result.usage.total_tokens}  latency_ms: {result.latency_ms:.2f}"
        )
        if result.truncated:
            print("warnings: " + "; ".join(result.warnings))
        print(
            "vector: ["
            + ", ".join(f"{value:.6f}" for value in result.vector[:8].tolist())
            + ", ...]"
        )
    return EXIT_OK


def _cmd_classify(args: argparse.Namespace) -> int:
    if bool(args.labels) == bool(args.labels_file):
        raise InvalidRequestError("provide exactly one of --labels or --labels-file")
    if args.labels_file:
        path = Path(args.labels_file).expanduser()
        if not path.is_file():
            raise InvalidRequestError(f"--labels-file not found: {path}")
        text = path.read_text(encoding="utf-8")
        try:
            labels = json.loads(text)
        except json.JSONDecodeError:
            try:
                labels = yaml.safe_load(text)
            except yaml.YAMLError as error:
                raise InvalidRequestError(
                    f"{path}: invalid JSON/YAML: {error}"
                ) from error
        if (
            isinstance(labels, Mapping)
            and "labels" in labels
            and isinstance(labels["labels"], Mapping)
        ):
            labels = labels["labels"]
        if isinstance(labels, Mapping):
            labels = {str(key): str(value) for key, value in labels.items()}
        elif isinstance(labels, Sequence) and not isinstance(labels, str):
            labels = [str(item) for item in labels]
        else:
            raise InvalidRequestError("labels file must contain a mapping or a list")
    else:
        labels = [item.strip() for item in args.labels.split(",") if item.strip()]
        if not labels:
            raise InvalidRequestError("--labels cannot be empty")
    model = _build_model(args)
    if args.image:
        content: Any = args.image
        # classify() expects PIL/dict/str; a str is treated as text, so wrap image
        from PIL import Image

        with Image.open(Path(args.image).expanduser()) as image:
            content = image.convert("RGB")
    else:
        text = (
            args.text
            if args.text is not None
            else _read_text(args.text_file, flag="--text-file")
        )
        content = text
    result = model.classify(
        content,
        labels,
        threshold=args.threshold,
        dimensions=args.dimensions,
    )
    payload = result.to_dict(top_k=args.top_k)
    if _as_json(args):
        _json_out(payload)
    else:
        print(
            f"label: {result.label}  score: {result.score:.4f} (cosine, not calibrated)"
        )
        for label, score in result.ranked(args.top_k):
            print(f"  {label}: {score:.4f}")
    return EXIT_OK


# ------------------------------------------------------------ export/search
def _cmd_export(args: argparse.Namespace) -> int:
    model = _build_model(args)
    modalities = tuple(
        item.strip() for item in args.modalities.split(",") if item.strip()
    )
    config = ExportConfig(
        task=args.task,
        role=args.role,
        dimensions=args.dimensions,
        chunk_size=args.chunk_size,
        chunk_overlap=args.chunk_overlap,
        audio_segment_seconds=args.audio_segment_seconds,
        video_fps=args.video_fps,
        video_clip_frames=args.video_clip_frames,
        modalities=modalities,
    )
    progress = None
    if not _as_json(args) and not getattr(args, "quiet", False):

        def progress(done: int, total: int) -> None:  # noqa: ARG001
            if total and (done == total or done % 50 == 0):
                print(f"  {done}/{total} files", file=sys.stderr)

    summary = export_corpus(
        model,
        args.input,
        args.output,
        config,
        incremental=not args.no_incremental,
        progress=progress,
    )
    payload = summary.to_dict()
    if _as_json(args):
        _json_out(payload)
    else:
        print(
            f"exported {summary.count} record(s) -> {summary.output} ({summary.elapsed_s:.2f}s)"
        )
        print(f"  embedded: {summary.embedded}  reused: {summary.reused}")
        print(
            "  modalities: "
            + ", ".join(
                f"{k}={v}" for k, v in sorted(summary.counts_by_modality.items())
            )
        )
        print(
            f"  space: {summary.space.id[:12]}  task: {summary.space.task}  dimensions: {summary.space.dimensions}"
        )
    return EXIT_OK


def _cmd_search(args: argparse.Namespace) -> int:
    space, _ = load_export(args.index)
    model = EmbeddingModel(
        args.model or space.model,
        variant=args.variant or space.variant,
        home=args.home,
        threads=getattr(args, "threads", AUTO_THREADS),
    )
    # Query with the same recipe the index manifest declares.
    if space.task == "universal":
        result = model.embed_text(args.query, dimensions=space.dimensions)
    elif space.task in ("search", "qa", "fact_check", "code"):
        result = model.embed_query(
            args.query, task=space.task, dimensions=space.dimensions
        )
    else:
        result = model.embed_text(
            args.query, task=space.task, role=None, dimensions=space.dimensions
        )
    index = EmbeddingIndex.from_export(args.index)
    hits = index.search(
        result.vector, top_k=args.top_k, modality=args.modality, drop=args.drop
    )
    payload = {
        "index": args.index,
        "query": args.query,
        "space": space.to_dict(),
        "hits": [hit.to_dict() for hit in hits],
    }
    if _as_json(args):
        _json_out(payload)
    else:
        for rank, hit in enumerate(hits, start=1):
            print(f"{rank:2d}. {hit.score:.4f}  {hit.modality:6s}  {hit.id}")
    return EXIT_OK


# --------------------------------------------------------------------- views
def _cmd_views(args: argparse.Namespace) -> int:
    command = args.views_command
    model = _build_model(args)
    store = ViewStore(args.root, model)
    if command == "list":
        payload = {
            "root": str(store.root),
            "sources": len(store.ids("universal")),
            "views": store.views(),
        }
        if _as_json(args):
            _json_out(payload)
        else:
            print(f"root: {store.root}  sources: {payload['sources']}")
            for name, manifest in payload["views"].items():
                print(
                    f"  {name}: task={manifest['task']} role={manifest.get('role')} dims={manifest['dimensions']} vectors={len(store.ids(name))}"
                )
        return EXIT_OK
    if command == "ingest":
        text = args.text
        if args.text_file is not None:
            text = _read_text(args.text_file, flag="--text-file")
        metadata = json.loads(args.metadata) if args.metadata else {}
        if not isinstance(metadata, dict):
            raise InvalidRequestError("--metadata must be a JSON object")
        record = store.ingest(
            args.source_id,
            text=text,
            title=args.title,
            images=args.image or None,
            audio=args.audio or None,
            video=args.video or None,
            metadata=metadata,
        )
        payload = {"id": record.id, "modality": record.modality}
        if _as_json(args):
            _json_out(payload)
        else:
            print(f"ingested {record.id} ({record.modality})")
        return EXIT_OK
    if command == "add-view":
        manifest = store.add_view(
            args.name,
            task=args.task,
            role=args.role,
            dimensions=args.dimensions,
        )
        payload = {"view": manifest, "sources": len(store.ids(args.name))}
        if _as_json(args):
            _json_out(payload)
        else:
            print(
                f"created view {args.name}: task={manifest['task']} role={manifest.get('role')} vectors={payload['sources']}"
            )
        return EXIT_OK
    if command == "query":
        hits = store.query(
            args.view,
            text=args.text,
            images=[args.image] if args.image else None,
            top_k=args.top_k,
        )
        payload = {"view": args.view, "hits": [hit.to_dict() for hit in hits]}
        if _as_json(args):
            _json_out(payload)
        else:
            for rank, hit in enumerate(hits, start=1):
                print(f"{rank:2d}. {hit.score:.4f}  {hit.modality:6s}  {hit.id}")
        return EXIT_OK
    if command == "delete":
        removed = store.delete(args.source_id)
        payload = {"id": args.source_id, "removed": removed}
        if _as_json(args):
            _json_out(payload)
        else:
            print(f"{'deleted' if removed else 'not found'}: {args.source_id}")
        return EXIT_OK
    raise InvalidRequestError(f"unknown views command: {command}")  # pragma: no cover


# --------------------------------------------------------------------- serve
def _cmd_serve(args: argparse.Namespace) -> int:
    try:
        import uvicorn
    except ImportError as error:  # pragma: no cover
        raise InvalidRequestError(
            'the REST server needs uvicorn: pip install "embedding-gemma2-toolkit[server]"'
        ) from error
    from .server import create_app

    app = create_app(
        model_id=args.model,
        variant=args.variant,
        home=args.home,
        threads=args.threads,
        max_loaded=args.max_models,
        api_key=args.api_key,
        cors_origins=args.cors_origin,
        max_body_bytes=int(args.max_body_mb * 1024 * 1024),
        rate_limit=args.rate_limit,
        rate_window=args.rate_window,
        rate_burst=args.rate_burst,
        max_concurrent=args.max_concurrent,
        timeout_s=args.timeout,
        metrics_enabled=not args.no_metrics,
        warmup=args.warmup,
        tracing=args.tracing,
        default_task=args.default_task,
        native_default_task=args.native_default_task,
        log_level=getattr(args, "log_level", None)
        or getattr(args, "cli_log_level", None)
        or "INFO",
        log_format=getattr(args, "log_format", None) or args.cli_log_format,
    )
    if (args.workers and args.workers > 1) or args.reload:
        _info(
            args,
            "note: --workers/--reload are accepted for compatibility; running single-process uvicorn",
        )
    uvicorn.run(app, host=args.host, port=args.port, log_level="info")
    return EXIT_OK


# -------------------------------------------------------------------- config
def _cmd_config(args: argparse.Namespace) -> int:
    store = ModelStore(home=args.home)
    config = store.config
    command = args.config_command
    keys = ("cache_dir", "current", "current_variant", "device", "threads")
    if command == "list":
        payload = {
            "home": str(config.home),
            "cache_dir": str(config.cache_dir),
            "current": config.current,
            "current_variant": config.current_variant,
            "device": config.device,
            "threads": config.threads,
        }
        if _as_json(args):
            _json_out(payload)
        else:
            for key, value in payload.items():
                print(f"{key} = {value if value is not None else '(none)'}")
        return EXIT_OK
    if command == "get":
        if args.key not in keys:
            raise InvalidRequestError(
                f"unknown config key {args.key!r}; available: {', '.join(keys)}"
            )
        value = getattr(config, args.key)
        payload = {
            "key": args.key,
            "value": str(value) if isinstance(value, Path) else value,
        }
        if _as_json(args):
            _json_out(payload)
        else:
            print(value if value is not None else "(none)")
        return EXIT_OK
    if command == "set":
        if args.key not in keys:
            raise InvalidRequestError(
                f"unknown config key {args.key!r}; available: {', '.join(keys)}"
            )
        value: Any = args.value
        if args.key == "cache_dir":
            value = Path(args.value).expanduser()
            if not value.is_absolute():
                value = (config.home / value).resolve()
        elif args.key == "threads":
            try:
                value = parse_threads(args.value)
            except ValueError as error:
                raise InvalidRequestError(str(error)) from error
        elif args.key in ("current", "current_variant"):
            value = None if args.value.lower() in ("none", "null", "") else args.value
        setattr(config, args.key, value)
        save_config(config)
        payload = {
            "key": args.key,
            "value": str(value) if isinstance(value, Path) else value,
        }
        if _as_json(args):
            _json_out(payload)
        else:
            print(f"{args.key} = {payload['value']}")
        return EXIT_OK
    raise InvalidRequestError(f"unknown config command: {command}")  # pragma: no cover


# -------------------------------------------------------------------- doctor
def _cmd_doctor(args: argparse.Namespace) -> int:
    store = ModelStore(home=args.home)
    entries = store.entries()

    def probe(module: str) -> bool:
        try:
            __import__(module)
            return True
        except ImportError:
            return False

    report = {
        "toolkit": __version__,
        "python": sys.version.split()[0],
        "home": str(store.config.home),
        "cache_dir": str(store.models_dir),
        "current": store.current(),
        "current_variant": store.current_variant(),
        "device": store.config.device,
        "threads": store.config.threads,
        "cached_models": [f"{entry.identifier}@{entry.variant}" for entry in entries],
        "catalog_models": len(catalog.CATALOG),
        "catalog_variants": sum(len(model.variants) for model in catalog.CATALOG),
        "cached_variants": len(entries),
        "adapters": sorted(ADAPTERS),
        "runtimes": {
            "onnxruntime": probe("onnxruntime"),
            "tokenizers": probe("tokenizers"),
            "Pillow": probe("PIL"),
            "soundfile (audio)": probe("soundfile"),
            "av (video)": probe("av"),
            "fastapi (REST)": probe("fastapi"),
        },
    }
    if _as_json(args):
        _json_out(report)
    else:
        print(f"embedding-toolkit {report['toolkit']} (python {report['python']})")
        print(f"home:       {report['home']}")
        print(f"cache_dir:  {report['cache_dir']}")
        print(
            f"current:    {report['current'] or '(none)'}"
            + (f"@{report['current_variant']}" if report["current_variant"] else "")
        )
        print(f"device:     {report['device']}  threads: {report['threads']}")
        print(f"cached:     {', '.join(report['cached_models']) or '(empty)'}")
        print(
            f"catalog:    {report['catalog_models']} models, {report['catalog_variants']} variants"
        )
        print(f"adapters:   {', '.join(report['adapters'])}")
        print("runtimes:")
        for label, ok in report["runtimes"].items():
            print(
                f"  {'✓' if ok else '·'} {label}: {'installed' if ok else 'not installed'}"
            )
    return EXIT_OK


def _cmd_version(args: argparse.Namespace) -> int:
    payload = {
        "name": "embedding-gemma2-toolkit",
        "version": __version__,
        "python": sys.version.split()[0],
    }
    if _as_json(args):
        _json_out(payload)
    else:
        print(f"{PROG} {__version__}")
    return EXIT_OK


def _cmd_completion(args: argparse.Namespace) -> int:
    commands = "models embed classify export search views serve config doctor version completion"
    if args.shell == "bash":
        print(f"complete -W '{commands}' {PROG}")
    elif args.shell == "zsh":
        print(f"#compdef {PROG}\n_arguments '1:command:({commands})'")
    else:
        print(f"complete -c {PROG} -f -a '{commands}'")
    return EXIT_OK


# ---------------------------------------------------------------------- main
def _exit_code(error: EmbeddingToolkitError) -> int:
    if isinstance(error, VerificationError):
        return EXIT_VERIFICATION
    if isinstance(error, (InvalidRequestError,)):
        return EXIT_USAGE
    return EXIT_RUNTIME


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    _configure_cli_logging(args)
    try:
        if args.command == "models":
            return _cmd_models(args)
        if args.command == "embed":
            return _cmd_embed(args)
        if args.command == "classify":
            return _cmd_classify(args)
        if args.command == "export":
            return _cmd_export(args)
        if args.command == "search":
            return _cmd_search(args)
        if args.command == "views":
            return _cmd_views(args)
        if args.command == "serve":
            return _cmd_serve(args)
        if args.command == "config":
            return _cmd_config(args)
        if args.command == "doctor":
            return _cmd_doctor(args)
        if args.command == "version":
            return _cmd_version(args)
        if args.command == "completion":
            return _cmd_completion(args)
        parser.error(f"unknown command {args.command!r}")  # pragma: no cover
        return EXIT_USAGE
    except KeyboardInterrupt:  # pragma: no cover
        return 130
    except EmbeddingToolkitError as error:
        if args.verbose:
            traceback.print_exc()
        print(f"{PROG}: error: {error}", file=sys.stderr)
        return _exit_code(error)
    except (json.JSONDecodeError, yaml.YAMLError) as error:
        if args.verbose:
            traceback.print_exc()
        print(f"{PROG}: error: {error}", file=sys.stderr)
        return EXIT_USAGE
    except OSError as error:
        if args.verbose:
            traceback.print_exc()
        print(f"{PROG}: error: {error}", file=sys.stderr)
        return EXIT_RUNTIME
    except Exception as error:  # noqa: BLE001
        if args.verbose:
            traceback.print_exc()
        print(f"{PROG}: error: {error}", file=sys.stderr)
        return EXIT_RUNTIME


__all__ = ["build_parser", "main"]
