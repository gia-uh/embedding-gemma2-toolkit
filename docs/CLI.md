# CLI reference (`etk`)

Global options before the subcommand: `--home DIR`, `-q/--quiet`,
`-v/--verbose`, `--log-level`, `--log-format text|json`, `--no-color`,
`--version`. Every leaf command accepts `--json` (machine-readable output).
Exit codes: `0` ok, `1` runtime/model failure, `2` usage/invalid input,
`3` verification failure.

## `etk models`

| Command | Description |
|---|---|
| `models list [--quant] [--license] [--adapter]` | Catalog models, variants, cache state |
| `models variants MODEL` | Variant sizes, roles, files, SHA256, cache flag |
| `models download MODEL [--variant NAME] [--revision R] [--force] [--dry-run]` | **Only network command**. Atomic, hash-verified download (`--dry-run` prints the plan) |
| `models use MODEL [--variant NAME]` | Persist active model/variant |
| `models current` | Show active model/variant |
| `models delete MODEL [--variant NAME] [--all-variants] [--yes]` | Delete cached variant(s), refuses the active one |
| `models verify [MODEL] [--variant NAME] [--all]` | Files + SHA256 + open ONNX sessions; exit 3 on failure |
| `models import PATH [--name NAME] [--adapter NAME] [--files ROLE=PATH ...]` | Copy a local model directory into the cache |

## `etk embed`

Flags: `--model`, `--variant`, `--threads`, `--text`/`--text-file`/`--input-jsonl`,
`--title`, `--image` (repeatable), `--audio` (repeatable), `--video`
(repeatable), `--task`, `--role`, `--dimensions`, `--strict`,
`--output-jsonl`, `--pretty`, `--json`.

```bash
etk embed --text "hola" --json
etk embed --text "consulta" --task search --role query --dimensions 256 --json
etk embed --image foto.jpg --json
etk embed --text "post <|image|>" --image foto.jpg --json
etk embed --input-jsonl in.jsonl --output-jsonl out.jsonl --task universal
```

JSONL input lines may be a string (universal text) or an object with `text`,
`title`, `task`, `role`, `dimensions`, `images`, `audio`, `video`; CLI flags act
as defaults for keys not present in a line. `--output-jsonl -` writes to stdout.
Without `--json`, a short human summary is printed.

## `etk classify`

`--text` / `--text-file` / `--image`, `--labels a,b,c` or
`--labels-file labels.yaml` (`labels: {name: description}` or a list),
`--dimensions`, `--threshold`, `--top-k`. Scores are cosine similarities, not
calibrated probabilities.

## `etk export` and `etk search`

```bash
etk export --input ./corpus --output index.jsonl --task universal \
  --dimensions 768 --chunk-size 512 --chunk-overlap 64 --modalities text,image,audio,video
etk search --index index.jsonl --query "auroras" --top-k 5 --json
```

`export` is incremental by default (reuses records for unchanged files; refuses
incompatible existing spaces; use `--no-incremental` to overwrite). `search`
uses the recipe recorded in the export manifest (`universal` raw, asymmetric
tasks with the query prefix, symmetric tasks with their shared prefix).

## `etk views`

`--root DIR` names the view store; model flags select the model/variant used for
embedding.

| Command | Description |
|---|---|
| `views list` | Show sources and view manifests |
| `views ingest --id ID [--text/--text-file] [--title] [--image ...] [--audio ...] [--video ...] [--metadata JSON]` | Add/replace a source; computes vectors in every active view |
| `views add-view NAME --task TASK [--role document] [--dimensions D]` | Derive a new isolated view (text/mixed re-embedded; media vectors reused) |
| `views query VIEW [--text TEXT] [--image PATH] [--top-k N]` | Query one view only |
| `views delete --id ID` | Delete a source from all views |

## `etk serve`

`--model`, `--variant`, `--threads`, `--host`, `--port`, `--workers`, `--reload`,
`--api-key`, `--cors-origin`, `--max-body-mb`, `--timeout`, `--max-models`,
`--max-concurrent`, `--rate-limit`, `--rate-window`, `--rate-burst`,
`--no-metrics`, `--tracing`, `--warmup`, `--default-task` (symmetric default for
`/v1/embeddings`, default `similarity`), `--native-default-task` (for
`/v1/embed`, default `universal`), `--log-level`, `--log-format`.
`--workers`/`--reload` are accepted for compatibility and run single-process.

## `etk config`, `doctor`, `version`, `completion`

`config list|get KEY|set KEY VALUE`; keys: `cache_dir`, `current`,
`current_variant`, `device`, `threads`. `doctor --json` reports Python, cache,
catalog counts, adapters and optional runtime availability. `completion
bash|zsh|fish` prints a completion line.
