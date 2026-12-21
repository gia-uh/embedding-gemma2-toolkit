from __future__ import annotations

import json
from pathlib import Path

from PIL import Image

import embedding_toolkit.cli as cli


def _run(args: list[str], capsys) -> tuple[int, str, str]:
    code = cli.main(args)
    captured = capsys.readouterr()
    return code, captured.out, captured.err


def test_cli_models_config_doctor_version(tmp_path: Path, capsys) -> None:
    home = str(tmp_path / "home")
    code, out, _ = _run(["--home", home, "models", "list", "--json"], capsys)
    assert code == 0
    payload = json.loads(out)
    assert payload["models"][0]["id"] == "embeddinggemma-2"
    assert [variant["name"] for variant in payload["models"][0]["variants"]] == [
        "q8",
        "q4-a8",
        "q4",
        "fp32",
    ]
    assert payload["cached"] == []

    code, out, _ = _run(["--home", home, "config", "list", "--json"], capsys)
    assert code == 0 and json.loads(out)["threads"] == "auto"

    code, out, _ = _run(["models", "variants", "embeddinggemma-2", "--json"], capsys)
    assert code == 0
    variants = json.loads(out)["variants"]
    assert variants[0]["name"] == "q8" and variants[0]["role"] == "default"
    assert len(variants) == 4

    code, out, _ = _run(
        [
            "--home",
            home,
            "models",
            "download",
            "embeddinggemma-2",
            "--dry-run",
            "--variant",
            "q4-a8",
            "--json",
        ],
        capsys,
    )
    assert code == 0 and json.loads(out)["variant"] == "q4-a8"
    assert json.loads(out)["dry_run"] is True

    code, out, _ = _run(
        [
            "--home",
            home,
            "models",
            "use",
            "embeddinggemma-2",
            "--variant",
            "q4",
            "--json",
        ],
        capsys,
    )
    assert code == 0
    assert json.loads(out) == {"current": "embeddinggemma-2", "current_variant": "q4"}
    code, out, _ = _run(["--home", home, "models", "current", "--json"], capsys)
    assert json.loads(out)["current_variant"] == "q4"
    code, out, _ = _run(
        ["--home", home, "config", "get", "current_variant", "--json"], capsys
    )
    assert json.loads(out)["value"] == "q4"
    code, out, _ = _run(
        ["--home", home, "config", "set", "threads", "8", "--json"], capsys
    )
    assert code == 0 and json.loads(out)["value"] == 8
    code, out, _ = _run(["--home", home, "config", "list", "--json"], capsys)
    assert json.loads(out)["threads"] == 8
    code, out, _ = _run(
        ["--home", home, "config", "set", "threads", "auto", "--json"], capsys
    )
    assert code == 0 and json.loads(out)["value"] == "auto"
    code, out, _ = _run(["--home", home, "config", "list", "--json"], capsys)
    assert json.loads(out)["threads"] == "auto"
    code, _, err = _run(
        ["--home", home, "config", "set", "threads", "0", "--json"], capsys
    )
    assert code == 2 and "threads must be >= 1" in err
    code, _, err = _run(
        ["--home", home, "config", "set", "nope", "1", "--json"], capsys
    )
    assert code == 2 and "unknown config key" in err
    code, _, err = _run(
        ["--home", home, "models", "variants", "unknown", "--json"], capsys
    )
    assert code == 1 and "not a catalog model" in err

    code, out, _ = _run(["--home", home, "doctor", "--json"], capsys)
    assert code == 0
    report = json.loads(out)
    assert report["catalog_models"] == 1 and report["current_variant"] == "q4"
    code, out, _ = _run(["version", "--json"], capsys)
    assert code == 0 and json.loads(out)["version"] == "0.1.1"
    code, out, _ = _run(["completion", "bash"], capsys)
    assert code == 0 and "complete -W" in out

    code, _, err = _run(
        ["--home", home, "models", "verify", "embeddinggemma-2", "--json"], capsys
    )
    assert code == 1 and "not in the toolkit cache" in err


def test_cli_models_import_and_verify_exit_code(tmp_path: Path, capsys) -> None:
    home = str(tmp_path / "home")
    source = tmp_path / "local"
    source.mkdir()
    (source / "model.onnx").write_bytes(b"not-onnx")
    (source / "config.json").write_text("{}", encoding="utf-8")
    (source / "tokenizer.json").write_text("{}", encoding="utf-8")
    code, out, err = _run(
        [
            "--home",
            home,
            "models",
            "import",
            str(source),
            "--name",
            "local-model",
            "--adapter",
            "embeddinggemma2",
            "--files",
            "text=model.onnx",
            "--files",
            "config=config.json",
            "--files",
            "tokenizer=tokenizer.json",
            "--json",
        ],
        capsys,
    )
    assert code == 0, err
    payload = json.loads(out)
    assert payload["identifier"] == "local-model" and payload["variant"] == "local"
    code, out, err = _run(
        ["--home", home, "models", "verify", "local-model", "--json"], capsys
    )
    assert code == 3
    report = json.loads(out)
    assert report["ok"] is False and report["reports"][0]["sessions"][
        "text"
    ].startswith("error:")


def test_cli_embed_single_and_batch_and_classify(
    tmp_path: Path, capsys, monkeypatch, fake_model, fake_adapter
) -> None:
    monkeypatch.setattr(cli, "_build_model", lambda args: fake_model)
    image_path = tmp_path / "tiny.png"
    Image.new("RGB", (8, 8), (1, 2, 3)).save(image_path)

    code, out, _ = _run(["embed", "--text", "hola", "--json"], capsys)
    assert code == 0
    payload = json.loads(out)
    assert payload["task"] == "universal" and payload["dimensions"] == 768
    assert len(payload["vector"]) == 768
    assert fake_adapter.requests[-1].task is None

    code, out, _ = _run(
        [
            "embed",
            "--text",
            "hola",
            "--task",
            "search",
            "--role",
            "query",
            "--dimensions",
            "256",
            "--json",
        ],
        capsys,
    )
    assert code == 0
    payload = json.loads(out)
    assert (
        payload["task"] == "search"
        and payload["role"] == "query"
        and payload["dimensions"] == 256
    )
    assert fake_adapter.formatted_texts[-1] == "task: search result | query: hola"

    code, out, _ = _run(["embed", "--image", str(image_path), "--json"], capsys)
    assert code == 0 and json.loads(out)["modality"] == "image"

    code, out, _ = _run(
        ["embed", "--text", "post <|image|>", "--image", str(image_path), "--json"],
        capsys,
    )
    assert code == 0 and json.loads(out)["modality"] == "mixed"

    code, out, _ = _run(["embed", "--text", "hola"], capsys)
    assert code == 0 and "modality: text" in out and "vector: [" in out

    code, _, err = _run(["embed", "--json"], capsys)
    assert code == 2 and "provide --text" in err

    text_file = tmp_path / "text.txt"
    text_file.write_text("desde archivo", encoding="utf-8")
    code, out, _ = _run(["embed", "--text-file", str(text_file), "--json"], capsys)
    assert code == 0 and fake_adapter.requests[-1].text == "desde archivo"

    batch_file = tmp_path / "in.jsonl"
    batch_file.write_text(
        "\n".join(
            [
                json.dumps(
                    {"text": "uno", "title": "T", "task": "search", "role": "document"}
                ),
                json.dumps("dos"),
                json.dumps({"text": "tres"}),
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    out_file = tmp_path / "out.jsonl"
    code, _, err = _run(
        [
            "embed",
            "--input-jsonl",
            str(batch_file),
            "--output-jsonl",
            str(out_file),
            "--task",
            "similarity",
        ],
        capsys,
    )
    assert code == 0, err
    lines = [
        json.loads(line) for line in out_file.read_text(encoding="utf-8").splitlines()
    ]
    assert len(lines) == 3
    assert lines[0]["task"] == "search" and lines[0]["role"] == "document"
    assert lines[1]["task"] == "similarity" and lines[2]["task"] == "similarity"
    assert fake_adapter.formatted_texts[-3] == "title: T | text: uno"

    bad_batch = tmp_path / "bad.jsonl"
    bad_batch.write_text("{not-json}\n", encoding="utf-8")
    code, _, err = _run(["embed", "--input-jsonl", str(bad_batch)], capsys)
    assert code == 2 and "invalid JSON" in err

    code, out, _ = _run(
        ["classify", "--text", "hola", "--labels", "gato,perro", "--json"], capsys
    )
    assert code == 0
    result = json.loads(out)
    assert set(result["scores"]) == {"gato", "perro"}
    assert result["scores_kind"] == "cosine_similarity"
    labels_file = tmp_path / "labels.yaml"
    labels_file.write_text(
        "labels:\n  factura: cobro o recibo\n  soporte: ayuda técnica\n",
        encoding="utf-8",
    )
    code, out, _ = _run(
        ["classify", "--text", "hola", "--labels-file", str(labels_file), "--json"],
        capsys,
    )
    assert code == 0 and set(json.loads(out)["scores"]) == {"factura", "soporte"}
    code, out, _ = _run(
        ["classify", "--image", str(image_path), "--labels", "a,b", "--json"], capsys
    )
    assert code == 0 and set(json.loads(out)["scores"]) == {"a", "b"}
    code, _, _ = _run(
        [
            "classify",
            "--text",
            "hola",
            "--labels",
            "a",
            "--labels-file",
            str(labels_file),
        ],
        capsys,
    )
    assert code == 2


def test_cli_export_search_and_views(
    tmp_path: Path, capsys, monkeypatch, fake_model, fake_adapter
) -> None:
    monkeypatch.setattr(cli, "_build_model", lambda args: fake_model)
    corpus = tmp_path / "corpus"
    corpus.mkdir()
    (corpus / "a.txt").write_text("uno dos tres cuatro", encoding="utf-8")
    (corpus / "b.txt").write_text("texto distinto", encoding="utf-8")
    index_path = tmp_path / "index.jsonl"
    code, out, err = _run(
        [
            "export",
            "--input",
            str(corpus),
            "--output",
            str(index_path),
            "--task",
            "universal",
            "--json",
        ],
        capsys,
    )
    assert code == 0, err
    summary = json.loads(out)
    assert summary["count"] == 2 and summary["embedded"] == 2
    assert index_path.is_file()

    monkeypatch.setattr(cli, "EmbeddingModel", lambda *args, **kwargs: fake_model)
    code, out, err = _run(
        [
            "search",
            "--index",
            str(index_path),
            "--query",
            "consulta",
            "--top-k",
            "2",
            "--json",
        ],
        capsys,
    )
    assert code == 0, err
    payload = json.loads(out)
    assert len(payload["hits"]) == 2
    assert payload["space"]["task"] == "universal"
    assert fake_adapter.requests[-1].text == "consulta"

    root = tmp_path / "views"
    code, out, err = _run(
        [
            "views",
            "ingest",
            "--root",
            str(root),
            "--id",
            "doc1",
            "--text",
            "hola mundo",
            "--json",
        ],
        capsys,
    )
    assert code == 0, err
    code, out, err = _run(
        [
            "views",
            "ingest",
            "--root",
            str(root),
            "--id",
            "doc2",
            "--text",
            "texto dos",
            "--metadata",
            '{"lang":"es"}',
            "--json",
        ],
        capsys,
    )
    assert code == 0, err
    code, out, err = _run(
        [
            "views",
            "add-view",
            "--root",
            str(root),
            "search",
            "--task",
            "search",
            "--json",
        ],
        capsys,
    )
    assert code == 0, err and json.loads(out)["view"]["task"] == "search"
    code, out, err = _run(
        ["views", "query", "--root", str(root), "search", "--text", "hola", "--json"],
        capsys,
    )
    assert code == 0, err
    hits = json.loads(out)["hits"]
    assert len(hits) == 2 and hits[0]["view"] == "search"
    assert fake_adapter.requests[-1].text == "task: search result | query: hola"
    code, out, err = _run(["views", "list", "--root", str(root), "--json"], capsys)
    assert code == 0 and set(json.loads(out)["views"]) == {"universal", "search"}
    code, out, err = _run(
        ["views", "delete", "--root", str(root), "--id", "doc1", "--json"], capsys
    )
    assert code == 0 and json.loads(out)["removed"] is True
    code, out, err = _run(["views", "list", "--root", str(root), "--json"], capsys)
    assert json.loads(out)["sources"] == 1
