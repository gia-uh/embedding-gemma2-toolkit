from __future__ import annotations

from pathlib import Path

import pytest

from embedding_toolkit import ModelStore, catalog
from embedding_toolkit.engine import OnnxEngine
from embedding_toolkit.errors import AdapterError, ModelNotFoundError, VerificationError
from embedding_toolkit.models import _sha256


def _synthetic_variant(tmp_path: Path) -> tuple[catalog.CatalogModel, Path]:
    repo_dir = tmp_path / "upstream"
    (repo_dir / "onnx").mkdir(parents=True)
    (repo_dir / "config.json").write_text('{"ok": true}\n', encoding="utf-8")
    (repo_dir / "tokenizer.json").write_text('{"tok": true}\n', encoding="utf-8")
    (repo_dir / "onnx" / "model.onnx").write_bytes(b"fake-onnx-graph")
    files = {
        "text": "onnx/model.onnx",
        "tokenizer": "tokenizer.json",
        "config": "config.json",
    }
    sha = {role: _sha256(repo_dir / relative) for role, relative in files.items()}
    variant = catalog.Variant(
        name="q8",
        repo="synthetic/repo",
        files=files,
        quant="q8",
        size_mb=1.0,
        role="default",
        revision="abc123",
        sha256=sha,
    )
    model = catalog.CatalogModel(
        id="synthetic-model",
        name="Synthetic",
        adapter="embeddinggemma2",
        license="MIT",
        params="1",
        architecture="test",
        variants=(variant,),
    )
    return model, repo_dir


def test_download_verify_use_delete_with_fake_upstream(
    monkeypatch, tmp_path: Path
) -> None:
    model, repo_dir = _synthetic_variant(tmp_path)
    monkeypatch.setattr(
        catalog, "get", lambda identifier: model if identifier == model.id else None
    )
    import embedding_toolkit.models as models_module

    monkeypatch.setattr(
        models_module.catalog,
        "get",
        lambda identifier: model if identifier == model.id else None,
    )
    monkeypatch.setattr(models_module.catalog, "CATALOG", (model,))

    def fake_download(
        repo_id: str, local_dir: Path, revision: str | None = None, allow_patterns=None
    ):
        assert repo_id == "synthetic/repo"
        assert revision == "abc123"
        for relative in allow_patterns or []:
            source = repo_dir / relative
            target = local_dir / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(source.read_bytes())
        return str(local_dir)

    monkeypatch.setattr(models_module, "_snapshot_download", fake_download)
    store = ModelStore(home=tmp_path / "home")
    entry = store.download("synthetic-model")
    assert entry.identifier == "synthetic-model" and entry.variant == "q8"
    assert entry.sha256["text"] == model.variants[0].sha256["text"]
    assert (entry.path / "model.json").is_file()
    assert str(entry.path).endswith("models/synthetic-model@q8")
    with pytest.raises(ModelNotFoundError):
        store.download("synthetic-model")
    report = store.verify("synthetic-model")
    assert report["ok"] is False  # fake .onnx cannot open as ONNX session
    assert report["sessions"]["text"].startswith("error:")
    resolved = store.resolve("synthetic-model")
    assert resolved.origin == "cache" and resolved.path == entry.path
    store.use("synthetic-model", "q8")
    with pytest.raises(ModelNotFoundError):
        store.delete("synthetic-model")
    # Delete refuses the in-use variant; switch current to another model id to allow deleting.
    store.config.current = "other"
    store.use("synthetic-model", "q8") if False else None
    store.config.current = "other"
    from embedding_toolkit.config import save_config

    save_config(store.config)
    store.delete("synthetic-model", "q8")
    assert store.entries() == []


def test_download_hash_mismatch_leaves_no_partial(monkeypatch, tmp_path: Path) -> None:
    model, repo_dir = _synthetic_variant(tmp_path)
    import embedding_toolkit.models as models_module

    monkeypatch.setattr(models_module.catalog, "get", lambda identifier: model)

    def fake_download(repo_id, local_dir, revision=None, allow_patterns=None):
        for relative in allow_patterns or []:
            target = local_dir / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(b"tampered")
        return str(local_dir)

    monkeypatch.setattr(models_module, "_snapshot_download", fake_download)
    store = ModelStore(home=tmp_path / "home")
    with pytest.raises(VerificationError):
        store.download("synthetic-model")
    assert store.entries() == []
    leftovers = (
        list((tmp_path / "home" / "models").glob("*"))
        if (tmp_path / "home" / "models").exists()
        else []
    )
    assert leftovers == []


def test_import_custom_model_and_resolve(tmp_path: Path) -> None:
    source = tmp_path / "src-model"
    source.mkdir()
    (source / "custom.onnx").write_bytes(b"weights")
    (source / "tokenizer.json").write_text("{}", encoding="utf-8")
    store = ModelStore(home=tmp_path / "home")
    entry = store.import_model(
        source,
        name="my-model",
        adapter="embeddinggemma2",
        files={"text": "custom.onnx", "tokenizer": "tokenizer.json"},
    )
    assert entry.identifier == "my-model" and entry.variant == "local"
    assert entry.sha256["text"] == _sha256(source / "custom.onnx")
    resolved = store.resolve("my-model")
    assert resolved.origin == "cache" and resolved.adapter == "embeddinggemma2"
    with pytest.raises(ModelNotFoundError):
        store.import_model(source, name="my-model")
    with pytest.raises(ModelNotFoundError):
        store.import_model(source, name="bad", files={"text": "missing.onnx"})


def test_resolve_catalog_not_downloaded_and_path(tmp_path: Path) -> None:
    store = ModelStore(home=tmp_path / "home")
    resolved = store.resolve("embeddinggemma-2", "q4")
    assert resolved.origin == "catalog"
    assert resolved.path is None
    assert resolved.variant is not None and resolved.variant.name == "q4"
    resolved_alias = store.resolve("embeddinggemma-2@fp32")
    assert resolved_alias.variant is not None and resolved_alias.variant.name == "fp32"
    local = tmp_path / "local"
    local.mkdir()
    resolved_path = store.resolve(str(local))
    assert resolved_path.origin == "path" and resolved_path.path == local.resolve()
    with pytest.raises(ModelNotFoundError):
        store.resolve("nope")
    with pytest.raises(ModelNotFoundError):
        store.resolve("embeddinggemma-2", "fp16")


def test_engine_paths_read_json_and_session_cache(monkeypatch, tmp_path: Path) -> None:
    (tmp_path / "config.json").write_text('{"image_token_id": 1}\n', encoding="utf-8")
    (tmp_path / "model.onnx").write_bytes(b"x")
    engine = OnnxEngine(
        tmp_path, {"config": "config.json", "text": "model.onnx"}, threads=2
    )
    assert engine.exists("config") and not engine.exists("vision")
    assert engine.read_json("config") == {"image_token_id": 1}
    with pytest.raises(AdapterError):
        engine.read_json("missing")
    opened: list[tuple[Path, int]] = []

    class FakeSession:
        pass

    def fake_open(path, threads=4, providers=("CPUExecutionProvider",)):
        opened.append((Path(path), threads))
        return FakeSession()

    monkeypatch.setattr("embedding_toolkit.engine.open_session", fake_open)
    first = engine.session("text")
    second = engine.session("text")
    assert first is second
    assert opened == [(tmp_path / "model.onnx", 2)]
    assert engine.loaded_roles == ("text",)
    engine.close()
    assert engine.loaded_roles == ()


def test_threads_auto_and_explicit(monkeypatch) -> None:
    from embedding_toolkit.threads import auto_threads, parse_threads, resolve_threads

    assert parse_threads("auto") == "auto"
    assert parse_threads(" 8 ") == 8
    for bad in (0, -1, "0", "abc", "", True):
        with pytest.raises(ValueError):
            parse_threads(bad)
    monkeypatch.setattr(
        "embedding_toolkit.threads._available_cpus", lambda: list(range(16))
    )
    monkeypatch.setattr(
        "embedding_toolkit.threads._physical_cores", lambda cpus: 12
    )
    assert auto_threads() == 8
    assert resolve_threads("auto") == 8
    assert resolve_threads(3) == 3
    engine = OnnxEngine(
        Path("."), {"config": "config.json", "text": "model.onnx"}, threads="auto"
    )
    assert engine.threads == 8
