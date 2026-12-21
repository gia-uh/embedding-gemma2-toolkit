from __future__ import annotations

import base64
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image

from embedding_toolkit import EmbeddingModel
from embedding_toolkit.errors import InvalidRequestError
from embedding_toolkit.server import create_app
from tests.conftest import FakeAdapter


def _png_bytes() -> bytes:
    from io import BytesIO

    buffer = BytesIO()
    Image.new("RGB", (8, 8), (10, 20, 30)).save(buffer, format="PNG")
    return buffer.getvalue()


def test_health_info_models_catalog_and_metrics(
    fake_model: EmbeddingModel, tmp_path: Path
) -> None:
    app = create_app(
        model=fake_model, default_task="similarity", home=str(tmp_path / "server-home")
    )
    with TestClient(app) as client:
        assert client.get("/health").json()["status"] == "ok"
        assert client.get("/v1/health").status_code == 200
        ready = client.get("/ready")
        assert ready.status_code == 200 and ready.json()["ready"] is True
        info = client.get("/v1/info").json()
        assert info["toolkit"] == "embedding-toolkit"
        assert info["default_task"] == "similarity"
        assert info["native_default_task"] == "universal"
        assert "768" in [str(item) for item in info["dimensions"]]

        models = client.get("/v1/models").json()
        assert models["object"] == "list"
        ids = [item["id"] for item in models["data"]]
        assert (
            "embeddinggemma-2" in ids
            and "embeddinggemma-2@q8" in ids
            and "embeddinggemma-2@fp32" in ids
        )
        one = client.get("/v1/models/embeddinggemma-2@q4")
        assert one.status_code == 200 and one.json()["metadata"]["variant"] == "q4"
        missing = client.get("/v1/models/nope")
        assert missing.status_code == 404
        assert missing.json()["error"]["code"] == "model_not_found"

        catalog_payload = client.get("/v1/embedding-models").json()
        assert catalog_payload["object"] == "list"
        entry = catalog_payload["data"][0]
        assert entry["id"] == "embeddinggemma-2"
        assert [item["name"] for item in entry["variants"]] == [
            "q8",
            "q4-a8",
            "q4",
            "fp32",
        ]
        assert entry["variants"][0]["role"] == "default"
        assert entry["variants"][0]["cached"] is False
        assert entry["capabilities"]["native_dimensions"] == 768

        metrics = client.get("/metrics")
        assert metrics.status_code == 200
        assert "etk_http_requests_total" in metrics.text
        assert "etk_http_request_duration_seconds" in metrics.text
        assert client.get("/openapi.json").status_code == 200


def test_embeddings_endpoint_contract(
    fake_model: EmbeddingModel, fake_adapter: FakeAdapter
) -> None:
    app = create_app(model=fake_model, default_task="similarity")
    with TestClient(app) as client:
        response = client.post(
            "/v1/embeddings",
            json={"model": "embeddinggemma-2@q8", "input": "hola mundo"},
        )
        assert response.status_code == 200
        payload = response.json()
        assert payload["object"] == "list"
        assert payload["model"] == "embeddinggemma-2"
        assert len(payload["data"]) == 1
        assert payload["data"][0]["object"] == "embedding"
        assert len(payload["data"][0]["embedding"]) == 768
        assert np.isclose(
            np.linalg.norm(payload["data"][0]["embedding"]), 1.0, atol=1e-5
        )
        assert payload["usage"]["prompt_tokens"] == payload["usage"]["total_tokens"]
        assert payload["usage"]["prompt_tokens"] > 0
        ext = payload["x_embedding_toolkit"]
        assert (
            ext["variant"] == "q8"
            and ext["task"] == "similarity"
            and ext["dimensions"] == 768
        )
        assert fake_adapter.requests[-1].task == "similarity"
        assert (
            fake_adapter.formatted_texts[-1]
            == "task: sentence similarity | query: hola mundo"
        )

        # dimensions + base64
        response = client.post(
            "/v1/embeddings",
            json={
                "model": "embeddinggemma-2@q8",
                "input": "hola",
                "dimensions": 256,
                "encoding_format": "base64",
            },
        )
        assert response.status_code == 200
        payload = response.json()
        encoded = payload["data"][0]["embedding"]
        assert isinstance(encoded, str) and len(encoded) > 0
        decoded = np.frombuffer(base64.b64decode(encoded), dtype="<f4")
        assert decoded.shape == (256,)
        assert payload["x_embedding_toolkit"]["dimensions"] == 256

        # batch input
        response = client.post(
            "/v1/embeddings",
            json={"input": ["uno", "dos", "tres"]},
        )
        assert response.status_code == 200
        payload = response.json()
        assert [item["index"] for item in payload["data"]] == [0, 1, 2]
        assert payload["usage"]["prompt_tokens"] > 0
        assert len(fake_adapter.requests[-3:]) == 3

        # errors
        cases = [
            ({"input": "hola", "task": "search"}, 400, "POST /v1/embed"),
            ({"input": "hola", "unknown": 1}, 400, "unsupported field"),
            ({"input": []}, 400, "cannot be empty"),
            ({"input": 5}, 400, "must be a string"),
            ({"input": "   "}, 400, "empty"),
            ({"input": ["a", 5]}, 400, "must be strings"),
            ({"input": "hola", "dimensions": 300}, 400, "invalid_dimensions"),
            ({"input": "hola", "encoding_format": "hex"}, 400, "encoding_format"),
            ({}, 400, "missing required field"),
            ({"input": "hola", "model": "other-model"}, 404, "model_not_found"),
            ({"input": "hola", "model": "embeddinggemma-2@q4"}, 404, "bound to"),
        ]
        for body, status, needle in cases:
            result = client.post("/v1/embeddings", json=body)
            assert result.status_code == status, (body, result.status_code, result.text)
            error = result.json()["error"]
            assert needle in (error["message"] + " " + str(error.get("code")))

        result = client.post("/v1/embeddings", json={"input": ["x"] * 257})
        assert (
            result.status_code == 400
            and "too many inputs" in result.json()["error"]["message"]
        )

        # malformed JSON
        result = client.post(
            "/v1/embeddings",
            content=b"{bad",
            headers={"content-type": "application/json"},
        )
        assert (
            result.status_code == 400
            and result.json()["error"]["type"] == "invalid_request_error"
        )
        result = client.post("/v1/embeddings", json=["not", "an", "object"])
        assert result.status_code == 400


def test_embeddings_universal_default_task(
    fake_model: EmbeddingModel, fake_adapter: FakeAdapter
) -> None:
    app = create_app(model=fake_model, default_task="universal")
    with TestClient(app) as client:
        result = client.post("/v1/embeddings", json={"input": "hola"})
        assert result.status_code == 200
        assert fake_adapter.requests[-1].task is None
        assert fake_adapter.formatted_texts[-1] == "hola"
        assert result.json()["x_embedding_toolkit"]["task"] == "universal"
    with pytest.raises(InvalidRequestError):
        create_app(model=fake_model, default_task="search")


def test_native_embed_json_and_multipart(
    fake_model: EmbeddingModel, fake_adapter: FakeAdapter
) -> None:
    app = create_app(
        model=fake_model, default_task="similarity", native_default_task="universal"
    )
    png = _png_bytes()
    with TestClient(app) as client:
        result = client.post(
            "/v1/embed",
            json={"text": "hola", "task": "search", "role": "query", "dimensions": 128},
        )
        assert result.status_code == 200
        payload = result.json()
        assert payload["object"] == "embedding"
        assert len(payload["data"][0]["embedding"]) == 128
        assert payload["data"][0]["modality"] == "text"
        assert payload["x_embedding_toolkit"]["task"] == "search"
        assert payload["x_embedding_toolkit"]["role"] == "query"
        assert payload["x_embedding_toolkit"]["variant"] == "q8"
        assert payload["usage"]["text_tokens"] > 0
        assert fake_adapter.formatted_texts[-1] == "task: search result | query: hola"

        result = client.post("/v1/embed", json={"text": "hola"})
        assert result.status_code == 200
        assert result.json()["x_embedding_toolkit"]["task"] == "universal"
        assert fake_adapter.requests[-1].task in (None, "universal")
        assert fake_adapter.formatted_texts[-1] == "hola"

        result = client.post(
            "/v1/embed",
            json={"text": "doc", "title": "T", "task": "search", "role": "document"},
        )
        assert result.status_code == 200
        assert fake_adapter.formatted_texts[-1] == "title: T | text: doc"

        b64 = base64.b64encode(png).decode("ascii")
        result = client.post(
            "/v1/embed",
            json={"text": "post <|image|>", "images": [f"data:image/png;base64,{b64}"]},
        )
        assert result.status_code == 200
        assert result.json()["data"][0]["modality"] == "mixed"
        assert fake_adapter.requests[-1].images == (png,)
        result = client.post("/v1/embed", json={"images": [b64]})
        assert (
            result.status_code == 200
            and result.json()["data"][0]["modality"] == "image"
        )
        result = client.post(
            "/v1/embed", json={"images": b64, "encoding_format": "base64"}
        )
        assert result.status_code == 200 and isinstance(result.json()["embedding"], str)

        # multipart
        result = client.post(
            "/v1/embed",
            data={
                "text": "hola <|image|>",
                "task": "search",
                "role": "document",
                "title": "T",
                "dimensions": "256",
            },
            files=[("images", ("tiny.png", png, "image/png"))],
        )
        assert result.status_code == 200, result.text
        payload = result.json()
        assert payload["data"][0]["modality"] == "mixed"
        assert payload["x_embedding_toolkit"]["dimensions"] == 256
        assert fake_adapter.requests[-1].images == (png,)
        assert fake_adapter.formatted_texts[-1] == "title: T | text: hola <|image|>"

        result = client.post(
            "/v1/embed",
            data={"text": "audio <|audio|>"},
            files=[("audio", ("a.wav", b"RIFFfake", "audio/wav"))],
        )
        assert result.status_code == 200
        assert result.json()["data"][0]["modality"] == "mixed"
        assert fake_adapter.requests[-1].audio == (b"RIFFfake",)

        # errors
        cases = [
            ({"text": "hola", "extra": 1}, 400, "unsupported field"),
            ({"images": ["not-base64!!"]}, 400, "invalid base64"),
            ({"dimensions": 300, "text": "hola"}, 400, "dimensions"),
            ({"task": "bogus", "text": "hola"}, 400, "unknown task"),
            ({"encoding_format": "hex", "text": "hola"}, 400, "encoding_format"),
            ({"images": [123]}, 400, "base64"),
            ({"task": "search", "text": "hola"}, 400, "role"),
        ]
        for body, status, needle in cases:
            response = client.post("/v1/embed", json=body)
            assert response.status_code == status, (
                body,
                response.status_code,
                response.text,
            )
            assert needle.lower() in response.json()["error"]["message"].lower()
        response = client.post(
            "/v1/embed",
            content=b"not json",
            headers={"content-type": "application/json"},
        )
        assert response.status_code == 400


def test_server_auth_rate_limit_and_body_limit(fake_model: EmbeddingModel) -> None:
    app = create_app(model=fake_model, api_key="s3cr3t")
    with TestClient(app) as client:
        assert client.get("/health").status_code == 200
        response = client.post("/v1/embeddings", json={"input": "hola"})
        assert response.status_code == 401
        assert response.json()["error"]["type"] == "authentication_error"
        response = client.post(
            "/v1/embeddings",
            json={"input": "hola"},
            headers={"authorization": "Bearer wrong"},
        )
        assert response.status_code == 401
        response = client.post(
            "/v1/embeddings",
            json={"input": "hola"},
            headers={"authorization": "Bearer s3cr3t"},
        )
        assert response.status_code == 200
        assert client.get("/v1/models").status_code == 401
        assert (
            client.get(
                "/v1/models", headers={"authorization": "Bearer s3cr3t"}
            ).status_code
            == 200
        )

    app_rate = create_app(model=fake_model, rate_limit=1, rate_window=60, rate_burst=1)
    with TestClient(app_rate) as client:
        first = client.post("/v1/embeddings", json={"input": "uno"})
        assert first.status_code == 200
        second = client.post("/v1/embeddings", json={"input": "dos"})
        assert second.status_code == 429
        assert "retry-after" in second.headers
        assert second.json()["error"]["code"] == "rate_limit_exceeded"
        assert client.get("/health").status_code == 200

    app_small = create_app(model=fake_model, max_body_bytes=200)
    with TestClient(app_small) as client:
        response = client.post("/v1/embeddings", json={"input": "x" * 500})
        assert response.status_code == 413
        assert response.json()["error"]["code"] == "request_too_large"
        small = client.post("/v1/embeddings", json={"input": "ok"})
        assert small.status_code == 200


def test_server_concurrency_gate_and_cors(fake_model: EmbeddingModel) -> None:
    class SlowAdapter(FakeAdapter):
        def encode(self, engine, request):
            time.sleep(0.35)
            return super().encode(engine, request)

        def warmup(self, engine):
            return None

        def count_tokens(self, engine, text):
            return max(1, len(text.split()))

    slow_model = EmbeddingModel(
        "embeddinggemma-2",
        adapter=SlowAdapter(),
        variant="q8",
        home=fake_model._store.config.home,
    )
    app = create_app(
        model=slow_model, max_concurrent=1, cors_origins=["http://example.com"]
    )
    with TestClient(app) as client:
        options = client.options(
            "/v1/embeddings",
            headers={
                "Origin": "http://example.com",
                "Access-Control-Request-Method": "POST",
            },
        )
        assert options.status_code == 200
        assert (
            options.headers.get("access-control-allow-origin") == "http://example.com"
        )

        def call() -> int:
            return client.post("/v1/embeddings", json={"input": "hola"}).status_code

        with ThreadPoolExecutor(max_workers=2) as pool:
            first = pool.submit(call)
            time.sleep(0.1)
            second = pool.submit(call)
            statuses = sorted([first.result(), second.result()])
        assert statuses == [200, 503]
