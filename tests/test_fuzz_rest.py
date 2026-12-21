from __future__ import annotations


import pytest
from fastapi.testclient import TestClient

from embedding_toolkit.server import create_app

pytestmark = pytest.mark.fuzz


MALFORMED_JSONL = [
    None,
    [],
    123,
    "just a string",
    {"input": None},
    {"input": {}},
    {"input": [[]]},
    {"input": ["ok", None]},
    {"input": "hola", "dimensions": "256"},
    {"input": "hola", "dimensions": True},
    {"input": "hola", "dimensions": -1},
    {"input": "hola", "dimensions": 999999999999999999999},
    {"input": "hola", "encoding_format": None},
    {"input": "hola", "encoding_format": 123},
    {"input": "hola", "model": 5},
    {"input": "hola", "user": {"nested": True}},
    {"input": "hola", "task": None},
    {"input": "hola", "role": "query"},
    {"text": "hola"},
    {"input": "x" * 5000, "task": "search"},
    {"input": "\x00\x01\uffff"},
]


def test_fuzz_embeddings_never_returns_500(fake_model) -> None:
    app = create_app(model=fake_model)
    with TestClient(app) as client:
        for payload in MALFORMED_JSONL:
            response = client.post("/v1/embeddings", json=payload)
            assert response.status_code < 500, (
                payload,
                response.status_code,
                response.text,
            )
            assert "error" in response.json() or response.status_code == 200
        for raw in [
            b"",
            b"null",
            b"[]",
            b"{",
            b"not json",
            b'{"input": "\\ud800"}',
            b'{"input": "' + b"a" * 4096 + b'"}',
        ]:
            response = client.post(
                "/v1/embeddings",
                content=raw,
                headers={"content-type": "application/json"},
            )
            assert response.status_code < 500, (
                raw[:40],
                response.status_code,
                response.text,
            )
            body = response.json()
            assert "error" in body or (
                response.status_code == 200 and body.get("object") == "list"
            )


MALFORMED_NATIVE = [
    None,
    [],
    {"text": 123},
    {"text": ""},
    {"title": ["x"]},
    {"task": 5},
    {"task": "nope"},
    {"role": 5},
    {"dimensions": "abc"},
    {"dimensions": 1},
    {"encoding_format": 5},
    {"images": 5},
    {"images": [5]},
    {"images": ["@@@notbase64@@@"]},
    {"images": ["data:image/png;base64,@@@"]},
    {"audio": ["%%%"]},
    {"video": ["..."]},
    {"unknown": True},
    {"text": "hola", "task": "search", "role": "invalid"},
    {"text": "hola", "task": "similarity", "role": "invalid"},
    {"text": "x <|image|> <|image|>", "images": []},
]


def test_fuzz_native_embed_never_returns_500(fake_model) -> None:
    app = create_app(model=fake_model)
    with TestClient(app) as client:
        for payload in MALFORMED_NATIVE:
            response = client.post("/v1/embed", json=payload)
            assert response.status_code < 500, (
                payload,
                response.status_code,
                response.text,
            )
            assert "error" in response.json() or response.status_code == 200
        for raw in [b"", b"{", b"[]", b"null", b'{"text": 1}']:
            response = client.post(
                "/v1/embed", content=raw, headers={"content-type": "application/json"}
            )
            assert response.status_code < 500, (
                raw,
                response.status_code,
                response.text,
            )
        # multipart with wrong content type / no parts
        response = client.post(
            "/v1/embed",
            content=b"not-a-valid-multipart",
            headers={"content-type": "multipart/form-data; boundary=xyz"},
        )
        assert response.status_code < 500
