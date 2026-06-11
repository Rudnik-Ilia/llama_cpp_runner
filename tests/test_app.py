from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from llm_server.embeddings import EmbeddingService
from llm_server.main import create_app


@pytest.fixture
def client(monkeypatch: pytest.MonkeyPatch) -> TestClient:
    monkeypatch.setenv("LLM_API_KEY", "")
    monkeypatch.setenv("LLM_CONFIG_PATH", "config/models.yaml")
    with TestClient(create_app()) as c:
        yield c


def test_health(client: TestClient) -> None:
    resp = client.get("/health")
    assert resp.status_code == 200
    assert resp.json()["status"] == "ok"


def test_list_models(client: TestClient) -> None:
    resp = client.get("/v1/models")
    assert resp.status_code == 200
    ids = {m["id"] for m in resp.json()["data"]}
    assert "qwen-4b" in ids and "embed" in ids


def test_metrics(client: TestClient) -> None:
    resp = client.get("/metrics")
    assert resp.status_code == 200
    assert b"llm_requests_total" in resp.content


def test_embeddings_route(client: TestClient, monkeypatch: pytest.MonkeyPatch) -> None:
    async def fake_embed(self: EmbeddingService, name: str, inputs: list[str]) -> dict:
        return {"object": "list", "data": [{"embedding": [0.1], "index": 0}], "model": name}

    monkeypatch.setattr(EmbeddingService, "embed", fake_embed)
    resp = client.post("/v1/embeddings", json={"model": "embed", "input": "hello"})
    assert resp.status_code == 200
    assert resp.json()["data"][0]["embedding"] == [0.1]


def test_auth_enforced(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LLM_API_KEY", "secret")
    monkeypatch.setenv("LLM_CONFIG_PATH", "config/models.yaml")
    with TestClient(create_app()) as c:
        assert c.get("/v1/models").status_code == 401
        assert c.get("/v1/models", headers={"Authorization": "Bearer secret"}).status_code == 200
        assert c.get("/health").status_code == 200  # health is unprotected
