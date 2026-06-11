from __future__ import annotations

import json
from types import SimpleNamespace

import httpx
import pytest
import respx
from fastapi import HTTPException
from fastapi.responses import StreamingResponse

from llm_server.config import SamplingDefaults
from llm_server.process_manager import ModelLease
from llm_server.proxy import forward_generation


class FakeProc:
    def __init__(self) -> None:
        self.base_url = "http://upstream"
        self._inflight = 0
        self.profile = SimpleNamespace(name="gen", sampling=SamplingDefaults(temperature=0.5))

    @property
    def inflight(self) -> int:
        return self._inflight

    def touch(self) -> None:
        pass


class FakeManager:
    def __init__(self, proc: FakeProc | None) -> None:
        self._proc = proc
        self.active = proc

    async def ensure_generation(self, name: str) -> ModelLease:
        if self._proc is None:
            raise KeyError(name)
        return ModelLease(self._proc)  # type: ignore[arg-type]


@respx.mock
async def test_forward_non_stream_applies_defaults_and_releases_slot() -> None:
    route = respx.post("http://upstream/v1/chat/completions").mock(
        return_value=httpx.Response(200, json={"id": "1", "object": "chat.completion"})
    )
    proc = FakeProc()
    async with httpx.AsyncClient() as client:
        resp = await forward_generation(
            FakeManager(proc), client, "/v1/chat/completions", {"model": "gen", "messages": []}
        )
    assert resp.status_code == 200
    sent = json.loads(route.calls.last.request.content)
    assert sent["temperature"] == 0.5  # default injected
    assert proc.inflight == 0  # slot released after non-stream request


@respx.mock
async def test_forward_non_json_upstream_relayed_verbatim() -> None:
    respx.post("http://upstream/v1/chat/completions").mock(
        return_value=httpx.Response(500, text="internal engine error", headers={"content-type": "text/plain"})
    )
    proc = FakeProc()
    async with httpx.AsyncClient() as client:
        resp = await forward_generation(
            FakeManager(proc), client, "/v1/chat/completions", {"model": "gen", "messages": []}
        )
    assert resp.status_code == 500
    assert resp.body == b"internal engine error"
    assert proc.inflight == 0


async def test_unknown_model_raises_404() -> None:
    async with httpx.AsyncClient() as client:
        with pytest.raises(HTTPException) as exc:
            await forward_generation(FakeManager(None), client, "/v1/chat/completions", {"model": "nope"})
    assert exc.value.status_code == 404


async def test_missing_model_raises_400() -> None:
    async with httpx.AsyncClient() as client:
        with pytest.raises(HTTPException) as exc:
            await forward_generation(FakeManager(FakeProc()), client, "/v1/chat/completions", {})
    assert exc.value.status_code == 400


@respx.mock
async def test_forward_stream_reserves_slot_before_iteration() -> None:
    respx.post("http://upstream/v1/chat/completions").mock(
        return_value=httpx.Response(200, content=b"data: {}\n\ndata: [DONE]\n\n")
    )
    proc = FakeProc()
    async with httpx.AsyncClient() as client:
        resp = await forward_generation(
            FakeManager(proc), client, "/v1/chat/completions", {"model": "gen", "stream": True}
        )
        assert isinstance(resp, StreamingResponse)
        # Critical: the slot is held BEFORE the body is iterated, so a swap/eviction
        # cannot kill the engine mid-stream.
        assert proc.inflight == 1
        body = b"".join([chunk async for chunk in resp.body_iterator])
        assert proc.inflight == 0  # released once the stream completes
    assert b"[DONE]" in body
