from __future__ import annotations

from collections.abc import AsyncIterator
from typing import Any

import httpx
from fastapi import HTTPException
from fastapi.responses import Response, StreamingResponse

from llm_server.logging import get_logger
from llm_server.process_manager import ModelLease, ModelManager, ModelStartupError

log = get_logger(__name__)


def _apply_sampling_defaults(body: dict[str, Any], defaults: dict[str, Any]) -> dict[str, Any]:
    for key, value in defaults.items():
        body.setdefault(key, value)
    return body


async def forward_generation(
    manager: ModelManager,
    client: httpx.AsyncClient,
    upstream_path: str,
    body: dict[str, Any],
) -> Response | StreamingResponse:
    name = body.get("model")
    if not name:
        raise HTTPException(status_code=400, detail="Field 'model' is required.")

    # ensure_generation hands back a reserved lease; releasing it is structural
    # (``async with`` here, or the streaming generator holds it for its lifetime).
    try:
        lease = await manager.ensure_generation(name)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=f"Unknown generation model: {name}") from exc
    except ModelStartupError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc

    try:
        body = _apply_sampling_defaults(body, lease.profile.sampling.as_dict())
        url = f"{lease.base_url}{upstream_path}"

        if body.get("stream"):
            # The generator owns the lease and releases it when the stream finishes
            # or the client disconnects.
            return StreamingResponse(
                _stream_upstream(client, url, body, lease),
                media_type="text/event-stream",
            )
    except BaseException:
        lease.release()
        raise

    async with lease:
        resp = await client.post(url, json=body, timeout=None)
        # Relay the upstream body and status verbatim; do not assume valid JSON so that
        # llama-server error pages / empty bodies reach the client with the real status.
        return Response(
            content=resp.content,
            status_code=resp.status_code,
            media_type=resp.headers.get("content-type"),
        )


async def _stream_upstream(
    client: httpx.AsyncClient,
    url: str,
    body: dict[str, Any],
    lease: ModelLease,
) -> AsyncIterator[bytes]:
    async with lease:
        async with client.stream("POST", url, json=body, timeout=None) as resp:
            async for chunk in resp.aiter_raw():
                yield chunk
