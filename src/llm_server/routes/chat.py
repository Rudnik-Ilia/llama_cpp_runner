from __future__ import annotations

from typing import Any

from fastapi import APIRouter, Request
from fastapi.responses import Response, StreamingResponse

from llm_server.proxy import forward_generation

router = APIRouter()


@router.post("/chat/completions", response_model=None)
async def chat_completions(request: Request) -> Response | StreamingResponse:
    body: dict[str, Any] = await request.json()
    return await forward_generation(request.app.state.manager, request.app.state.client, "/v1/chat/completions", body)


@router.post("/completions", response_model=None)
async def completions(request: Request) -> Response | StreamingResponse:
    body: dict[str, Any] = await request.json()
    return await forward_generation(request.app.state.manager, request.app.state.client, "/v1/completions", body)
