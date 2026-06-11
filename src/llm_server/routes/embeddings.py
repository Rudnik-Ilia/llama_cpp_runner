from __future__ import annotations

from typing import Any

from fastapi import APIRouter, HTTPException, Request

router = APIRouter()


@router.post("/embeddings")
async def create_embeddings(request: Request) -> dict[str, Any]:
    body: dict[str, Any] = await request.json()
    name = body.get("model")
    if not name:
        raise HTTPException(status_code=400, detail="Field 'model' is required.")

    raw_input = body.get("input")
    if raw_input is None:
        raise HTTPException(status_code=400, detail="Field 'input' is required.")
    inputs = [raw_input] if isinstance(raw_input, str) else list(raw_input)

    try:
        return await request.app.state.embeddings.embed(name, inputs)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=f"Unknown embedding model: {name}") from exc
