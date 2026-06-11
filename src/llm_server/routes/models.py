from __future__ import annotations

import time

from fastapi import APIRouter, Request

router = APIRouter()


@router.get("/models")
async def list_models(request: Request) -> dict[str, object]:
    config = request.app.state.config
    created = int(time.time())
    data = [
        {"id": m.name, "object": "model", "created": created, "owned_by": "local", "type": m.type}
        for m in config.models
    ]
    return {"object": "list", "data": data}
