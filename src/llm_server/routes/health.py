from __future__ import annotations

from fastapi import APIRouter, Request

router = APIRouter()


@router.get("/health")
async def health(request: Request) -> dict[str, object]:
    manager = request.app.state.manager
    active = manager.active
    return {
        "status": "ok",
        "active_model": active.profile.name if active else None,
    }
