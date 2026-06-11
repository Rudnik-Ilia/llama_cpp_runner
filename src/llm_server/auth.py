from __future__ import annotations

import secrets

from starlette.requests import Request
from starlette.responses import JSONResponse
from starlette.types import ASGIApp, Receive, Scope, Send

PROTECTED_PREFIX = "/v1"


class AuthMiddleware:
    """Requires a Bearer API key for /v1/* routes. Disabled when api_key is empty."""

    def __init__(self, app: ASGIApp, api_key: str) -> None:
        self.app = app
        self.api_key = api_key

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http" or not self.api_key:
            await self.app(scope, receive, send)
            return

        path = scope.get("path", "")
        if not path.startswith(PROTECTED_PREFIX):
            await self.app(scope, receive, send)
            return

        request = Request(scope, receive)
        header = request.headers.get("authorization", "")
        token = header[7:] if header.lower().startswith("bearer ") else ""
        if not secrets.compare_digest(token, self.api_key):
            response = JSONResponse(
                {"error": {"message": "Invalid API key.", "type": "invalid_request_error", "code": "invalid_api_key"}},
                status_code=401,
            )
            await response(scope, receive, send)
            return

        await self.app(scope, receive, send)
