from __future__ import annotations

import time

from prometheus_client import CONTENT_TYPE_LATEST, Counter, Gauge, Histogram, generate_latest
from starlette.requests import Request
from starlette.responses import Response
from starlette.types import ASGIApp, Receive, Scope, Send

REQUESTS = Counter("llm_requests_total", "Total HTTP requests", ["path", "status"])
LATENCY = Histogram("llm_request_seconds", "Request latency in seconds", ["path"])
ACTIVE_MODEL = Gauge("llm_active_model_loaded", "1 if a generation model is loaded", ["model"])
INFLIGHT = Gauge("llm_inflight_requests", "In-flight generation requests")
GPU_MEM_USED = Gauge("llm_gpu_memory_used_bytes", "GPU memory used (bytes)", ["index"])


class MetricsMiddleware:
    def __init__(self, app: ASGIApp) -> None:
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        path = scope.get("path", "")
        start = time.perf_counter()
        status_holder = {"code": 500}

        async def send_wrapper(message: dict) -> None:
            if message["type"] == "http.response.start":
                status_holder["code"] = message["status"]
            await send(message)

        try:
            await self.app(scope, receive, send_wrapper)
        finally:
            LATENCY.labels(path=path).observe(time.perf_counter() - start)
            REQUESTS.labels(path=path, status=str(status_holder["code"])).inc()


def _refresh_runtime_metrics(request: Request) -> None:
    manager = getattr(request.app.state, "manager", None)
    if manager is not None:
        ACTIVE_MODEL.clear()
        active = manager.active
        if active is not None:
            ACTIVE_MODEL.labels(model=active.profile.name).set(1)
            INFLIGHT.set(active.inflight)
        else:
            INFLIGHT.set(0)
    try:
        import pynvml

        pynvml.nvmlInit()
        for i in range(pynvml.nvmlDeviceGetCount()):
            handle = pynvml.nvmlDeviceGetHandleByIndex(i)
            GPU_MEM_USED.labels(index=str(i)).set(pynvml.nvmlDeviceGetMemoryInfo(handle).used)
        pynvml.nvmlShutdown()
    except Exception:
        pass


async def metrics_endpoint(request: Request) -> Response:
    _refresh_runtime_metrics(request)
    return Response(content=generate_latest(), media_type=CONTENT_TYPE_LATEST)
