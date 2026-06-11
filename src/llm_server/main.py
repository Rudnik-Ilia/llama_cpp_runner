from __future__ import annotations

from contextlib import asynccontextmanager

import httpx
from fastapi import FastAPI

from llm_server.auth import AuthMiddleware
from llm_server.config import load_models_config
from llm_server.embeddings import EmbeddingService
from llm_server.logging import configure_logging, get_logger
from llm_server.metrics import MetricsMiddleware, metrics_endpoint
from llm_server.process_manager import ModelManager
from llm_server.routes import chat, embeddings, health, models
from llm_server.settings import get_settings

log = get_logger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    settings = get_settings()
    configure_logging(settings.log_level, settings.log_json)
    config = load_models_config(settings.config_path)

    client = httpx.AsyncClient()
    manager = ModelManager(settings, config, client)
    embedding_service = EmbeddingService(config)

    app.state.settings = settings
    app.state.config = config
    app.state.client = client
    app.state.manager = manager
    app.state.embeddings = embedding_service
    manager.start_eviction()
    log.info("gateway.startup", models=[m.name for m in config.models])
    try:
        yield
    finally:
        await manager.shutdown()
        await client.aclose()
        log.info("gateway.shutdown")


def create_app() -> FastAPI:
    settings = get_settings()
    app = FastAPI(title="local-llm-server", version="0.1.0", lifespan=lifespan)

    app.add_middleware(MetricsMiddleware)
    app.add_middleware(AuthMiddleware, api_key=settings.api_key)

    app.include_router(health.router)
    app.include_router(models.router, prefix="/v1")
    app.include_router(chat.router, prefix="/v1")
    app.include_router(embeddings.router, prefix="/v1")
    app.add_route("/metrics", metrics_endpoint, methods=["GET"])
    return app
