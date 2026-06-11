from __future__ import annotations

import asyncio
from typing import TYPE_CHECKING, Any

from llm_server.config import ModelsConfig
from llm_server.logging import get_logger

if TYPE_CHECKING:
    from llama_cpp import Llama

log = get_logger(__name__)


class EmbeddingService:
    """Serves OpenAI-compatible embeddings via llama-cpp-python on CPU (lazy-loaded)."""

    def __init__(self, config: ModelsConfig) -> None:
        self._config = config
        self._models: dict[str, Llama] = {}
        self._load_lock = asyncio.Lock()

    async def _get_model(self, name: str) -> Llama:
        if name in self._models:
            return self._models[name]
        async with self._load_lock:
            if name in self._models:
                return self._models[name]
            profile = self._config.get(name)
            if profile is None or profile.type != "embedding":
                raise KeyError(name)
            llm = await asyncio.to_thread(self._load, profile.path, profile.n_ctx, profile.n_threads)
            self._models[name] = llm
            log.info("embedding.loaded", model=name)
            return llm

    @staticmethod
    def _load(path: Any, n_ctx: int | None, n_threads: int | None) -> Llama:
        from llama_cpp import Llama

        return Llama(model_path=str(path), embedding=True, n_ctx=n_ctx or 2048, n_threads=n_threads, verbose=False)

    async def embed(self, name: str, inputs: list[str]) -> dict[str, Any]:
        llm = await self._get_model(name)
        result = await asyncio.to_thread(llm.create_embedding, inputs)
        result["model"] = name
        return result
