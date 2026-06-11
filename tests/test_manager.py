from __future__ import annotations

import asyncio
import time
from types import SimpleNamespace

import httpx
import pytest

from llm_server.config import ModelsConfig
from llm_server.process_manager import LlamaServerProcess, ModelManager
from llm_server.settings import AppSettings


def _proc() -> LlamaServerProcess:
    from llm_server.config import ModelProfile

    profile = ModelProfile(name="gen", type="generation", path="x.gguf")
    return LlamaServerProcess(profile, "127.0.0.1", 8081)


def test_lease_reserves_and_releases() -> None:
    proc = _proc()
    assert proc.inflight == 0
    lease = proc.lease()
    assert proc.inflight == 1
    lease.release()
    assert proc.inflight == 0


def test_lease_release_is_idempotent() -> None:
    proc = _proc()
    lease = proc.lease()
    lease.release()
    lease.release()  # second release must be a no-op
    assert proc.inflight == 0


async def test_lease_async_with_releases_on_success() -> None:
    proc = _proc()
    async with proc.lease():
        assert proc.inflight == 1
    assert proc.inflight == 0


async def test_lease_async_with_releases_on_exception() -> None:
    proc = _proc()
    with pytest.raises(ValueError, match="boom"):
        async with proc.lease():
            assert proc.inflight == 1
            raise ValueError("boom")
    assert proc.inflight == 0  # released even when the body raises


def test_inflight_is_read_only() -> None:
    proc = _proc()
    with pytest.raises(AttributeError):
        proc.inflight = 5  # type: ignore[misc]


def _manager(drain_timeout_s: float = 5.0) -> ModelManager:
    settings = AppSettings()
    settings.drain_timeout_s = drain_timeout_s
    config = ModelsConfig.model_validate(
        {"models": [{"name": "gen", "type": "generation", "path": "x.gguf"}]}
    )
    return ModelManager(settings, config, httpx.AsyncClient())


class FakeProc:
    def __init__(self, inflight: int = 0) -> None:
        self.inflight = inflight
        self.profile = SimpleNamespace(name="gen")
        self.stopped = False

    async def stop(self) -> None:
        self.stopped = True


async def test_drain_and_stop_waits_for_inflight() -> None:
    mgr = _manager(drain_timeout_s=5.0)
    proc = FakeProc(inflight=1)

    async def release_later() -> None:
        await asyncio.sleep(0.2)
        proc.inflight = 0

    start = time.monotonic()
    releaser = asyncio.create_task(release_later())
    await mgr._drain_and_stop(proc)  # type: ignore[arg-type]
    await releaser

    assert proc.stopped is True
    assert time.monotonic() - start >= 0.2  # it actually waited for the slot to drain
    await mgr.shutdown()


async def test_drain_and_stop_honors_timeout() -> None:
    mgr = _manager(drain_timeout_s=0.3)
    proc = FakeProc(inflight=1)  # never released

    start = time.monotonic()
    await mgr._drain_and_stop(proc)  # type: ignore[arg-type]
    elapsed = time.monotonic() - start

    assert proc.stopped is True  # stopped anyway after timeout
    assert 0.25 <= elapsed < 2.0
    await mgr.shutdown()


async def test_evict_loop_survives_errors() -> None:
    mgr = _manager()

    class Bomb:
        profile = SimpleNamespace(name="boom")

        @property
        def inflight(self) -> int:
            raise RuntimeError("boom")

    mgr._active = Bomb()  # type: ignore[assignment]
    mgr.start_eviction(interval_s=0.02)
    await asyncio.sleep(0.1)

    assert mgr._evict_task is not None
    assert not mgr._evict_task.done()  # one bad iteration must not kill the loop

    mgr._active = None
    await mgr.shutdown()
