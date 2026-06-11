from __future__ import annotations

import asyncio
import socket
import time

import httpx

from llm_server.config import ModelProfile, ModelsConfig
from llm_server.logging import get_logger
from llm_server.settings import AppSettings

log = get_logger(__name__)


class ModelStartupError(RuntimeError):
    pass


class LlamaServerProcess:
    """A single managed llama-server subprocess bound to one generation model.

    The in-flight counter is private: it is mutated only through :class:`ModelLease`,
    so the "reserve before use, release exactly once" invariant lives in one place.
    """

    def __init__(self, profile: ModelProfile, host: str, port: int) -> None:
        self.profile = profile
        self.host = host
        self.port = port
        self.proc: asyncio.subprocess.Process | None = None
        self.last_used: float = time.monotonic()
        self._inflight: int = 0

    @property
    def base_url(self) -> str:
        return f"http://{self.host}:{self.port}"

    @property
    def inflight(self) -> int:
        """Number of reserved slots. Read-only; mutate via :class:`ModelLease`."""
        return self._inflight

    def lease(self) -> ModelLease:
        """Reserve one in-flight slot and return a lease that releases it on exit.

        The reservation happens synchronously here, so callers can reserve atomically
        (no ``await`` between a liveness check and the reservation).
        """
        return ModelLease(self)

    def is_alive(self) -> bool:
        return self.proc is not None and self.proc.returncode is None

    def touch(self) -> None:
        self.last_used = time.monotonic()

    async def start(self, settings: AppSettings, default_n_ctx: int, client: httpx.AsyncClient) -> None:
        args = self.profile.server_args(
            bin_path=settings.llama_server_bin,
            host=self.host,
            port=self.port,
            default_n_ctx=default_n_ctx,
        )
        log.info("llama_server.start", model=self.profile.name, port=self.port, args=args)
        self.proc = await asyncio.create_subprocess_exec(*args)
        await self._wait_healthy(client, settings.startup_timeout_s)
        self.touch()
        log.info("llama_server.ready", model=self.profile.name, port=self.port)

    async def _wait_healthy(self, client: httpx.AsyncClient, timeout_s: float) -> None:
        deadline = time.monotonic() + timeout_s
        while time.monotonic() < deadline:
            if not self.is_alive():
                raise ModelStartupError(f"llama-server for {self.profile.name} exited during startup")
            try:
                resp = await client.get(f"{self.base_url}/health", timeout=2.0)
                if resp.status_code == 200:
                    return
            except httpx.HTTPError:
                pass
            await asyncio.sleep(0.5)
        await self.stop()
        raise ModelStartupError(f"llama-server for {self.profile.name} not healthy within {timeout_s}s")

    async def stop(self) -> None:
        if self.proc is None or self.proc.returncode is not None:
            return
        log.info("llama_server.stop", model=self.profile.name, port=self.port)
        self.proc.terminate()
        try:
            await asyncio.wait_for(self.proc.wait(), timeout=10.0)
        except TimeoutError:
            self.proc.kill()
            await self.proc.wait()


class ModelLease:
    """An async-context-manager handle for one reserved in-flight slot.

    Creating a lease reserves the slot; leaving the ``async with`` block (or calling
    :meth:`release`) frees it exactly once. The slot keeps the engine alive against
    swap/eviction for the whole lifetime of the lease, so a streaming generator can
    simply hold the lease for as long as it streams.
    """

    def __init__(self, proc: LlamaServerProcess) -> None:
        self._proc = proc
        self._released = False
        proc._inflight += 1
        proc.touch()

    @property
    def profile(self) -> ModelProfile:
        return self._proc.profile

    @property
    def base_url(self) -> str:
        return self._proc.base_url

    async def __aenter__(self) -> ModelLease:
        return self

    async def __aexit__(self, *exc_info: object) -> bool:
        self.release()
        return False

    def release(self) -> None:
        if self._released:
            return
        self._released = True
        self._proc._inflight -= 1
        self._proc.touch()


def _is_port_free(host: str, port: int) -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        return sock.connect_ex((host, port)) != 0


class ModelManager:
    """Keeps a single active generation model loaded, swapping on demand."""

    def __init__(self, settings: AppSettings, config: ModelsConfig, client: httpx.AsyncClient) -> None:
        self._settings = settings
        self._config = config
        self._client = client
        self._active: LlamaServerProcess | None = None
        self._swap_lock = asyncio.Lock()
        self._evict_task: asyncio.Task[None] | None = None

    @property
    def active(self) -> LlamaServerProcess | None:
        return self._active

    def _allocate_port(self) -> int:
        for port in range(self._settings.port_range_start, self._settings.port_range_end + 1):
            if _is_port_free(self._settings.spawn_host, port):
                return port
        raise ModelStartupError("No free port available for llama-server")

    async def ensure_generation(self, name: str) -> ModelLease:
        """Return a ready engine for ``name`` as a reserved :class:`ModelLease`.

        The lease holds one in-flight slot; the caller releases it structurally via
        ``async with`` (or by handing it to a streaming generator). Reserving here
        (with no ``await`` between the liveness check and ``proc.lease()``) keeps the
        model safe from swap/eviction until the request completes.
        """
        profile = self._config.get(name)
        if profile is None or profile.type != "generation":
            raise KeyError(name)

        active = self._active
        if active is not None and active.profile.name == name and active.is_alive():
            return active.lease()

        async with self._swap_lock:
            active = self._active
            if active is not None and active.profile.name == name and active.is_alive():
                return active.lease()
            if active is not None:
                self._active = None
                await self._drain_and_stop(active)

            port = self._allocate_port()
            proc = LlamaServerProcess(profile, self._settings.spawn_host, port)
            await proc.start(self._settings, self._config.defaults.n_ctx, self._client)
            self._active = proc
            return proc.lease()

    async def _drain_and_stop(self, proc: LlamaServerProcess) -> None:
        deadline = time.monotonic() + self._settings.drain_timeout_s
        # Poll: inflight is decremented by request coroutines we do not own, so there is
        # no single Event to await here.
        while proc.inflight > 0 and time.monotonic() < deadline:  # noqa: ASYNC110
            await asyncio.sleep(0.1)
        if proc.inflight > 0:
            log.warning("model.drain_timeout", model=proc.profile.name, inflight=proc.inflight)
        await proc.stop()

    def start_eviction(self, interval_s: float = 15.0) -> None:
        if self._evict_task is None:
            self._evict_task = asyncio.create_task(self._evict_loop(interval_s))

    async def _evict_loop(self, interval_s: float) -> None:
        while True:
            await asyncio.sleep(interval_s)
            try:
                proc = self._active
                if proc is None or proc.inflight > 0:
                    continue
                ttl = self._config.ttl_for(proc.profile)
                if time.monotonic() - proc.last_used <= ttl:
                    continue
                async with self._swap_lock:
                    if (
                        self._active is proc
                        and proc.inflight == 0
                        and time.monotonic() - proc.last_used > ttl
                    ):
                        # Null synchronously (no await) before stopping so the fast path
                        # cannot hand this process to a new request mid-shutdown.
                        self._active = None
                        log.info("model.evict_idle", model=proc.profile.name, idle_ttl=ttl)
                        await proc.stop()
            except Exception:
                log.exception("model.evict_loop_error")

    async def shutdown(self) -> None:
        if self._evict_task is not None:
            self._evict_task.cancel()
            try:
                await self._evict_task
            except asyncio.CancelledError:
                pass
            self._evict_task = None
        if self._active is not None:
            await self._active.stop()
            self._active = None
