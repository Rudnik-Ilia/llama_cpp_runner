from __future__ import annotations

from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, Field, model_validator


class Defaults(BaseModel):
    idle_ttl_seconds: int = 300
    n_ctx: int = 4096


class SamplingDefaults(BaseModel):
    model_config = {"extra": "allow"}

    temperature: float | None = None
    top_p: float | None = None
    top_k: int | None = None
    min_p: float | None = None
    repeat_penalty: float | None = None
    max_tokens: int | None = None

    def as_dict(self) -> dict[str, Any]:
        return {k: v for k, v in self.model_dump(exclude_none=True).items()}


class ModelProfile(BaseModel):
    name: str
    type: Literal["generation", "embedding"]
    path: Path

    n_ctx: int | None = None
    idle_ttl_seconds: int | None = None
    sampling: SamplingDefaults = Field(default_factory=SamplingDefaults)

    # generation (llama-server) knobs
    n_gpu_layers: int = 99
    n_parallel: int = 1
    flash_attn: bool = True
    cache_type_k: str | None = None
    cache_type_v: str | None = None
    extra_flags: list[str] = Field(default_factory=list)

    # embedding (llama-cpp-python) knobs
    n_threads: int | None = None

    @model_validator(mode="after")
    def _check_embedding(self) -> ModelProfile:
        if self.type == "embedding":
            self.n_gpu_layers = 0
        return self

    def server_args(self, *, bin_path: Path, host: str, port: int, default_n_ctx: int) -> list[str]:
        n_ctx = self.n_ctx or default_n_ctx
        args = [
            str(bin_path),
            "-m",
            str(self.path),
            "-ngl",
            str(self.n_gpu_layers),
            "-c",
            str(n_ctx),
            "--host",
            host,
            "--port",
            str(port),
            "--parallel",
            str(self.n_parallel),
            "--cont-batching",
        ]
        if self.flash_attn:
            args.append("--flash-attn")
        if self.cache_type_k:
            args += ["--cache-type-k", self.cache_type_k]
        if self.cache_type_v:
            args += ["--cache-type-v", self.cache_type_v]
        args += self.extra_flags
        return args


class ModelsConfig(BaseModel):
    defaults: Defaults = Field(default_factory=Defaults)
    models: list[ModelProfile]

    @model_validator(mode="after")
    def _unique_names(self) -> ModelsConfig:
        names = [m.name for m in self.models]
        dupes = {n for n in names if names.count(n) > 1}
        if dupes:
            raise ValueError(f"Duplicate model names: {sorted(dupes)}")
        return self

    def get(self, name: str) -> ModelProfile | None:
        return next((m for m in self.models if m.name == name), None)

    def ttl_for(self, profile: ModelProfile) -> int:
        return profile.idle_ttl_seconds or self.defaults.idle_ttl_seconds


def load_models_config(path: Path) -> ModelsConfig:
    if not path.exists():
        raise FileNotFoundError(f"Models config not found: {path}")
    raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    return ModelsConfig.model_validate(raw)
