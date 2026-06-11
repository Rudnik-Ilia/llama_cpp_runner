from __future__ import annotations

from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class AppSettings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="LLM_", env_file=".env", extra="ignore")

    api_key: str = Field(default="", description="Bearer key required for /v1/* (empty disables auth).")
    host: str = "0.0.0.0"
    port: int = 8080

    config_path: Path = Path("config/models.yaml")
    llama_server_bin: Path = Path("bin/llama-server.exe")

    spawn_host: str = "127.0.0.1"
    port_range_start: int = 8081
    port_range_end: int = 8181
    startup_timeout_s: float = 120.0
    drain_timeout_s: float = 300.0

    log_level: str = "INFO"
    log_json: bool = False


def get_settings() -> AppSettings:
    return AppSettings()
