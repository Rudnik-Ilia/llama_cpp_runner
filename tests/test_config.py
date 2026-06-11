from __future__ import annotations

from pathlib import Path

import pytest

from llm_server.config import ModelsConfig, load_models_config

VALID = """
defaults:
  idle_ttl_seconds: 120
  n_ctx: 8192
models:
  - name: gen
    type: generation
    path: D:/models/gen.gguf
    n_parallel: 3
    cache_type_k: q8_0
    cache_type_v: q8_0
  - name: emb
    type: embedding
    path: D:/models/emb.gguf
"""


def _write(tmp_path: Path, text: str) -> Path:
    p = tmp_path / "models.yaml"
    p.write_text(text, encoding="utf-8")
    return p


def test_load_valid(tmp_path: Path) -> None:
    cfg = load_models_config(_write(tmp_path, VALID))
    assert {m.name for m in cfg.models} == {"gen", "emb"}
    assert cfg.ttl_for(cfg.get("gen")) == 120


def test_embedding_forces_no_gpu_layers(tmp_path: Path) -> None:
    cfg = load_models_config(_write(tmp_path, VALID))
    assert cfg.get("emb").n_gpu_layers == 0


def test_duplicate_names_rejected() -> None:
    with pytest.raises(ValueError, match="Duplicate"):
        ModelsConfig.model_validate(
            {"models": [
                {"name": "x", "type": "generation", "path": "a.gguf"},
                {"name": "x", "type": "generation", "path": "b.gguf"},
            ]}
        )


def test_server_args_contains_perf_flags(tmp_path: Path) -> None:
    cfg = load_models_config(_write(tmp_path, VALID))
    args = cfg.get("gen").server_args(
        bin_path=Path("bin/llama-server.exe"), host="127.0.0.1", port=8081, default_n_ctx=4096
    )
    assert "--cont-batching" in args
    assert "--flash-attn" in args
    assert args[args.index("--parallel") + 1] == "3"
    assert args[args.index("--cache-type-k") + 1] == "q8_0"
    assert args[args.index("-c") + 1] == "4096"
