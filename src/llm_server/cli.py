from __future__ import annotations

import typer
from rich.console import Console
from rich.table import Table

from llm_server.config import load_models_config
from llm_server.settings import get_settings

app = typer.Typer(add_completion=False, help="Local OpenAI-compatible LLM gateway.")
console = Console()


@app.command("validate-config")
def validate_config() -> None:
    """Validate .env settings and the models YAML registry."""
    settings = get_settings()
    try:
        cfg = load_models_config(settings.config_path)
    except Exception as exc:
        console.print(f"[red]Config invalid:[/red] {exc}")
        raise typer.Exit(code=1) from exc

    table = Table(title=f"Models ({settings.config_path})")
    table.add_column("name")
    table.add_column("type")
    table.add_column("n_ctx")
    table.add_column("ngl")
    table.add_column("path exists")
    for m in cfg.models:
        table.add_row(
            m.name,
            m.type,
            str(m.n_ctx or cfg.defaults.n_ctx),
            str(m.n_gpu_layers),
            "[green]yes[/green]" if m.path.exists() else "[red]no[/red]",
        )
    console.print(table)

    if not settings.llama_server_bin.exists():
        console.print(f"[yellow]warning:[/yellow] llama-server binary not found: {settings.llama_server_bin}")
    if not settings.api_key:
        console.print("[yellow]warning:[/yellow] LLM_API_KEY is empty - auth disabled.")
    console.print("[green]Config OK[/green]")


@app.command("check-gpu")
def check_gpu() -> None:
    """Report NVIDIA GPU memory via NVML."""
    try:
        import pynvml

        pynvml.nvmlInit()
        count = pynvml.nvmlDeviceGetCount()
        for i in range(count):
            h = pynvml.nvmlDeviceGetHandleByIndex(i)
            name = pynvml.nvmlDeviceGetName(h)
            mem = pynvml.nvmlDeviceGetMemoryInfo(h)
            console.print(f"GPU{i} {name}: {mem.used // 1024**2} / {mem.total // 1024**2} MiB used")
        pynvml.nvmlShutdown()
    except Exception as exc:
        console.print(f"[red]NVML unavailable:[/red] {exc}")
        raise typer.Exit(code=1) from exc


@app.command("serve")
def serve() -> None:
    """Start the gateway."""
    import uvicorn

    settings = get_settings()
    uvicorn.run(
        "llm_server.main:create_app",
        factory=True,
        host=settings.host,
        port=settings.port,
        log_level=settings.log_level.lower(),
    )


if __name__ == "__main__":
    app()
