# local-llm-server

A local, **OpenAI-compatible** API gateway for running **GGUF** language models on
**Windows** with an **NVIDIA** GPU. Point any OpenAI client (Cursor, Continue, the
`openai` SDK, LangChain, your own agent) at this server and run everything privately on
your own machine.

> Подробная документация на русском языке — в папке [`docs/`](docs/README.md).

---

## Table of contents

1. [What it is](#1-what-it-is)
2. [Architecture](#2-architecture)
3. [How a request flows](#3-how-a-request-flows)
4. [Requirements](#4-requirements)
5. [Installation](#5-installation)
6. [Getting the llama-server binary](#6-getting-the-llama-server-binary)
7. [Configuration](#7-configuration)
8. [Running the server](#8-running-the-server)
9. [Using the API](#9-using-the-api)
10. [Observability](#10-observability)
11. [Performance tuning for 6 GB VRAM](#11-performance-tuning-for-6-gb-vram)
12. [Project layout](#12-project-layout)
13. [Development](#13-development)
14. [Troubleshooting](#14-troubleshooting)
15. [FAQ](#15-faq)
16. [License](#16-license)

---

## 1. What it is

This project is a **thin control-plane + reverse-proxy**, not an inference engine.

- **Generation** (chat / completions) is handled by the native **`llama-server`** binary
  from [llama.cpp](https://github.com/ggml-org/llama.cpp). It is the fastest option on
  consumer NVIDIA hardware and supports continuous batching, flash-attention and
  KV-cache quantization.
- **Embeddings** are served in-process by **`llama-cpp-python`** on the **CPU**, so they
  never compete with generation for your limited VRAM.
- **FastAPI** ties it together: OpenAI-compatible routing, model lifecycle management,
  API-key auth, and Prometheus metrics.

### Design decisions

| Concern | Decision | Rationale |
|---|---|---|
| Engine | native `llama-server` | maximum tokens/sec on NVIDIA |
| Embeddings | `llama-cpp-python` on CPU | keeps VRAM free for generation |
| Multiple models | **swap-on-demand** | only ~6 GB VRAM; one gen model fits at a time |
| Concurrency | `--parallel` + continuous batching | handles 1–3 simultaneous requests |
| Config | YAML registry + `.env` | declarative, reproducible |
| Runtime | native Windows + `uv` | lowest RAM overhead (no WSL/Docker VM) |

**Swap-on-demand** means: you can declare many models, but only one generation model is
resident in VRAM at any moment. The gateway routes by the `model` field of each request,
lazily starts the matching `llama-server`, and shuts down an idle model after a TTL.

---

## 2. Architecture

```mermaid
flowchart LR
    client["OpenAI client / agent"] -->|HTTP /v1/*| gw["FastAPI gateway\n(auth, routing, metrics)"]
    gw -->|chat / completions| mgr["ModelManager\n(swap-on-demand + TTL)"]
    mgr -->|spawns / proxies| ls["llama-server.exe\n(CUDA, GPU)"]
    gw -->|embeddings| emb["EmbeddingService\nllama-cpp-python (CPU)"]
```

Components (in `src/llm_server/`):

| Module | Responsibility |
|---|---|
| `main.py` | App factory, lifespan, middleware wiring |
| `settings.py` | Environment configuration (`pydantic-settings`) |
| `config.py` | YAML model registry + validation, builds `llama-server` args |
| `process_manager.py` | Spawns/stops `llama-server`, health checks, swap lock, idle eviction, crash recovery |
| `proxy.py` | Forwards chat/completions, applies sampling defaults, streams SSE |
| `embeddings.py` | Lazy CPU embeddings via `llama-cpp-python` |
| `auth.py` | Bearer API-key middleware for `/v1/*` |
| `metrics.py` | Prometheus metrics + request middleware |
| `routes/` | `health`, `models`, `chat`, `embeddings` endpoints |
| `cli.py` | `validate-config`, `check-gpu`, `serve` |

---

## 3. How a request flows

**Chat / completions:**

1. Client sends `POST /v1/chat/completions` with `{"model": "qwen-4b", ...}`.
2. `AuthMiddleware` validates the Bearer key (if `LLM_API_KEY` is set).
3. `ModelManager.ensure_generation("qwen-4b")`:
   - if that model is already active and alive → reuse it;
   - otherwise acquire the swap lock, stop the previous model, allocate a free port,
     start a new `llama-server`, and wait until its `/health` is green.
4. Sampling defaults from the model profile are injected for any fields the request omits.
5. The request is proxied to the engine. If `"stream": true`, bytes are relayed verbatim
   as Server-Sent Events.
6. In-flight counters prevent the idle-eviction loop from killing a busy model.

**Embeddings:**

1. Client sends `POST /v1/embeddings` with `{"model": "embed", "input": "..."}`.
2. `EmbeddingService` lazily loads the GGUF embedding model on CPU (first call only).
3. Embeddings are computed in a worker thread and returned in OpenAI format.

---

## 4. Requirements

- Windows 10 / 11
- NVIDIA GPU with CUDA drivers (project assumes ~6 GB VRAM)
- Python 3.12+
- [uv](https://docs.astral.sh/uv/) package manager
- A **CUDA build** of `llama-server.exe` (see section 6)
- One or more **GGUF** model files

---

## 5. Installation

Install dependencies into a local virtual environment:

```
uv sync
```

`llama-cpp-python` is installed as a **prebuilt CPU wheel** (no C++ compilation needed);
the wheel index is pinned in `pyproject.toml`.

---

## 6. Getting the llama-server binary

The native engine is not a Python package — download it from llama.cpp releases.

Open the releases page:

```
https://github.com/ggml-org/llama.cpp/releases
```

Download an asset named like `llama-bXXXX-bin-win-cuda-x64.zip`.

Unzip it and copy `llama-server.exe` together with all its `.dll` files into the `bin/`
folder of this project. The final path must match `LLM_LLAMA_SERVER_BIN`
(default `bin/llama-server.exe`).

Verify the engine runs:

```
bin\llama-server.exe --version
```

---

## 7. Configuration

There are two configuration sources: **`.env`** (process/server settings) and
**`config/models.yaml`** (the model registry).

### 7.1 Environment (`.env`)

Create it from the template:

```
copy .env.example .env
```

All variables use the `LLM_` prefix:

| Variable | Default | Description |
|---|---|---|
| `LLM_HOST` | `0.0.0.0` | Gateway bind address (`0.0.0.0` = reachable on LAN) |
| `LLM_PORT` | `8080` | Gateway port |
| `LLM_API_KEY` | _(empty)_ | Bearer key required for `/v1/*`. Empty = auth disabled |
| `LLM_CONFIG_PATH` | `config/models.yaml` | Path to the model registry |
| `LLM_LLAMA_SERVER_BIN` | `bin/llama-server.exe` | Native engine binary |
| `LLM_SPAWN_HOST` | `127.0.0.1` | Host the engines bind to (internal) |
| `LLM_PORT_RANGE_START` | `8081` | First port used for spawned engines |
| `LLM_PORT_RANGE_END` | `8181` | Last port used for spawned engines |
| `LLM_STARTUP_TIMEOUT_S` | `120` | Max seconds to wait for an engine to become healthy |
| `LLM_LOG_LEVEL` | `INFO` | `DEBUG` / `INFO` / `WARNING` / `ERROR` |
| `LLM_LOG_JSON` | `false` | `true` for JSON logs, `false` for console logs |

### 7.2 Model registry (`config/models.yaml`)

```yaml
defaults:
  idle_ttl_seconds: 300   # unload a generation model after N seconds idle
  n_ctx: 16384            # default context if a model omits n_ctx

models:
  - name: qwen-4b         # the value clients pass as "model"
    type: generation      # generation | embedding
    path: D:/models/qwen2.5-4b-instruct-q4_k_m.gguf
    n_ctx: 16384
    n_gpu_layers: 99      # 99 = offload all layers to GPU
    n_parallel: 3         # KV-cache slots for concurrent requests
    flash_attn: true
    cache_type_k: q8_0    # quantize KV cache to save VRAM
    cache_type_v: q8_0
    sampling:             # defaults injected when a request omits them
      temperature: 0.7
      top_p: 0.9

  - name: embed
    type: embedding
    path: D:/models/nomic-embed-text-v1.5.Q8_0.gguf
    n_ctx: 2048
    n_threads: 4          # CPU threads for embeddings
```

#### Field reference

`defaults`:

| Field | Default | Description |
|---|---|---|
| `idle_ttl_seconds` | `300` | Idle timeout before a generation model is unloaded |
| `n_ctx` | `4096` | Fallback context size |

`models[]` (shared):

| Field | Default | Applies to | Description |
|---|---|---|---|
| `name` | _(required)_ | both | Identifier clients send as `model` |
| `type` | _(required)_ | both | `generation` or `embedding` |
| `path` | _(required)_ | both | Absolute path to the `.gguf` file |
| `n_ctx` | `defaults.n_ctx` | both | Context window |
| `idle_ttl_seconds` | `defaults` | generation | Per-model idle timeout override |
| `sampling` | _(none)_ | generation | Default sampling params |

`models[]` (generation, become `llama-server` flags):

| Field | Default | Flag | Description |
|---|---|---|---|
| `n_gpu_layers` | `99` | `-ngl` | Layers offloaded to GPU |
| `n_parallel` | `1` | `--parallel` | Concurrent request slots |
| `flash_attn` | `true` | `--flash-attn` | Flash attention |
| `cache_type_k` | _(none)_ | `--cache-type-k` | KV key cache type (e.g. `q8_0`) |
| `cache_type_v` | _(none)_ | `--cache-type-v` | KV value cache type |
| `extra_flags` | `[]` | _(raw)_ | Any extra `llama-server` flags |

`models[]` (embedding):

| Field | Default | Description |
|---|---|---|
| `n_threads` | _(auto)_ | CPU threads used by `llama-cpp-python` |

> For embedding models `n_gpu_layers` is forced to `0` automatically.

### 7.3 Validate the configuration

```
uv run llm-server validate-config
```

This prints a table of models, shows whether each `.gguf` path exists, and warns if the
engine binary or API key is missing.

Check GPU memory via NVML:

```
uv run llm-server check-gpu
```

---

## 8. Running the server

```
uv run llm-server serve
```

The gateway listens on `LLM_HOST:LLM_PORT` (default `0.0.0.0:8080`). With `0.0.0.0`, other
machines on your LAN can reach it at `http://<windows-ip>:8080/v1`.

> The first request for a model triggers a cold start (the engine loads the weights),
> which takes a few seconds. Subsequent requests are fast until the model is evicted.

---

## 9. Using the API

OpenAI-compatible endpoints (all under `/v1` except health/metrics):

| Method | Path | Auth | Description |
|---|---|---|---|
| POST | `/v1/chat/completions` | yes | Chat (streaming + non-streaming) |
| POST | `/v1/completions` | yes | Text completion |
| POST | `/v1/embeddings` | yes | Embeddings (CPU) |
| GET | `/v1/models` | yes | List configured models |
| GET | `/health` | no | Liveness + active model |
| GET | `/metrics` | no | Prometheus metrics |

### 9.1 curl — chat

```
curl http://localhost:8080/v1/chat/completions -H "Authorization: Bearer change-me" -H "Content-Type: application/json" -d "{\"model\":\"qwen-4b\",\"messages\":[{\"role\":\"user\",\"content\":\"Hello\"}]}"
```

### 9.2 curl — streaming chat

```
curl -N http://localhost:8080/v1/chat/completions -H "Authorization: Bearer change-me" -H "Content-Type: application/json" -d "{\"model\":\"qwen-4b\",\"stream\":true,\"messages\":[{\"role\":\"user\",\"content\":\"Hello\"}]}"
```

### 9.3 curl — embeddings

```
curl http://localhost:8080/v1/embeddings -H "Authorization: Bearer change-me" -H "Content-Type: application/json" -d "{\"model\":\"embed\",\"input\":\"hello world\"}"
```

### 9.4 Python (openai SDK)

```python
from openai import OpenAI

client = OpenAI(base_url="http://localhost:8080/v1", api_key="change-me")

resp = client.chat.completions.create(
    model="qwen-4b",
    messages=[{"role": "user", "content": "Explain GGUF in one sentence."}],
)
print(resp.choices[0].message.content)
```

### 9.5 Point an agent / IDE at it

Set the OpenAI base URL to `http://<host>:8080/v1` and the API key to your `LLM_API_KEY`.
Works with Cursor, Continue, and any OpenAI-compatible client.

---

## 10. Observability

`GET /metrics` exposes Prometheus metrics:

| Metric | Type | Description |
|---|---|---|
| `llm_requests_total{path,status}` | counter | Requests by path and HTTP status |
| `llm_request_seconds{path}` | histogram | Request latency |
| `llm_active_model_loaded{model}` | gauge | `1` when a generation model is resident |
| `llm_inflight_requests` | gauge | In-flight generation requests |
| `llm_gpu_memory_used_bytes{index}` | gauge | GPU memory used per device (via NVML) |

Logs are structured (`structlog`); set `LLM_LOG_JSON=true` to emit JSON for log shippers.

---

## 11. Performance tuning for 6 GB VRAM

VRAM is the hard constraint. Practical guidance:

- **Model size**: a 3–4B model at `Q4_K_M` (~2.5–3 GB) leaves room for a 16k KV cache.
  A 7–8B model usually needs reduced `n_gpu_layers` and/or smaller context.
- **KV-cache quantization**: set `cache_type_k: q8_0` and `cache_type_v: q8_0` to roughly
  halve KV memory at a small quality cost — this is what makes 16k context viable.
- **`n_parallel`**: each slot gets `n_ctx / n_parallel` effective context. With 16k and
  `n_parallel: 3`, each concurrent request sees ~5k tokens. Lower it if you need long
  single-request context.
- **`n_gpu_layers`**: start at `99` (all). If you hit CUDA OOM, lower it so some layers
  run on CPU (slower but fits).
- **Idle eviction**: tune `idle_ttl_seconds` so a model unloads when you stop using it,
  freeing VRAM for the next one.
- **Embeddings on CPU**: keep the embedding model small; remember it also uses your
  limited 8 GB system RAM.

Use `uv run llm-server check-gpu` while a model is loaded to see real memory usage.

---

## 12. Project layout

```
.
├── bin/                      # llama-server.exe + DLLs (you provide)
├── config/
│   └── models.yaml           # model registry
├── src/llm_server/
│   ├── main.py               # FastAPI app factory + lifespan
│   ├── settings.py           # env settings
│   ├── config.py             # YAML registry + validation
│   ├── process_manager.py    # engine lifecycle, swap, eviction
│   ├── proxy.py              # request forwarding + SSE streaming
│   ├── embeddings.py         # CPU embeddings
│   ├── auth.py               # API-key middleware
│   ├── metrics.py            # Prometheus middleware + endpoint
│   ├── logging.py            # structlog setup
│   ├── cli.py                # CLI commands
│   └── routes/               # health, models, chat, embeddings
├── tests/
├── .env.example
└── pyproject.toml
```

---

## 13. Development

Lint:

```
uv run ruff check .
```

Auto-fix lint:

```
uv run ruff check --fix .
```

Run tests:

```
uv run pytest -q
```

Tests use mocked upstreams (`respx`) and do **not** require a real `llama-server` or GGUF
files. Line length is capped at 120 characters (enforced by ruff).

---

## 14. Troubleshooting

| Symptom | Likely cause | Fix |
|---|---|---|
| `validate-config` warns "binary not found" | `llama-server.exe` missing | Place it in `bin/` (section 6) |
| `503` on first request | engine failed to start within timeout | Check the model path; raise `LLM_STARTUP_TIMEOUT_S`; inspect logs |
| `404 Unknown generation model` | `model` not in `models.yaml` or wrong type | Fix the `model` value or the registry |
| `401 Invalid API key` | wrong / missing Bearer header | Send `Authorization: Bearer <LLM_API_KEY>` |
| CUDA out of memory | model + context too big for 6 GB | Lower `n_gpu_layers`, shrink `n_ctx`, enable `cache_type_*: q8_0` |
| Engine never becomes healthy | wrong CUDA build or missing DLLs | Re-download the CUDA `win-cuda` zip and copy all DLLs |
| `No free port available` | port range exhausted | Widen `LLM_PORT_RANGE_START..END` |

---

## 15. FAQ

**Can it serve several models at once?**
Not in VRAM simultaneously — one generation model is resident at a time and the gateway
swaps on demand. Embeddings (CPU) run alongside generation.

**Why not just use the built-in `llama-cpp-python` server?**
The native `llama-server` is faster (real continuous batching, no Python in the hot loop).
This project keeps Python only for the control-plane and CPU embeddings.

**Does it work without a GPU?**
Generation will be slow but functional if you set `n_gpu_layers: 0`. The project is
optimized for NVIDIA, though.

**Is it production-grade?**
It is a single-node, low-concurrency (1–3 requests) private server. For high-concurrency
multi-user production on NVIDIA, use vLLM instead.

---

## 16. License

Released under the [MIT License](LICENSE). Copyright (c) 2026 irudnik.
