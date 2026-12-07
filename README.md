# Joy Local AI

Run AI models on your own computer. One Rust program that can stand in for Ollama or LM Studio:

- **Ollama's API** (`/api/chat`, `/api/generate`, `/api/tags`, `/api/pull`, `/api/embed`…), and when
  Ollama itself isn't running it also answers on Ollama's port, 11434, so apps made for Ollama work
  unchanged. Models you already pulled with Ollama are used where they are: nothing is downloaded twice.
- **OpenAI's API** at `/v1` (`chat/completions` with tool calling enforced by grammar, so small models
  still make valid tool calls; JSON output; `completions`; `embeddings`; `models`).
- **Its own studio** at <http://127.0.0.1:33090/>: installed and running models, downloads from Hugging
  Face and the Ollama library, chat with every sampling setting, speed tests, MCP servers and agents.
- **MCP both ways**: chats can use MCP servers' tools (the engine runs them), and the engine is an MCP
  server itself at `/mcp` (or `joy-engine mcp` over stdio).
- **A2A agents** at `/a2a/<name>`.
- llama.cpp runs inside the program, on the graphics card through Vulkan (Windows, Linux) or Metal
  (macOS), or on the processor.

It is the local AI of [JoyCreate](https://github.com/DisciplesofLove) (the Rust and Electron apps start
it) and of Joy OS, where the same requests are answered on the same port.

## Run

    joy-engine serve                 the engine and studio on http://127.0.0.1:33090/
    joy-engine list                  the models it can serve
    joy-engine model                 the model used when a request names none, and why
    joy-engine use NAME              always use NAME when a request names none ("" to stop)
    joy-engine bench [--model NAME]  speed test: reads a fixed text, writes 64 tokens
    joy-engine devices               the graphics cards and processors llama.cpp sees
    joy-engine mcp                   stdio MCP bridge to a running engine

`serve` options: `--host`, `--port` (33090), `--ctx` (32768), `--gpu-layers` (999 = all),
`--keep-alive SECONDS` (900), `--models DIR` (more folders to look in).

Settings from the environment: `JOY_ENGINE_PORT`, `JOY_ENGINE_OLLAMA_PORT` (11434; `0` turns the
Ollama stand-in off), `JOY_ENGINE_MODELS_DIR` (where pulled models go: `D:\JoyModels` when there is a
D: drive, else the app data folder), `JOY_ENGINE_MODELS` (more folders), `JOY_ENGINE_CTX`,
`JOY_ENGINE_GPU_LAYERS`, `JOY_ENGINE_KEEP_ALIVE`, `JOY_ENGINE_MAX_MODELS` (3 loaded at once),
`JOY_ENGINE_BUDGET_GB` (how big a model counts as fitting; half the memory by default), `JOY_MODEL`
(the default model), `JOY_ENGINE_DEBUG`.

### Which model answers

A request that names a model gets that model. One that names none gets `$JOY_MODEL`, else the one
pinned with `joy-engine use`, else the biggest chat model that fits in half the memory, else the
smallest. Models load on their first request (or `POST /v1/engine/load`) and unload after the
keep-alive time.

## Engine requests

| Request | What it does |
|---|---|
| `GET /v1/engine/status` | version, loaded models, settings, default model |
| `POST /v1/engine/load {model?}` | load a model now |
| `POST /v1/engine/unload {model?}` | unload one, or all |
| `GET`/`PUT /v1/engine/default` | the default model and why; pin one |
| `POST`/`GET /v1/engine/bench` | run a speed test; earlier results |
| `GET /v1/engine/search?q=` / `files?repo=` | GGUF models on Hugging Face and their sizes |
| `GET /v1/engine/pulls` | downloads and how far they are |
| `GET /v1/engine/presets` | named variants of a model (system prompt, settings, LoRA) |
| `GET /v1/mcp/servers`, `PUT`/`DELETE /v1/mcp/servers/NAME` | MCP servers chats can use |
| `GET /v1/agents`, `PUT`/`DELETE /v1/agents/NAME` | A2A agents |

## Build

Windows (needs the Visual Studio C++ Build Tools with CMake, and the Vulkan SDK for the graphics card):

    ./build.ps1          # release build in D:\jet or ~\.jet
    ./build.ps1 -Cpu     # processor only
    ./build.ps1 -Test

Linux and macOS:

    cargo build --release                              # Vulkan (Linux: libvulkan-dev, glslc)
    cargo build --release --no-default-features        # processor only
    cargo build --release --no-default-features --features metal   # macOS

Programs for Windows, Linux and macOS are attached to each tagged release (`v*`) with a
`SHA256SUMS.txt`.

Licence: Apache-2.0 (see `LICENSE`). llama.cpp is MIT licensed.
