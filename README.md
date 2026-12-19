# Inkling 2 Mini OpenAI-compatible server

Thin FastAPI wrapper around a local MLX Inkling 2 Mini model. It exposes an OpenAI-compatible `/v1/chat/completions` endpoint and separates Inkling's special tags into `reasoning_content`, `content`, and `tool_calls`.

## Files

- `inkling_openai_server.py` - FastAPI app, model loading, tag parser, endpoints
- `serve.py` - uvicorn launcher
- `test_tag_parser.py` - minimal parser self-check

## Requirements

Use a Python environment that supports Inkling 2 Mini (MLX + the Inkling model classes in `transformers`/`mlx-lm`). Install dependencies:

```sh
uv sync
```

If your environment does not already include Inkling support, install the compatible `mlx-lm` and `transformers` versions first.

## Usage

Run with an environment that already has the Inkling-compatible dependencies:

```sh
cd inkling-mlx-server
uv run --with fastapi --with uvicorn --with "git+https://github.com/jundot/mlx-lm@inkling2-mini" \
  python3 serve.py --host 127.0.0.1 --port 8080
```

Or run it without cloning, via uvx:

```sh
INKLING_MODEL_PATH=/path/to/Inkling-2-Mini \
  uvx --from git+https://github.com/extreajp/inkling-mlx-server serve-inkling
```

The server has no authentication, so it binds to localhost by default.
Pass `--host 0.0.0.0` only if you intend to expose it on your LAN.

If dependencies are already installed in the active Python environment, this also works:

```sh
cd inkling-mlx-server
python3 serve.py --host 127.0.0.1 --port 8080
```

Environment variables:

- `INKLING_MODEL_PATH` - model directory (default: `../Models/Inkling-2-Mini`)
- `INKLING_MODEL_NAME` - served model name (default: `inkling-2-mini`)

## Endpoints

- `GET /health`
- `GET /v1/models`
- `POST /v1/chat/completions`

Example:

```sh
curl http://127.0.0.1:8080/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"messages":[{"role":"user","content":"Say hi in one word."}],"stream":false,"max_tokens":2048}'
```

Streaming is supported with `"stream": true`.

## Notes

- `reasoning_effort` can be passed in the request body and is forwarded to the chat template.
- Default `max_tokens` is `8192`.
- Prompt KV-cache prefix reuse is enabled for faster multi-turn responses.
- First version is text-focused. Image inputs are not processed as pixels.
- Tool calls are parsed from Inkling's invoke tags into OpenAI-style `tool_calls`.
- Large model weights are not part of this repository; place them under `Models/` or set `INKLING_MODEL_PATH`.
- The model is loaded with `trust_remote_code=True`, which executes Python code bundled in the model directory. Only point `INKLING_MODEL_PATH` at weights from a source you trust (e.g. the official release); third-party variants such as uncensored fine-tunes can carry arbitrary code.
- Running `python3 serve.py` directly requires FastAPI, uvicorn, and the Inkling-compatible `mlx-lm` branch to already be installed.
