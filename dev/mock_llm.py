"""A stand-in for vLLM's OpenAI-compatible server, for dev mode and tests (no GPU).

Routes, matching the vLLM ones the workshop uses:
  GET  /health                      200 when up
  GET  /v1/models                   the base model plus loaded LoRA adapters
  POST /v1/chat/completions         reply from bankdesk.mock_policy.respond(model, messages, tools)
                                    when that module exists, else an echo of the last user message.
                                    An adapter whose adapter_config.json has "mock_profile" (the mock
                                    trainer writes it for continued training) answers with that profile.
  POST /v1/load_lora_adapter        {lora_name, lora_path}  (400 if already loaded or path missing)
  POST /v1/unload_lora_adapter      {lora_name}             (404 if not loaded)
Every /v1 route requires `Authorization: Bearer <api key>` (vLLM's --api-key).

Run:  python dev/mock_llm.py --port 8001 --api-key secret [--base-model ...] [--latency-ms 30]
"""

from __future__ import annotations

import argparse
import asyncio
import functools
import json
import os
import random
import time
import uuid
from pathlib import Path
from typing import Any

import uvicorn
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, Response

DEFAULT_BASE_MODEL = "Qwen/Qwen3-4B-Instruct-2507"


def _error(status: int, message: str, kind: str = "BadRequestError") -> JSONResponse:
    return JSONResponse({"error": {"message": message, "type": kind, "param": None, "code": status}}, status_code=status)


@functools.cache
def _policy() -> Any:
    try:
        from bankdesk import mock_policy  # type: ignore[attr-defined]

        return mock_policy.respond
    except Exception:  # noqa: BLE001 - any import problem means "no policy yet"
        return None


def _profile(path: str) -> dict | None:
    """The scripted behaviour an adapter carries (``mock_profile`` in its adapter_config.json), if any."""
    try:
        config = json.loads((Path(path) / "adapter_config.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    profile = config.get("mock_profile") if isinstance(config, dict) else None
    return profile if isinstance(profile, dict) else None


def _normalize(message: dict[str, Any]) -> dict[str, Any]:
    """Make a policy reply look exactly like a vLLM assistant message."""
    # Keep any extra keys (the mock policy adds `mock_latency_ms` and `mock_mistake` for the simulator).
    out: dict[str, Any] = {**message, "role": "assistant", "content": message.get("content")}
    out.pop("tool_calls", None)
    calls = []
    for call in message.get("tool_calls") or []:
        fn = dict(call.get("function") or {})
        if not isinstance(fn.get("arguments"), str):
            fn["arguments"] = json.dumps(fn.get("arguments") or {})
        calls.append({"id": call.get("id") or f"chatcmpl-tool-{uuid.uuid4().hex[:16]}", "type": "function",
                      "function": fn})
    if calls:
        out["tool_calls"] = calls
    elif out["content"] is None:
        out["content"] = ""
    return out


def create_mock_app(api_key: str, base_model: str = DEFAULT_BASE_MODEL, latency_ms: float = 0.0) -> FastAPI:
    """Build the mock vLLM app."""
    app = FastAPI(title="mock vLLM")
    loaded: dict[str, str] = {}
    profiles: dict[str, dict] = {}  # learned behaviour of continued-training adapters, by name
    stats = {"chat_requests": 0}

    @app.middleware("http")
    async def _auth(request: Request, call_next: Any) -> Response:
        if request.url.path.startswith("/v1/") and request.headers.get("authorization") != f"Bearer {api_key}":
            return _error(401, "Unauthorized", "AuthenticationError")
        return await call_next(request)

    @app.get("/health")
    async def health() -> Response:
        return Response(status_code=200)

    @app.get("/mock/stats")
    async def mock_stats() -> dict[str, Any]:
        return {**stats, "loaded": sorted(loaded)}

    @app.get("/v1/models")
    async def models() -> dict[str, Any]:
        data = [{"id": base_model, "object": "model", "owned_by": "vllm", "root": base_model, "parent": None}]
        data += [{"id": n, "object": "model", "owned_by": "vllm", "root": p, "parent": base_model}
                 for n, p in sorted(loaded.items())]
        return {"object": "list", "data": data}

    @app.post("/v1/load_lora_adapter")
    async def load(request: Request) -> Response:
        body = await request.json()
        name, path = body.get("lora_name"), body.get("lora_path")
        if not name or not path:
            return _error(400, "Both 'lora_name' and 'lora_path' must be provided.")
        if name in loaded:
            return _error(400, f"The lora adapter '{name}' has already been loaded.")
        if not Path(path).exists():
            return _error(400, f"Loading lora {name} failed: No adapter found for {path}")
        loaded[name] = path
        profile = _profile(path)
        if profile is not None:
            profiles[name] = profile
        else:
            profiles.pop(name, None)
        return Response(f"Success: LoRA adapter '{name}' added successfully.", media_type="text/plain")

    @app.post("/v1/unload_lora_adapter")
    async def unload(request: Request) -> Response:
        body = await request.json()
        name = body.get("lora_name")
        if name not in loaded:
            return _error(404, f"The lora adapter '{name}' cannot be found.", "NotFoundError")
        del loaded[name]
        profiles.pop(name, None)
        return Response(f"Success: LoRA adapter '{name}' removed successfully.", media_type="text/plain")

    @app.post("/v1/chat/completions")
    async def chat(request: Request) -> Response:
        body = await request.json()
        model = body.get("model")
        if model != base_model and model not in loaded:
            return _error(404, f"The model `{model}` does not exist.", "NotFoundError")
        messages = body.get("messages") or []
        if latency_ms > 0:
            await asyncio.sleep(latency_ms / 1000 * random.uniform(0.5, 1.5))
        stats["chat_requests"] += 1
        policy_model = "base" if model == base_model else model
        respond = _policy()
        if respond is not None:
            learned = profiles.get(model)
            reply = respond(policy_model, messages, body.get("tools"), learned) if learned else \
                respond(policy_model, messages, body.get("tools"))
            message = _normalize(dict(reply))
        else:
            last = next((m for m in reversed(messages) if m.get("role") == "user"), {})
            content = last.get("content") if isinstance(last.get("content"), str) else ""
            message = {"role": "assistant", "content": f"[{policy_model}] echo: {content[:200]}"}
        finish = "tool_calls" if message.get("tool_calls") else "stop"
        prompt_tokens = sum(len(str(m.get("content") or "")) // 4 + 4 for m in messages)
        completion_tokens = len(str(message.get("content") or "")) // 4 + 1
        return JSONResponse(
            {
                "id": f"chatcmpl-{uuid.uuid4().hex}",
                "object": "chat.completion",
                "created": int(time.time()),
                "model": model,
                "choices": [{"index": 0, "message": message, "logprobs": None, "finish_reason": finish}],
                "usage": {
                    "prompt_tokens": prompt_tokens,
                    "completion_tokens": completion_tokens,
                    "total_tokens": prompt_tokens + completion_tokens,
                },
            }
        )

    return app


def main() -> None:
    """Parse arguments and serve the mock."""
    parser = argparse.ArgumentParser(description="Mock vLLM server for dev mode and tests.")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8001)
    parser.add_argument("--api-key", default=os.environ.get("WORKER_TOKEN", ""))
    parser.add_argument("--base-model", default=os.environ.get("BASE_MODEL", DEFAULT_BASE_MODEL))
    parser.add_argument("--latency-ms", type=float, default=float(os.environ.get("MOCK_LLM_LATENCY_MS", "20")))
    args = parser.parse_args()
    if not args.api_key:
        raise SystemExit("--api-key (or WORKER_TOKEN) is required, like vLLM's --api-key.")
    try:
        import resource

        soft, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
        wanted = 65536 if hard == resource.RLIM_INFINITY else min(65536, hard)
        if soft < wanted:
            resource.setrlimit(resource.RLIMIT_NOFILE, (wanted, hard))
    except (ImportError, ValueError, OSError):
        pass
    app = create_mock_app(args.api_key, args.base_model, args.latency_ms)
    uvicorn.run(app, host=args.host, port=args.port, log_level="warning", access_log=False, backlog=4096)


if __name__ == "__main__":
    main()
