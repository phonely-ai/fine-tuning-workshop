"""A stand-in for vLLM's OpenAI-compatible server, for dev mode, tests and load tests (no GPU).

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

Load tests: the same routes also answer under ``/w/<worker id>/``, each prefix a separate GPU with its
own loaded adapters and requests in flight, so one process can stand in for many workers (a fake
worker's vLLM URL is then ``http://host:port/w/<worker id>``).
  --latency-model tokens   time per request = (a + b * prompt tokens + c * completion tokens) ms, the
                           coefficients the API uses for the event GPU (workshop_api.config.MODEL_MS),
                           times (1 + requests in flight on that GPU / --batch-k): a GPU serving many
                           requests at once answers each more slowly. --time-scale multiplies it.
  --reply synthetic        cheap scripted replies (a tool call, then a sentence, in turn) instead of the
                           bankdesk policy, so the mock itself is not the bottleneck.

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
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import uvicorn
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, Response

DEFAULT_BASE_MODEL = "Qwen/Qwen3-4B-Instruct-2507"
# Model time on the event GPU (RTX PRO 4500, vLLM), ms = a + b * prompt + c * completion tokens; the same
# numbers as workshop_api.config.MODEL_MS for Qwen3-4B-Instruct-2507 (base, adapter).
DEFAULT_MS_BASE = (3.0, 0.0066, 11.2)
DEFAULT_MS_ADAPTER = (17.0, 0.0017, 14.2)
# Requests in flight at which one GPU answers each request twice as slowly as when idle. 38 matches the
# measured pool throughput (about 60 requests per second per GPU at the API's cap of 96 in flight).
DEFAULT_BATCH_K = 38.0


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


_WORDS = ("thanks", "for", "calling", "the", "bank", "can", "I", "have", "your", "account", "number", "please",
          "and", "date", "of", "birth", "so", "that", "we", "verify", "who", "you", "are", "today")


def synthetic_reply(messages: list[dict[str, Any]], tools: list[dict[str, Any]] | None) -> dict[str, Any]:
    """A cheap stand-in reply: a tool call on even assistant turns (when tools are offered), else a
    sentence of 15 to 45 words. Enough to drive a load test's conversation, not to be graded."""
    turn = sum(1 for m in messages if m.get("role") == "assistant")
    if tools and turn % 2 == 0:
        name = (tools[turn // 2 % len(tools)].get("function") or {}).get("name") or "lookup"
        args = {"account_id": f"A{random.randint(100000, 999999)}", "reason": "caller asked"}
        return {"role": "assistant", "content": None,
                "tool_calls": [{"id": f"chatcmpl-tool-{uuid.uuid4().hex[:16]}", "type": "function",
                                "function": {"name": name, "arguments": json.dumps(args)}}]}
    words = random.randint(15, 45)
    return {"role": "assistant", "content": " ".join(random.choice(_WORDS) for _ in range(words)) + "."}


def _tokens(text_len: int) -> int:
    return text_len // 4 + 1


def prompt_tokens(messages: list[dict[str, Any]], tools: list[dict[str, Any]] | None) -> int:
    """About four characters per token, chat-template overhead included, tool definitions included."""
    chars = sum(len(str(m.get("content") or "")) + len(json.dumps(m.get("tool_calls"))) * bool(m.get("tool_calls"))
                + 16 for m in messages)
    if tools:
        chars += len(json.dumps(tools))
    return _tokens(chars)


def completion_tokens(message: dict[str, Any]) -> int:
    chars = len(str(message.get("content") or ""))
    for call in message.get("tool_calls") or []:
        fn = call.get("function") or {}
        chars += len(str(fn.get("name") or "")) + len(str(fn.get("arguments") or "")) + 24
    return _tokens(chars)


@dataclass
class Gpu:
    """One stand-in GPU: its loaded adapters and the requests it is answering now."""

    loaded: dict[str, str] = field(default_factory=dict)
    profiles: dict[str, dict] = field(default_factory=dict)  # learned behaviour of continued-training adapters
    inflight: int = 0
    chat_requests: int = 0
    by_model: dict[str, int] = field(default_factory=dict)  # chat requests answered, per model name


@dataclass
class Latency:
    """How long a reply takes: 'fixed' (latency_ms, +-50%) or 'tokens' (see the module docstring)."""

    model: str = "fixed"
    latency_ms: float = 0.0
    ms_base: tuple[float, float, float] = DEFAULT_MS_BASE
    ms_adapter: tuple[float, float, float] = DEFAULT_MS_ADAPTER
    batch_k: float = DEFAULT_BATCH_K
    time_scale: float = 1.0

    def seconds(self, is_base: bool, prompt: int, completion: int, inflight: int) -> float:
        if self.model == "tokens":
            a, b, c = self.ms_base if is_base else self.ms_adapter
            ms = (a + b * prompt + c * completion) * (1 + max(inflight - 1, 0) / self.batch_k)
            return ms / 1000 * random.uniform(0.9, 1.1) * self.time_scale
        if self.latency_ms > 0:
            return self.latency_ms / 1000 * random.uniform(0.5, 1.5) * self.time_scale
        return 0.0


def create_mock_app(api_key: str, base_model: str = DEFAULT_BASE_MODEL, latency_ms: float = 0.0,
                    latency: Latency | None = None, reply: str = "policy") -> FastAPI:
    """Build the mock vLLM app (``reply``: 'policy' or 'synthetic')."""
    app = FastAPI(title="mock vLLM")
    timing = latency or Latency(latency_ms=latency_ms)
    gpus: dict[str, Gpu] = {}

    def gpu(wid: str) -> Gpu:
        found = gpus.get(wid)
        if found is None:
            found = gpus[wid] = Gpu()
        return found

    @app.middleware("http")
    async def _auth(request: Request, call_next: Any) -> Response:
        path = request.url.path
        if (path.startswith("/v1/") or (path.startswith("/w/") and "/v1/" in path)) and \
                request.headers.get("authorization") != f"Bearer {api_key}":
            return _error(401, "Unauthorized", "AuthenticationError")
        return await call_next(request)

    async def health(wid: str = "") -> Response:
        gpu(wid)
        return Response(status_code=200)

    async def mock_stats(wid: str = "") -> dict[str, Any]:
        g = gpu(wid)
        return {"chat_requests": g.chat_requests, "inflight": g.inflight, "loaded": sorted(g.loaded),
                "gpus": len(gpus), "all_chat_requests": sum(x.chat_requests for x in gpus.values())}

    @app.get("/mock/all")
    async def mock_all() -> dict[str, Any]:
        """Every stand-in GPU's chat requests per model (a load test's view of where requests went)."""
        return {wid or "-": dict(g.by_model) for wid, g in gpus.items()}

    async def models(wid: str = "") -> dict[str, Any]:
        g = gpu(wid)
        data = [{"id": base_model, "object": "model", "owned_by": "vllm", "root": base_model, "parent": None}]
        data += [{"id": n, "object": "model", "owned_by": "vllm", "root": p, "parent": base_model}
                 for n, p in sorted(g.loaded.items())]
        return {"object": "list", "data": data}

    async def load(request: Request, wid: str = "") -> Response:
        g = gpu(wid)
        body = await request.json()
        name, path = body.get("lora_name"), body.get("lora_path")
        if not name or not path:
            return _error(400, "Both 'lora_name' and 'lora_path' must be provided.")
        if name in g.loaded:
            return _error(400, f"The lora adapter '{name}' has already been loaded.")
        if not Path(path).exists():
            return _error(400, f"Loading lora {name} failed: No adapter found for {path}")
        g.loaded[name] = path
        profile = _profile(path)
        if profile is not None:
            g.profiles[name] = profile
        else:
            g.profiles.pop(name, None)
        return Response(f"Success: LoRA adapter '{name}' added successfully.", media_type="text/plain")

    async def unload(request: Request, wid: str = "") -> Response:
        g = gpu(wid)
        body = await request.json()
        name = body.get("lora_name")
        if name not in g.loaded:
            return _error(404, f"The lora adapter '{name}' cannot be found.", "NotFoundError")
        del g.loaded[name]
        g.profiles.pop(name, None)
        return Response(f"Success: LoRA adapter '{name}' removed successfully.", media_type="text/plain")

    async def chat(request: Request, wid: str = "") -> Response:
        g = gpu(wid)
        body = await request.json()
        model = body.get("model")
        if model != base_model and model not in g.loaded:
            return _error(404, f"The model `{model}` does not exist.", "NotFoundError")
        messages = body.get("messages") or []
        tools = body.get("tools")
        policy_model = "base" if model == base_model else model
        respond = _policy() if reply == "policy" else None
        if reply == "synthetic":
            message = synthetic_reply(messages, tools)
        elif respond is not None:
            learned = g.profiles.get(model)
            answer = respond(policy_model, messages, tools, learned) if learned else respond(policy_model, messages, tools)
            message = _normalize(dict(answer))
        else:
            last = next((m for m in reversed(messages) if m.get("role") == "user"), {})
            content = last.get("content") if isinstance(last.get("content"), str) else ""
            message = {"role": "assistant", "content": f"[{policy_model}] echo: {content[:200]}"}
        if timing.model == "tokens":
            n_prompt, n_completion = prompt_tokens(messages, tools), completion_tokens(message)
        else:
            n_prompt = sum(len(str(m.get("content") or "")) // 4 + 4 for m in messages)
            n_completion = len(str(message.get("content") or "")) // 4 + 1
        g.inflight += 1
        try:
            delay = timing.seconds(model == base_model, n_prompt, n_completion, g.inflight)
            if delay > 0:
                await asyncio.sleep(delay)
        finally:
            g.inflight -= 1
        g.chat_requests += 1
        g.by_model[model] = g.by_model.get(model, 0) + 1
        finish = "tool_calls" if message.get("tool_calls") else "stop"
        return JSONResponse(
            {
                "id": f"chatcmpl-{uuid.uuid4().hex}",
                "object": "chat.completion",
                "created": int(time.time()),
                "model": model,
                "choices": [{"index": 0, "message": message, "logprobs": None, "finish_reason": finish}],
                "usage": {
                    "prompt_tokens": n_prompt,
                    "completion_tokens": n_completion,
                    "total_tokens": n_prompt + n_completion,
                },
            }
        )

    for prefix in ("", "/w/{wid}"):
        app.add_api_route(f"{prefix}/health", health, methods=["GET"])
        app.add_api_route(f"{prefix}/mock/stats", mock_stats, methods=["GET"])
        app.add_api_route(f"{prefix}/v1/models", models, methods=["GET"])
        app.add_api_route(f"{prefix}/v1/load_lora_adapter", load, methods=["POST"])
        app.add_api_route(f"{prefix}/v1/unload_lora_adapter", unload, methods=["POST"])
        app.add_api_route(f"{prefix}/v1/chat/completions", chat, methods=["POST"])
    return app


def _coefficients(raw: str) -> tuple[float, float, float]:
    parts = [float(x) for x in raw.split(",")]
    if len(parts) != 3:
        raise SystemExit(f"expected three numbers a,b,c, got {raw!r}")
    return (parts[0], parts[1], parts[2])


def main() -> None:
    """Parse arguments and serve the mock."""
    parser = argparse.ArgumentParser(description="Mock vLLM server for dev mode, tests and load tests.")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8001)
    parser.add_argument("--api-key", default=os.environ.get("WORKER_TOKEN", ""))
    parser.add_argument("--base-model", default=os.environ.get("BASE_MODEL", DEFAULT_BASE_MODEL))
    parser.add_argument("--latency-ms", type=float, default=float(os.environ.get("MOCK_LLM_LATENCY_MS", "20")))
    parser.add_argument("--latency-model", choices=("fixed", "tokens"), default="fixed")
    parser.add_argument("--ms-base", default=",".join(map(str, DEFAULT_MS_BASE)))
    parser.add_argument("--ms-adapter", default=",".join(map(str, DEFAULT_MS_ADAPTER)))
    parser.add_argument("--batch-k", type=float, default=DEFAULT_BATCH_K)
    parser.add_argument("--time-scale", type=float, default=1.0)
    parser.add_argument("--reply", choices=("policy", "synthetic"), default="policy")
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
    latency = Latency(model=args.latency_model, latency_ms=args.latency_ms, ms_base=_coefficients(args.ms_base),
                      ms_adapter=_coefficients(args.ms_adapter), batch_k=args.batch_k, time_scale=args.time_scale)
    app = create_mock_app(args.api_key, args.base_model, latency=latency, reply=args.reply)
    uvicorn.run(app, host=args.host, port=args.port, log_level="warning", access_log=False, backlog=4096)


if __name__ == "__main__":
    main()
