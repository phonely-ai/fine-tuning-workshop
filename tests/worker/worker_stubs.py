"""In-process stand-ins for the coordinator API and vLLM, used by the worker tests."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Annotated, Any

from fastapi import FastAPI, File, Form, Request, UploadFile
from fastapi.responses import JSONResponse, PlainTextResponse, Response

TOKEN = "worker-secret"
BASE_MODEL = "Qwen/Qwen3-4B-Instruct-2507"


def _authorized(request: Request) -> bool:
    return request.headers.get("authorization") == f"Bearer {TOKEN}"


def _err(status: int, code: str, message: str = "") -> JSONResponse:
    return JSONResponse({"error": {"code": code, "message": message or code}}, status_code=status)


@dataclass
class ApiState:
    """What the stub API knows and what it has received."""

    heartbeat_s: float = 0.05
    workers: dict[str, dict] = field(default_factory=dict)
    registrations: list[dict] = field(default_factory=list)
    heartbeats: list[dict] = field(default_factory=list)
    commands: list[dict] = field(default_factory=list)
    queue: list[dict] = field(default_factory=list)
    files: dict[str, bytes] = field(default_factory=dict)
    adapters: dict[str, bytes] = field(default_factory=dict)
    progress: dict[str, list[dict]] = field(default_factory=dict)
    completed: dict[str, dict] = field(default_factory=dict)
    failed: dict[str, dict] = field(default_factory=dict)
    cancel_on_progress: set[str] = field(default_factory=set)
    gone_jobs: set[str] = field(default_factory=set)  # 404 on progress, complete and fail
    reject_complete: set[str] = field(default_factory=set)  # 404 only on complete
    stale: dict[str, set[str]] = field(default_factory=dict)  # job -> endpoints answering 409 stale_attempt
    stale_refusals: list[tuple[str, str]] = field(default_factory=list)
    heartbeat_errors: int = 0  # answer this many heartbeats with HTTP 500
    claims: int = 0
    claim_bodies: list[dict] = field(default_factory=list)

    def restart(self) -> None:
        """Forget every worker, as an API restart that loses its registry would."""
        self.workers.clear()


def make_api(state: ApiState) -> FastAPI:
    """The worker endpoints of SPEC.md, backed by `state`."""
    app = FastAPI()

    @app.middleware("http")
    async def auth(request: Request, call_next):
        if not _authorized(request):
            return _err(401, "unauthorized")
        return await call_next(request)

    @app.post("/worker/register")
    async def register(body: dict) -> dict:
        state.workers[body["worker_id"]] = body
        state.registrations.append(body)
        return {"ok": True, "heartbeat_s": state.heartbeat_s, "base_model": BASE_MODEL}

    @app.post("/worker/heartbeat")
    async def heartbeat(body: dict):
        if state.heartbeat_errors > 0:
            state.heartbeat_errors -= 1
            return _err(500, "internal")
        if body.get("worker_id") not in state.workers:
            return _err(404, "unknown_worker")
        state.heartbeats.append(body)
        commands, state.commands = state.commands, []
        return {"commands": commands}

    @app.post("/worker/jobs/claim")
    async def claim(body: dict):
        if body.get("worker_id") not in state.workers:
            return _err(404, "unknown_worker")
        state.claims += 1
        state.claim_bodies.append(body)
        if not state.queue:
            return Response(status_code=204)
        return {"job": state.queue.pop(0)}

    def refusal(job_id: str, endpoint: str) -> JSONResponse | None:
        if job_id in state.gone_jobs:
            return _err(404, "job_not_found")
        if endpoint in state.stale.get(job_id, set()):
            state.stale_refusals.append((job_id, endpoint))
            return _err(409, "stale_attempt", "another attempt owns this job")
        return None

    @app.post("/worker/jobs/{job_id}/progress")
    async def progress(job_id: str, body: dict):
        if (r := refusal(job_id, "progress")) is not None:
            return r
        state.progress.setdefault(job_id, []).append(body)
        return {"ok": True, "cancel": job_id in state.cancel_on_progress}

    @app.post("/worker/jobs/{job_id}/complete")
    async def complete(
        job_id: str,
        adapter: Annotated[UploadFile, File()],
        metrics: Annotated[str, Form()],
        worker_id: Annotated[str, Form()],
        attempt: Annotated[int | None, Form()] = None,
    ):
        if (r := refusal(job_id, "complete")) is not None:
            return r
        if job_id in state.reject_complete:
            return _err(404, "job_not_found")
        state.completed[job_id] = {
            "archive": await adapter.read(),
            "metrics": json.loads(metrics),
            "worker_id": worker_id,
            "attempt": attempt,
        }
        return {"ok": True}

    @app.post("/worker/jobs/{job_id}/fail")
    async def fail(job_id: str, body: dict):
        if (r := refusal(job_id, "fail")) is not None:
            return r
        state.failed[job_id] = body
        return {"ok": True}

    @app.get("/worker/files/{file_id}")
    async def get_file(file_id: str):
        if file_id not in state.files:
            return _err(404, "file_not_found")
        return Response(state.files[file_id], media_type="application/jsonl")

    @app.get("/worker/adapters/{adapter_id:path}")
    async def get_adapter(adapter_id: str):
        if adapter_id not in state.adapters:
            return _err(404, "adapter_not_found")
        return Response(state.adapters[adapter_id], media_type="application/gzip")

    return app


@dataclass
class VllmState:
    """The stub vLLM's registered adapters and the calls it received."""

    healthy: bool = True
    loras: dict[str, str] = field(default_factory=dict)
    loads: list[dict] = field(default_factory=list)
    unloads: list[str] = field(default_factory=list)
    chats: list[dict] = field(default_factory=list)
    broken_models: set[str] = field(default_factory=set)  # chat with these answers HTTP 500
    refuse_loads: bool = False
    metrics: str = (
        "# HELP vllm:num_requests_running x\n"
        'vllm:num_requests_running{engine="0",model_name="base"} 2.0\n'
        'vllm:num_requests_waiting{engine="0",model_name="base"} 1.0\n'
    )

    def restart(self) -> None:
        """A vLLM restart: every runtime-loaded adapter is gone."""
        self.loras.clear()


def make_vllm(state: VllmState) -> FastAPI:
    """The parts of vLLM 0.34's OpenAI server the agent uses."""
    app = FastAPI()

    def guard(request: Request) -> JSONResponse | None:
        if not state.healthy:
            return JSONResponse({"error": "down"}, status_code=503)
        if request.url.path.startswith("/v1") and not _authorized(request):
            return JSONResponse({"error": "Unauthorized"}, status_code=401)
        return None

    @app.get("/health")
    async def health(request: Request):
        return guard(request) or Response(status_code=200)

    @app.get("/metrics")
    async def metrics(request: Request):
        return guard(request) or PlainTextResponse(state.metrics)

    @app.get("/v1/models")
    async def models(request: Request):
        if (r := guard(request)) is not None:
            return r
        data: list[dict[str, Any]] = [{"id": BASE_MODEL, "parent": None}, {"id": "base", "parent": None}]
        data += [{"id": n, "parent": BASE_MODEL, "root": p} for n, p in state.loras.items()]
        return {"object": "list", "data": data}

    @app.post("/v1/load_lora_adapter")
    async def load(request: Request):
        if (r := guard(request)) is not None:
            return r
        body = await request.json()
        state.loads.append(body)
        name, path = body["lora_name"], body["lora_path"]
        if name in state.loras and not body.get("load_inplace"):
            return JSONResponse(
                {"error": {"message": f"The lora adapter '{name}' has already been loaded."}}, 400
            )
        if state.refuse_loads:
            return JSONResponse({"error": {"message": "LoRA rank mismatch"}}, 500)
        config = Path(path) / "adapter_config.json"
        if not config.is_file():
            return JSONResponse({"error": {"message": f"No adapter found for {path}"}}, 404)
        state.loras[name] = path
        return PlainTextResponse(f"Success: LoRA adapter '{name}' added successfully.")

    @app.post("/v1/chat/completions")
    async def chat(request: Request):
        if (r := guard(request)) is not None:
            return r
        body = await request.json()
        state.chats.append(body)
        model = body["model"]
        if model not in (BASE_MODEL, "base") and model not in state.loras:
            return JSONResponse({"error": {"message": f"The model `{model}` does not exist."}}, 404)
        if model in state.broken_models:
            return JSONResponse({"error": {"message": "CUDA error: illegal memory access"}}, 500)
        message = {"role": "assistant", "content": "H"}
        return {"choices": [{"index": 0, "message": message, "finish_reason": "length"}]}

    @app.post("/v1/unload_lora_adapter")
    async def unload(request: Request):
        if (r := guard(request)) is not None:
            return r
        name = (await request.json())["lora_name"]
        state.unloads.append(name)
        if name not in state.loras:
            return JSONResponse({"error": {"message": "not found"}}, 404)
        del state.loras[name]
        return PlainTextResponse("Success")

    return app
