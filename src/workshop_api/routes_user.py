"""Routes for attendees (Bearer user token): SPEC.md, "Users"."""

from __future__ import annotations

import asyncio
import time
from typing import Any

from fastapi import APIRouter, Request, UploadFile
from fastapi.responses import JSONResponse
from pydantic import BaseModel

from .adapters import visible_adapters
from .auth import CurrentUser
from .errors import APIError
from .files import MAX_BYTES, check_jsonl, public_file
from .services import Svc

router = APIRouter(prefix="/v1")


class TrainingJobRequest(BaseModel):
    name: str
    file_id: str
    recipe: dict[str, Any] | None = None


class LeaderboardRequest(BaseModel):
    model: str
    recipe: Any
    metrics: dict[str, Any]
    notes: str | None = ""


@router.get("/me")
async def me(user: CurrentUser) -> dict[str, Any]:
    return user.as_dict()


@router.get("/status")
async def status(user: CurrentUser, svc: Svc) -> dict[str, Any]:
    return svc.status(user.username)


@router.get("/models")
async def models(user: CurrentUser, svc: Svc) -> dict[str, Any]:
    data = [
        {"id": "base", "object": "model", "owned_by": "workshop"},
        {"id": "claude", "object": "model", "owned_by": "anthropic"},
    ]
    data += [{"id": a["id"], "object": "model", "owned_by": a["owner"]} for a in visible_adapters(svc.db, user)]
    return {"object": "list", "data": data}


async def _json_body(request: Request) -> dict[str, Any]:
    try:
        body = await request.json()
    except ValueError:
        raise APIError(400, "invalid_request", "The request body must be JSON.") from None
    if not isinstance(body, dict):
        raise APIError(400, "invalid_request", "The request body must be a JSON object.")
    return body


@router.post("/chat/completions")
async def chat_completions(
    request: Request, user: CurrentUser, svc: Svc
) -> JSONResponse:
    started = time.perf_counter()
    body = await _json_body(request)
    model = body.get("model")
    if not isinstance(model, str) or not model:
        raise APIError(400, "invalid_request", "'model' is required: 'base', 'claude' or an adapter id.")
    if not isinstance(body.get("messages"), list) or not body["messages"]:
        raise APIError(400, "invalid_request", "'messages' must be a non-empty list.")
    if body.get("stream"):
        raise APIError(400, "streaming_not_supported", "Streaming is not supported here; leave 'stream' unset.")
    headers: dict[str, str] = {}
    if model == "claude":
        result, hit, timing = await svc.claude.complete(user.username, body)
        headers["x-workshop-cache"] = "hit" if hit else "miss"
        headers["x-workshop-backend"] = svc.settings.claude_backend
    else:
        result, timing = await svc.router.forward(user, body)
        headers["x-workshop-backend"] = "vllm"
    total_ms = int((time.perf_counter() - started) * 1000)
    # Latency is the model's service time only (for a cached Claude answer: the original call's),
    # so queueing in this service never counts against a model; queueing is reported separately.
    service_ms = timing.service_ms if timing.service_ms is not None else total_ms
    headers["x-workshop-latency-ms"] = str(service_ms)
    # Model time on a GPU of its own (Claude: its service time). Simulated callers use this.
    headers["x-workshop-model-ms"] = str(timing.model_ms if timing.model_ms is not None else service_ms)
    headers["x-workshop-wait-ms"] = str(timing.wait_ms)
    headers["x-workshop-total-ms"] = str(total_ms)
    return JSONResponse(result, headers=headers)


@router.post("/files")
async def upload_file(
    file: UploadFile, user: CurrentUser, svc: Svc
) -> dict[str, Any]:
    data = await file.read(MAX_BYTES + 1)
    with svc.files.reserve(user.username, len(data), svc.settings.upload_quota_bytes):
        checked = await asyncio.to_thread(check_jsonl, data)  # parsing 20 MB is too slow for the event loop
        row = svc.files.save(user.username, file.filename, data, checked)
    return public_file(row)


@router.get("/files")
async def list_files(user: CurrentUser, svc: Svc) -> dict[str, Any]:
    return {"data": [public_file(r) for r in svc.files.list_for(user.username)]}


@router.post("/training/jobs")
async def create_job(
    req: TrainingJobRequest, user: CurrentUser, svc: Svc
) -> dict[str, Any]:
    file_row = svc.files.get(req.file_id)
    owned = file_row is not None and file_row["owner"] == user.username
    digest = svc.files.sha256(file_row) if owned else None  # type: ignore[arg-type]
    job = svc.jobs.create(user, req.name, file_row, req.recipe, data_sha256=digest)
    if job["status"] == "succeeded":
        await svc.workers.notify()
    return job


@router.get("/training/jobs")
async def list_jobs(user: CurrentUser, svc: Svc) -> dict[str, Any]:
    return {"data": svc.jobs.list_for(user)}


@router.get("/training/jobs/{job_id}")
async def get_job(job_id: str, user: CurrentUser, svc: Svc) -> dict[str, Any]:
    return svc.jobs.public(svc.jobs.get_for(user, job_id))


@router.post("/training/jobs/{job_id}/cancel")
async def cancel_job(
    job_id: str, user: CurrentUser, svc: Svc
) -> dict[str, Any]:
    job = svc.jobs.cancel(user, job_id)
    await svc.workers.notify()
    return job


@router.get("/adapters")
async def adapters(user: CurrentUser, svc: Svc) -> dict[str, Any]:
    return {"data": visible_adapters(svc.db, user)}


@router.post("/leaderboard")
async def submit(
    req: LeaderboardRequest, user: CurrentUser, svc: Svc
) -> dict[str, Any]:
    if req.model != "claude":
        svc.router.check_model(user, req.model)
    return svc.leaderboard.submit(user, req.model_dump())


@router.get("/leaderboard")
async def leaderboard(
    user: CurrentUser, svc: Svc, table: int | None = None
) -> dict[str, Any]:
    return {"data": svc.leaderboard.entries(table)}


class PredictionRequest(BaseModel):
    question: str
    answer: Any


@router.post("/predictions")
async def predict(req: PredictionRequest, user: CurrentUser, svc: Svc) -> dict[str, Any]:
    return svc.predictions.submit(user, req.question, req.answer)


@router.get("/predictions")
async def predictions(user: CurrentUser, svc: Svc, question: str | None = None) -> dict[str, Any]:
    """One question's distribution (`?question=`), or every question's as {data: [...]}."""
    if question is None:
        return {"data": svc.predictions.all(user)}
    return svc.predictions.distribution(svc.predictions.check_question(question), user)

