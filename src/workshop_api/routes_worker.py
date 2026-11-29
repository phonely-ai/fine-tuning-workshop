"""Routes for GPU workers (Bearer WORKER_TOKEN): SPEC.md, "Workers"."""

from __future__ import annotations

import asyncio
import json
import logging
import os
from pathlib import Path
from typing import Annotated, Any

from fastapi import APIRouter, Depends, Form, UploadFile
from fastapi.responses import FileResponse, Response
from pydantic import BaseModel

from .adapters import archive_path, stage_upload
from .auth import require_worker
from .errors import APIError
from .identity import adapter_owner
from .services import Services, Svc
from .workers import Worker

log = logging.getLogger("workshop_api.worker")
router = APIRouter(prefix="/worker", dependencies=[Depends(require_worker)])


class ArchiveResponse(FileResponse):
    """A file sent in 1 MB chunks rather than 64 KB (an adapter archive is about 120 MB, and every chunk is one
    trip to a thread and through the ASGI stack on the event loop), at most ARCHIVE_SENDS at once: with 450
    archives going out together (three shared adapters preloaded onto 150 workers) the API grew to 9 GB.
    The others wait their turn; a worker waits up to 300 s for its download to start."""

    chunk_size = 1024 * 1024

    def __init__(self, *args: Any, slots: asyncio.Semaphore, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.slots = slots

    async def __call__(self, scope: Any, receive: Any, send: Any) -> None:
        async with self.slots:
            await super().__call__(scope, receive, send)


# Workers without a GPU (dev, CPU tests) report nulls for GPU fields, so those are optional.
class RegisterRequest(BaseModel):
    worker_id: str
    gpu_name: str | None = None
    gpu_mem_gb: float | None = None
    vllm_url: str
    max_lora_rank: int | None = None
    max_jobs: int | None = None  # training runs it may hold at once (default 1)


class HeartbeatRequest(BaseModel):
    worker_id: str
    state: str | None = "idle"
    vllm_healthy: bool | None = False
    loaded_adapters: list[str] | None = None
    inflight: int | None = 0
    gpu_mem_used_gb: float | None = None
    job_id: str | None = None
    job_ids: list[str] | None = None  # every run in progress; a one-job worker may send job_id only


class ClaimRequest(BaseModel):
    worker_id: str
    # The runs the worker is still training. None (a one-job worker, which claims only when idle):
    # nothing, so any job we think runs there was lost.
    running_jobs: list[str] | None = None


class ProgressRequest(BaseModel):
    worker_id: str
    attempt: int
    step: int | None = None
    total_steps: int | None = None
    loss: float | None = None
    epoch: float | None = None
    log_lines: list[str] | None = None


class FailRequest(BaseModel):
    worker_id: str
    attempt: int
    error: str | None = ""
    log_tail: list[str] | None = None


def _known(svc: Services, worker_id: str) -> Worker:
    worker = svc.workers.get(worker_id)
    if worker is None:
        raise APIError(404, "unknown_worker", f"Worker {worker_id} is not registered (or was removed); register again.")
    return worker


@router.post("/register")
async def register(req: RegisterRequest, svc: Svc) -> dict[str, Any]:
    worker, previous = svc.workers.register(req.model_dump())
    if previous is not None:
        # The worker restarted: whatever it was running is gone.
        for row in svc.db.all("SELECT * FROM jobs WHERE status='running' AND worker=?", (worker.id,)):
            svc.jobs.requeue_or_fail(row, f"worker {worker.id} restarted")
    log.info(json.dumps({"event": "worker_registered", "worker": worker.id, "gpu": worker.gpu_name,
                         "max_jobs": worker.max_jobs}))
    await svc.workers.notify()
    return {"ok": True, "heartbeat_s": svc.settings.heartbeat_s, "base_model": svc.settings.base_model}


@router.post("/heartbeat")
async def heartbeat(req: HeartbeatRequest, svc: Svc) -> dict[str, Any]:
    worker = _known(svc, req.worker_id)
    changed = svc.workers.heartbeat(worker, req.model_dump())
    for job_id in worker.job_ids:
        svc.jobs.expected_cancels(worker, job_id)
    svc.workers.ensure_loaded(worker, svc.preload_ready())  # PRELOAD_ADAPTERS on every healthy worker
    commands = svc.workers.commands_for(worker)
    if changed:  # 150 workers send 75 heartbeats a second: wake waiting requests only when it matters
        await svc.workers.notify()
    return {"commands": commands}


@router.post("/jobs/claim", response_model=None)
async def claim(req: ClaimRequest, svc: Svc) -> dict[str, Any] | Response:
    worker = _known(svc, req.worker_id)
    job = svc.jobs.claim(worker, req.running_jobs)
    if job is None:
        return Response(status_code=204)
    worker.job_ids = [*(req.running_jobs or []), job["id"]]
    worker.job_id = worker.job_ids[0]
    worker.state = "training"
    return {"job": job}


@router.post("/jobs/{job_id}/progress")
async def progress(job_id: str, req: ProgressRequest, svc: Svc) -> dict[str, Any]:
    cancel = svc.jobs.progress(job_id, req.worker_id, req.attempt, req.model_dump())
    return {"ok": True, "cancel": cancel}


@router.post("/jobs/{job_id}/complete")
async def complete(
    job_id: str,
    adapter: UploadFile,
    svc: Svc,
    worker_id: Annotated[str, Form()],
    attempt: Annotated[int, Form()],
    metrics: Annotated[str, Form()] = "{}",
) -> dict[str, Any]:
    try:
        metrics_obj = json.loads(metrics or "{}")
    except json.JSONDecodeError:
        raise APIError(400, "invalid_metrics", "'metrics' must be a JSON string.") from None
    row = svc.jobs.current_attempt(job_id, worker_id, attempt)  # fail fast on stale attempts
    dest = archive_path(svc.settings.adapters_dir, f"{row['owner']}/{row['name']}")
    staged = await asyncio.to_thread(stage_upload, adapter.file, dest)
    # Check again after the upload: the job may have been cancelled or requeued meanwhile. From here to
    # the end there is no await, so the check, the move and the database update happen together.
    try:
        row = svc.jobs.current_attempt(job_id, worker_id, attempt)
    except APIError:
        staged.unlink(missing_ok=True)  # never touch the accepted archive
        raise
    os.replace(staged, dest)
    svc.jobs.complete(row, str(dest), metrics_obj if isinstance(metrics_obj, dict) else {})
    await svc.workers.notify()
    return {"ok": True}


@router.post("/jobs/{job_id}/fail")
async def fail(job_id: str, req: FailRequest, svc: Svc) -> dict[str, Any]:
    svc.jobs.fail(job_id, req.worker_id, req.attempt, req.error or "", req.log_tail or [])
    return {"ok": True}


@router.get("/files/{file_id}")
async def get_file(file_id: str, svc: Svc) -> FileResponse:
    row = svc.files.get(file_id)
    path = svc.files.path(file_id)
    if row is None or not path.exists():
        raise APIError(404, "file_not_found", f"Unknown file {file_id}.")
    return FileResponse(path, media_type="application/x-ndjson", filename=f"{file_id}.jsonl")


@router.get("/adapters/{adapter_id:path}")
async def get_adapter(adapter_id: str, svc: Svc) -> FileResponse:
    row = svc.db.one("SELECT * FROM adapters WHERE id = ?", (adapter_id,))
    if row is None or adapter_owner(adapter_id) is None:
        raise APIError(404, "adapter_not_found", f"Unknown adapter {adapter_id}.")
    # An adapter from the training cache shares another adapter's archive, so use the stored path.
    path = Path(row["path"]) if row["path"] else archive_path(svc.settings.adapters_dir, adapter_id)
    if not path.exists():
        raise APIError(404, "adapter_not_found", f"The archive for {adapter_id} is missing.")
    return ArchiveResponse(path, media_type="application/gzip", filename=path.name, slots=svc.archive_slots)
