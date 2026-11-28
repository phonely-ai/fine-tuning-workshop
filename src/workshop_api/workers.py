"""GPU worker registry, kept in memory (liveness does not need to survive a restart)."""

from __future__ import annotations

import asyncio
import time
from dataclasses import dataclass, field
from typing import Any

from .config import Settings

# Re-send a load command if the worker has not reported the adapter loaded after this long.
LOAD_RESEND_S = 15.0
# Forget a load request nobody is waiting for after this long.
LOAD_EXPIRE_S = 180.0
# The most training runs one worker may hold at once, whatever it asks for at registration.
MAX_JOBS_PER_WORKER = 8


@dataclass
class Worker:
    """What the coordinator knows about one GPU worker."""

    id: str
    gpu_name: str
    gpu_mem_gb: float
    vllm_url: str
    max_lora_rank: int
    registered_at: float
    last_seen: float
    state: str = "idle"
    vllm_healthy: bool = False
    loaded_adapters: set[str] = field(default_factory=set)
    reported_inflight: int = 0
    gpu_mem_used_gb: float = 0.0
    job_id: str | None = None  # the oldest training run the worker reported
    job_ids: list[str] = field(default_factory=list)  # every training run it reported
    max_jobs: int = 1  # training runs it may hold at once (its MAX_CONCURRENT_JOBS)
    inflight: int = 0  # chat requests the router has sent and not yet seen finish
    pending_loads: dict[str, float] = field(default_factory=dict)  # adapter -> last time we asked (0 = never)
    load_requested_at: dict[str, float] = field(default_factory=dict)
    pending_unloads: set[str] = field(default_factory=set)
    pending_cancels: set[str] = field(default_factory=set)
    last_used: dict[str, float] = field(default_factory=dict)  # adapter -> last routed request

    def age(self, now: float | None = None) -> float:
        return (now or time.monotonic()) - self.last_seen

    def public(self, unhealthy_after: float) -> dict[str, Any]:
        """The worker as shown in /v1/status."""
        return {
            "id": self.id,
            "gpu": self.gpu_name,
            "healthy": self.is_healthy(unhealthy_after),
            "state": self.state,
            "loaded_adapters": sorted(self.loaded_adapters),
            "inflight": self.inflight,
            "max_jobs": self.max_jobs,
            "running_jobs": len(self.job_ids),
        }

    def is_healthy(self, unhealthy_after: float) -> bool:
        return self.vllm_healthy and self.age() <= unhealthy_after


class WorkerRegistry:
    """Live workers, plus an asyncio Condition that wakes waiters whenever anything changes."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.workers: dict[str, Worker] = {}
        self.changed = asyncio.Condition()

    async def notify(self) -> None:
        """Wake every coroutine waiting for a worker or capacity change."""
        async with self.changed:
            self.changed.notify_all()

    def register(self, body: dict[str, Any]) -> tuple[Worker, Worker | None]:
        """Add or replace a worker. Returns (new worker, previous record with the same id or None)."""
        now = time.monotonic()
        previous = self.workers.get(body["worker_id"])
        worker = Worker(
            id=body["worker_id"],
            gpu_name=str(body.get("gpu_name") or "unknown"),
            gpu_mem_gb=float(body.get("gpu_mem_gb") or 0),
            vllm_url=str(body["vllm_url"]).rstrip("/"),
            max_lora_rank=int(body.get("max_lora_rank") or 64),
            registered_at=now,
            last_seen=now,
            max_jobs=min(max(int(body.get("max_jobs") or 1), 1), MAX_JOBS_PER_WORKER),
        )
        if previous is not None:
            worker.inflight = previous.inflight  # requests already sent are still counted down
        self.workers[worker.id] = worker
        return worker, previous

    def get(self, worker_id: str) -> Worker | None:
        return self.workers.get(worker_id)

    def heartbeat(self, worker: Worker, body: dict[str, Any]) -> None:
        """Record a heartbeat's reported state."""
        worker.last_seen = time.monotonic()
        worker.state = str(body.get("state") or "idle")
        worker.vllm_healthy = bool(body.get("vllm_healthy"))
        worker.loaded_adapters = {str(a) for a in body.get("loaded_adapters") or []}
        worker.reported_inflight = int(body.get("inflight") or 0)
        worker.gpu_mem_used_gb = float(body.get("gpu_mem_used_gb") or 0)
        worker.job_id = body.get("job_id") or None
        job_ids = body.get("job_ids")
        if job_ids is None:  # a one-job worker reports job_id only
            job_ids = [worker.job_id] if worker.job_id else []
        worker.job_ids = [str(j) for j in job_ids if j]
        for adapter in list(worker.pending_loads):
            if adapter in worker.loaded_adapters:
                del worker.pending_loads[adapter]
                worker.load_requested_at.pop(adapter, None)
        worker.pending_unloads &= worker.loaded_adapters

    def commands_for(self, worker: Worker) -> list[dict[str, Any]]:
        """Drain the commands to send in this heartbeat's response."""
        now = time.monotonic()
        commands: list[dict[str, Any]] = []
        for job_id in sorted(worker.pending_cancels):
            commands.append({"op": "cancel_job", "job_id": job_id})
        worker.pending_cancels.clear()
        for adapter in sorted(worker.pending_unloads):
            commands.append({"op": "unload_adapter", "adapter": adapter})
            worker.last_used.pop(adapter, None)
        worker.pending_unloads.clear()
        for adapter, sent_at in list(worker.pending_loads.items()):
            if now - worker.load_requested_at.get(adapter, now) > LOAD_EXPIRE_S:
                del worker.pending_loads[adapter]
                worker.load_requested_at.pop(adapter, None)
                continue
            if sent_at == 0 or now - sent_at >= LOAD_RESEND_S:
                commands.append({"op": "load_adapter", "adapter": adapter})
                worker.pending_loads[adapter] = now
        commands.extend(self._evictions(worker))
        return commands

    def _evictions(self, worker: Worker) -> list[dict[str, Any]]:
        """Unload least-recently-used adapters when a worker holds more than the configured number."""
        extra = len(worker.loaded_adapters) - self.settings.max_loaded_adapters
        if extra <= 0:
            return []
        by_age = sorted(worker.loaded_adapters, key=lambda a: worker.last_used.get(a, 0.0))
        victims = by_age[:extra]
        for adapter in victims:
            worker.last_used.pop(adapter, None)
        return [{"op": "unload_adapter", "adapter": a} for a in victims]

    def request_load(self, worker: Worker, adapter: str) -> None:
        """Ask a worker to load an adapter at its next heartbeat (no-op if already asked)."""
        if adapter not in worker.pending_loads:
            worker.pending_loads[adapter] = 0.0
            worker.load_requested_at[adapter] = time.monotonic()

    def healthy(self) -> list[Worker]:
        limit = self.settings.worker_unhealthy_s
        return [w for w in self.workers.values() if w.is_healthy(limit)]

    def remove_dead(self) -> list[Worker]:
        """Drop workers silent for longer than WORKER_REMOVE_S and return them."""
        now = time.monotonic()
        dead = [w for w in self.workers.values() if w.age(now) > self.settings.worker_remove_s]
        for w in dead:
            del self.workers[w.id]
        return dead

    def public(self) -> list[dict[str, Any]]:
        limit = self.settings.worker_unhealthy_s
        return [w.public(limit) for w in sorted(self.workers.values(), key=lambda w: w.id)]
