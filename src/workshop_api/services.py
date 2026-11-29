"""The service objects one API process holds, built once at startup."""

from __future__ import annotations

import asyncio
import os
import time
from collections import deque
from dataclasses import dataclass, field
from typing import Annotated, Any

from fastapi import Depends, Request

from .claude import ClaudeService
from .config import Settings
from .db import Database
from .errors import RecentErrors
from .files import FileStore
from .identity import UserStore
from .jobs import JobService
from .leaderboard import Leaderboard
from .predictions import Predictions
from .router import Router
from .workers import WorkerRegistry

ARCHIVE_SENDS = 96  # adapter archives (about 120 MB each) the API sends at once: 150 at once stayed under 0.8 GB,
# 450 at once grew the API to 9 GB; 32 queued runs' start downloads for up to 90 s at 150 workers


class LoopLag:
    """How late the event loop wakes up (shown on the admin page). Everything runs on one loop, so lag here
    is the time every request waits before it is even looked at; above about 100 ms the API is overloaded."""

    def __init__(self, interval_s: float = 0.25, keep: int = 1200) -> None:
        self.interval_s = interval_s
        self.samples: deque[float] = deque(maxlen=keep)  # the last five minutes at the default interval
        self.max_ms = 0.0

    async def run(self) -> None:
        loop = asyncio.get_running_loop()
        while True:
            started = loop.time()
            await asyncio.sleep(self.interval_s)
            lag_ms = max(0.0, (loop.time() - started - self.interval_s) * 1000)
            self.samples.append(lag_ms)
            self.max_ms = max(self.max_ms, lag_ms)

    def public(self) -> dict[str, Any]:
        recent = sorted(self.samples)
        if not recent:
            return {"lag_ms_p50": None, "lag_ms_p95": None, "lag_ms_max_recent": None, "lag_ms_max": None}
        return {"lag_ms_p50": round(recent[len(recent) // 2], 1),
                "lag_ms_p95": round(recent[min(len(recent) - 1, int(0.95 * len(recent)))], 1),
                "lag_ms_max_recent": round(recent[-1], 1), "lag_ms_max": round(self.max_ms, 1)}


@dataclass
class Services:
    """Everything a route handler needs."""

    settings: Settings
    db: Database
    users: UserStore
    files: FileStore
    workers: WorkerRegistry
    jobs: JobService
    router: Router
    claude: ClaudeService
    leaderboard: Leaderboard
    recent_errors: RecentErrors
    predictions: Predictions
    loop_lag: LoopLag = field(default_factory=LoopLag)
    room_cache: dict[str, tuple[float, str]] = field(default_factory=dict)  # room view: grouping -> (rendered at, html)
    _preload: tuple[float, list[str]] = (-1e9, [])  # (checked at, PRELOAD_ADAPTERS that exist)
    # Adapter archives sent at once (routes_worker.ArchiveResponse); made inside the running event loop.
    archive_slots: asyncio.Semaphore = field(default_factory=lambda: asyncio.Semaphore(ARCHIVE_SENDS))

    def preload_ready(self) -> list[str]:
        """The PRELOAD_ADAPTERS that are published (with an archive), checked at most every 5 s: each worker's
        heartbeat asks for these to be loaded."""
        checked_at, ready = self._preload
        if time.monotonic() - checked_at >= 5.0:
            rows = [self.db.one("SELECT path FROM adapters WHERE id = ?", (a,)) for a in self.settings.preload_adapters]
            ready = [a for a, r in zip(self.settings.preload_adapters, rows) if r and r["path"] and os.path.isfile(r["path"])]
            self._preload = (time.monotonic(), ready)
        return ready

    def preload_changed(self) -> None:
        """A shared adapter was published: the next preload_ready() looks again (prepare waits on its list)."""
        self._preload = (-1e9, [])

    @classmethod
    def build(cls, settings: Settings) -> Services:
        settings.data_dir.mkdir(parents=True, exist_ok=True)
        settings.adapters_dir.mkdir(parents=True, exist_ok=True)
        db = Database(settings.db_path)
        recent = RecentErrors()
        workers = WorkerRegistry(settings)
        return cls(
            settings=settings,
            db=db,
            users=UserStore(db),
            files=FileStore(db, settings.files_dir),
            workers=workers,
            jobs=JobService(db, settings, workers),
            router=Router(settings, db, workers, recent),
            claude=ClaudeService(settings, db, recent),
            leaderboard=Leaderboard(db, settings.leaderboard_metric),
            recent_errors=recent,
            predictions=Predictions(db, settings.prediction_questions),
        )

    async def close(self) -> None:
        await self.router.close()
        self.claude.close()
        self.db.close()

    def status(self, username: str | None = None) -> dict[str, Any]:
        """The body of GET /v1/status. `queue_wait_s`: about how long a run this person queued now would
        wait for a GPU (someone who has not trained yet, without a person), None when no GPU is ready."""
        counts = self.jobs.counts()
        position = self.jobs.position_if_queued_now(username or "")
        return {
            "workers": self.workers.public(),
            "preload_adapters": self.preload_ready(),
            "queue_length": counts["queued"],
            "running_jobs": counts["running"],
            "queue_wait_s": self.jobs.eta_s(position),
            "base_model": self.settings.base_model,
            "event_calls": self.settings.event_calls,
            "claude": {
                "available": self.claude.available,
                "backend": self.settings.claude_backend,
                "cache_entries": self.claude.cache_entries(),
            },
        }

    def admin_state(self) -> dict[str, Any]:
        """Everything in status plus users, jobs by status, Claude usage and recent errors."""
        state = self.status()
        now = time.monotonic()
        for public, worker in zip(state["workers"], sorted(self.workers.workers.values(), key=lambda w: w.id)):
            public["last_seen_s"] = round(now - worker.last_seen, 1)
            public["job_id"] = worker.job_id
            public["vllm_url"] = worker.vllm_url
            public["gpu_mem_gb"] = worker.gpu_mem_gb
            public["gpu_mem_used_gb"] = worker.gpu_mem_used_gb
            public["pending_loads"] = sorted(worker.pending_loads)
        state["users"] = {"count": self.users.count(), "list": self.users.list()}
        state["jobs"] = {
            "counts": self.jobs.counts(),
            "active": self.jobs.active_public(),
        }
        state["claude"].update(
            {
                "backend": self.settings.claude_backend,
                "thinking": self.settings.claude_thinking,
                "model_id": self.settings.bedrock_model_id,
                "in_flight": self.claude.limiter.in_flight,
                "totals": self.claude.usage_totals(),
                "by_user": self.claude.usage(),
                "last_error": self.claude.last_error,
            }
        )
        state["recent_errors"] = self.recent_errors.list()
        state["db"] = self.db.stats.public()
        state["loop"] = self.loop_lag.public()
        return state


async def services(request: Request) -> Services:
    """FastAPI dependency: the Services of this app."""
    return request.app.state.services


Svc = Annotated[Services, Depends(services)]
