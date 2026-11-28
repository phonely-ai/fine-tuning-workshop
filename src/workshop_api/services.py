"""The service objects one API process holds, built once at startup."""

from __future__ import annotations

import time
from dataclasses import dataclass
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

    def status(self) -> dict[str, Any]:
        """The body of GET /v1/status."""
        counts = self.jobs.counts()
        return {
            "workers": self.workers.public(),
            "queue_length": counts["queued"],
            "running_jobs": counts["running"],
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
            "active": [self.jobs.public(r) for r in self.jobs.active_rows()],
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
        return state


async def services(request: Request) -> Services:
    """FastAPI dependency: the Services of this app."""
    return request.app.state.services


Svc = Annotated[Services, Depends(services)]
