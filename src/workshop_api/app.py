"""The FastAPI application: routes, error format, prefix handling, request logging, housekeeping."""

from __future__ import annotations

import asyncio
import contextlib
import hmac
import json
import logging
import random
import time
from collections.abc import AsyncIterator
from typing import Any

import anyio.to_thread
from fastapi import FastAPI
from starlette.exceptions import HTTPException as StarletteHTTPException

from . import routes_admin, routes_user, routes_worker
from .adapters import MAX_ARCHIVE_BYTES
from .config import Settings
from .errors import error_body, install_error_handlers
from .services import Services

PREFIX = "/services/workshop"
log = logging.getLogger("workshop_api")
SLOW_MS = 10_000  # a routine request slower than this is logged at INFO anyway


def request_kind(method: str, path: str) -> str | None:
    """The routine, frequent requests (a room runs thousands a minute): logged at DEBUG when they succeed
    quickly, and counted in the per-minute summary instead. None for every other request."""
    if path == "/v1/chat/completions":
        return "chat"
    if path in ("/worker/heartbeat", "/worker/jobs/claim", "/healthz", "/v1/status"):
        return path.rsplit("/", 1)[-1]
    if path.startswith("/worker/jobs/") and path.endswith("/progress"):
        return "progress"
    if method == "GET" and path.startswith("/v1/training/jobs/"):
        return "job_poll"
    return None


class RequestStats:
    """Per-minute counts and latency percentiles of the routine requests, logged as one INFO line
    (journald drops lines beyond 10,000 per 30 s per service, which one line per chat would exceed)."""

    def __init__(self, window_s: float = 60.0, keep: int = 20_000) -> None:
        self.window_s = window_s
        self.keep = keep
        self.started = time.monotonic()
        self.ms: dict[str, list[float]] = {}
        self.count: dict[str, int] = {}
        self.errors: dict[str, int] = {}
        self.max_ms: dict[str, float] = {}  # exact, whatever the sample keeps

    def add(self, kind: str, status: int, ms: float) -> None:
        n = self.count.get(kind, 0) + 1
        self.count[kind] = n
        if ms > self.max_ms.get(kind, -1.0):
            self.max_ms[kind] = ms
        if status >= 400:
            self.errors[kind] = self.errors.get(kind, 0) + 1
        samples = self.ms.setdefault(kind, [])
        if len(samples) < self.keep:
            samples.append(ms)
        else:  # a fair sample of the window once it is long (reservoir sampling)
            j = random.randrange(n)
            if j < self.keep:
                samples[j] = ms

    def flush_if_due(self) -> None:
        elapsed = time.monotonic() - self.started
        if elapsed < self.window_s:
            return
        summary: dict[str, Any] = {}
        for kind, n in sorted(self.count.items()):
            v = sorted(self.ms.get(kind) or [0.0])
            summary[kind] = {"n": n, "per_s": round(n / elapsed, 1), "p50_ms": round(v[len(v) // 2], 1),
                             "p95_ms": round(v[min(len(v) - 1, int(0.95 * len(v)))], 1),
                             "max_ms": round(self.max_ms.get(kind, v[-1]), 1),
                             "errors": self.errors.get(kind, 0)}
        if summary:
            log.info(json.dumps({"event": "requests", "window_s": round(elapsed), **summary}))
        self.started = time.monotonic()
        self.ms, self.count, self.errors, self.max_ms = {}, {}, {}, {}


class PrefixAndLogMiddleware:
    """Serve every route both at `/` and under `/services/workshop/`, and log one JSON line per request.

    JupyterHub proxies the API under /services/workshop/, so that prefix is stripped before routing.
    Routine requests (chat, heartbeats, claims, progress, job polls, status) are logged at DEBUG unless
    they fail or are slow, and summarised once a minute at INFO (`RequestStats`).
    """

    def __init__(self, app: Any, stats: RequestStats | None = None) -> None:
        self.app = app
        self.stats = stats or RequestStats()

    async def __call__(self, scope: dict[str, Any], receive: Any, send: Any) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        path: str = scope["path"]
        if path == PREFIX or path.startswith(PREFIX + "/"):
            scope = dict(scope)
            scope["path"] = path[len(PREFIX):] or "/"
            scope["workshop_prefix"] = PREFIX  # the admin cookie is scoped to the path the browser used
            raw = scope.get("raw_path")
            if isinstance(raw, bytes) and raw.startswith(PREFIX.encode()):
                scope["raw_path"] = raw[len(PREFIX):] or b"/"
        started = time.perf_counter()
        status = {"code": 500}

        async def send_wrapper(message: dict[str, Any]) -> None:
            if message["type"] == "http.response.start":
                status["code"] = message["status"]
            await send(message)

        try:
            await self.app(scope, receive, send_wrapper)
        finally:
            ms = (time.perf_counter() - started) * 1000
            kind = request_kind(scope["method"], scope["path"])
            level = logging.INFO
            if kind is not None:
                self.stats.add(kind, status["code"], ms)
                if status["code"] < 400 and ms < SLOW_MS:
                    level = logging.DEBUG
            if log.isEnabledFor(level):
                state = scope.get("state") or {}
                log.log(
                    level,
                    json.dumps(
                        {
                            "event": "request",
                            "method": scope["method"],
                            "path": scope["path"],
                            "status": status["code"],
                            "ms": round(ms, 1),
                            "user": state.get("user") if isinstance(state, dict) else None,
                        }
                    ),
                )


# An adapter archive upload: the archive (at most MAX_ARCHIVE_BYTES) plus the multipart form around it.
ARCHIVE_REQUEST_BYTES = MAX_ARCHIVE_BYTES + 1024 * 1024


class BodyLimitMiddleware:
    """Refuse oversized request bodies before any parsing: by Content-Length, then while streaming.

    Limits: training-data uploads 25 MB, other requests 2 MB, adapter archives (worker completion,
    admin upload) 2 GB plus the form. An archive route also checks its bearer token here, before a
    single byte of the body is read: FastAPI would otherwise spool the whole upload to disk before the
    route's own authentication runs.
    """

    def __init__(self, app: Any, settings: Settings) -> None:
        self.app = app
        self.settings = settings

    @staticmethod
    def archive_route(path: str) -> str | None:
        """"admin" or "worker" for the routes that take adapter archives, else None."""
        if path == "/admin/adapters":
            return "admin"
        if path.startswith("/worker/jobs/") and path.endswith("/complete"):
            return "worker"
        return None

    def limit_for(self, path: str) -> int:
        if self.archive_route(path):
            return ARCHIVE_REQUEST_BYTES
        if path == "/v1/files":
            return self.settings.max_upload_request_bytes
        return self.settings.max_json_request_bytes

    async def __call__(self, scope: dict[str, Any], receive: Any, send: Any) -> None:
        if scope["type"] != "http" or scope["method"] in ("GET", "HEAD", "OPTIONS"):
            await self.app(scope, receive, send)
            return
        archive = self.archive_route(scope["path"])
        if archive:
            token = (self.settings.admin_token if archive == "admin" else self.settings.worker_token).encode()
            header = dict(scope.get("headers") or []).get(b"authorization", b"")
            scheme, _, given = header.partition(b" ")
            if scheme.lower() != b"bearer" or not given.strip() or not hmac.compare_digest(given.strip(), token):
                await _send_json(send, 401, error_body("unauthorized", f"{archive.capitalize()} token missing or wrong."))
                return
        limit = self.limit_for(scope["path"])
        message = (
            f"The request is too large: the limit is {limit // (1024 * 1024)} MB"
            + (" for an upload." if scope["path"] == "/v1/files" else ".")
        )
        length = dict(scope.get("headers") or []).get(b"content-length")
        if length is not None and length.isdigit() and int(length) > limit:
            await _send_json(send, 413, error_body("request_too_large", message))
            return
        received = 0
        started = False

        async def limited_receive() -> dict[str, Any]:
            nonlocal received
            msg = await receive()
            if msg["type"] == "http.request":
                received += len(msg.get("body", b""))
                if received > limit:
                    raise StarletteHTTPException(413, detail=message)
            return msg

        async def tracking_send(msg: dict[str, Any]) -> None:
            nonlocal started
            if msg["type"] == "http.response.start":
                started = True
            await send(msg)

        try:
            await self.app(scope, limited_receive, tracking_send)
        except StarletteHTTPException as exc:
            if exc.status_code != 413 or started:
                raise
            await _send_json(send, 413, error_body("request_too_large", message))


async def _send_json(send: Any, status: int, body: dict[str, Any]) -> None:
    data = json.dumps(body).encode()
    await send({"type": "http.response.start", "status": status,
                "headers": [(b"content-type", b"application/json"), (b"content-length", str(len(data)).encode())]})
    await send({"type": "http.response.body", "body": data})


FILE_THREADS = 64  # anyio threads for file reads and writes (Starlette uses them for uploads and downloads);
# more made the API grow to several GB (each thread's malloc arena), hence also MALLOC_ARENA_MAX in hub.env
CHECKPOINT_EVERY_S = 10.0  # the database's WAL is copied back in a thread this often (Database.checkpoint)


async def _housekeeping(svc: Services, request_stats: RequestStats | None = None) -> None:
    """Every few seconds: drop dead workers, requeue their jobs, fail jobs past the time limit, and wake the
    waiting requests if the set of healthy workers changed; once a minute, log the routine requests' summary."""
    healthy_before: frozenset[str] = frozenset()
    while True:
        await asyncio.sleep(svc.settings.reaper_interval_s)
        try:
            removed = svc.workers.remove_dead()
            for worker in removed:
                log.warning(json.dumps({"event": "worker_removed", "worker": worker.id}))
                svc.recent_errors.add("workers", f"worker {worker.id} stopped heartbeating and was removed")
                svc.jobs.on_worker_removed(worker)
            svc.jobs.sweep()
            healthy = frozenset(w.id for w in svc.workers.healthy())
            if removed or healthy != healthy_before:  # e.g. a worker went silent: its waiters look elsewhere
                await svc.workers.notify()
            healthy_before = healthy
            if request_stats is not None:
                request_stats.flush_if_due()
        except Exception as exc:  # housekeeping must never die
            log.exception("housekeeping failed")
            svc.recent_errors.add("housekeeping", f"{type(exc).__name__}: {exc}")


async def _checkpoints(svc: Services) -> None:
    """Every CHECKPOINT_EVERY_S, copy the database's WAL back in a thread (one at a time), apart from
    housekeeping, so that a slow disk never holds up finding dead workers or timed-out runs."""
    while True:
        await asyncio.sleep(CHECKPOINT_EVERY_S)
        try:
            await asyncio.to_thread(svc.db.checkpoint)
        except Exception as exc:  # noqa: BLE001 - the next one tries again
            svc.recent_errors.add("database", f"checkpoint failed: {type(exc).__name__}: {exc}")


def create_app(settings: Settings) -> FastAPI:
    """Build the API for the given settings."""
    request_stats = RequestStats()

    @contextlib.asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        # Starlette reads and writes upload and download files in anyio's threads, 40 at a time by default:
        # with a hundred adapter archives (about 120 MB each) moving at once, a 1 MB training file waited
        # tens of seconds for a thread.
        anyio.to_thread.current_default_thread_limiter().total_tokens = FILE_THREADS
        svc = Services.build(settings)
        app.state.services = svc
        app.state.recent_errors = svc.recent_errors
        tasks = [asyncio.create_task(_housekeeping(svc, request_stats)), asyncio.create_task(_checkpoints(svc)),
                 asyncio.create_task(svc.loop_lag.run())]
        log.info(json.dumps({"event": "started", "data_dir": str(settings.data_dir),
                             "claude_backend": settings.claude_backend, "base_model": settings.base_model}))
        try:
            yield
        finally:
            for task in tasks:
                task.cancel()
            for task in tasks:
                with contextlib.suppress(asyncio.CancelledError):
                    await task
            await svc.close()

    app = FastAPI(title="Workshop API", lifespan=lifespan, docs_url="/docs", redoc_url=None)
    install_error_handlers(app)
    app.include_router(routes_user.router)
    app.include_router(routes_worker.router)
    app.include_router(routes_admin.admin)
    app.include_router(routes_admin.public)
    app.add_middleware(BodyLimitMiddleware, settings=settings)
    app.add_middleware(PrefixAndLogMiddleware, stats=request_stats)  # added last, so it runs first (strips the prefix)
    return app
