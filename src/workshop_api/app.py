"""The FastAPI application: routes, error format, prefix handling, request logging, housekeeping."""

from __future__ import annotations

import asyncio
import contextlib
import hmac
import json
import logging
import time
from collections.abc import AsyncIterator
from typing import Any

from fastapi import FastAPI
from starlette.exceptions import HTTPException as StarletteHTTPException

from . import routes_admin, routes_user, routes_worker
from .adapters import MAX_ARCHIVE_BYTES
from .config import Settings
from .errors import error_body, install_error_handlers
from .services import Services

PREFIX = "/services/workshop"
log = logging.getLogger("workshop_api")


class PrefixAndLogMiddleware:
    """Serve every route both at `/` and under `/services/workshop/`, and log one JSON line per request.

    JupyterHub proxies the API under /services/workshop/, so that prefix is stripped before routing.
    Worker heartbeats are logged at DEBUG to keep the log readable.
    """

    def __init__(self, app: Any) -> None:
        self.app = app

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
            level = logging.DEBUG if scope["path"] in ("/worker/heartbeat", "/healthz") else logging.INFO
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
                            "ms": round((time.perf_counter() - started) * 1000, 1),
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


async def _housekeeping(svc: Services) -> None:
    """Every few seconds: drop dead workers, requeue their jobs, fail jobs past the time limit."""
    while True:
        await asyncio.sleep(svc.settings.reaper_interval_s)
        try:
            for worker in svc.workers.remove_dead():
                log.warning(json.dumps({"event": "worker_removed", "worker": worker.id}))
                svc.recent_errors.add("workers", f"worker {worker.id} stopped heartbeating and was removed")
                svc.jobs.on_worker_removed(worker)
            svc.jobs.sweep()
            await svc.workers.notify()
        except Exception as exc:  # housekeeping must never die
            log.exception("housekeeping failed")
            svc.recent_errors.add("housekeeping", f"{type(exc).__name__}: {exc}")


def create_app(settings: Settings) -> FastAPI:
    """Build the API for the given settings."""

    @contextlib.asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        svc = Services.build(settings)
        app.state.services = svc
        app.state.recent_errors = svc.recent_errors
        task = asyncio.create_task(_housekeeping(svc))
        log.info(json.dumps({"event": "started", "data_dir": str(settings.data_dir),
                             "claude_backend": settings.claude_backend, "base_model": settings.base_model}))
        try:
            yield
        finally:
            task.cancel()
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
    app.add_middleware(PrefixAndLogMiddleware)  # added last, so it runs first (strips the prefix)
    return app
