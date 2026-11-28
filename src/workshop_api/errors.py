"""One error type for the whole service, rendered as {"error": {"code", "message"}}."""

from __future__ import annotations

import time
from collections import deque
from typing import Any

from fastapi import Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from starlette.exceptions import HTTPException as StarletteHTTPException


class APIError(Exception):
    """An error with an HTTP status, a stable code and a one-line plain-English message."""

    def __init__(
        self,
        status: int,
        code: str,
        message: str,
        *,
        retry_after: float | None = None,
        extra: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(message)
        self.status = status
        self.code = code
        self.message = message
        self.retry_after = retry_after
        self.extra = extra or {}


def error_body(code: str, message: str, **extra: Any) -> dict[str, Any]:
    """Build the JSON error body used by every route."""
    body: dict[str, Any] = {"error": {"code": code, "message": message}}
    body.update(extra)
    return body


class RecentErrors:
    """A small ring buffer of recent server-side problems, shown on the admin page."""

    def __init__(self, size: int = 50) -> None:
        self._items: deque[dict[str, Any]] = deque(maxlen=size)

    def add(self, where: str, message: str, user: str | None = None) -> None:
        self._items.append(
            {
                "at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                "where": where,
                "user": user,
                "message": message[:500],
            }
        )

    def list(self) -> list[dict[str, Any]]:
        return list(reversed(self._items))


def _response(exc: APIError) -> JSONResponse:
    headers = {}
    if exc.retry_after is not None:
        headers["Retry-After"] = str(max(1, round(exc.retry_after)))
    return JSONResponse(error_body(exc.code, exc.message, **exc.extra), status_code=exc.status, headers=headers)


def install_error_handlers(app: Any) -> None:
    """Render APIError, HTTP errors and validation errors in the shared error format."""

    @app.exception_handler(APIError)
    async def _api_error(request: Request, exc: APIError) -> JSONResponse:
        if exc.status >= 500:
            recent: RecentErrors | None = getattr(request.app.state, "recent_errors", None)
            if recent is not None:
                recent.add(request.url.path, f"{exc.code}: {exc.message}", getattr(request.state, "user", None))
        return _response(exc)

    @app.exception_handler(StarletteHTTPException)
    async def _http_error(request: Request, exc: StarletteHTTPException) -> JSONResponse:
        code = {404: "not_found", 405: "method_not_allowed", 413: "request_too_large"}.get(exc.status_code, "http_error")
        message = exc.detail if isinstance(exc.detail, str) else "Request failed."
        if exc.status_code == 404:
            message = f"There is no route {request.method} {request.url.path}."
        return JSONResponse(error_body(code, message), status_code=exc.status_code)

    @app.exception_handler(RequestValidationError)
    async def _validation_error(request: Request, exc: RequestValidationError) -> JSONResponse:
        first = exc.errors()[0] if exc.errors() else {}
        where = ".".join(str(p) for p in first.get("loc", ()) if p != "body")
        message = f"Invalid request: {where + ': ' if where else ''}{first.get('msg', 'bad input')}."
        return JSONResponse(error_body("invalid_request", message), status_code=400)

    @app.exception_handler(Exception)
    async def _unexpected(request: Request, exc: Exception) -> JSONResponse:
        recent: RecentErrors | None = getattr(request.app.state, "recent_errors", None)
        if recent is not None:
            recent.add(request.url.path, f"{type(exc).__name__}: {exc}", getattr(request.state, "user", None))
        return JSONResponse(
            error_body("internal_error", "Something went wrong on the workshop server. Please try again."),
            status_code=500,
        )
