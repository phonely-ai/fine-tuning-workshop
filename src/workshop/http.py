"""Configuration and the HTTP layer: auth header, retries with backoff and jitter, friendly errors."""

from __future__ import annotations

import os
import random
import sys
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import httpx

from .errors import WorkshopError

DEFAULT_API_URL = "http://127.0.0.1:8090"
RETRY_STATUSES = {429, 502, 503, 504}


@dataclass
class Config:
    """Where the API is and who we are. Read from the environment unless set with configure()."""

    api_url: str
    token: str
    retries: int = 6
    backoff_s: float = 1.0
    max_backoff_s: float = 15.0
    timeout_s: float = 360.0


_config: Config | None = None
_client: httpx.Client | None = None
_lock = threading.Lock()


def _token_from_env() -> str:
    token = os.environ.get("WORKSHOP_TOKEN", "").strip()
    if token:
        return token
    path = Path.home() / ".workshop" / "token"
    try:
        return path.read_text().strip()
    except OSError:
        return ""


def configure(
    api_url: str | None = None,
    token: str | None = None,
    *,
    retries: int | None = None,
    backoff_s: float | None = None,
    timeout_s: float | None = None,
) -> Config:
    """Override where the SDK connects and how it retries (normally everything comes from the environment)."""
    global _config, _client
    with _lock:
        cfg = _config or _from_env()
        if api_url is not None:
            cfg.api_url = api_url.rstrip("/")
        if token is not None:
            cfg.token = token
        if retries is not None:
            cfg.retries = retries
        if backoff_s is not None:
            cfg.backoff_s = backoff_s
        if timeout_s is not None:
            cfg.timeout_s = timeout_s
        _config = cfg
        if _client is not None:
            _client.close()
            _client = None
        return cfg


def _from_env() -> Config:
    retries = os.environ.get("WORKSHOP_RETRIES", "").strip()
    return Config(
        api_url=os.environ.get("WORKSHOP_API_URL", DEFAULT_API_URL).rstrip("/"),
        token=_token_from_env(),
        retries=int(retries) if retries else 6,
    )


def config() -> Config:
    """The current configuration (read from the environment on first use)."""
    global _config
    with _lock:
        if _config is None:
            _config = _from_env()
        return _config


def _http() -> httpx.Client:
    global _client
    cfg = config()
    with _lock:
        if _client is None:
            _client = httpx.Client(
                base_url=cfg.api_url,
                timeout=httpx.Timeout(cfg.timeout_s, connect=10.0),
                limits=httpx.Limits(max_connections=64, max_keepalive_connections=32),
            )
        return _client


def _message_from(resp: httpx.Response) -> tuple[str, str, Any]:
    try:
        body = resp.json()
    except ValueError:
        return "", resp.text.strip()[:200] or f"HTTP {resp.status_code}", None
    err = body.get("error") if isinstance(body, dict) else None
    if isinstance(err, dict):
        return str(err.get("code") or ""), str(err.get("message") or f"HTTP {resp.status_code}"), body
    return "", f"HTTP {resp.status_code}", body


def _delay(cfg: Config, attempt: int, resp: httpx.Response | None) -> float:
    """Exponential backoff with full jitter, never shorter than the server's Retry-After."""
    backoff = min(cfg.max_backoff_s, cfg.backoff_s * (2**attempt))
    delay = random.uniform(backoff / 2, backoff)
    if resp is not None:
        try:
            delay = max(delay, min(float(resp.headers.get("retry-after", 0)), 60.0))
        except ValueError:
            pass
    return delay


def request(method: str, path: str, **kwargs: Any) -> httpx.Response:
    """Send a request to the workshop API, retrying 429/502/503/504 and connection errors.

    Raises WorkshopError with a one-line message for anything that does not succeed.
    """
    cfg = config()
    if not cfg.token:
        raise WorkshopError(
            "No workshop token found. Open this notebook from the workshop hub, or set WORKSHOP_TOKEN."
        )
    headers = {"Authorization": f"Bearer {cfg.token}", **kwargs.pop("headers", {})}
    last_problem = ""
    last_error: WorkshopError | None = None
    for attempt in range(cfg.retries + 1):
        resp: httpx.Response | None = None
        try:
            resp = _http().request(method, path, headers=headers, **kwargs)
        except httpx.TimeoutException:
            last_problem, last_error = "The workshop service took too long to answer.", None
        except httpx.TransportError:
            last_problem, last_error = f"Cannot reach the workshop service at {cfg.api_url}.", None
        else:
            if resp.status_code < 400:
                return resp
            code, message, body = _message_from(resp)
            if resp.status_code not in RETRY_STATUSES:
                raise WorkshopError(message, status=resp.status_code, code=code, body=body)
            last_error = WorkshopError(message, status=resp.status_code, code=code, body=body)
        if attempt < cfg.retries:
            delay = _delay(cfg, attempt, resp)
            _notice(last_error.message if last_error else last_problem, delay)
            time.sleep(delay)
            if "files" in kwargs:
                _rewind(kwargs["files"])
    if last_error is not None:
        raise last_error
    raise WorkshopError(f"{last_problem} Tried {cfg.retries + 1} times; try again in a minute or ask an organiser.")


_last_notice = 0.0


def _notice(problem: str, delay: float) -> None:
    """Say once in a while why a call is taking long, so a waiting notebook does not look frozen."""
    global _last_notice
    now = time.monotonic()
    if delay >= 3 and now - _last_notice > 30:
        _last_notice = now
        sys.stderr.write(f"workshop: {problem}; retrying automatically...\n")
        sys.stderr.flush()


def _rewind(files: Any) -> None:
    """File objects in a multipart upload must be read again from the start on retry."""
    values = files.values() if isinstance(files, dict) else files
    for value in values:
        obj = value[1] if isinstance(value, tuple) and len(value) > 1 else value
        if hasattr(obj, "seek"):
            obj.seek(0)


def get_json(path: str, **kwargs: Any) -> Any:
    return request("GET", path, **kwargs).json()


def post_json(path: str, body: Any = None, **kwargs: Any) -> Any:
    return request("POST", path, json=body, **kwargs).json()
