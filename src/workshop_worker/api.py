"""Async client for the coordinator API's worker endpoints (SPEC.md, "Workers")."""

from __future__ import annotations

import json
from typing import Any
from urllib.parse import quote

import httpx


class ApiError(Exception):
    """An API call failed. `transient` errors (network, 5xx, 429) are worth retrying."""

    def __init__(self, message: str, status: int | None = None, code: str = "", transient: bool = False):
        super().__init__(message)
        self.status = status
        self.code = code
        self.transient = transient


class UnknownWorker(ApiError):
    """The API does not know this worker (it restarted or dropped us): register again."""


class JobGone(ApiError):
    """The job is no longer ours (cancelled, requeued or deleted): stop working on it."""


class StaleAttempt(JobGone):
    """409 `stale_attempt`: the job was requeued and another attempt (maybe elsewhere) owns it now.

    The worker must stop the trainer, throw away its adapter and go back to idle.
    """


def attempt_fields(worker_id: str, attempt: int | None) -> dict[str, Any]:
    """The fields that tell the API which worker and which attempt of a job a call is about."""
    fields: dict[str, Any] = {"worker_id": worker_id}
    if attempt is not None:
        fields["attempt"] = attempt
    return fields


def _error_parts(resp: httpx.Response) -> tuple[str, str]:
    try:
        body = resp.json()
        err = body.get("error", body) if isinstance(body, dict) else {}
        if isinstance(err, dict):
            return str(err.get("code", "")), str(err.get("message", "") or err.get("detail", ""))
        return "", str(err)
    except ValueError:
        return "", resp.text[:200]


class ApiClient:
    """Calls the worker endpoints with the worker bearer token."""

    def __init__(self, base_url: str, token: str, transport: httpx.AsyncBaseTransport | None = None):
        self.http = httpx.AsyncClient(
            base_url=base_url,
            headers={"Authorization": f"Bearer {token}"},
            timeout=httpx.Timeout(30.0, connect=5.0),
            transport=transport,
        )

    async def aclose(self) -> None:
        """Close the connection pool."""
        await self.http.aclose()

    async def _request(self, method: str, path: str, scope: str, **kwargs: Any) -> httpx.Response:
        """Send one request and turn failures into ApiError subclasses.

        `scope` says what a 404 means: "worker" (unknown worker), "job" (job gone) or "other".
        """
        try:
            resp = await self.http.request(method, path, **kwargs)
        except httpx.HTTPError as e:
            raise ApiError(f"{method} {path}: {type(e).__name__}: {e}", transient=True) from None
        if resp.status_code < 400:
            return resp
        code, message = _error_parts(resp)
        text = f"{method} {path}: HTTP {resp.status_code} {code} {message}".strip()
        status = resp.status_code
        if status == 401 and scope != "register":
            raise UnknownWorker(text, status, code)
        if scope == "worker" and status == 404:
            raise UnknownWorker(text, status, code)
        if scope == "job" and status == 409 and code == "stale_attempt":
            raise StaleAttempt(text, status, code)
        if scope == "job" and status in (404, 409, 410):
            if "worker" in code.lower():
                raise UnknownWorker(text, status, code)
            raise JobGone(text, status, code)
        raise ApiError(text, status, code, transient=status >= 500 or status == 429)

    async def register(self, body: dict[str, Any]) -> dict[str, Any]:
        """POST /worker/register."""
        return (await self._request("POST", "/worker/register", "register", json=body)).json()

    async def heartbeat(self, body: dict[str, Any]) -> list[dict[str, Any]]:
        """POST /worker/heartbeat; returns the list of commands."""
        resp = await self._request("POST", "/worker/heartbeat", "worker", json=body)
        try:
            commands = resp.json().get("commands") or []
        except (ValueError, AttributeError):
            return []
        return [c for c in commands if isinstance(c, dict)]

    async def claim(self, worker_id: str, running_jobs: list[str] | None = None) -> dict[str, Any] | None:
        """POST /worker/jobs/claim; returns the job or None when there is nothing to run (204).

        `running_jobs` lists the jobs this worker is still training, so the API knows the others it
        thought were running here are lost (and requeues them) while these keep their slots.
        """
        body: dict[str, Any] = {"worker_id": worker_id}
        if running_jobs is not None:
            body["running_jobs"] = list(running_jobs)
        resp = await self._request("POST", "/worker/jobs/claim", "worker", json=body)
        if resp.status_code == 204 or not resp.content:
            return None
        job = resp.json().get("job")
        return job if isinstance(job, dict) else None

    async def progress(self, job_id: str, body: dict[str, Any]) -> bool:
        """POST progress; returns True if the API asks us to cancel."""
        resp = await self._request(
            "POST", f"/worker/jobs/{quote(job_id, safe='')}/progress", "job", json=body
        )
        try:
            return bool(resp.json().get("cancel"))
        except (ValueError, AttributeError):
            return False

    async def complete(
        self, job_id: str, archive: bytes, metrics: dict[str, Any], worker_id: str, attempt: int | None
    ) -> None:
        """POST complete with the adapter tar.gz, metrics, worker_id and attempt (multipart form)."""
        form = {k: str(v) for k, v in attempt_fields(worker_id, attempt).items()}
        await self._request(
            "POST",
            f"/worker/jobs/{quote(job_id, safe='')}/complete",
            "job",
            files={"adapter": ("adapter.tar.gz", archive, "application/gzip")},
            data={"metrics": json.dumps(metrics), **form},
            timeout=httpx.Timeout(300.0, connect=5.0),
        )

    async def fail(
        self, job_id: str, error: str, log_tail: list[str], worker_id: str, attempt: int | None
    ) -> None:
        """POST fail with a plain-English error, the last log lines, worker_id and attempt."""
        await self._request(
            "POST",
            f"/worker/jobs/{quote(job_id, safe='')}/fail",
            "job",
            json={"error": error, "log_tail": log_tail, **attempt_fields(worker_id, attempt)},
        )

    async def get_file(self, file_id: str) -> bytes:
        """GET a training file (JSONL bytes)."""
        resp = await self._request(
            "GET",
            f"/worker/files/{quote(file_id, safe='')}",
            "other",
            timeout=httpx.Timeout(300.0, connect=5.0),
        )
        return resp.content

    async def get_adapter(self, adapter_id: str) -> bytes:
        """GET an adapter tar.gz (the id is URL-encoded, slash included)."""
        resp = await self._request(
            "GET",
            f"/worker/adapters/{quote(adapter_id, safe='')}",
            "other",
            timeout=httpx.Timeout(300.0, connect=5.0),
        )
        return resp.content
