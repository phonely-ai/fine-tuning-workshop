"""A training run as seen from a notebook: `ws.train(...)` returns a Job."""

from __future__ import annotations

import sys
import time
from typing import Any
from urllib.parse import quote

from . import http
from .errors import WorkshopError

CACHED_MESSAGE = ("Ready at once: this exact training set was already trained (same data and settings), "
                  "so {adapter} needed no training.")


def cached_message(adapter: str) -> str:
    """The one line `Job.wait` prints when the training cache answered."""
    return CACHED_MESSAGE.format(adapter=adapter)


def wait_words(seconds: float | None) -> str:
    """A queue wait in plain words: "under a minute", "about 4 min", "about 1 h 10 min"; "" if unknown."""
    if seconds is None:
        return ""
    if seconds < 60:
        return "under a minute"
    minutes = round(seconds / 60)
    if minutes < 60:
        return f"about {minutes} min"
    return f"about {minutes // 60} h {minutes % 60} min" if minutes % 60 else f"about {minutes // 60} h"


def _describe(job: dict[str, Any]) -> str:
    """One status line for a job."""
    status = job["status"]
    label = f"{job['owner']}/{job['name']}"
    shared = " (sharing an identical run that is already queued)" if job.get("shared_run") else ""
    if status == "queued":
        wait = wait_words(job.get("eta_s"))
        return (f"{label}: waiting for a GPU, position {job.get('position') or '?'} in the queue"
                f"{f', starts in {wait}' if wait else ''}{shared}")
    if status == "running":
        p = job.get("progress") or {}
        step, total, loss = p.get("step"), p.get("total_steps"), p.get("loss")
        if not step:
            return f"{label}: starting on {job.get('worker') or 'a GPU'}"
        text = f"{label}: step {step}/{total or '?'}"
        if job.get("shared_run"):
            text += " (shared run)"
        if loss is not None:
            text += f", loss {loss:.4f}"
        return text
    if status == "succeeded":
        if job.get("shared_run"):
            return f"done: {job.get('adapter')} (trained once for everyone who chose the same data and settings)"
        return f"done: {job.get('adapter')}"
    if status == "failed":
        return f"{label}: failed: {job.get('error') or 'no reason given'}"
    return f"{label}: {status}"


class Job:
    """A training run. Use `wait()` to block until it finishes and get the adapter id."""

    def __init__(self, info: dict[str, Any]) -> None:
        self.id: str = info["id"]
        self._info = info

    def __repr__(self) -> str:
        return f"<Job {self.id} {_describe(self._info)}>"

    def info(self) -> dict[str, Any]:
        """The full job object, fetched fresh from the server."""
        self._info = http.get_json(f"/v1/training/jobs/{quote(self.id)}")
        return self._info

    def status(self) -> str:
        """One of queued, running, succeeded, failed, cancelled."""
        return self.info()["status"]

    def logs(self) -> list[str]:
        """The last log lines from the trainer."""
        return list(self.info().get("log_tail") or [])

    def cancel(self) -> dict[str, Any]:
        """Cancel this run (queued or running). Returns the job object."""
        self._info = http.post_json(f"/v1/training/jobs/{quote(self.id)}/cancel")
        return self._info

    @property
    def cached(self) -> bool:
        """True if this exact training set was already trained, so the model was ready at once."""
        return bool(self._info.get("cached"))

    @property
    def adapter(self) -> str | None:
        """The adapter id once the run has succeeded."""
        return self._info.get("adapter")

    def wait(self, progress: bool = True, poll_s: float = 3) -> str:
        """Block until the run ends. Returns the adapter id, or raises WorkshopError if it did not succeed.

        With `progress=True` a single line is updated in place: queue position, then step and loss,
        then "done: <adapter>". If the same data and settings were already trained (`job.cached`),
        it says so in one line and returns at once.
        """
        poll_s = max(1.0, float(poll_s))
        width = 0
        try:
            while True:
                job = self.info()
                if job.get("cached") and job["status"] == "succeeded":
                    print(cached_message(job["adapter"]))
                    return job["adapter"]
                if progress:
                    line = _describe(job)
                    sys.stdout.write("\r" + line.ljust(width))
                    sys.stdout.flush()
                    width = max(width, len(line))
                if job["status"] not in ("queued", "running"):
                    break
                time.sleep(poll_s)
        except KeyboardInterrupt:
            if progress:
                sys.stdout.write("\n")
            print("Stopped waiting. The run keeps going on the server: call job.wait() again or job.cancel().")
            raise
        if progress:
            sys.stdout.write("\n")
            sys.stdout.flush()
        if job["status"] == "succeeded":
            return job["adapter"]
        if job["status"] == "cancelled":
            raise WorkshopError(f"Training run '{job['name']}' was cancelled.", code="job_cancelled", body=job)
        raise WorkshopError(
            f"Training run '{job['name']}' failed: {job.get('error') or 'no reason given'}. "
            "See job.logs() for details.",
            code="job_failed",
            body=job,
        )
