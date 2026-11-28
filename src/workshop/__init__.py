"""The workshop SDK: `import workshop as ws`.

Everything goes through the workshop API (URL in WORKSHOP_API_URL, token in WORKSHOP_TOKEN or
~/.workshop/token). Calls retry by themselves when the GPUs or Claude are busy; anything that
still fails raises `ws.WorkshopError` with a one-line explanation.

    ws.me()                                   who am I: {"user", "table", "name"}
    ws.status()                               GPU pool and training queue
    ws.models()                               model ids I may use
    ws.chat(model, messages, tools=None, **kw)  one chat completion, as a dict
    ws.client()                               an openai.OpenAI client pointed at the workshop
    ws.upload(data)                           upload JSONL training data (path or list of dicts)
    ws.train(name, data, recipe=None)         start a LoRA training run -> Job
    job.wait() / job.status() / job.logs() / job.cancel()
    ws.jobs(), ws.adapters()                  my runs; adapters I may use
    ws.submit(model, metrics, recipe, notes)  post a result to the leaderboard
    ws.leaderboard(table=None)                results so far (a DataFrame if pandas is installed)
    ws.predict(question, answer)              my prediction for a room question (a later one replaces it)
    ws.predictions(question=None)             the room's answers: counts per answer, mean for numbers
    ws.update_notebooks()                     fetch new workshop content without touching my edits
"""

from __future__ import annotations

import io
import json
import os
from pathlib import Path
from typing import Any

from . import http
from .errors import WorkshopError, install_notebook_display
from .http import configure
from .jobs import Job
from .notebooks import update_notebooks

__all__ = [
    "Job",
    "WorkshopError",
    "adapters",
    "chat",
    "client",
    "configure",
    "jobs",
    "leaderboard",
    "me",
    "models",
    "predict",
    "predictions",
    "status",
    "submit",
    "train",
    "update_notebooks",
    "upload",
]


def me() -> dict[str, Any]:
    """Who you are: {"user": "07-maria", "table": 7, "name": "maria"}."""
    return http.get_json("/v1/me")


def status() -> dict[str, Any]:
    """The GPU pool, the training queue, and Claude: {available, backend ("bedrock" or "mock"), cache_entries}."""
    return http.get_json("/v1/status")


def models() -> list[str]:
    """The model ids you may use: base, claude, shared adapters, yours and your table's."""
    return [m["id"] for m in http.get_json("/v1/models")["data"]]


def client() -> Any:
    """An `openai.OpenAI` client that talks to the workshop (model "base", "claude" or an adapter id)."""
    import openai

    cfg = http.config()
    if not cfg.token:
        raise WorkshopError("No workshop token found. Open this notebook from the workshop hub, or set WORKSHOP_TOKEN.")
    return openai.OpenAI(base_url=cfg.api_url + "/v1", api_key=cfg.token, max_retries=cfg.retries,
                         timeout=cfg.timeout_s)


def chat(model: str, messages: list[dict[str, Any]], tools: list[dict[str, Any]] | None = None,
         **kwargs: Any) -> dict[str, Any]:
    """One chat completion. Returns the OpenAI response as a dict.

    The extra key "workshop" says where the time went, in milliseconds:
      model_ms    how long the model takes on a GPU of its own (base and adapters: from the token
                  counts, measured on the event GPU; Claude: its service time). Use this to judge speed:
                  it does not change with how busy the room's shared GPUs are.
      latency_ms  the model's own service time right now (for a cached Claude answer, the original call's)
      wait_ms     time spent waiting in the workshop service's queues
      total_ms    total time inside the workshop service
      cache       "hit" or "miss" for Claude, None otherwise
      backend     "bedrock" or "mock" for Claude, "vllm" for base and adapters
    """
    body: dict[str, Any] = {"model": model, "messages": messages, **kwargs}
    if tools:
        body["tools"] = tools
    resp = http.request("POST", "/v1/chat/completions", json=body)
    data = resp.json()
    data["workshop"] = {
        "model_ms": _int_header(resp, "x-workshop-model-ms"),
        "latency_ms": _int_header(resp, "x-workshop-latency-ms"),
        "wait_ms": _int_header(resp, "x-workshop-wait-ms"),
        "total_ms": _int_header(resp, "x-workshop-total-ms"),
        "cache": resp.headers.get("x-workshop-cache"),
        "backend": resp.headers.get("x-workshop-backend"),
    }
    return data


def _int_header(resp: Any, name: str) -> int | None:
    value = resp.headers.get(name)
    return int(value) if value and value.isdigit() else None


def _jsonl_bytes(rows: list[dict[str, Any]]) -> bytes:
    if not isinstance(rows, list) or not all(isinstance(r, dict) for r in rows):
        raise WorkshopError("Training data must be a list of dicts (one example each) or a path to a .jsonl file.")
    if not rows:
        raise WorkshopError("The training data is empty.")
    return ("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n").encode()


def upload(data: str | os.PathLike[str] | list[dict[str, Any]], filename: str | None = None) -> str:
    """Upload JSONL training data (a path or a list of dicts). Returns the file id."""
    if isinstance(data, list):
        payload = _jsonl_bytes(data)
        name = filename or "data.jsonl"
    else:
        path = Path(data)
        if not path.is_file():
            raise WorkshopError(f"There is no file at {path}.")
        payload = path.read_bytes()
        name = filename or path.name
    resp = http.request("POST", "/v1/files", files={"file": (name, io.BytesIO(payload), "application/jsonl")})
    return resp.json()["id"]


def train(name: str, data: str | os.PathLike[str] | list[dict[str, Any]],
          recipe: dict[str, Any] | None = None) -> Job:
    """Start a LoRA training run on the shared GPUs. `data` is a file id, a path or a list of dicts.

    Your adapter will be called "<your user>/<name>". Only one run per person can be queued or
    running at a time. `recipe` sets the training settings; `recipe={"init_adapter": "shared/live"}`
    continues training that adapter (one you may use) instead of starting a new one.
    """
    if isinstance(data, str) and data.startswith("file-") and not Path(data).exists():
        file_id = data
    else:
        file_id = upload(data, filename=f"{name}.jsonl")
    try:
        info = http.post_json("/v1/training/jobs", {"name": name, "file_id": file_id, "recipe": recipe or {}})
    except WorkshopError as err:
        # If a retried request already created this exact run, hand it back instead of failing.
        existing = (err.body or {}).get("job") if isinstance(err.body, dict) else None
        if err.code == "job_already_active" and existing and existing.get("name") == name \
                and existing.get("file_id") == file_id:
            return Job(existing)
        raise
    return Job(info)


def jobs() -> list[dict[str, Any]]:
    """Your training runs, newest first."""
    return http.get_json("/v1/training/jobs")["data"]


def adapters() -> list[dict[str, Any]]:
    """Adapters you may use: shared ones, yours and your table's."""
    return http.get_json("/v1/adapters")["data"]


def submit(model: str, metrics: dict[str, float], recipe: str, notes: str = "") -> dict[str, Any]:
    """Post an evaluation result to the leaderboard."""
    return http.post_json("/v1/leaderboard", {"model": model, "metrics": metrics, "recipe": recipe, "notes": notes})


def leaderboard(table: int | None = None) -> Any:
    """Leaderboard entries (optionally for one table): a pandas DataFrame if pandas is installed."""
    params = {"table": table} if table is not None else None
    rows = http.get_json("/v1/leaderboard", params=params)["data"]
    try:
        import pandas as pd
    except ImportError:
        return rows
    flat = []
    for r in rows:
        row = {k: v for k, v in r.items() if k != "metrics"}
        row.update(r.get("metrics") or {})
        flat.append(row)
    return pd.DataFrame(flat)


def predict(question: str, answer: str | float) -> dict[str, Any]:
    """Record your prediction for a room question, e.g. ws.predict("which-agent-wins", "ours").

    The answer is a short text or a number. Answering again replaces your earlier answer.
    """
    return http.post_json("/v1/predictions", {"question": question, "answer": answer})


def predictions(question: str | None = None) -> Any:
    """The room's answers to a question: {"count", "counts": {answer: n}, "mean", "median", "mine"}.

    Without a question, a list with one such dict per question.
    """
    if question is None:
        return http.get_json("/v1/predictions")["data"]
    return http.get_json("/v1/predictions", params={"question": question})


install_notebook_display()
