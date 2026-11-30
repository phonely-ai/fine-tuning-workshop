"""A fake ``workshop`` SDK for running the notebooks headless without the API (content tests only).

It implements the SPEC interface in-process: chat goes to ``bankdesk.mock_policy``, training finishes
at once, and the table has two simulated tablemates. Continued training (``init_adapter``) records
the behaviour the mock trainer would work out (``mock_policy.learned_profile``), and chat uses it.
Environment: ``WORKSHOP_USER`` (default ``07-maria``), ``FAKE_TABLEMATES`` (default
``ana:all-hindsight-varied-300-s1,li:all-logged-fixed-300-s2``).
"""

from __future__ import annotations

import json
import os
import secrets
import time
from pathlib import Path

from bankdesk import mock_policy, recipes

BASE_MODEL = "Qwen/Qwen3-4B-Instruct-2507"
# What ./workshop prepare publishes: shared/<design>-<size>-s<seed>, and the live model as shared/live.
SHARED = (*recipes.standard_runs(base_model=BASE_MODEL), "live")
_ROWS: dict[str, list[dict]] = {}  # uploaded rows by file id (this process only)


class WorkshopError(Exception):
    """A plain-English error, like the real SDK raises."""


def _load_state() -> dict:
    path = os.environ.get("FAKE_WORKSHOP_STATE")
    if path and Path(path).exists():
        return json.loads(Path(path).read_text())
    return {"files": {}, "jobs": [], "adapters": [], "board": [], "predictions": {}, "profiles": {}}


def _save_state() -> None:
    path = os.environ.get("FAKE_WORKSHOP_STATE")
    if path:
        Path(path).write_text(json.dumps(_STATE))


_STATE: dict = _load_state()  # shared across notebooks when FAKE_WORKSHOP_STATE names a file


def _user() -> str:
    return os.environ.get("WORKSHOP_USER", "07-maria")


def me() -> dict:
    u = _user()
    return {"user": u, "table": int(u[:2]), "name": u.split("-", 1)[1]}


def _tablemates() -> list[dict]:
    t = me()["table"]
    out = []
    spec = os.environ.get("FAKE_TABLEMATES", "ana:all-hindsight-varied-300-s1,li:all-logged-fixed-300-s2")
    for item in filter(None, spec.split(",")):
        name, recipe = item.split(":")
        owner = f"{t:02d}-{name}"
        out.append({"id": f"{owner}/{recipe}", "owner": owner, "table": t, "created_at": "2026-12-01T03:20:00Z",
                    "job_id": "job-fake", "recipe": {}})  # fmt: skip
    return out


def status() -> dict:
    return {
        "workers": [
            {
                "id": f"gpu-{i}",
                "gpu": "RTX PRO 4500",
                "healthy": True,
                "state": "idle",
                "loaded_adapters": [],
                "inflight": 0,
            }
            for i in range(1, 5)
        ],
        "queue_length": 0,
        "running_jobs": 0,
        "base_model": BASE_MODEL,
        "event_calls": 12,
        "claude": {"available": True, "cache_entries": 0},
    }


def adapters() -> list[dict]:
    shared = [{"id": f"shared/{r}", "owner": "shared", "table": None, "created_at": "2026-11-30T00:00:00Z",
               "job_id": None, "recipe": {"lora_rank": 16, "lora_alpha": 32}, "parent": None}
              for r in SHARED]  # fmt: skip
    return shared + _tablemates() + list(_STATE["adapters"])


def models() -> list[str]:
    return ["base", "claude", *[a["id"] for a in adapters()]]


def _check_model(model: str) -> None:
    if model in ("base", "claude") or model.startswith("shared/"):
        return
    owner = model.split("/", 1)[0]
    if int(owner[:2]) != me()["table"]:
        raise WorkshopError(
            f"You can only use adapters from your own table; {model} belongs to another table."
        )


def chat(model: str, messages: list[dict], tools: list[dict] | None = None, **kwargs) -> dict:
    _check_model(model)
    return mock_policy.completion(model, messages, tools, _STATE.get("profiles", {}).get(model))


def client():
    raise WorkshopError("The fake SDK has no OpenAI client; use ws.chat.")


def upload(data, filename: str | None = None) -> str:
    if isinstance(data, (str, Path)):
        lines = [ln for ln in Path(data).read_text().splitlines() if ln.strip()]
        rows = [json.loads(ln) for ln in lines]
    else:
        rows = list(data)
        json.dumps(rows[:1])
    if not rows or len(rows) > 20000:
        raise WorkshopError(f"Training files need 1 to 20,000 examples; this one has {len(rows)}.")
    for r in rows:
        if set(r) - {"prompt", "completion", "tools"} or "prompt" not in r or "completion" not in r:
            raise WorkshopError("Each example needs 'prompt' and 'completion' (and optionally 'tools').")
    fid = "file-" + secrets.token_urlsafe(8)
    _STATE["files"][fid] = len(rows)
    _ROWS[fid] = rows
    _save_state()
    return fid


class Job:
    def __init__(self, data: dict):
        self._d = data
        self.id = data["id"]

    @property
    def cached(self) -> bool:
        return bool(self._d.get("cached"))

    def info(self) -> dict:
        return self._d

    def status(self) -> str:
        return self._d["status"]

    def wait(self, progress: bool = True, poll_s: float = 3) -> str:
        if self.cached:
            print(f"Ready at once: this exact training set was already trained (same data and settings), "
                  f"so {self._d['adapter']} needed no training.")
            return self._d["adapter"]
        if progress:
            print(f"\rqueued (position 1) ... step {self._d['progress']['total_steps']}/"
                  f"{self._d['progress']['total_steps']}, loss 0.41 ... done: {self._d['adapter']}")  # fmt: skip
        return self._d["adapter"]

    def logs(self) -> list[str]:
        return ["fake trainer: done"]

    def cancel(self) -> dict:
        return self._d


def train(name: str, data, recipe: dict | None = None) -> Job:
    fid = data if isinstance(data, str) and data.startswith("file-") else upload(data)
    n = _STATE["files"].get(fid, 0)
    adapter = f"{_user()}/{name}"
    if any(a["id"] == adapter for a in _STATE["adapters"]):
        raise WorkshopError(f"You already have an adapter called '{name}'. Pick a different name for this run.")
    recipe = dict(recipe or {})
    start = recipe.get("init_adapter")
    if start:  # continued training: the start must be one you may use, and keeps its rank and alpha
        if start not in {a["id"] for a in adapters()}:
            raise WorkshopError(f"There is no adapter called '{start}' to start from (yet).")
        _check_model(start)
        recipe.update(lora_rank=16, lora_alpha=32)
        profiles = _STATE.setdefault("profiles", {})
        profiles[adapter] = mock_policy.learned_profile(_ROWS.get(fid, []), start=profiles.get(start), start_id=start)
    batch = int(recipe.get("batch_size") or 8)
    job = {
        "id": "job-" + secrets.token_urlsafe(8), "name": name, "owner": _user(), "table": me()["table"],
        "status": "succeeded", "position": None, "file_id": fid, "recipe": recipe,
        "progress": {"step": max(1, n // batch), "total_steps": max(1, n // batch), "loss": 0.41, "epoch": 1},
        "adapter": adapter, "created_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "cached": name in SHARED,  # the organisers pre-trained every standard design and size
    }  # fmt: skip
    _STATE["jobs"].insert(0, job)
    _STATE["adapters"].append({"id": adapter, "owner": _user(), "table": me()["table"], "parent": start or None,
                               "created_at": job["created_at"], "job_id": job["id"], "recipe": recipe})  # fmt: skip
    _save_state()
    return Job(job)


def jobs() -> list[dict]:
    return list(_STATE["jobs"])


def submit(model: str, metrics: dict, recipe: str, notes: str = "") -> dict:
    if not isinstance(metrics.get("dollars_per_call"), (int, float)):
        raise WorkshopError("A leaderboard entry needs metrics['dollars_per_call'] (standard test set).")
    entry = {"user": _user(), "table": me()["table"], "model": model, "recipe": recipe, "metrics": metrics,
             "notes": notes, "created_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}  # fmt: skip
    _STATE["board"].append(entry)
    _save_state()
    return entry


def _tablemate_entries() -> list[dict]:
    """Two posts per simulated tablemate: an older one and a newer one."""
    out = []
    for i, a in enumerate(_tablemates()):
        for k, dollars in enumerate((1.5 + i, 6.0 + i)):
            out.append({"user": a["owner"], "table": a["table"], "model": a["id"], "recipe": a["id"].split("/")[1],
                        "metrics": {"dollars_per_call": dollars, "dollars_rule_change": dollars - 3, "accuracy": 0.7,
                                    "hangup_rate": 0.0, "latency_ms_p50": 300, "calls": 50},
                        "notes": "", "created_at": f"2026-12-01T03:2{k}:00Z"})  # fmt: skip
    return out


def leaderboard(table: int | None = None):
    import pandas as pd

    entries = _tablemate_entries() + _STATE["board"]
    rows = [{"user": e["user"], "table": e["table"], "model": e["model"], "recipe": e["recipe"],
             "created_at": e["created_at"], **e["metrics"]}
            for e in entries if table is None or e["table"] == table]  # fmt: skip
    return pd.DataFrame(rows)


def predict(question: str, answer) -> dict:
    if isinstance(answer, bool) or not isinstance(answer, (str, int, float)):
        raise WorkshopError("'answer' must be a short text or a number.")
    value = " ".join(answer.split()).lower() if isinstance(answer, str) else float(answer)
    replaced = question in _STATE["predictions"]
    _STATE["predictions"][question] = value
    _save_state()
    return {"user": _user(), "question": question, "answer": value, "replaced": replaced}


def predictions(question: str | None = None):
    """The room's answers: two simulated tablemates plus you (numbers get a mean)."""
    if question is None:
        return [predictions(q) for q in _STATE["predictions"]]
    mine = _STATE["predictions"].get(question)
    room = [mine] if mine is not None else []
    if question.startswith(("score-", "rule-")):
        room += [2.0, 4.0]
    elif question.startswith("most-"):
        room += ["claude", "base"]
    elif question.endswith(("-fix-works", "-fix-breaks-ordinary")):
        room += ["yes", "no"]
    elif question == "best-design":
        room += [recipes.DESIGN_WORDS["all-hindsight-varied"], recipes.DESIGN_WORDS["all-logged-fixed"]]
    elif question.startswith("fix-"):
        room += ["training-data", "prompt"]
    elif question in ("ship-fix", "capstone-rung"):
        room += ["tool design", "rl"]
    elif question == "rl-retries":
        room += [5.0, 40.0]
    counts: dict = {}
    for v in room:
        label = str(int(v)) if isinstance(v, float) and v.is_integer() else str(v)
        counts[label] = counts.get(label, 0) + 1
    numbers = [v for v in room if isinstance(v, float)]
    return {"question": question, "count": len(room), "counts": dict(sorted(counts.items(), key=lambda kv: -kv[1])),
            "numeric_count": len(numbers), "mean": sum(numbers) / len(numbers) if numbers else None,
            "median": None, "mine": mine}


def update_notebooks() -> list[str]:
    return []
