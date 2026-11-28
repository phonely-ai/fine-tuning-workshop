"""Finding and loading the workshop data (the logged calls).

The data lives in a ``data/`` folder next to the notebooks (attendees), or in ``content/data/`` in the
repo. ``BANKDESK_DATA`` overrides both. If the files are missing, they are generated on the fly
(deterministic, a few seconds).
"""

from __future__ import annotations

import json
import os
from pathlib import Path

REPO_DATA = Path(__file__).resolve().parents[2] / "content" / "data"
LOGS_FILE = "logs.jsonl"


def data_dir() -> Path | None:
    """The first folder that holds the logs: $BANKDESK_DATA, ./data, ../data, ~/data, the repo's content/data."""
    cands = [os.environ.get("BANKDESK_DATA")]
    cands += [Path.cwd() / "data", Path.cwd().parent / "data", Path.home() / "data", REPO_DATA]
    for c in cands:
        if c and (Path(c) / LOGS_FILE).exists():
            return Path(c)
    return None


def read_jsonl(path: Path) -> list[dict]:
    """Read a JSONL file."""
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def write_jsonl(path: Path, rows: list[dict]) -> int:
    """Write rows as JSONL; returns the number of bytes written."""
    text = "".join(json.dumps(r, separators=(",", ":")) + "\n" for r in rows)
    path.write_text(text, encoding="utf-8")
    return len(text.encode())


def load_logs(n: int | None = None) -> list[dict]:
    """The logged past calls (2,000), each with its scenario card, transcript and outcome."""
    d = data_dir()
    if d is None:
        from .make_data import simulate_logs

        print("Logged calls not found on disk; simulating them now (a few seconds).")
        logs = simulate_logs()
    else:
        logs = read_jsonl(d / LOGS_FILE)
    return logs[:n] if n else logs

