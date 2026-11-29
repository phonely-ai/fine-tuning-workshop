"""Generate the workshop data: ``python -m bankdesk.make_data [--out DIR] [--calls N]``.

Writes, deterministically (same bytes every run):

- ``logs.jsonl``: past calls handled by an imperfect scripted agent, with outcomes and its mistakes.
- ``manifest.json``: counts and sizes.

With ``--habits`` it writes ``logs_habits.jsonl`` instead: the same callers with the caller habits on in the
default wording (``caller_wording_habits.json``: volunteering details, self-corrections, asking why, at
the rates of the alternative tables), for training on callers who do not wait to be asked.

The test sets are not files: ``bankdesk.scenarios`` generates them the same way every time.

Everything is synthetic. No real calls are used.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

from .data import LOGS_FILE, REPO_DATA, write_jsonl
from .policy import STANDARD
from .scenarios import rule_change_set, standard_set, training_scenarios

HABITS_FILE = "logs_habits.jsonl"


def simulate_logs(n: int = 2000, caller_wording: str | None = None) -> list[dict]:
    """Simulate ``n`` past calls with the imperfect logged agent and return them as log records.
    ``caller_wording`` names a wording table for the callers (``"habits"``: the default wording with the
    caller habits on); the logs then also record it and each call's habits."""
    from . import mock_policy
    from .sim import Switches, run_eval

    switches = Switches(caller_wording=caller_wording) if caller_wording else None
    res = run_eval(
        "logged-agent",
        training_scenarios(n),
        STANDARD,
        chat=mock_policy.chat,
        switches=switches,
        progress=False,
    )
    return [r.to_log() for r in res]


def main(argv: list[str] | None = None) -> dict:
    """Write the data files and print a short summary."""
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", type=Path, default=REPO_DATA)
    ap.add_argument("--calls", type=int, default=2000)
    ap.add_argument("--habits", action="store_true", help=f"write {HABITS_FILE}: callers with habits")
    args = ap.parse_args(argv)
    out: Path = args.out
    out.mkdir(parents=True, exist_ok=True)
    if args.habits:
        logs = simulate_logs(args.calls, caller_wording="habits")
        size = write_jsonl(out / HABITS_FILE, logs)
        habits = dict(sorted(Counter(h for lg in logs for h in lg.get("caller_habits", [])).items()))
        print(
            f"Wrote {len(logs)} calls with caller habits {habits} to {out / HABITS_FILE} ({size / 1e6:.2f} MB)."
        )
        return {"calls": len(logs), "habits": habits, "bytes": size}

    logs = simulate_logs(args.calls)
    sizes = {LOGS_FILE: write_jsonl(out / LOGS_FILE, logs)}
    sets = {"standard": standard_set(), "rule_change": rule_change_set()}
    manifest = {
        "synthetic": True,
        "logs": {
            "calls": len(logs),
            "outcomes": dict(sorted(Counter(lg["outcome"] for lg in logs).items())),
            "scores": dict(sorted(Counter(lg["score"]["outcome"] for lg in logs).items())),
            "mistakes": dict(sorted(Counter(m["kind"] for lg in logs for m in lg["mistakes"]).items())),
        },
        "test_sets": {name: len(scs) for name, scs in sets.items()},
        "bytes": sizes,
        "total_mb": round(sum(sizes.values()) / 1e6, 2),
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {len(logs)} logged calls to {out} ({manifest['total_mb']} MB).")
    return manifest


if __name__ == "__main__":
    main()
