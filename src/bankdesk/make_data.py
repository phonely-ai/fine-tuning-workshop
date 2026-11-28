"""Generate the workshop data: ``python -m bankdesk.make_data [--out DIR] [--calls N]``.

Writes, deterministically (same bytes every run):

- ``logs.jsonl``: past calls handled by an imperfect scripted agent, with outcomes and its mistakes.
- ``manifest.json``: counts and sizes.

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


def simulate_logs(n: int = 2000) -> list[dict]:
    """Simulate ``n`` past calls with the imperfect logged agent and return them as log records."""
    from . import mock_policy
    from .sim import run_eval

    res = run_eval("logged-agent", training_scenarios(n), STANDARD, chat=mock_policy.chat, progress=False)
    return [r.to_log() for r in res]


def main(argv: list[str] | None = None) -> dict:
    """Write the data files and print a short summary."""
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", type=Path, default=REPO_DATA)
    ap.add_argument("--calls", type=int, default=2000)
    args = ap.parse_args(argv)
    out: Path = args.out
    out.mkdir(parents=True, exist_ok=True)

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
