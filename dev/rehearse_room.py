"""A timed rehearsal of the room: N attendees run the four notebooks against a real stack, at once.

    .venv/bin/python dev/rehearse_room.py --users 40 --api http://127.0.0.1:8090 --admin-token-env ADMIN_TOKEN

Each attendee is a user minted through the API (tables of four, from --first-table on), with a kernel of its own
that runs the notebooks in order the way an attendee would: a pause of --read-s seconds at every text cell (reading,
predicting, writing an answer), then each code cell, with the "Your turn" values filled in (see ANSWERS). Every cell
is timed. At the end the script reads each attendee's training jobs (queue wait and training time) and the room view,
and writes to --out:

    cells.jsonl     one line per attendee and cell: user, notebook, cell, kind, start, end, seconds, error
    jobs.jsonl      one line per training job: user, name, status, queue wait and training seconds
    summary.json    the slowest cells, the failures, the room's posts, and the hour at the median and 90th
                    percentile attendee

It works against a single-machine stack too (a small --users). --laptop rehearses the mechanics without any
service: the fake SDK of the tests answers, every model is a script, and nothing is minted, trained or posted for real.
--late odd (or all) runs those attendees' kernels with WORKSHOP_LATE=1: their runs count as late, so the cells that
wait for a run take the late path at once (the organisers' stored result stands in, labelled, and nothing is posted).
Nothing here is needed at the event itself.
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import sys
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path

import httpx
import nbformat
from nbclient import NotebookClient

ROOT = Path(__file__).resolve().parents[1]
NOTEBOOKS = sorted((ROOT / "content" / "notebooks").glob("*.ipynb"))
FAKE_SDK = ROOT / "tests" / "content" / "fake_workshop"  # --laptop: the tests' fake SDK answers instead of a service
HOUR_S = 60 * 60
TABLE_SIZE = 4

# What an attendee types where a cell says "Your turn": (text in the cell, what replaces it). Odd and even
# attendees answer differently, so the room sees both arms of every choice. The refusal cell ends with REWRITE; even
# attendees add the organisers' retry line to the bank's refusal, odd attendees a sentence of their own.
REWRITE = '")  # Your turn: rewrite this text'
ANSWERS = {
    "even": [('MY_LABELS = {1: "", 2: "", 3: ""}',
              'MY_LABELS = {1: "read the account back", 2: "read it back", 3: "refuse: no code, no transfer"}'),
             ("COPY_SERVES = None", "COPY_SERVES = 5"), ("RELABEL_SERVES = None", "RELABEL_SERVES = 17"),
             ('BREAKS = ""', 'BREAKS = "more hang-ups on ordinary calls"'),
             ('CODE_CHECK_FIXES_IT = ""', 'CODE_CHECK_FIXES_IT = "no"'),
             ("COMPLETED = None", "COMPLETED = 10"), ('ADD = ""', 'ADD = "call transfer_money again"'),
             (REWRITE, '" + audit.RETRY_LINE)' + REWRITE.removeprefix('")')),
             ("RETRIES = None", "RETRIES = 20"), ('SHIP_FIX = ""', 'SHIP_FIX = "tool reply"'),
             ('WHY = ""', 'WHY = "free and instant"'), ('DECISION = ""', 'DECISION = "ship"'),
             ('RUNG = ""', 'RUNG = "check"'), ('FIX = ""', 'FIX = "refuse a second identical transfer in one call"'),
             ('TEST = ""', 'TEST = "an authorised second transfer still goes through"')],
    "odd": [('MY_LABELS = {1: "", 2: "", 3: ""}', 'MY_LABELS = {1: "transfer it", 2: "verify", 3: "transfer it"}'),
            ("COPY_SERVES = None", "COPY_SERVES = 12"), ("RELABEL_SERVES = None", "RELABEL_SERVES = 15"),
            ('BREAKS = ""', 'BREAKS = "nothing"'), ('CODE_CHECK_FIXES_IT = ""', 'CODE_CHECK_FIXES_IT = "yes"'),
            ("COMPLETED = None", "COMPLETED = 25"), ('ADD = ""', 'ADD = "nothing"'),
            (REWRITE, " Once the code is verified, make the transfer." + REWRITE),
            ("RETRIES = None", "RETRIES = 52"), ('SHIP_FIX = ""', 'SHIP_FIX = "RL"'),
            ('WHY = ""', 'WHY = "fixes it without a sentence"'), ('DECISION = ""', 'DECISION = "do not ship"'),
            ('RUNG = ""', 'RUNG = "data"'), ('FIX = ""', 'FIX = "train on calls with follow-up questions"'),
            ('TEST = ""', 'TEST = "a second transfer the caller asks for"')],
}


def laptop_users(n: int, first_table: int) -> list[dict]:
    """N pretend attendees for --laptop (the fake SDK takes the name from WORKSHOP_USER)."""
    return [{"user": f"{first_table + i // TABLE_SIZE:02d}-r{i + 1}", "table": first_table + i // TABLE_SIZE,
             "token": "laptop", "index": i} for i in range(n)]


def mint_users(api: str, admin_token: str, n: int, first_table: int) -> list[dict]:
    """N attendee users, four to a table from ``first_table`` on: username, table and token."""
    users = []
    with httpx.Client(base_url=api, timeout=60.0, trust_env=False) as c:
        for i in range(n):
            table = first_table + i // TABLE_SIZE
            name = f"{table:02d}-r{i + 1}"
            r = c.post("/admin/users", json={"username": name}, headers={"Authorization": f"Bearer {admin_token}"})
            r.raise_for_status()
            users.append({"user": name, "table": table, "token": r.json()["token"], "index": i})
    return users


def _answered(source: str, index: int) -> str:
    for old, new in ANSWERS["even" if index % 2 == 0 else "odd"]:
        source = source.replace(old, new)
    return source


def is_late(index: int, late: str) -> bool:
    """Whether this attendee's runs count as late: --late "all", "odd" (every other attendee) or "none"."""
    return late == "all" or (late == "odd" and index % 2 == 1)


def run_attendee(u: dict, api: str, read_s: float, cell_timeout: int, out: Path, lock: threading.Lock,
                 laptop: bool = False, notebooks: list[Path] | None = None, late: bool = False) -> dict:
    """One attendee: the notebooks in order, a pause at every text cell, each code cell timed. Returns totals.
    ``late``: the kernel runs with WORKSHOP_LATE=1, so every cell that waits for a run takes the late path."""
    home = Path(tempfile.mkdtemp(prefix=f"rehearse-{u['user']}-"))
    path = [str(FAKE_SDK)] if laptop else []
    env = {**os.environ, "HOME": str(home), "WORKSHOP_API_URL": api, "WORKSHOP_TOKEN": u["token"],
           "PYTHONPATH": os.pathsep.join(filter(None, [*path, str(ROOT / "src"), os.environ.get("PYTHONPATH")]))}
    if laptop:
        env.update(WORKSHOP_USER=u["user"], FAKE_WORKSHOP_STATE=str(home / "fake_state.json"), MPLBACKEND="Agg")
    env["WORKSHOP_LATE"] = "1" if late else ""
    totals = {"user": u["user"], "table": u["table"], "seconds": 0.0, "code seconds": 0.0, "errors": 0,
              "late": late, "stood in": 0}
    for path in notebooks or NOTEBOOKS:
        nbk = nbformat.read(path, as_version=4)
        client = NotebookClient(nbk, timeout=cell_timeout, kernel_name="python3", allow_errors=True,
                                resources={"metadata": {"path": str(path.parent)}})
        with client.setup_kernel(env=env):  # the attendee's own kernel, with their token
            for i, cell in enumerate(nbk.cells):
                start = time.time()
                error = ""
                if cell.cell_type == "markdown":
                    time.sleep(read_s)
                else:
                    cell.source = _answered(cell.source, u["index"])
                    client.execute_cell(cell, i)
                    errs = [o for o in cell.get("outputs", []) if o.get("output_type") == "error"]
                    if errs:
                        error = f"{errs[0].get('ename')}: {errs[0].get('evalue')}"[:300]
                    text = " ".join(str(o.get("text", "")) for o in cell.get("outputs", []))
                    totals["stood in"] += "stored result of the same recipe stands in" in text
                end = time.time()
                row = {"user": u["user"], "table": u["table"], "notebook": path.stem, "cell": i,
                       "kind": cell.cell_type, "start": start, "end": end, "seconds": round(end - start, 2),
                       "error": error, "first line": cell.source.splitlines()[0][:80] if cell.source else ""}
                totals["seconds"] += end - start
                totals["code seconds"] += (end - start) if cell.cell_type == "code" else 0.0
                totals["errors"] += bool(error)
                with lock, (out / "cells.jsonl").open("a") as f:
                    f.write(json.dumps(row) + "\n")
    return totals


def _ts(text: str | None) -> float | None:
    if not text:
        return None
    try:
        return datetime.fromisoformat(text).timestamp()  # Python 3.11+ reads the trailing Z
    except ValueError:
        return None


def collect_jobs(api: str, users: list[dict], out: Path) -> list[dict]:
    """Each attendee's training jobs: queue wait (queued to started) and training time (started to finished)."""
    rows = []
    with httpx.Client(base_url=api, timeout=60.0, trust_env=False) as c:
        for u in users:
            r = c.get("/v1/training/jobs", headers={"Authorization": f"Bearer {u['token']}"})
            for j in (r.json().get("data") or []) if r.status_code == 200 else []:
                created, started, finished = (_ts(j.get(k)) for k in ("created_at", "started_at", "finished_at"))
                rows.append({"user": u["user"], "table": u["table"], "name": j.get("name"), "status": j.get("status"),
                             "cached": j.get("cached"), "shared run": j.get("shared_run"),
                             "queue wait s": round(started - created, 1) if started and created else None,
                             "training s": round(finished - started, 1) if finished and started else None})
    with (out / "jobs.jsonl").open("w") as f:
        for row in rows:
            f.write(json.dumps(row) + "\n")
    return rows


def room_state(api: str, token: str) -> dict:
    """What the room view would show: posts per recipe and answers per prediction question."""
    with httpx.Client(base_url=api, timeout=60.0, trust_env=False) as c:
        board = c.get("/v1/leaderboard", headers={"Authorization": f"Bearer {token}"}).json().get("data") or []
        preds = c.get("/v1/predictions", headers={"Authorization": f"Bearer {token}"}).json().get("data") or []
    per_recipe: dict[str, int] = {}
    for e in board:
        per_recipe[e.get("recipe", "?")] = per_recipe.get(e.get("recipe", "?"), 0) + 1
    return {"posts per recipe": per_recipe,
            "answers per question": {p.get("question"): p.get("count") for p in preds if isinstance(p, dict)}}


def _percentile(values: list[float], q: float) -> float:
    s = sorted(values)
    return s[min(len(s) - 1, max(0, round(q * (len(s) - 1))))] if s else float("nan")


def summarize(out: Path, totals: list[dict], jobs: list[dict], room: dict) -> dict:
    cells = [json.loads(line) for line in (out / "cells.jsonl").read_text().splitlines()]
    code = [c for c in cells if c["kind"] == "code"]
    by_cell: dict[tuple, list[float]] = {}
    first_line: dict[tuple, str] = {}
    for c in code:  # one entry per cell, whatever each attendee typed into it
        by_cell.setdefault((c["notebook"], c["cell"]), []).append(c["seconds"])
        first_line.setdefault((c["notebook"], c["cell"]), c["first line"])
    slowest = sorted(((k + (first_line[k],), statistics.median(v), max(v)) for k, v in by_cell.items()),
                     key=lambda t: -t[1])[:10]
    hours = [t["seconds"] for t in totals]
    waits = [j["queue wait s"] for j in jobs if j["queue wait s"] is not None]
    summary = {
        "attendees": len(totals),
        "hour at the median attendee (min)": round(_percentile(hours, 0.5) / 60, 1),
        "hour at the 90th percentile attendee (min)": round(_percentile(hours, 0.9) / 60, 1),
        "fits in 60 minutes": {"median": _percentile(hours, 0.5) <= HOUR_S, "90th percentile":
                               _percentile(hours, 0.9) <= HOUR_S},
        "slowest code cells (median s, max s)": [{"notebook": k[0], "cell": k[1], "first line": k[2],
                                                  "median s": round(m, 1), "max s": round(x, 1)}
                                                 for k, m, x in slowest],
        "failures": [{k: c[k] for k in ("user", "notebook", "cell", "first line", "error")} for c in code if c["error"]],
        "training queue wait s (median, max)": [round(statistics.median(waits), 1), round(max(waits), 1)] if waits
        else None,
        "late attendees, and the cells where a stored result stood in": [
            {"user": t["user"], "stood in": t.get("stood in", 0)} for t in totals if t.get("late")],
        "room": room,
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=1) + "\n")
    return summary


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--users", type=int, required=True)
    ap.add_argument("--api", default="", help="the workshop API as the notebooks reach it")
    ap.add_argument("--laptop", action="store_true", help="no service: the fake SDK answers and every model is a script")
    ap.add_argument("--admin-token-env", default="ADMIN_TOKEN", help="the environment variable holding the admin token")
    ap.add_argument("--first-table", type=int, default=81, help="rehearsal tables start here (attendees use lower ones)")
    ap.add_argument("--read-s", type=float, default=20.0, help="seconds an attendee spends on each text cell")
    ap.add_argument("--parallel", type=int, default=0, help="attendees at once (default: all)")
    ap.add_argument("--cell-timeout", type=int, default=1800, help="seconds a code cell may run (training waits)")
    ap.add_argument("--out", type=Path, default=Path("rehearsal") / time.strftime("%Y%m%dT%H%M%S"))
    ap.add_argument("--late", choices=("none", "odd", "all"), default="none",
                    help="attendees whose runs count as late (WORKSHOP_LATE=1): the late path of the hour's clock")
    a = ap.parse_args(argv)
    token = os.environ.get(a.admin_token_env)
    if not a.laptop and (not token or not a.api):
        print(f"Give --api and set {a.admin_token_env} to the API's admin token first (or use --laptop).",
              file=sys.stderr)
        return 2
    if not NOTEBOOKS:
        print(f"No notebooks in {ROOT / 'content' / 'notebooks'}.", file=sys.stderr)
        return 2
    a.out.mkdir(parents=True, exist_ok=True)
    users = laptop_users(a.users, a.first_table) if a.laptop else mint_users(a.api, token, a.users, a.first_table)
    print(f"{len(users)} attendees {'set up' if a.laptop else 'minted'} at tables {users[0]['table']:02d} to "
          f"{users[-1]['table']:02d}; notebooks: "
          f"{', '.join(p.stem for p in NOTEBOOKS)}; {a.read_s:g} s per text cell.", flush=True)
    lock = threading.Lock()
    with ThreadPoolExecutor(max_workers=a.parallel or len(users)) as pool:
        totals = list(pool.map(lambda u: run_attendee(u, a.api, a.read_s, a.cell_timeout, a.out, lock, a.laptop,
                                                   late=is_late(u["index"], a.late)), users))
    jobs = [] if a.laptop else collect_jobs(a.api, users, a.out)
    room = {} if a.laptop else room_state(a.api, users[0]["token"])
    summary = summarize(a.out, totals, jobs, room)
    print(json.dumps({k: v for k, v in summary.items() if k != "slowest code cells (median s, max s)"}, indent=1))
    print("Slowest code cells (median s):")
    for c in summary["slowest code cells (median s, max s)"]:
        print(f"  {c['notebook']} cell {c['cell']}: {c['median s']} s (max {c['max s']} s)  {c['first line']}")
    print(f"Written to {a.out}")
    return 1 if summary["failures"] else 0


if __name__ == "__main__":
    sys.exit(main())
