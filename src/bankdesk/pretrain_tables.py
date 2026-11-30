"""Pre-train the notebooks' per-table runs before doors, so that each table's run comes back at once.

With fewer GPUs than tables, a room that starts its runs together queues in waves (a 500-example run of
the 4B model takes about 7 minutes on the event GPU: 38 tables on 12 GPUs wait up to about 22 minutes).
In the notebooks' "one per table" mode every member of a table submits the same examples and settings
(``bankdesk.audit.who_trains``), so a run the organisers already trained with that data and those settings
is found by the service's training cache and is ready at once, under each person's own adapter name.

This builds every table's runs exactly as a member's notebook does (``bankdesk.audit``: the run's arms in
``training.json``, ``who_trains``, ``training_rows``, the run's recipe and ``adapter_name``) and submits
them through the SDK, so the upload is byte for byte the notebook's and the cache key is the same. Each
table gets a service account of its own (``00-t01``, ``00-t02``, ...: the service runs one job per person
at a time), so tables train in parallel on whatever GPUs there are. Then it checks every table: the same
run submitted again by another account must come back from the cache at once.

By default it trains every run in ``training.json``: run 1 and each table's run 2 patch (by table parity). It
refuses unless the published ``capacity`` is "one per table" (with "everyone", nobody's notebook would ask for
these runs); ``--force`` trains them anyway. Run it after the shared adapters the runs continue from are
published (``./workshop prepare``), and do not republish those afterwards: a run continued from a republished
start is a different run and trains again. A second run of this command picks up what is already trained or
training.

    ADMIN_TOKEN=... python -m bankdesk.pretrain_tables --api http://127.0.0.1:8090 --tables 1-40
"""

from __future__ import annotations

import argparse
import dataclasses
import os
import sys
import time
from typing import Any

import httpx

ACTIVE = ("queued", "running")


def parse_tables(spec: str) -> list[int]:
    """``"1-40"`` or ``"1,3,5-8"`` -> table numbers (1 to 99)."""
    out: set[int] = set()
    for part in spec.split(","):
        part = part.strip()
        if not part:
            continue
        lo, _, hi = part.partition("-")
        first, last = int(lo), int(hi or lo)
        if not 1 <= first <= last <= 99:
            raise ValueError(f"tables are 1 to 99: {part!r}")
        out.update(range(first, last + 1))
    return sorted(out)


def table_runs(table: int, run_name: str) -> list[tuple[str, list[dict[str, Any]], dict[str, Any]]]:
    """(adapter name, training examples, recipe) of each adapter a member of `table` trains for `run_name`
    in "one per table" mode, in the order their notebook trains them: the notebooks' own functions."""
    from . import audit  # the notebooks' training runs (one per person, or one per table)

    cfg = audit.training_config()
    choose, spec = audit._run_spec(cfg, run_name)
    fields = {f.name for f in dataclasses.fields(audit.Arm)}
    every = [audit.Arm(**{k: v for k, v in a.items() if k in fields}) for a in spec]
    member = f"{table:02d}-member"  # any name at the table: tablemates share its examples, seed and parity
    whose, seed, parity = audit.who_trains(member, "one per table")
    arms = [every[parity % len(every)]] if choose in ("parity", "table parity") else every
    run = audit.TrainingRun(run_name, arms, member, seed, dict(cfg.get("settings") or {}), whose)
    return [(audit.adapter_name(run_name, arm, seed), audit.training_rows(arm.data, arm.examples, seed),
             run._recipe(arm)) for arm in arms]


def all_runs() -> list[str]:
    """Every run in training.json, in the order the notebooks start them."""
    from . import audit

    return list(audit.training_config().get("runs") or {})


class _Account:
    """One service account's progress through its table's runs."""

    def __init__(self, table: int, token: str, runs: list[tuple[str, list[dict[str, Any]], dict[str, Any]]]) -> None:
        self.table, self.token, self.runs = table, token, runs
        self.next = 0  # index of the run to submit next
        self.job_id: str | None = None
        self.done: list[str] = []
        self.error: str | None = None

    @property
    def finished(self) -> bool:
        return self.error is not None or (self.job_id is None and self.next >= len(self.runs))


def _mint(client: httpx.Client, admin_token: str, username: str) -> str:
    resp = client.post("/admin/users", json={"username": username}, headers={"Authorization": f"Bearer {admin_token}"})
    resp.raise_for_status()
    return resp.json()["token"]


def _submit(api_url: str, token: str, name: str, rows: list[dict[str, Any]], recipe: dict[str, Any]) -> dict[str, Any]:
    """ws.train as this account: the notebook's own upload, byte for byte."""
    import workshop as ws

    ws.configure(api_url=api_url, token=token)
    return ws.train(name, rows, recipe=recipe).info()


def pretrain(api_url: str, admin_token: str, tables: list[int], run_name: str | list[str], *, verify: bool = True,
             poll_s: float = 10.0, timeout_s: float = 3 * 3600, out: Any = sys.stdout) -> int:
    """Train every table's runs (tables in parallel), then check each is a cache hit. Returns 0 when all are.
    ``run_name``: one run in training.json, or several, trained in that order."""
    run_names = [run_name] if isinstance(run_name, str) else list(run_name)
    client = httpx.Client(base_url=api_url, timeout=120)
    say = lambda text: print(text, file=out, flush=True)
    accounts = []
    for t in tables:
        token = _mint(client, admin_token, f"00-t{t:02d}")
        import workshop as ws

        ws.configure(api_url=api_url, token=token)  # the recipe of a continued run names the start through the API
        accounts.append(_Account(t, token, [r for name in run_names for r in table_runs(t, name)]))
    say(f"{len(accounts)} tables, {sum(len(a.runs) for a in accounts)} runs of {', '.join(map(repr, run_names))}")
    deadline = time.time() + timeout_s
    while not all(a.finished for a in accounts):
        if time.time() > deadline:
            say("FAIL: not finished in time")
            return 1
        for a in accounts:
            if a.finished:
                continue
            h = {"Authorization": f"Bearer {a.token}"}
            if a.job_id is None:
                name, rows, recipe = a.runs[a.next]
                mine = {x["id"] for x in client.get("/v1/adapters", headers=h).json()["data"]}
                if f"00-t{a.table:02d}/{name}" in mine:  # trained by an earlier run of this command
                    a.done.append(name)
                    a.next += 1
                    continue
                active = [j for j in client.get("/v1/training/jobs", headers=h).json()["data"]
                          if j["status"] in ACTIVE and j["name"] == name]
                job = active[0] if active else _submit(api_url, a.token, name, rows, recipe)
                a.job_id = job["id"]
                if job["status"] == "succeeded":
                    say(f"table {a.table:02d}: {name} was already trained ({'cache' if job.get('cached') else 'done'})")
            job = client.get(f"/v1/training/jobs/{a.job_id}", headers=h).json()
            if job["status"] == "succeeded":
                a.done.append(a.runs[a.next][0])
                a.next += 1
                a.job_id = None
                say(f"table {a.table:02d}: {job['adapter']} trained")
            elif job["status"] not in ACTIVE:
                a.error = f"{job['status']}: {job.get('error')}"
                say(f"FAIL table {a.table:02d}: {a.runs[a.next][0]} {a.error}")
        if not all(a.finished for a in accounts):
            time.sleep(poll_s)
    failed = [a for a in accounts if a.error]
    if failed:
        return 1
    if not verify:
        return 0
    misses = 0
    stamp = time.strftime("%H%M%S")
    for a in accounts:  # what a table member's notebook will see: the same runs, back at once from the cache
        token = _mint(client, admin_token, f"00-v{a.table:02d}")
        for i, (name, rows, recipe) in enumerate(a.runs):
            started = time.perf_counter()
            # The cache does not look at the name: a fresh one per check, so the check can run again later.
            job = _submit(api_url, token, f"check-{stamp}-{i}", rows, recipe)
            took = time.perf_counter() - started
            if job["status"] == "succeeded" and job.get("cached"):
                say(f"PASS table {a.table:02d}: {name} comes back from the cache in {took:.2f} s")
            else:
                misses += 1
                say(f"FAIL table {a.table:02d}: {name} is not a cache hit (status {job['status']}); "
                    "a member's notebook would train it again")
                if job["status"] in ACTIVE:  # do not leave a duplicate run in the queue
                    client.post(f"/v1/training/jobs/{job['id']}/cancel", headers={"Authorization": f"Bearer {token}"})
    return 1 if misses else 0


def use_content_data() -> str | None:
    """Read the same data files the attendees' notebooks read: when BANKDESK_DATA is unset (a shell on the hub),
    point it at the live content's data folder ($WORKSHOP_CONTENT_DIR/data), as `prepare` does. Without it the
    habit-caller logs that run 2 draws from are not found, and the logged calls are simulated instead of read."""
    if os.environ.get("BANKDESK_DATA"):
        return os.environ["BANKDESK_DATA"]
    content_data = os.path.join(os.environ.get("WORKSHOP_CONTENT_DIR", "/opt/workshop/content/current"), "data")
    if os.path.exists(os.path.join(content_data, "logs.jsonl")):
        os.environ["BANKDESK_DATA"] = os.path.realpath(content_data)
        return os.environ["BANKDESK_DATA"]
    return None


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--api", default=os.environ.get("WORKSHOP_API_URL", "http://127.0.0.1:8090"))
    p.add_argument("--tables", required=True, help='table numbers, e.g. "1-40" or "1,3,5-8"')
    p.add_argument("--run", default="", help="one run in training.json (default: every run, both run 2 choices)")
    p.add_argument("--force", action="store_true",
                   help='train even when the published capacity is not "one per table"')
    p.add_argument("--no-verify", action="store_true", help="skip the cache-hit check at the end")
    p.add_argument("--poll-s", type=float, default=10.0)
    args = p.parse_args(argv)
    token = os.environ.get("ADMIN_TOKEN", "")
    if not token:
        print("ADMIN_TOKEN must be set (the organisers' token).", file=sys.stderr)
        return 2
    use_content_data()
    try:
        from . import audit
    except ImportError:
        print("These notebooks have no per-table runs (bankdesk.audit is missing): nothing to pre-train.",
              file=sys.stderr)
        return 2
    capacity = audit.training_config().get("capacity", "everyone")
    if capacity != "one per table" and not args.force:
        print(f'The published training.json says capacity "{capacity}": every person trains their own run, so runs '
              'trained per table would never be asked for. Set capacity to "one per table" and publish the content '
              "first (./workshop content), or pass --force.", file=sys.stderr)
        return 2
    runs = [args.run] if args.run else all_runs()
    return pretrain(args.api.rstrip("/"), token, parse_tables(args.tables), runs, verify=not args.no_verify,
                    poll_s=args.poll_s)


if __name__ == "__main__":
    raise SystemExit(main())
