"""Operator commands that run ON the hub machine (the `workshop` CLI calls them through SSM).

    python -m workshop_hub.ops status [--expect N --instances i-a,i-b]   pool, queue and Claude
    python -m workshop_hub.ops smoke [--quick]   end-to-end check; PASS/FAIL per step
    python -m workshop_hub.ops export --out DIR [--s3 s3://bucket/exports/<ts>/]
    python -m workshop_hub.ops reset-password NN-name
    python -m workshop_hub.ops prepare [--sizes 300] [--seeds 0,1,2]   the live model, the obvious fixes, the design space, baselines, Claude cache
    python -m workshop_hub.ops release   publish the held-back notebooks (notebook 03) to the live content

They read ADMIN_TOKEN, WORKSHOP_API_URL and DATA_DIR from the environment (/etc/workshop/hub.env).
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sqlite3
import subprocess
import sys
import tarfile
import tempfile
import time
from datetime import UTC, datetime

import httpx

from workshop_hub.auth import PasswordStore
from workshop_hub.settings import HubSettings

OPERATOR_USER = "00-host"
SMOKE_USER = "99-smoke"


class Api:
    """Small synchronous client for the workshop API."""

    def __init__(self, url: str, admin_token: str, transport: httpx.BaseTransport | None = None):
        self.url = url.rstrip("/")
        self.admin_token = admin_token
        self.client = httpx.Client(base_url=self.url, timeout=120.0, transport=transport, trust_env=False)

    def user_token(self, username: str) -> str:
        r = self.client.post(
            "/admin/users",
            json={"username": username},
            headers={"Authorization": f"Bearer {self.admin_token}"},
        )
        r.raise_for_status()
        return r.json()["token"]

    def get(self, path: str, token: str, **kw) -> httpx.Response:
        return self.client.get(path, headers={"Authorization": f"Bearer {token}"}, **kw)

    def post(self, path: str, token: str, **kw) -> httpx.Response:
        return self.client.post(path, headers={"Authorization": f"Bearer {token}"}, **kw)


def _api(settings: HubSettings, transport=None) -> Api:
    if not settings.admin_token:
        sys.exit("ADMIN_TOKEN is not set. Load /etc/workshop/hub.env first.")
    return Api(settings.api_url, settings.admin_token, transport)


# ---------------------------------------------------------------- status


def parse_instances(spec: str) -> list[str]:
    """'i-0a,i-0b' -> ['i-0a', 'i-0b'] (the GPU worker instances the Auto Scaling group launched)."""
    return [part.strip() for part in spec.split(",") if part.strip()]


def cmd_status(
    settings: HubSettings,
    as_json: bool = False,
    expect: int | None = None,
    instances: list[str] | None = None,
    transport=None,
) -> int:
    """Print the pool, the queue and Claude's state.

    Returns 1 if the API does not answer, or if fewer healthy workers are registered than
    `expect`; then names the launched instances that have not registered (workers register
    under their instance id).
    """
    api = _api(settings, transport)
    try:
        api.client.get("/healthz").raise_for_status()
        status = api.get("/v1/status", api.user_token(OPERATOR_USER)).json()
    except httpx.HTTPError as exc:
        print(f"api: NOT ANSWERING at {settings.api_url} ({exc})")
        return 1
    workers = status.get("workers", [])
    healthy = sum(1 for w in workers if w.get("healthy"))
    if as_json:
        print(json.dumps(status, indent=1))
    else:
        print(f"api: ok at {settings.api_url}, base model {status.get('base_model')}")
        print(f"workers: {len(workers)} registered, {healthy} healthy")
        for w in workers:
            print(
                f"  {w.get('id')}: {w.get('gpu')}, {'healthy' if w.get('healthy') else 'UNHEALTHY'}, "
                f"{w.get('state')}, {len(w.get('loaded_adapters') or [])} adapters loaded, "
                f"{w.get('inflight')} requests in flight"
            )
        print(f"training queue: {status.get('queue_length')} waiting, {status.get('running_jobs')} running")
        claude = status.get("claude") or {}
        print(f"claude: {'available' if claude.get('available') else 'NOT available'}")
    if expect is None:
        return 0
    registered = {str(w.get("id")) for w in workers}
    missing = [i for i in instances or [] if not any(i in r or r in i for r in registered)]
    if missing:
        print(f"not registered yet: {', '.join(missing)} (still booting, or see ./workshop logs worker <id>)")
    if healthy < expect:
        print(f"WORKERS: {healthy} healthy of {expect} wanted")
        return 1
    print(f"WORKERS: {healthy} healthy of {expect} wanted: OK")
    return 0


# ---------------------------------------------------------------- smoke

SMOKE_EXAMPLES = [
    {
        "prompt": [{"role": "user", "content": f"What is {i} plus {i}?"}],
        "completion": [{"role": "assistant", "content": f"{i} plus {i} is {2 * i}."}],
    }
    for i in range(1, 17)
]


def cmd_smoke(
    settings: HubSettings,
    quick: bool = False,
    train_timeout_s: int = 1200,
    poll_s: float = 5.0,
    transport=None,
) -> int:
    """Mint a test user, train a tiny adapter, chat with base, the adapter and Claude.

    Prints PASS or FAIL for every step and returns the number of failures. --quick skips the
    training run (and the adapter chat).
    """
    api = _api(settings, transport)
    fails = 0

    def report(ok: bool, step: str, detail: str) -> bool:
        nonlocal fails
        print(f"{'PASS' if ok else 'FAIL'} {step}: {detail}", flush=True)
        fails += 0 if ok else 1
        return ok

    def chat(token: str, model: str) -> tuple[bool, str]:
        body = {
            "model": model,
            "messages": [{"role": "user", "content": "Reply with the single word OK."}],
            "max_tokens": 16,
        }  # no temperature 0: the API caches only those, and smoke must reach the real model
        start = time.monotonic()
        try:
            r = api.post("/v1/chat/completions", token, json=body)
        except httpx.HTTPError as exc:
            return False, f"{type(exc).__name__}: {exc}"
        ms = int((time.monotonic() - start) * 1000)
        if r.status_code != 200:
            return False, f"HTTP {r.status_code}: {r.text[:200]}"
        text = (r.json()["choices"][0]["message"].get("content") or "").strip().replace("\n", " ")
        return True, f"answered {text[:40]!r} in {ms} ms"

    try:
        api.client.get("/healthz").raise_for_status()
        report(True, "api", f"{settings.api_url}/healthz answers")
    except httpx.HTTPError as exc:
        report(False, "api", f"{settings.api_url} does not answer: {exc}")
        return fails

    try:
        token = api.user_token(SMOKE_USER)
        report(True, "user", f"minted a token for {SMOKE_USER}")
    except (httpx.HTTPError, KeyError) as exc:
        report(False, "user", f"POST /admin/users failed: {exc}")
        return fails

    status = api.get("/v1/status", token).json()
    healthy = [w for w in status.get("workers", []) if w.get("healthy")]
    report(bool(healthy), "workers", f"{len(healthy)} healthy GPU worker(s)")

    adapter = None
    if not quick:
        # Unique data every run: the training cache would otherwise answer from an earlier smoke run
        # and no training would actually be tested.
        stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%S%f")
        examples = SMOKE_EXAMPLES + [{
            "prompt": [{"role": "user", "content": f"Smoke run {stamp}: say done."}],
            "completion": [{"role": "assistant", "content": "Done."}],
        }]
        data = "".join(json.dumps(x) + "\n" for x in examples).encode()
        r = api.post("/v1/files", token, files={"file": ("smoke.jsonl", data, "application/jsonl")})
        if report(r.status_code == 200, "upload", f"HTTP {r.status_code} {r.text[:120]}"):
            file_id = r.json()["id"]
            name = "smoke" + datetime.now(UTC).strftime("%H%M%S")
            r = api.post(
                "/v1/training/jobs",
                token,
                json={"name": name, "file_id": file_id, "recipe": {"max_steps": 5, "lora_rank": 8}},
            )
            job = r.json() if r.status_code in (200, 201, 409) else None
            if isinstance(job, dict) and not job.get("id"):
                # 409 carries the existing job, either at the top level or next to the error.
                job = job.get("job") or (job.get("error") or {}).get("job")
            if job and job.get("id"):
                report(True, "train-submit", f"job {job['id']} ({'existing' if r.status_code == 409 else 'new'})")
                deadline = time.monotonic() + train_timeout_s
                while time.monotonic() < deadline:
                    job = api.get(f"/v1/training/jobs/{job['id']}", token).json()
                    if job.get("status") in ("succeeded", "failed", "cancelled"):
                        break
                    time.sleep(poll_s)
                ok = job.get("status") == "succeeded"
                adapter = job.get("adapter") if ok else None
                report(ok, "train", f"{job.get('status')} {job.get('adapter') or job.get('error') or ''}".strip())
            else:
                report(False, "train-submit", f"HTTP {r.status_code}: {r.text[:200]}")

    ok, detail = chat(token, "base")
    report(ok, "chat-base", detail)
    if adapter:
        ok, detail = chat(token, adapter)
        report(ok, "chat-adapter", f"{adapter} {detail}")
    elif not quick:
        report(False, "chat-adapter", "skipped: no adapter from the training step")
    ok, detail = chat(token, "claude")
    report(ok, "chat-claude", detail)
    print(f"smoke: {'all PASS' if fails == 0 else f'{fails} FAIL'}")
    return fails


# ---------------------------------------------------------------- export


def _columns(db: sqlite3.Connection, table: str) -> list[str]:
    return [row[1] for row in db.execute(f"PRAGMA table_info({table})")]


def _rows(db: sqlite3.Connection, table: str, wanted: list[str], json_cols: tuple[str, ...] = ()) -> list[dict]:
    """Rows of `table` with only the `wanted` columns that exist; JSON columns decoded."""
    cols = [c for c in wanted if c in _columns(db, table)]
    if not cols:
        return []
    out = []
    for row in db.execute(f"SELECT {', '.join(cols)} FROM {table}"):  # table and column names are fixed above
        item = dict(zip(cols, row, strict=True))
        for c in json_cols:
            if isinstance(item.get(c), str):
                try:
                    item[c] = json.loads(item[c])
                except ValueError:
                    pass
        out.append(item)
    return out


# Exported columns. Never: users (tokens), files (uploads), claude_cache, password hashes.
LEADERBOARD_COLS = ["id", "user", "table_no", "name", "model", "recipe", "metrics", "notes", "created_at"]
JOB_COLS = ["id", "name", "owner", "table_no", "status", "file_id", "recipe", "progress", "worker",
            "created_at", "started_at", "finished_at", "adapter", "error", "requeues", "cached", "train_key"]
ADAPTER_COLS = ["id", "owner", "table_no", "job_id", "recipe", "metrics", "created_at", "train_key", "serve_id"]
USAGE_COLS = ["user", "requests", "cache_hits", "input_tokens", "output_tokens", "errors"]


def cmd_export(settings: HubSettings, out: str, s3: str = "", db_name: str = "workshop.db", transport=None) -> int:
    """Write fresh result files (not the raw database) into OUT/export.tar.gz.

    leaderboard.json, jobs.json (no tokens), adapters.json plus the adapter archives,
    claude_usage.json (per person and totals), and leaderboard.html. Tokens, password hashes,
    uploaded training files and the Claude cache are never exported. With --s3, also upload it.
    """
    os.makedirs(out, mode=0o700, exist_ok=True)
    work = tempfile.mkdtemp(prefix="export-", dir=out)  # mode 0700
    root = os.path.join(work, "export")
    os.makedirs(root)
    db_path = os.path.join(settings.state_dir, db_name)
    written = []

    def dump(name: str, data) -> None:
        with open(os.path.join(root, name), "w") as f:
            json.dump(data, f, indent=1)
        written.append(name)

    adapters: list[dict] = []
    if os.path.isfile(db_path):
        db = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
        try:
            dump("leaderboard.json", _rows(db, "leaderboard", LEADERBOARD_COLS, ("metrics",)))
            dump("jobs.json", _rows(db, "jobs", JOB_COLS, ("recipe", "progress")))
            adapters = _rows(db, "adapters", ADAPTER_COLS, ("recipe", "metrics"))
            dump("adapters.json", adapters)
            usage = _rows(db, "claude_usage", USAGE_COLS)
            totals = {c: sum(int(u.get(c) or 0) for u in usage) for c in USAGE_COLS[1:]}
            dump("claude_usage.json", {"totals": totals, "per_user": usage})
        finally:
            db.close()
    else:
        print(f"WARNING: no API database at {db_path}")

    # Adapter archives: regular files only, at DATA_DIR/adapters/<owner>/<name>.tar.gz.
    src_root = os.path.join(settings.state_dir, "adapters")
    copied = 0
    for a in adapters:
        owner, _, name = str(a["id"]).partition("/")
        src = os.path.join(src_root, owner, f"{name}.tar.gz")
        if os.path.isfile(src) and not os.path.islink(src):
            dest = os.path.join(root, "adapters", owner, f"{name}.tar.gz")
            os.makedirs(os.path.dirname(dest), exist_ok=True)
            shutil.copyfile(src, dest)
            copied += 1
    print(f"wrote {', '.join(written) or 'no result files'}; {copied} adapter archive(s)")

    try:
        html = httpx.Client(base_url=settings.api_url, transport=transport, trust_env=False, timeout=30)
        with open(os.path.join(root, "leaderboard.html"), "w") as f:
            f.write(html.get("/leaderboard").text)
    except httpx.HTTPError as exc:
        print(f"WARNING: could not save the leaderboard page: {exc}")

    archive = os.path.join(out, "export.tar.gz")
    fd = os.open(archive, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "wb") as raw, tarfile.open(fileobj=raw, mode="w:gz") as tar:
        tar.add(root, arcname="export")
    shutil.rmtree(work)
    print(f"wrote {archive} ({os.path.getsize(archive)} bytes)")
    if s3:
        dest = s3.rstrip("/") + "/export.tar.gz"
        subprocess.run(["aws", "s3", "cp", "--only-show-errors", archive, dest], check=True)
        print(f"uploaded to {dest}")
    return 0


# ---------------------------------------------------------------- prepare


ORGANISER_USER = "00-organiser"


def _list_args(flag: str, values: list[int] | None) -> list[str]:
    return [flag, *[str(n) for n in values]] if values else []


RESULTS_FILE = "baselines.json"


def _publish(src: str, dest: str) -> None:
    """Copy ``src`` to ``dest`` under a temporary name, then rename it: readers see old or new, never half."""
    os.makedirs(os.path.dirname(dest), mode=0o755, exist_ok=True)
    tmp = f"{dest}.publish-{os.getpid()}"
    shutil.copyfile(src, tmp)
    os.chmod(tmp, 0o644)
    os.replace(tmp, dest)


def cmd_prepare(settings: HubSettings, sizes: list[int] | None = None, concurrency: int = 16,
                run=subprocess.call, transport=None, seeds: list[int] | None = None) -> int:
    """Before attendees log in, in six steps (the live model first: notebook 02 needs it most):

    1. train the live model (copy every logged call, the base model's standard size, seed 0) and
       publish it as shared/live: every fix in notebook 02 continues from it;
    2. score it on every failure type's test calls and on both test sets;
    3. train round 1 of notebook 02, the obvious fix of every failure type (from shared/live, published
       as shared/obvious-<failure>), and score each on its failure's test calls and the standard set;
    4. pre-train every design at the standard size and every seed (8 x seeds runs, 24 by default) and
       publish each as shared/<design>-<size>-s<seed>;
    5. evaluate the comparison models (Claude, base, approve-everything, every shared run) on both
       test sets; check that every evaluation the event needs completed; only then publish the results
       (the event's results folder and the live content's data/baselines.json) and send the
       design-space summary to the room view;
    6. run Claude in each setup notebook 03 runs, on both test sets, so its answers are cached.

    The results are built in a work file in ``settings.results_dir``, never on top of the shipped
    content's file. `sizes` default to the base model's standard size and `seeds` to
    bankdesk.recipes.SEEDS; giving either one prepares only those runs (to split the work) and merges
    their baselines with the event's published results, if those come from real runs of this event and
    base model (make_baselines --merge refuses anything else). Steps 1 to 3 run when seed 0 is among
    the seeds (the live model is a seed-0 run). If an evaluation is missing or has more calls that
    failed to run than allowed, no results are published and the exit status is 1.
    `run` is subprocess.call; `transport` is for the API client.
    """
    content_data = os.path.join(os.path.realpath(settings.content_dir), "data")
    results = settings.results_dir
    os.makedirs(results, mode=0o755, exist_ok=True)
    final = os.path.join(results, RESULTS_FILE)
    work = os.path.join(results, "baselines.partial.json")
    env = {**os.environ, "BANKDESK_DATA": content_data, "ADMIN_TOKEN": settings.admin_token,
           "WORKSHOP_API_URL": settings.api_url}
    if settings.event_id:
        env["WORKSHOP_EVENT_ID"] = settings.event_id
    what = (f"size(s) {', '.join(map(str, sizes))}" if sizes else "the standard size") + " and " + (
        f"seed(s) {', '.join(map(str, seeds))}" if seeds else "every standard seed")
    subset = [*_list_args("--sizes", sizes), *_list_args("--seeds", seeds)]
    live = seeds is None or 0 in seeds
    total, step = (6 if live else 3), 0
    if os.path.exists(work):
        os.remove(work)
    if subset and os.path.exists(final):
        shutil.copyfile(final, work)  # the starting point to merge into (make_baselines checks it may)

    def say(text: str) -> None:
        nonlocal step
        step += 1
        print(f"Step {step} of {total}: {text}", flush=True)

    if live:
        say("train the live model (copy every logged call, the standard size, seed 0) and publish it as "
            "shared/live ...")
        rc = run([sys.executable, "-m", "bankdesk.make_shared_adapters", "--api", settings.api_url, "--live"], env=env)
        if rc:
            print("FAIL: training the live model did not finish; nothing else was changed.")
            return rc
        env["WORKSHOP_TOKEN"] = _api(settings, transport).user_token(ORGANISER_USER)
        say("score the live model on every failure type's test calls and both test sets ...")
        rc = run([sys.executable, "-m", "bankdesk.make_baselines", "--out", work, "--concurrency", str(concurrency),
                  "--models", "shared/live", *(["--merge"] if subset else [])], env=env)
        if rc:
            print("FAIL: scoring the live model did not finish; no results were published.")
            return rc
        say("train the obvious fix of every failure type (round 1 of notebook 02) from shared/live and score "
            "each ...")
        rc = run([sys.executable, "-m", "bankdesk.make_shared_adapters", "--api", settings.api_url, "--obvious"],
                 env=env)
        if rc:
            print("FAIL: training the obvious fixes did not finish; no results were published.")
            return rc
        from bankdesk.make_baselines import obvious_models

        rc = run([sys.executable, "-m", "bankdesk.make_baselines", "--out", work, "--concurrency", str(concurrency),
                  "--models", *obvious_models(), "--merge"], env=env)
        if rc:
            print("FAIL: scoring the obvious fixes did not finish; no results were published.")
            return rc
    say(f"pre-train the eight designs at {what} and publish them as shared/<design>-<size>-s<seed> ...")
    rc = run([sys.executable, "-m", "bankdesk.make_shared_adapters", "--api", settings.api_url, *subset], env=env)
    if rc:
        print("FAIL: training the design space did not finish; no results were published.")
        return rc
    env["WORKSHOP_TOKEN"] = _api(settings, transport).user_token(ORGANISER_USER)
    say(f"evaluate the comparison models on both test sets, check that every evaluation completed, then "
        f"publish the results to {final} and the live content, and send the design space to the room view ...")
    rc = run([sys.executable, "-m", "bankdesk.make_baselines", "--out", work, "--concurrency", str(concurrency),
              *subset, "--no-live", *(["--merge"] if subset or live else [])], env=env)
    if rc:
        print("FAIL: the baselines did not finish; no results were published.")
        return rc
    rc = run([sys.executable, "-m", "bankdesk.make_baselines", "--verify", "--out", work, *subset, "--post-room"],
             env=env)
    if rc or not os.path.exists(work):
        print(f"FAIL: some evaluations are missing or incomplete (listed above); no results were published. "
              f"Fix the cause and run prepare again (it reuses what is already trained). Work file: {work}")
        return rc or 1
    _publish(work, final)
    _publish(final, os.path.join(content_data, RESULTS_FILE))
    os.remove(work)
    with open(final, encoding="utf-8") as f:
        source = json.load(f).get("backend") or "unknown models"
    print(f"Published the results ({source}): {final} and {os.path.join(content_data, RESULTS_FILE)}.")
    say("warm the Claude cache with notebook 03's setups (long prompt, workflow, code checks) on both test "
        "sets ...")
    rc = run([sys.executable, "-m", "bankdesk.make_baselines", "--warm-claude", "--concurrency", str(concurrency)],
             env=env)
    if rc:
        print("FAIL: warming the Claude cache did not finish (the notebooks still work; Claude runs live).")
        return rc
    print(f"Done. The results come from {source}. People who log in for the first time from now on get "
          "them; anyone already working runs `import workshop; workshop.update_notebooks()`.")
    return 0


# ---------------------------------------------------------------- release


def held_dir(content_dir: str) -> str:
    """Where the held-back notebooks of the live content wait: ``<version>.held`` next to the version
    that ``content/current`` points at (bootstrap/hub/install.sh puts them there)."""
    return os.path.realpath(content_dir) + ".held"


RELEASED_MARKER = ".released"


def cmd_release(settings: HubSettings) -> int:
    """Publish the held-back notebooks into the live content, so `ws.update_notebooks()` delivers them.

    Copies every file under ``<version>.held/`` into the live content folder (each file written to a
    temporary name, then renamed), and marks the version released so that a later
    `./workshop content` keeps them published. Safe to run again.
    """
    live = os.path.realpath(settings.content_dir)
    held = held_dir(settings.content_dir)
    if not os.path.isdir(live):
        print(f"FAIL: no live content at {settings.content_dir}.")
        return 1
    if not os.path.isdir(held):
        print(f"Nothing is held back for this content version ({held} does not exist).")
        return 1
    written = []
    for root, dirs, files in os.walk(held):
        dirs[:] = sorted(d for d in dirs if not d.startswith(".") and d != "__pycache__")
        for name in sorted(files):
            if name.startswith("."):
                continue
            src = os.path.join(root, name)
            rel = os.path.relpath(src, held)
            dest = os.path.join(live, rel)
            os.makedirs(os.path.dirname(dest), mode=0o755, exist_ok=True)
            tmp = f"{dest}.release-{os.getpid()}"
            shutil.copyfile(src, tmp)
            os.chmod(tmp, 0o644)
            os.replace(tmp, dest)
            written.append(rel)
    with open(os.path.join(held, RELEASED_MARKER), "w") as f:
        f.write(datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ") + "\n")
    if not written:
        print(f"Nothing to publish: {held} holds no files.")
        return 1
    print("Published: " + ", ".join(written))
    print("Tell the room to run the last cell of notebook 02, or `import workshop; workshop.update_notebooks()` "
          "in any notebook (people who log in for the first time from now on get it anyway).")
    return 0


# ---------------------------------------------------------------- main


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m workshop_hub.ops", description=__doc__.split("\n")[0])
    sub = parser.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("status", help="pool, queue and Claude")
    p.add_argument("--json", action="store_true")
    p.add_argument("--expect", type=int, default=None, help="exit 1 if fewer healthy workers than this")
    p.add_argument("--instances", default="", help="comma-separated worker instance ids that should register")
    p = sub.add_parser("smoke", help="end-to-end check")
    p.add_argument("--quick", action="store_true", help="skip the training run")
    p.add_argument("--train-timeout", type=int, default=1200)
    p = sub.add_parser("export", help="results: leaderboard, jobs, adapters, Claude usage")
    p.add_argument("--out", required=True)
    p.add_argument("--s3", default="")
    p = sub.add_parser("reset-password", help="the next login for this name sets a new password")
    p.add_argument("username")
    p = sub.add_parser("prepare", help="the live model, the design space, the baselines, the Claude cache")
    p.add_argument("--sizes", nargs="+", default=None,
                   help="training-set sizes, e.g. 300 (default: the base model's standard size)")
    p.add_argument("--seeds", nargs="+", default=None,
                   help="training seeds, e.g. 0,1 (default: bankdesk.recipes.SEEDS)")
    sub.add_parser("release", help="publish the held-back notebooks (notebook 03)")
    args = parser.parse_args(argv)
    settings = HubSettings.from_env()
    if args.cmd == "prepare":
        sizes = [int(x) for v in (args.sizes or []) for x in v.split(",") if x.strip()] or None
        seeds = [int(x) for v in (args.seeds or []) for x in v.split(",") if x.strip()] or None
        return cmd_prepare(settings, sizes, seeds=seeds)
    if args.cmd == "release":
        return cmd_release(settings)
    if args.cmd == "status":
        return cmd_status(settings, args.json, args.expect, parse_instances(args.instances))
    if args.cmd == "smoke":
        return 1 if cmd_smoke(settings, args.quick, args.train_timeout) else 0
    if args.cmd == "export":
        return cmd_export(settings, args.out, args.s3)
    if PasswordStore(settings.users_file).delete(args.username):
        print(f"{args.username}: password cleared; their next login sets a new one")
        return 0
    print(f"{args.username}: no password stored (never logged in?)")
    return 1


if __name__ == "__main__":
    sys.exit(main())
