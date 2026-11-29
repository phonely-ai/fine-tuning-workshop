"""Operator commands that run ON the hub machine (the `workshop` CLI calls them through SSM).

    python -m workshop_hub.ops status [--expect N --instances i-a,i-b]   pool, queue and Claude
    python -m workshop_hub.ops smoke [--quick]   end-to-end check; PASS/FAIL per step
    python -m workshop_hub.ops export --out DIR [--s3 s3://bucket/exports/<ts>/]
    python -m workshop_hub.ops reset-password NN-name
    python -m workshop_hub.ops prepare [--adapters s3://bucket/adapters/ | DIR] [--preload-timeout S]   the organisers' adapters from their archives, the live model, a check of the notebooks' models, every GPU holding the preloaded ones
    python -m workshop_hub.ops release   publish the held-back notebooks (notebook 03) to the live content

They read ADMIN_TOKEN, WORKSHOP_API_URL and DATA_DIR from the environment (/etc/workshop/hub.env).
"""

from __future__ import annotations

import argparse
import hashlib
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
from pathlib import Path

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
    wanted = ["shared/live", *[f"shared/{e['name']}" for e in event_adapters() if e.get("required", True)]]
    try:
        listed = {m.get("id") for m in api.get("/v1/models", token).json().get("data", [])}
    except (httpx.HTTPError, ValueError) as exc:
        listed = set()
        report(False, "notebook-models", f"GET /v1/models failed: {exc}")
    missing = [m for m in wanted if m not in listed]
    report(not missing, "notebook-models", f"missing {', '.join(missing)} (run ./workshop prepare)" if missing
           else f"{', '.join(wanted)} published")
    for model in [m for m in wanted if m in listed]:
        ok, detail = _answers(api, token, model)
        report(ok, "notebook-model-answers", f"{model} {detail}")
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
EVENT_ADAPTERS = Path(__file__).with_name("event_adapters.json")  # names, files and what each adapter is
EVENT_SUMS = Path(__file__).with_name("event_adapters.sha256")  # the sha256 of each archive, as sha256sum writes it
DEFAULT_ADAPTERS_DIR = "/opt/workshop/adapters"  # single-machine mode: the archives copied here
PRELOAD_TIMEOUT_S = 600  # prepare waits this long for every healthy GPU to hold the preloaded shared adapters
PRELOAD_POLL_S = 5.0


def event_adapters(manifest: str | os.PathLike = EVENT_ADAPTERS, sums: str | os.PathLike = EVENT_SUMS) -> list[dict]:
    """The organisers' adapters the notebooks run, each with the sha256 its archive must have. They come from
    files, never from a new training run: the breaks the notebooks show belong to these exact weights."""
    with open(sums, encoding="utf-8") as f:
        digest = {parts[1].lstrip("*"): parts[0] for parts in (line.split() for line in f) if len(parts) == 2}
    with open(manifest, encoding="utf-8") as f:
        entries = json.load(f)["adapters"]
    missing = [e["file"] for e in entries if e["file"] not in digest]
    if missing:
        raise ValueError(f"{sums} has no sha256 for {', '.join(missing)}")
    return [{**e, "sha256": digest[e["file"]]} for e in entries]


def file_sha256(path: str | os.PathLike) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _fetch(source: str, name: str, work: str, run=subprocess.call) -> str | None:
    """A local path to one archive: copied from s3://<bucket>/<prefix>/ into ``work``, or found in a local folder."""
    if source.startswith("s3://"):
        dest = os.path.join(work, name)
        rc = run(["aws", "s3", "cp", "--only-show-errors", f"{source.rstrip('/')}/{name}", dest], env=dict(os.environ))
        return dest if rc == 0 and os.path.isfile(dest) else None
    path = os.path.join(source, name)
    if not os.path.isfile(path):
        return None
    dest = os.path.join(work, name)
    shutil.copyfile(path, dest)  # hash and upload this private copy, never a file someone could still replace
    return dest


def publish_adapters(settings: HubSettings, source: str, run=subprocess.call, transport=None,
                     entries: list[dict] | None = None) -> int:
    """Publish the organisers' adapters from their archives as shared/<name> (POST /admin/adapters; an adapter of
    that name is replaced). Every archive is fetched and checked against its sha256 first: a missing required one
    or any mismatch publishes nothing and returns 1; a missing optional one is skipped and said."""
    entries = event_adapters() if entries is None else entries
    api = _api(settings, transport)
    with tempfile.TemporaryDirectory(prefix="adapters-") as work:
        ready = []
        for e in entries:
            path = _fetch(source, e["file"], work, run)
            if path is None:
                if e.get("required", True):
                    print(f"FAIL: {e['file']} is not in {source}. Upload it first (./workshop upload-adapters DIR); "
                          "nothing was published.")
                    return 1
                print(f"skipped shared/{e['name']}: {e['file']} is not in {source} (optional)")
                continue
            digest = file_sha256(path)
            if digest != e["sha256"]:
                print(f"FAIL: {e['file']} has sha256 {digest}, not the {e['sha256']} this repository expects: "
                      "refused, and nothing was published.")
                return 1
            ready.append((e, path))
        done = []
        for e, path in ready:
            with open(path, "rb") as fh:
                r = api.client.post("/admin/adapters", headers={"Authorization": f"Bearer {settings.admin_token}"},
                                    data={"name": e["name"]}, files={"adapter": (e["file"], fh, "application/gzip")},
                                    timeout=900.0)
            if r.status_code != 200:
                print(f"FAIL: publishing shared/{e['name']}: HTTP {r.status_code} {r.text[:200]}. Already replaced: "
                      f"{', '.join(done) or 'none'}. Fix the cause and run prepare again: it republishes all of them.")
                return 1
            done.append(f"shared/{e['name']}")
            try:
                same = bool(r.json().get("unchanged"))
            except (ValueError, AttributeError):
                same = False
            note = "; the archive already published, so the GPUs keep their copy" if same else ""
            print(f"published shared/{e['name']} from {e['file']} (sha256 {e['sha256'][:12]}, checked{note})",
                  flush=True)
    return 0


def cmd_prepare(settings: HubSettings, adapters: str = "", run=subprocess.call, transport=None,
                preload_timeout_s: float = PRELOAD_TIMEOUT_S, poll_s: float = PRELOAD_POLL_S) -> int:
    """Before attendees log in, in four steps:

    1. publish the organisers' adapters the notebooks run (event_adapters.json) from their archives, each checked
       against its sha256 (event_adapters.sha256): from s3://<bucket>/releases/adapters/ (``./workshop upload-adapters``
       puts them there) or a local folder (single-machine mode, default /opt/workshop/adapters);
    2. train the live model (copy every logged call, the standard size, seed 0) and publish it as shared/live;
    3. check that every model the notebooks run is listed and answers;
    4. wait until every healthy worker holds the preloaded shared adapters (FAIL after ``preload_timeout_s``).

    The notebooks make no live Claude calls, so there is no Claude cache to warm. ``run`` is subprocess.call;
    ``transport`` is for the API client.
    """
    source = adapters or settings.adapters_source or DEFAULT_ADAPTERS_DIR
    content_data = os.path.join(os.path.realpath(settings.content_dir), "data")
    env = {**os.environ, "BANKDESK_DATA": content_data, "ADMIN_TOKEN": settings.admin_token,
           "WORKSHOP_API_URL": settings.api_url}
    if settings.event_id:
        env["WORKSHOP_EVENT_ID"] = settings.event_id
    total, step = 4, 0

    def say(text: str) -> None:
        nonlocal step
        step += 1
        print(f"Step {step} of {total}: {text}", flush=True)

    entries = event_adapters()
    say(f"publish the organisers' adapters from {source}, each checked against its sha256 ...")
    rc = publish_adapters(settings, source, run, transport, entries)
    if rc:
        return rc
    say("train the live model (copy every logged call, the standard size, seed 0) and publish it as shared/live ...")
    rc = run([sys.executable, "-m", "bankdesk.make_shared_adapters", "--api", settings.api_url, "--live"], env=env)
    if rc:
        print("FAIL: training the live model did not finish.")
        return rc
    say("check that every model the notebooks run is listed and answers ...")
    api = _api(settings, transport)
    token = api.user_token(ORGANISER_USER)
    wanted = ["shared/live", *[f"shared/{e['name']}" for e in entries if e.get("required", True)]]
    fails = notebook_models_check(api, token, wanted)
    if fails:
        return 1
    say(f"wait until every healthy GPU holds the preloaded shared adapters (up to {preload_timeout_s:.0f} s) ...")
    if wait_for_preloads(api, token, preload_timeout_s, poll_s):
        return 1
    print("Done. Every model the notebooks run is published and answers, and every GPU holds the preloaded ones.")
    return 0


def _missing_preloads(status: dict) -> tuple[list[str], int, dict[str, list[str]]]:
    """From GET /v1/status: (the preloaded adapters, how many workers are healthy, {healthy worker id: the
    preloaded adapters it does not report yet})."""
    wanted = [str(a) for a in status.get("preload_adapters") or []]
    healthy = [w for w in status.get("workers") or [] if w.get("healthy")]
    missing = {}
    for worker in healthy:
        held = set(worker.get("loaded_adapters") or [])
        lacks = [a for a in wanted if a not in held]
        if lacks:
            missing[str(worker.get("id"))] = lacks
    return wanted, len(healthy), missing


def _workers_missing(missing: dict[str, list[str]], limit: int = 10) -> str:
    """'w1 (shared/live), w2 (shared/live, shared/e10-r-s2) and 3 more'."""
    items = sorted(missing.items())
    text = ", ".join(f"{wid} ({', '.join(lacks)})" for wid, lacks in items[:limit])
    return text + (f" and {len(items) - limit} more" if len(items) > limit else "")


def wait_for_preloads(api: Api, token: str, timeout_s: float = PRELOAD_TIMEOUT_S,
                      poll_s: float = PRELOAD_POLL_S) -> int:
    """0 once every healthy worker reports every preloaded shared adapter (GET /v1/status: ``preload_adapters``
    against each worker's ``loaded_adapters``). Until then the first evaluations crowd onto the few GPUs that
    already hold them. Prints the workers still missing one about every 30 s; after ``timeout_s``, FAIL with
    each of them, and 1."""
    start = time.monotonic()
    said_at = -1e9
    while True:
        waited = time.monotonic() - start
        missing: dict[str, list[str]] = {}
        try:
            r = api.get("/v1/status", token)
            status = r.json() if r.status_code == 200 else None
            problem = "" if r.status_code == 200 else f"GET /v1/status answered HTTP {r.status_code}"
        except (httpx.HTTPError, ValueError) as exc:
            status, problem = None, f"GET /v1/status failed: {type(exc).__name__}: {exc}"
        if isinstance(status, dict):
            if "preload_adapters" not in status:
                print("FAIL preloads: the API does not report preload_adapters in /v1/status (an older API?).")
                return 1
            wanted, healthy, missing = _missing_preloads(status)
            if healthy and not missing:
                print(f"PASS preloads: all {healthy} healthy workers hold {', '.join(wanted)}" if wanted else
                      "PASS preloads: nothing to preload (PRELOAD_ADAPTERS names no published adapter)")
                return 0
            problem = (f"{len(missing)} of {healthy} healthy workers still miss a preloaded adapter"
                       if healthy else "no healthy worker yet")
        elif not problem:
            problem = "GET /v1/status did not answer with a JSON object"
        if waited >= timeout_s:
            print(f"FAIL preloads: after {waited:.0f} s, {problem}.")
            for wid, lacks in sorted(missing.items()):
                print(f"  {wid} lacks {', '.join(lacks)}")
            print("Look at each with ./workshop logs worker <id>. Once it is fixed or replaced, run prepare again "
                  "(the same archives change nothing on the GPUs that already hold them)." if missing else
                  "See ./workshop status.", flush=True)
            return 1
        if time.monotonic() - said_at >= 30:
            print(f"waiting ({waited:.0f} s): {problem}" + (f": {_workers_missing(missing)}" if missing else ""),
                  flush=True)
            said_at = time.monotonic()
        time.sleep(poll_s)


def notebook_models_check(api: Api, token: str, wanted: list[str]) -> int:
    """PASS or FAIL for each model the notebooks run: listed by the API, and one short answer from it."""
    listed = {m.get("id") for m in api.get("/v1/models", token).json().get("data", [])}
    fails = 0
    for model in wanted:
        if model not in listed:
            print(f"FAIL {model}: not listed by the API (run ./workshop prepare)")
            fails += 1
            continue
        ok, detail = _answers(api, token, model)
        print(f"{'PASS' if ok else 'FAIL'} {model}: {detail}")
        fails += 0 if ok else 1
    return fails


def _answers(api: Api, token: str, model: str) -> tuple[bool, str]:
    """(True, ...) when the model returns an assistant message the simulator can use."""
    body = {"model": model, "messages": [{"role": "user", "content": "Reply with the single word OK."}],
            "max_tokens": 16}
    try:
        r = api.post("/v1/chat/completions", token, json=body)
        msg = (r.json().get("choices") or [{}])[0].get("message") if r.status_code == 200 else None
    except (httpx.HTTPError, ValueError, AttributeError, IndexError) as exc:
        return False, f"{type(exc).__name__}: {exc}"
    if r.status_code != 200:
        return False, f"HTTP {r.status_code} {r.text[:120]}"
    if not isinstance(msg, dict) or not (msg.get("content") or msg.get("tool_calls")):
        return False, "answered without an assistant message"
    return True, "answers"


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
    p = sub.add_parser("prepare", help="the organisers' adapters from their archives, the live model, a check")
    p.add_argument("--adapters", default="",
                   help="where the adapter archives are: s3://<bucket>/releases/adapters/ or a folder (default: EVENT_ADAPTERS, "
                        f"else {DEFAULT_ADAPTERS_DIR})")
    p.add_argument("--preload-timeout", type=int, default=PRELOAD_TIMEOUT_S,
                   help=f"seconds to wait for every healthy GPU to hold the preloaded shared adapters "
                        f"(default {PRELOAD_TIMEOUT_S})")
    sub.add_parser("release", help="publish the held-back notebooks (notebook 03)")
    args = parser.parse_args(argv)
    settings = HubSettings.from_env()
    if args.cmd == "prepare":
        return cmd_prepare(settings, args.adapters, preload_timeout_s=args.preload_timeout)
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
