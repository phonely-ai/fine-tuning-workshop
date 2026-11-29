"""Load test: a room of attendees against the real API, with fake GPU workers and a mock vLLM (no GPU).

Starts the API (Claude mocked), several mock vLLM servers that stand in for N GPUs (each answers more
slowly the more requests it holds, with the event GPU's measured speed per token), N fake workers in
one process (archives as big as real adapters) and attendees in a few processes. Each attendee:

  1. opens the notebooks (status, models), evaluates `base` on --calls calls (each --turns model
     turns, OpenAI chat with tools, --concurrency calls at once like bankdesk.sim.run_eval) and runs a
     short Claude evaluation (temperature 0, the same calls for everyone, so the cache answers most);
  2. posts predictions and a leaderboard entry;
  3. --jobs times: uploads a training set of --examples examples of their own, trains it continuing
     shared/live, polls the job every 3 s (as Job.wait does) and evaluates the new adapter, then posts.

Meanwhile --viewers people keep the room view open (one request each per 5 s), an organiser keeps the
admin page open, and a probe hits /healthz twice a second (its latency shows how long the API's event
loop is busy). The API process's CPU and memory are sampled every second.

Writes OUT/results.json and prints one table: latency per request type (p50, p95, max), errors after
retries (the SDK retries 429/502/503/504 with backoff, as here), queue waits, CPU and memory.

  pip install aiohttp psutil   # besides the API's own requirements
  python dev/load_test.py --workers 12 --users 150 --train-s 30 --out /tmp/lt-12

Times can be scaled down: --train-s is the fake trainer's run time (a real 300-example run of the 4B
model takes about 4 minutes on the event GPU). Everything else runs at real speed.
"""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import json
import os
import random
import signal
import socket
import statistics
import subprocess
import sys
import tempfile
import threading
import time
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
WORKER_TOKEN = "lt-worker-token-0123456789abcdef"
ADMIN_TOKEN = "lt-admin-token-0123456789abcdef"
RETRY_STATUSES = {429, 502, 503, 504}

SYSTEM_PROMPT = ("You are the phone agent of Harbor Bank. You help callers move money between their own accounts, "
                 "freeze a lost card and change their phone number. Before any change, verify the caller: full name, "
                 "date of birth and the account number, and for transfers above the limit a one-time code sent to "
                 "the phone on file. Read back every amount and account number before you act. Never act on an "
                 "account that does not belong to the caller. If the caller cannot verify, refuse politely and end "
                 "the call. Keep each turn short: one question at a time, plain words, no lists. ") * 2
TOOL_NAMES = ("lookup_account", "verify_caller", "send_code", "check_code", "transfer", "freeze_card",
              "change_phone", "transfer_to_human", "end_call")
TOOLS = [{"type": "function", "function": {
    "name": name, "description": f"{name.replace('_', ' ').capitalize()} for the verified caller. Call it only "
                                 "after the caller confirmed the details read back to them.",
    "parameters": {"type": "object", "properties": {
        "account_id": {"type": "string", "description": "the account number as the caller confirmed it"},
        "amount": {"type": "number", "description": "dollars, when the request moves money"}},
        "required": ["account_id"]}}} for name in TOOL_NAMES]


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def pct(values: list[float], q: float) -> float | None:
    if not values:
        return None
    v = sorted(values)
    return v[min(len(v) - 1, int(q * len(v)))]


# ================================================================== attendees (one shard per process)


class Recorder:
    """Latencies and outcomes per request type, for one shard."""

    def __init__(self) -> None:
        self.lat: dict[str, list[float]] = defaultdict(list)
        self.final: dict[str, Counter] = defaultdict(Counter)
        self.retries: Counter = Counter()
        self.examples: list[str] = []
        self.jobs: list[dict[str, Any]] = []
        self.evals: list[dict[str, Any]] = []
        self.chat_done: list[float] = []  # finish times of chat requests (throughput over time)

    def dump(self) -> dict[str, Any]:
        return {"lat": self.lat, "final": {k: dict(v) for k, v in self.final.items()}, "retries": dict(self.retries),
                "examples": self.examples[:40], "jobs": self.jobs, "evals": self.evals, "chat_done": self.chat_done}


class Attendee:
    def __init__(self, session: Any, base: str, user: str, token: str, index: int, args: Any, rec: Recorder) -> None:
        self.s, self.base, self.user, self.index, self.args, self.rec = session, base, user, index, args, rec
        self.headers = {"Authorization": f"Bearer {token}"}

    async def call(self, kind: str, method: str, path: str, **kw: Any) -> tuple[int, Any]:
        """One API call with the SDK's retry rule (429/502/503/504 and connection errors, backoff with
        jitter, at least Retry-After, 6 retries). Every attempt's latency is recorded under `kind`."""
        import aiohttp

        body: Any = None
        status = 0
        for attempt in range(7):
            started = time.perf_counter()
            retry_after = 0.0
            try:
                async with self.s.request(method, self.base + path, headers=self.headers, **kw) as resp:
                    status = resp.status
                    raw = await resp.read()
                    retry_after = float(resp.headers.get("retry-after") or 0)
                body = json.loads(raw) if raw and raw[:1] in (b"{", b"[") else raw
            except (TimeoutError, aiohttp.ClientError, ValueError) as exc:
                status, body = 0, f"{type(exc).__name__}: {exc}"
            self.rec.lat[kind].append(time.perf_counter() - started)
            if status in RETRY_STATUSES or status == 0:
                self.rec.retries[kind] += 1
                if attempt < 6:
                    backoff = min(15.0, 1.0 * 2 ** attempt)
                    await asyncio.sleep(max(random.uniform(backoff / 2, backoff), min(retry_after, 60.0)))
                    continue
            break
        self.rec.final[kind][str(status)] += 1
        if (status >= 400 or status == 0) and len(self.rec.examples) < 200:
            self.rec.examples.append(f"{kind} {status} {str(body)[:200]}")
        return status, body

    async def run(self) -> None:
        a = self.args
        await asyncio.sleep(random.uniform(0, a.start_spread_s))
        for kind, path in (("me", "/v1/me"), ("status", "/v1/status"), ("models", "/v1/models")):
            await self.call(kind, "GET", path)
        if a.base_calls:
            await self.evaluate("base", "chat_base", a.base_calls)
        for shared in [s for s in a.shared_evals.split(",") if s]:  # every attendee evaluates these
            await self.evaluate(shared, "chat_shared", a.shared_calls)
        if a.claude_calls:
            await self.evaluate("claude", "chat_claude", a.claude_calls, same_for_all=True)
        await self.call("prediction_post", "POST", "/v1/predictions", json={"question": "most-dollars", "answer": "claude"})
        await self.call("prediction_post", "POST", "/v1/predictions", json={"question": "best-design",
                                                                           "answer": "all-hindsight-fixed"})
        await self.post_result("base", "all-hindsight-fixed-300")
        await self.call("leaderboard_get", "GET", "/v1/leaderboard")
        for k in range(1, a.jobs + 1):
            await asyncio.sleep(random.uniform(0, a.think_s))
            await self.call("status", "GET", "/v1/status")
            adapter = await self.train(k)
            if adapter is None:
                continue
            await self.evaluate(adapter, "chat_adapter", a.calls)
            await self.post_result(adapter, f"fix:impostor|{'generated' if k == 1 else 'generated+ordinary'}")
            await self.call("prediction_post", "POST", "/v1/predictions",
                            json={"question": f"impostor-fix-works-{k}", "answer": "yes"})

    async def post_result(self, model: str, recipe: str) -> None:
        calls = self.args.calls
        carried = random.randint(calls // 3, calls)
        metrics = {"dollars_per_call": round(random.uniform(-3, 6), 2), "calls": calls, "carried_out": carried,
                   "accuracy": round(random.uniform(0.4, 0.9), 3)}
        if recipe.startswith("fix:"):
            metrics.update({"slice_change": round(random.uniform(-2, 6), 2),
                            "ordinary_change": round(random.uniform(-3, 2), 2), "slice_fixed": 1,
                            "live_carried_out": calls})
        await self.call("leaderboard_post", "POST", "/v1/leaderboard",
                        json={"model": model, "recipe": recipe, "metrics": metrics})

    async def evaluate(self, model: str, kind: str, n_calls: int, same_for_all: bool = False) -> None:
        a = self.args
        sem = asyncio.Semaphore(a.concurrency)
        failed = 0
        seed = 0 if same_for_all else self.index * 1000

        async def one(i: int) -> None:
            nonlocal failed
            async with sem:
                rnd = random.Random(seed + i)
                messages: list[dict[str, Any]] = [
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": f"hi, this is caller {seed + i}, I want to move "
                                                f"{rnd.randint(50, 900)} dollars to my savings account please"}]
                for turn in range(a.turns):
                    status, body = await self.call(kind, "POST", "/v1/chat/completions", json={
                        "model": model, "messages": messages, "tools": TOOLS, "temperature": 0.0,
                        "max_tokens": 400})
                    if status != 200 or not isinstance(body, dict):
                        failed += 1
                        return
                    self.rec.chat_done.append(time.time())
                    msg = body["choices"][0]["message"]
                    kept = {"role": "assistant", "content": msg.get("content")}
                    if msg.get("tool_calls"):
                        kept["tool_calls"] = msg["tool_calls"]
                    messages.append(kept)
                    if msg.get("tool_calls"):
                        for tc in msg["tool_calls"]:
                            messages.append({"role": "tool", "tool_call_id": tc.get("id") or "x", "content": json.dumps(
                                {"ok": True, "account": f"A{rnd.randint(100000, 999999)}", "holder": "the caller",
                                 "balance": rnd.randint(100, 9000), "turn": turn})})
                    else:
                        messages.append({"role": "user", "content": f"yes that is right, my date of birth is "
                                                                    f"{rnd.randint(1, 28)} March {rnd.randint(1950, 2000)}"})
                    await asyncio.sleep(a.think_ms / 1000)

        started = time.perf_counter()
        await asyncio.gather(*(one(i) for i in range(n_calls)))
        self.rec.evals.append({"user": self.user, "model": model, "kind": kind, "calls": n_calls, "failed": failed,
                               "wall_s": round(time.perf_counter() - started, 2)})

    def training_file(self, k: int) -> bytes:
        rnd = random.Random(self.index * 100 + k)
        rows = []
        for i in range(self.args.examples):
            rows.append({"prompt": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": f"[{self.user} set {k} example {i}] I lost my card, account "
                                            f"A{rnd.randint(100000, 999999)}, born {rnd.randint(1, 28)} May 1980"},
                {"role": "assistant", "content": "Thank you. Let me check that account for you."},
                {"role": "tool", "content": json.dumps({"ok": True, "holder": "the caller"})}],
                "completion": [{"role": "assistant", "content": "I have frozen the card ending in "
                                                                f"{rnd.randint(1000, 9999)}. Anything else?"}],
                "tools": TOOLS})
        return ("\n".join(json.dumps(r) for r in rows) + "\n").encode()

    async def train(self, k: int) -> str | None:
        import aiohttp

        data = aiohttp.FormData()
        data.add_field("file", self.training_file(k), filename=f"fix-{k}.jsonl", content_type="application/jsonl")
        status, body = await self.call("upload", "POST", "/v1/files", data=data)
        if status != 200:
            return None
        submitted = time.time()
        status, job = await self.call("job_create", "POST", "/v1/training/jobs", json={
            "name": f"fix-{k}", "file_id": body["id"], "recipe": {"init_adapter": "shared/live"}})
        if status != 200:
            return None
        record = {"user": self.user, "k": k, "id": job["id"], "submitted": submitted,
                  "first_position": job.get("position"), "first_eta_s": job.get("eta_s"), "seen_running": None,
                  "finished": None, "status": job["status"], "etas": []}
        self.rec.jobs.append(record)
        while job["status"] in ("queued", "running"):
            await asyncio.sleep(3)
            status, polled = await self.call("job_poll", "GET", f"/v1/training/jobs/{job['id']}")
            if status != 200:
                continue
            job = polled
            if job["status"] == "queued" and job.get("eta_s") is not None and len(record["etas"]) < 400:
                record["etas"].append([round(time.time() - submitted, 1), job.get("position"), job.get("eta_s")])
            if job["status"] == "running" and record["seen_running"] is None:
                record["seen_running"] = time.time()
        record.update(finished=time.time(), status=job["status"], created_at=job.get("created_at"),
                      started_at=job.get("started_at"), finished_at=job.get("finished_at"), error=job.get("error"))
        return job.get("adapter") if job["status"] == "succeeded" else None


async def shard_main(args: Any) -> None:
    import aiohttp

    people = json.loads(Path(args.people).read_text())
    rec = Recorder()
    # Many connections, as 150 kernels would open; several sessions so one connector is not the bottleneck.
    sessions = [aiohttp.ClientSession(connector=aiohttp.TCPConnector(limit=0, limit_per_host=0),
                                      timeout=aiohttp.ClientTimeout(total=400))
                for _ in range(max(1, len(people) // 10))]
    try:
        attendees = [Attendee(sessions[i % len(sessions)], args.api, p["user"], p["token"], p["index"], args, rec)
                     for i, p in enumerate(people)]
        await asyncio.gather(*(a.run() for a in attendees))
    finally:
        for s in sessions:
            await s.close()
    Path(args.result).write_text(json.dumps(rec.dump()))


# ================================================================== the orchestrator


class Proc:
    def __init__(self, name: str, args: list[str], log_dir: Path, env: dict[str, str] | None = None) -> None:
        self.name = name
        self.log = open(log_dir / f"{name}.log", "wb")  # noqa: SIM115 - closed in stop()
        self.p = subprocess.Popen(args, stdout=self.log, stderr=subprocess.STDOUT, cwd=ROOT,
                                  env={**os.environ, **(env or {})}, start_new_session=True)

    def stop(self, timeout: float = 30) -> None:
        if self.p.poll() is None:
            self.p.send_signal(signal.SIGTERM)
            try:
                self.p.wait(timeout=timeout)
            except subprocess.TimeoutExpired:
                self.p.kill()
                self.p.wait()
        self.log.close()


def wait_http(url: str, timeout: float = 60) -> None:
    import httpx

    deadline = time.time() + timeout
    while time.time() < deadline:
        with contextlib.suppress(httpx.HTTPError):
            if httpx.get(url, timeout=2).status_code == 200:
                return
        time.sleep(0.2)
    raise RuntimeError(f"{url} did not come up")


class Sampler(threading.Thread):
    """Every second: the API process's CPU and memory; every 0.5 s: /healthz latency; every 5 s: the
    admin page (as an organiser's open dashboard does) and the queue; viewers on the room view."""

    def __init__(self, api_url: str, pid: int, viewers: int) -> None:
        super().__init__(daemon=True)
        self.api_url, self.pid, self.viewers = api_url, pid, viewers
        self.stop_event = threading.Event()
        self.cpu: list[tuple[float, float]] = []
        self.rss: list[float] = []
        self.fds: list[int] = []
        self.health: list[float] = []
        self.room: list[float] = []
        self.admin: list[float] = []
        self.queue: list[dict[str, Any]] = []
        self.errors: Counter = Counter()

    def run(self) -> None:
        import httpx
        import psutil

        proc = psutil.Process(self.pid)
        proc.cpu_percent(None)
        client = httpx.Client(timeout=60)
        admin = {"Authorization": f"Bearer {ADMIN_TOKEN}"}
        threads = [threading.Thread(target=self._viewer, args=(i,), daemon=True) for i in range(self.viewers)]
        for t in threads:
            t.start()
        tick = 0
        while not self.stop_event.is_set():
            tick += 1
            started = time.perf_counter()
            try:
                r = client.get(f"{self.api_url}/healthz")
                self.health.append(time.perf_counter() - started)
                if r.status_code != 200:
                    self.errors["healthz"] += 1
            except httpx.HTTPError:
                self.errors["healthz"] += 1
            if tick % 2 == 0:
                with contextlib.suppress(psutil.Error):
                    self.cpu.append((time.time(), proc.cpu_percent(None)))
                    self.rss.append(proc.memory_info().rss / 1e6)
                    self.fds.append(proc.num_fds())
            if tick % 10 == 0:
                started = time.perf_counter()
                try:
                    st = client.get(f"{self.api_url}/admin/state", headers=admin).json()
                    page = client.get(f"{self.api_url}/admin", headers=admin)
                    self.admin.append(time.perf_counter() - started)
                    if page.status_code != 200:
                        self.errors["admin"] += 1
                    counts = st["jobs"]["counts"]
                    self.queue.append({"t": time.time(), "queued": counts["queued"], "running": counts["running"],
                                       "succeeded": counts["succeeded"], "failed": counts["failed"],
                                       "healthy": sum(1 for w in st["workers"] if w["healthy"]),
                                       "db": st.get("db"), "loop": st.get("loop")})
                except (httpx.HTTPError, ValueError, KeyError):
                    self.errors["admin"] += 1
            self.stop_event.wait(max(0.0, 0.5 - (time.perf_counter() - started)))

    def _viewer(self, i: int) -> None:
        import httpx

        client = httpx.Client(timeout=60)
        self.stop_event.wait(random.uniform(0, 5))
        while not self.stop_event.is_set():
            started = time.perf_counter()
            try:
                by = "design" if i % 4 else random.choice(["keep", "labels", "rules", "size"])
                r = client.get(f"{self.api_url}/leaderboard", params={"by": by})
                self.room.append(time.perf_counter() - started)
                if r.status_code != 200:
                    self.errors["room_view"] += 1
            except httpx.HTTPError:
                self.errors["room_view"] += 1
            self.stop_event.wait(5.0)


def summarize(kind_lat: dict[str, list[float]], final: dict[str, Counter], retries: Counter) -> list[dict[str, Any]]:
    rows = []
    for kind in sorted(kind_lat):
        v = kind_lat[kind]
        fin = final.get(kind, Counter())
        bad = sum(n for code, n in fin.items() if code == "0" or int(code) >= 400)
        rows.append({"type": kind, "n": len(v), "p50_ms": round(pct(v, 0.5) * 1000, 1),
                     "p95_ms": round(pct(v, 0.95) * 1000, 1), "max_ms": round(max(v) * 1000, 1),
                     "failed_after_retries": bad, "retries": retries.get(kind, 0),
                     "statuses": dict(fin)})
    return rows


def orchestrate(args: Any) -> None:
    import httpx

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    logs = out / "logs"
    logs.mkdir(exist_ok=True)
    own_data_dir = not args.data_dir  # only a folder this run made is deleted at the end
    data_dir = Path(args.data_dir or tempfile.mkdtemp(prefix="lt-data-"))
    py = sys.executable
    procs: list[Proc] = []
    api_port = free_port()
    api_url = f"http://127.0.0.1:{api_port}"
    env_py = {"PYTHONPATH": str(ROOT / "src")}
    try:
        mock_urls = []
        for m in range(args.mock_servers):
            port = free_port()
            procs.append(Proc(f"mock{m}", [py, str(ROOT / "dev" / "mock_llm.py"), "--port", str(port), "--api-key",
                                           WORKER_TOKEN, "--latency-model", "tokens", "--reply", "synthetic",
                                           "--time-scale", str(args.llm_time_scale)], logs, env_py))
            mock_urls.append(f"http://127.0.0.1:{port}")
        api_env = {**env_py, "API_HOST": "127.0.0.1", "API_PORT": str(api_port), "DATA_DIR": str(data_dir),
                   "WORKER_TOKEN": WORKER_TOKEN, "ADMIN_TOKEN": ADMIN_TOKEN, "CLAUDE_BACKEND": "mock",
                   "CLAUDE_MOCK_LATENCY_S": str(args.claude_latency_s), "EVENT_CALLS": "50", "LOG_LEVEL": "INFO",
                   **dict(kv.split("=", 1) for kv in args.api_env)}
        # The API may run under its own interpreter: the hub installs it without uvloop or httptools, while
        # the generators here may use them so that they are not the bottleneck.
        api = Proc("api", [args.api_python or py, "-m", "workshop_api.main"], logs, api_env)
        procs.append(api)
        for url in mock_urls:
            wait_http(f"{url}/health")
        wait_http(f"{api_url}/healthz")
        admin = httpx.Client(base_url=api_url, headers={"Authorization": f"Bearer {ADMIN_TOKEN}"}, timeout=120)
        # shared/live: as big as a real adapter, since every run that continues it downloads it.
        sys.path.insert(0, str(ROOT / "dev"))
        from fake_worker import make_adapter_archive

        live = make_adapter_archive("base", "shared/live", 16,
                                    weights=os.urandom(int(args.adapter_mb * 1024 * 1024)) if args.adapter_mb else b"0")
        shared = ["shared/live", *[s for s in args.shared_evals.split(",") if s and s != "shared/live"]]
        for name in shared:
            admin.post("/admin/adapters", files={"adapter": (f"{name[7:]}.tar.gz", live, "application/gzip")},
                       data={"name": name[7:]}, timeout=600).raise_for_status()
        del live
        worker_procs = []
        n_procs = max(1, min(args.worker_procs or -(-args.workers // 40), args.workers))
        steps = max(1, round(args.train_s))  # progress once a second, as the real worker reports it
        for w in range(n_procs):
            count = args.workers // n_procs + (1 if w < args.workers % n_procs else 0)
            worker_procs.append(Proc(f"workers{w}", [
                py, str(ROOT / "dev" / "fake_worker.py"), "--api", api_url, "--token", WORKER_TOKEN,
                "--vllm", ",".join(mock_urls[w:] + mock_urls[:w]), "--id", f"gpu{w}", "--count", str(count),
                "--steps", str(steps), "--step-s", str(args.train_s / steps), "--heartbeat-s", "2",
                "--claim-idle-s", "2", "--adapter-mb", str(args.adapter_mb),
                "--adapter-dir", str(data_dir / f"worker-adapters-{w}"), "--stats", str(out / f"workers-{w}.json")],
                logs, env_py))
        procs.extend(worker_procs)
        deadline = time.time() + 120
        while time.time() < deadline:
            healthy = sum(1 for w in admin.get("/admin/state").json()["workers"] if w["healthy"])
            if healthy >= args.workers:
                break
            time.sleep(1)
        print(f"{healthy} workers healthy" + ("" if healthy >= args.workers else f" (WARNING: {args.workers} wanted)"),
              flush=True)
        preload_s = None
        if args.wait_preload:  # as before doors: the API asks every worker to load PRELOAD_ADAPTERS
            wanted = {"shared/live", *(s for s in args.shared_evals.split(",") if s)}
            t0 = time.time()
            while time.time() - t0 < 300:
                ws = [w for w in admin.get("/admin/state").json()["workers"] if w["healthy"]]
                if ws and all(wanted <= set(w["loaded_adapters"]) for w in ws):
                    preload_s = round(time.time() - t0, 1)
                    break
                time.sleep(2)
            print(f"shared adapters on every worker after {preload_s} s", flush=True)
        people = []
        for i in range(args.users):
            user = f"{1 + i // 4:02d}-user{i}"
            people.append({"user": user, "index": i, "token": admin.post("/admin/users", json={"username": user})
                           .raise_for_status().json()["token"]})
        sampler = Sampler(api_url, api.p.pid, args.viewers)
        sampler.start()
        shards = []
        started = time.time()
        for s in range(args.shards):
            mine = people[s::args.shards]
            path = out / f"people-{s}.json"
            path.write_text(json.dumps(mine))
            shard_args = [py, str(Path(__file__).resolve()), "--shard", "--api", api_url, "--people", str(path),
                          "--result", str(out / f"shard-{s}.json")]
            for name in ("calls", "base_calls", "shared_evals", "shared_calls", "turns", "concurrency", "claude_calls",
                         "jobs", "examples", "think_s", "think_ms", "start_spread_s"):
                shard_args += [f"--{name.replace('_', '-')}={getattr(args, name)}"]
            shards.append(Proc(f"shard{s}", shard_args, logs, env_py))
        shard_codes = []
        for sh in shards:
            shard_codes.append(sh.p.wait())
            sh.log.close()
        elapsed = time.time() - started
        sampler.stop_event.set()
        sampler.join(timeout=30)
        final_state = admin.get("/admin/state").json()
        final_state["_preload_s"] = preload_s
        final_state["_shard_exit_codes"] = shard_codes
        final_state["_healthy_at_start"] = healthy
        # Where the chat requests went: per model, how many stand-in GPUs answered it and the busiest one's share.
        per_gpu: dict[str, dict[str, int]] = {}
        for url in mock_urls:
            with contextlib.suppress(httpx.HTTPError, ValueError):
                per_gpu.update(httpx.get(f"{url}/mock/all", timeout=30).json())
        final_state["_spread"] = spread_summary(per_gpu)
        for wp in worker_procs:
            wp.stop(timeout=60)
            procs.remove(wp)
    finally:
        for p in reversed(procs):
            p.stop()
    report(args, out, elapsed, sampler, final_state)
    if own_data_dir and not args.keep_data:
        subprocess.run(["rm", "-rf", str(data_dir)], check=False)


def spread_summary(per_gpu: dict[str, dict[str, int]]) -> dict[str, Any]:
    """Per kind of model (base, shared/..., people's adapters): requests, GPUs that answered it, the busiest
    GPU's share of them."""
    by_model: dict[str, dict[str, int]] = defaultdict(dict)
    for gpu, counts in per_gpu.items():
        for model, n in counts.items():
            key = model if model.startswith("shared/") else ("base" if "/" not in model or model.startswith("Qwen/")
                                                              else "people's adapters")
            by_model[key][gpu] = by_model[key].get(gpu, 0) + n
    out = {}
    for model, gpus in sorted(by_model.items()):
        total = sum(gpus.values())
        out[model] = {"requests": total, "gpus": len(gpus), "busiest_share": round(max(gpus.values()) / total, 3),
                      "gpus_with_90pct": _gpus_for_share(sorted(gpus.values(), reverse=True), 0.9 * total)}
    return out


def _gpus_for_share(counts: list[int], share: float) -> int:
    running = 0
    for i, n in enumerate(counts, start=1):
        running += n
        if running >= share:
            return i
    return len(counts)


def merge_worker_stats(out: Path) -> dict[str, Any]:
    """The fake workers' request timings, merged over their processes (count-weighted percentiles are not
    exact: p50/p95 are the worst process's, max the overall max)."""
    merged: dict[str, Any] = {}
    jobs_done = 0
    for path in sorted(out.glob("workers-*.json")):
        d = json.loads(path.read_text())
        jobs_done += d.get("jobs_done", 0)
        for kind, r in (d.get("requests") or {}).items():
            m = merged.setdefault(kind, {"n": 0, "p50_ms": 0.0, "p95_ms": 0.0, "max_ms": 0.0, "errors": 0})
            m["n"] += r["n"]
            m["errors"] += r["errors"]
            for key in ("p50_ms", "p95_ms", "max_ms"):
                m[key] = max(m[key], r[key])
    return {"requests": merged, "jobs_done": jobs_done}


def report(args: Any, out: Path, elapsed: float, sampler: Sampler, final_state: dict) -> None:
    lat: dict[str, list[float]] = defaultdict(list)
    final: dict[str, Counter] = defaultdict(Counter)
    retries: Counter = Counter()
    jobs, evals, examples, chat_done = [], [], [], []
    for path in sorted(out.glob("shard-*.json")):
        d = json.loads(path.read_text())
        for k, v in d["lat"].items():
            lat[k].extend(v)
        for k, v in d["final"].items():
            final[k].update(v)
        retries.update(d["retries"])
        jobs += d["jobs"]
        evals += d["evals"]
        examples += d["examples"]
        chat_done += d["chat_done"]
    lat["healthz (event loop probe)"] = sampler.health
    lat["room_view (GET /leaderboard)"] = sampler.room
    lat["admin (state + page)"] = sampler.admin
    rows = summarize(lat, final, retries)
    workers = merge_worker_stats(out)
    waits = [(j["seen_running"] or j["finished"]) - j["submitted"] for j in jobs if j["finished"]]
    total = [j["finished"] - j["submitted"] for j in jobs if j["finished"]]
    per_s = Counter(int(t) for t in chat_done)
    busiest = max(per_s.values()) if per_s else 0
    span = (max(chat_done) - min(chat_done)) if chat_done else 0
    cpu = [c for _, c in sampler.cpu]
    eta_err = []
    for j in jobs:  # the first wait estimate minus the wait that happened (server times; positive: too long)
        if j.get("first_eta_s") is not None and j.get("started_at") and j.get("created_at"):
            waited = (datetime.strptime(j["started_at"], "%Y-%m-%dT%H:%M:%SZ")
                      - datetime.strptime(j["created_at"], "%Y-%m-%dT%H:%M:%SZ")).total_seconds()
            eta_err.append(j["first_eta_s"] - waited)
    result = {
        "config": {k: v for k, v in vars(args).items() if k not in ("people", "result")},
        "elapsed_s": round(elapsed, 1),
        "requests": rows,
        "worker_requests": workers.get("requests"),
        "jobs": {"n": len(jobs), "by_status": dict(Counter(j["status"] for j in jobs)),
                 "queue_wait_s": {"p50": pct(waits, 0.5), "p95": pct(waits, 0.95), "max": max(waits, default=None)},
                 "submit_to_done_s": {"p50": pct(total, 0.5), "p95": pct(total, 0.95), "max": max(total, default=None)},
                 "first_estimate_minus_actual_wait_s": {"p05": pct(eta_err, 0.05), "p50": pct(eta_err, 0.5),
                                                        "p95": pct(eta_err, 0.95), "n": len(eta_err)},
                 "errors": Counter(j.get("error") for j in jobs if j["status"] != "succeeded").most_common(5)},
        "evals": {kind: {"n": len(v), "wall_s_p50": pct([e["wall_s"] for e in v], 0.5),
                         "wall_s_p95": pct([e["wall_s"] for e in v], 0.95),
                         "failed_calls": sum(e["failed"] for e in v)}
                  for kind, v in ((k, [e for e in evals if e["kind"] == k]) for k in sorted({e["kind"] for e in evals}))},
        "chat": {"requests": len(chat_done), "mean_per_s": round(len(chat_done) / span, 1) if span else None,
                 "busiest_second": busiest},
        "api_process": {"cpu_pct_mean": round(statistics.fmean(cpu), 1) if cpu else None,
                        "cpu_pct_p95": pct(cpu, 0.95), "cpu_pct_max": max(cpu, default=None),
                        "rss_mb_max": round(max(sampler.rss, default=0), 1), "fds_max": max(sampler.fds, default=None)},
        "api_db_and_loop": {"db": final_state.get("db"), "loop": final_state.get("loop")},
        "claude": (final_state.get("claude") or {}).get("totals"),
        "preload_s": final_state.get("_preload_s"),
        "spread": final_state.get("_spread"),
        "sampler_errors": dict(sampler.errors),
        "shard_exit_codes": final_state.get("_shard_exit_codes"),
        "workers_healthy_at_start": final_state.get("_healthy_at_start"),
        "error_examples": examples[:20],
        "queue_over_time": sampler.queue,
    }
    (out / "results.json").write_text(json.dumps(result, indent=1, default=str))
    print(f"\n== {args.users} users, {args.workers} fake workers, trainer {args.train_s:g} s, {args.calls} calls x "
          f"{args.turns} turns per evaluation, {args.concurrency} at once; {elapsed:.0f} s")
    print(f"{'request type':34s} {'n':>8s} {'p50 ms':>9s} {'p95 ms':>9s} {'max ms':>9s} {'failed':>7s} {'retries':>8s}")
    for r in rows:
        print(f"{r['type']:34s} {r['n']:8d} {r['p50_ms']:9.1f} {r['p95_ms']:9.1f} {r['max_ms']:9.1f} "
              f"{r['failed_after_retries']:7d} {r['retries']:8d}")
    for kind, r in sorted((workers.get("requests") or {}).items()):
        print(f"{'worker ' + kind:34s} {r['n']:8d} {r['p50_ms']:9.1f} {r['p95_ms']:9.1f} {r['max_ms']:9.1f} "
              f"{r['errors']:7d}")
    j = result["jobs"]
    print(f"jobs: {j['n']} {j['by_status']}; queue wait s p50 {j['queue_wait_s']['p50']} p95 {j['queue_wait_s']['p95']} "
          f"max {j['queue_wait_s']['max']}; first estimate minus actual wait s {j['first_estimate_minus_actual_wait_s']}")
    print(f"evaluations: {json.dumps(result['evals'])}")
    print(f"chat: {result['chat']}; API process: {result['api_process']}")
    print(f"API db/loop: {json.dumps(result['api_db_and_loop'])}")
    print(f"where requests went: {json.dumps(result['spread'])}; shared adapters preloaded in {result['preload_s']} s")
    if examples:
        print("error examples:", *examples[:8], sep="\n  ")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--workers", type=int, default=12)
    p.add_argument("--users", type=int, default=150)
    p.add_argument("--train-s", type=float, default=30.0, help="fake trainer run time (real: about 240 s)")
    p.add_argument("--calls", type=int, default=60)
    p.add_argument("--base-calls", type=int, default=None, help="calls of the base evaluation (default --calls; 0: none)")
    p.add_argument("--shared-evals", default="", help="shared adapters everyone evaluates, comma-separated")
    p.add_argument("--shared-calls", type=int, default=30)
    p.add_argument("--wait-preload", action="store_true",
                   help="before attendees start, wait until every worker holds the --shared-evals adapters")
    p.add_argument("--turns", type=int, default=8)
    p.add_argument("--concurrency", type=int, default=8)
    p.add_argument("--claude-calls", type=int, default=10)
    p.add_argument("--jobs", type=int, default=2)
    p.add_argument("--examples", type=int, default=300)
    p.add_argument("--think-s", type=float, default=10.0, help="pause before each training run, at most")
    p.add_argument("--think-ms", type=float, default=2.0, help="the simulator's own time between turns")
    p.add_argument("--start-spread-s", type=float, default=20.0)
    p.add_argument("--viewers", type=int, default=20, help="people with the room view open")
    p.add_argument("--adapter-mb", type=float, default=122.0)
    p.add_argument("--claude-latency-s", type=float, default=1.0)
    p.add_argument("--llm-time-scale", type=float, default=1.0)
    p.add_argument("--mock-servers", type=int, default=6)
    p.add_argument("--shards", type=int, default=6, help="attendee processes")
    p.add_argument("--worker-procs", type=int, default=0, help="fake-worker processes (default: one per 40)")
    p.add_argument("--api-python", default="", help="interpreter for the API (default: this one)")
    p.add_argument("--api-env", nargs="*", default=[], help="extra KEY=VALUE for the API")
    p.add_argument("--out", default="")
    p.add_argument("--data-dir", default="")
    p.add_argument("--keep-data", action="store_true")
    # shard mode (internal)
    p.add_argument("--shard", action="store_true", help=argparse.SUPPRESS)
    p.add_argument("--api", default="", help=argparse.SUPPRESS)
    p.add_argument("--people", default="", help=argparse.SUPPRESS)
    p.add_argument("--result", default="", help=argparse.SUPPRESS)
    args = p.parse_args()
    if args.base_calls is None:
        args.base_calls = args.calls
    if args.shard:
        asyncio.run(shard_main(args))
        return
    if not args.out:
        args.out = tempfile.mkdtemp(prefix=f"lt-{args.workers}-")
    orchestrate(args)


if __name__ == "__main__":
    main()
