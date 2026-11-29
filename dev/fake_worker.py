"""A minimal GPU worker that speaks the SPEC worker protocol, with a fake trainer. For dev and tests.

The real worker is `workshop_worker`; this one exists so the API can be tested on its own.
It registers, heartbeats, carries out load/unload/cancel commands against a (mock) vLLM,
claims jobs, "trains" for a few seconds while reporting progress, uploads a tiny adapter
archive and loads it into its vLLM.

Run:  python dev/fake_worker.py --api http://127.0.0.1:8090 --token $WORKER_TOKEN \
          --vllm http://127.0.0.1:8001 --id fake-1 [--steps 5 --step-s 0.4]

Load tests: ``--count N`` runs N workers in this one process (ids ``<id>-001`` ...), each with its own
stand-in GPU on the mock vLLM (``<vllm>/w/<worker id>``; ``--vllm`` may list several mock servers,
comma-separated, used in turn). ``--adapter-mb`` makes every uploaded archive that big (a real rank-16
adapter of the 4B model is about 122 MB), and downloads are streamed and discarded instead of
unpacked, so a hundred workers fit in one small process. ``--stats FILE`` writes how long each kind
of request to the API took when the process stops.
"""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import io
import json
import os
import signal
import socket
import tarfile
import tempfile
import time
from collections import defaultdict
from pathlib import Path
from typing import Any
from urllib.parse import quote

import httpx


def make_adapter_archive(base_model: str, adapter_id: str, rank: int, extra: dict[str, Any] | None = None,
                         weights: bytes = b"\0" * 64) -> bytes:
    """A tar.gz shaped like a PEFT adapter directory (``extra`` goes into its config)."""
    config = {
        "base_model_name_or_path": base_model,
        "peft_type": "LORA",
        "r": rank,
        "lora_alpha": 2 * rank,
        "target_modules": "all-linear",
        "fake": True,
        "adapter_id": adapter_id,
        **(extra or {}),
    }
    buf = io.BytesIO()
    # Stored, not compressed, when the weights are big random bytes (compressing them would only burn CPU).
    with tarfile.open(fileobj=buf, mode="w:gz", compresslevel=0 if len(weights) > 1 << 20 else 9) as tar:
        for name, data in (
            ("adapter_config.json", json.dumps(config).encode()),
            ("adapter_model.safetensors", weights),
        ):
            info = tarfile.TarInfo(name)
            info.size = len(data)
            tar.addfile(info, io.BytesIO(data))
    return buf.getvalue()


def _learned(lines: list[str], start_archive: bytes, start: str) -> dict | None:
    """What the scripted stand-in model learns from these examples (bankdesk.mock_policy), as the mock
    trainer records it; None when the workshop task is not installed."""
    try:
        from bankdesk import mock_policy

        with tarfile.open(fileobj=io.BytesIO(start_archive), mode="r:gz") as tar:
            member = next(m for m in tar.getmembers() if m.name.endswith("adapter_config.json"))
            config = json.loads(tar.extractfile(member).read())  # type: ignore[union-attr]
        rows = [json.loads(line) for line in lines]
        return mock_policy.learned_profile(rows, start=config.get("mock_profile"), start_id=start)
    except Exception:  # noqa: BLE001 - a dev-only nicety
        return None


class Timings:
    """Seconds per kind of API request, for a load test's report."""

    def __init__(self) -> None:
        self.samples: dict[str, list[float]] = defaultdict(list)
        self.errors: dict[str, int] = defaultdict(int)

    def add(self, kind: str, seconds: float, ok: bool = True) -> None:
        self.samples[kind].append(seconds)
        if not ok:
            self.errors[kind] += 1

    def dump(self) -> dict[str, Any]:
        out: dict[str, Any] = {}
        for kind, values in sorted(self.samples.items()):
            v = sorted(values)
            out[kind] = {"n": len(v), "p50_ms": round(v[len(v) // 2] * 1000, 1),
                         "p95_ms": round(v[min(len(v) - 1, int(0.95 * len(v)))] * 1000, 1),
                         "max_ms": round(v[-1] * 1000, 1), "errors": self.errors.get(kind, 0)}
        return out


class FakeWorker:
    """One fake worker. `await run()` until `stop()`."""

    def __init__(
        self,
        api_url: str,
        token: str,
        vllm_url: str,
        worker_id: str,
        adapter_dir: Path,
        steps: int = 5,
        step_s: float = 0.4,
        heartbeat_s: float = 1.0,
        gpu_name: str = "FakeGPU-24GB",
        claim_idle_s: float = 0.5,
        big_archive: bytes | None = None,
        timings: Timings | None = None,
        api: httpx.AsyncClient | None = None,
        vllm: httpx.AsyncClient | None = None,
    ) -> None:
        headers = {"Authorization": f"Bearer {token}"}
        self._own_clients = api is None
        self.api = api or httpx.AsyncClient(base_url=api_url.rstrip("/"), headers=headers, timeout=30)
        self.vllm = vllm or httpx.AsyncClient(headers=headers, timeout=30)
        self.vllm_url = vllm_url.rstrip("/")
        self.worker_id = worker_id
        self.adapter_dir = adapter_dir
        self.steps = steps
        self.step_s = step_s
        self.heartbeat_s = heartbeat_s
        self.gpu_name = gpu_name
        self.claim_idle_s = claim_idle_s
        # Load tests: one big archive (built once per process) is uploaded for every run, and downloads
        # are streamed and discarded instead of unpacked.
        self.big_archive = big_archive
        self.timings = timings or Timings()
        self.base_model = "base"
        self.job_id: str | None = None
        self.cancelled: set[str] = set()
        self.state = "idle"
        self.jobs_done = 0
        self._stop = asyncio.Event()
        self._registered = asyncio.Event()
        self._tasks: set[asyncio.Task[None]] = set()  # adapter loads in the background (strong references)
        self._loading: set[str] = set()  # adapters being loaded now

    def stop(self) -> None:
        self._stop.set()

    async def run(self) -> None:
        """Register, then heartbeat and work until stopped."""
        await self._register()
        tasks = [asyncio.create_task(self._heartbeat_loop()), asyncio.create_task(self._work_loop())]
        await self._stop.wait()
        for t in tasks:
            t.cancel()
        for t in tasks:
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await t
        if self._own_clients:
            await self.api.aclose()
            await self.vllm.aclose()

    async def _sleep(self, seconds: float) -> None:
        with contextlib.suppress(TimeoutError):
            await asyncio.wait_for(self._stop.wait(), timeout=seconds)

    async def _timed(self, kind: str, method: str, url: str, **kwargs: Any) -> httpx.Response:
        started = time.perf_counter()
        ok = False
        try:
            resp = await self.api.request(method, url, **kwargs)
            ok = resp.status_code < 500
            return resp
        finally:
            self.timings.add(kind, time.perf_counter() - started, ok)

    async def _register(self) -> None:
        self._registered.clear()
        body = {"worker_id": self.worker_id, "gpu_name": self.gpu_name, "gpu_mem_gb": 24.0,
                "vllm_url": self.vllm_url, "max_lora_rank": 64}
        while not self._stop.is_set():
            try:
                resp = await self._timed("register", "POST", "/worker/register", json=body)
                if resp.status_code == 200:
                    self.base_model = resp.json().get("base_model", self.base_model)
                    self._registered.set()
                    return
            except httpx.HTTPError:
                pass
            await self._sleep(0.5)

    async def _loaded(self) -> tuple[bool, list[str]]:
        try:
            resp = await self.vllm.get(f"{self.vllm_url}/v1/models")
            ids = [m["id"] for m in resp.json()["data"] if m.get("parent")]
            return resp.status_code == 200, ids
        except (httpx.HTTPError, ValueError, KeyError):
            return False, []

    async def _heartbeat_loop(self) -> None:
        while not self._stop.is_set():
            started = time.monotonic()
            healthy, loaded = await self._loaded()
            body = {"worker_id": self.worker_id, "state": self.state, "vllm_healthy": healthy,
                    "loaded_adapters": loaded, "inflight": 0, "gpu_mem_used_gb": 1.0, "job_id": self.job_id}
            try:
                resp = await self._timed("heartbeat", "POST", "/worker/heartbeat", json=body)
                if resp.status_code == 404:
                    await self._register()
                    continue
                for cmd in resp.json().get("commands", []):
                    await self._command(cmd)
            except (httpx.HTTPError, ValueError):
                pass
            await self._sleep(self.heartbeat_s - (time.monotonic() - started))

    async def _command(self, cmd: dict[str, Any]) -> None:
        op = cmd.get("op")
        if op == "cancel_job":
            self.cancelled.add(cmd["job_id"])
        elif op == "load_adapter":  # in the background, like the real agent: heartbeats go on meanwhile
            if cmd["adapter"] in self._loading:  # the API repeats a load not reported yet; one is enough
                return
            self._loading.add(cmd["adapter"])
            task = asyncio.create_task(self._load_adapter(cmd["adapter"]))
            self._tasks.add(task)
            task.add_done_callback(lambda t, a=cmd["adapter"]: (self._tasks.discard(t), self._loading.discard(a)))
        elif op == "unload_adapter":
            await self.vllm.post(f"{self.vllm_url}/v1/unload_lora_adapter", json={"lora_name": cmd["adapter"]})

    async def _download(self, kind: str, url: str) -> bytes | None:
        """GET an archive from the API: kept in memory (tiny archives) or streamed and discarded (big ones)."""
        started = time.perf_counter()
        ok = False
        try:
            if self.big_archive is None:
                resp = await self.api.get(url)
                ok = resp.status_code == 200
                return resp.content if ok else None
            async with self.api.stream("GET", url) as resp:
                if resp.status_code != 200:
                    return None
                async for _ in resp.aiter_bytes(1 << 20):
                    pass
                ok = True
                return b""
        finally:
            self.timings.add(kind, time.perf_counter() - started, ok)

    async def _load_adapter(self, adapter_id: str, archive: bytes | None = None) -> None:
        target = self.adapter_dir / adapter_id.replace("/", "__")
        try:
            if archive is None:
                archive = await self._download("adapter_download", f"/worker/adapters/{quote(adapter_id, safe='')}")
                if archive is None:
                    return
            target.mkdir(parents=True, exist_ok=True)
            if self.big_archive is None:
                with tarfile.open(fileobj=io.BytesIO(archive), mode="r:gz") as tar:
                    tar.extractall(target, filter="data")
            elif not (target / "adapter_config.json").exists():
                (target / "adapter_config.json").write_text(json.dumps({"r": 16, "fake": True}))
            await self.vllm.post(f"{self.vllm_url}/v1/load_lora_adapter",
                                 json={"lora_name": adapter_id, "lora_path": str(target)})
        except (httpx.HTTPError, OSError, tarfile.TarError):
            pass

    async def _work_loop(self) -> None:
        while not self._stop.is_set():
            await self._registered.wait()
            try:
                resp = await self._timed("claim", "POST", "/worker/jobs/claim", json={"worker_id": self.worker_id})
            except httpx.HTTPError:
                await self._sleep(self.claim_idle_s)
                continue
            if resp.status_code == 404:
                await self._register()
                continue
            if resp.status_code != 200:
                await self._sleep(self.claim_idle_s)
                continue
            await self._train(resp.json()["job"])

    async def _train(self, job: dict[str, Any]) -> None:
        job_id = job["id"]
        ident = {"worker_id": self.worker_id, "attempt": job["attempt"]}  # every report names its attempt
        self.job_id, self.state = job_id, "training"
        try:
            data = await self._timed("file_download", "GET", f"/worker/files/{quote(job['file_id'], safe='')}")
            examples = [ln for ln in data.text.splitlines() if ln.strip()]
            extra: dict[str, Any] = {}
            start = job["recipe"].get("init_adapter")
            if start:  # continued training: the starting adapter must be downloadable, as for the real worker
                start_archive = await self._download("start_download", f"/worker/adapters/{quote(start, safe='')}")
                if start_archive is None:
                    await self.api.post(f"/worker/jobs/{job_id}/fail", json={
                        **ident, "error": f"could not download the starting adapter {start}", "log_tail": []})
                    return
                extra["init_adapter"] = start
                if self.big_archive is None:
                    profile = _learned(examples, start_archive, start)
                    if profile is not None:
                        extra["mock_profile"] = profile
            max_steps = int(job["recipe"].get("max_steps") or 0)
            total = min(self.steps, max_steps) if max_steps else self.steps
            for step in range(1, total + 1):
                await self._sleep(self.step_s)
                if self._stop.is_set():
                    return
                loss = round(2.0 / step, 4)
                resp = await self._timed(
                    "progress", "POST", f"/worker/jobs/{job_id}/progress",
                    json={**ident, "step": step, "total_steps": total, "loss": loss, "epoch": step / total,
                          "log_lines": [f"step {step}/{total} loss {loss} ({len(examples)} examples)"]},
                )
                if job_id in self.cancelled or resp.status_code != 200 or resp.json().get("cancel"):
                    return
            archive = self.big_archive or make_adapter_archive(job.get("base_model", self.base_model),
                                                               job["adapter_id"], int(job["recipe"]["lora_rank"]),
                                                               extra)
            resp = await self._timed(
                "complete", "POST", f"/worker/jobs/{job_id}/complete",
                files={"adapter": ("adapter.tar.gz", archive, "application/gzip")},
                data={**{k: str(v) for k, v in ident.items()},
                      "metrics": json.dumps({"final_loss": round(2.0 / total, 4), "examples": len(examples)})},
                timeout=600,
            )
            if resp.status_code == 200:
                self.jobs_done += 1
                await self._load_adapter(job["adapter_id"], archive if self.big_archive is None else b"")
        except httpx.HTTPError as exc:
            with contextlib.suppress(httpx.HTTPError):
                await self.api.post(f"/worker/jobs/{job_id}/fail",
                                    json={**ident, "error": f"fake trainer: {exc}", "log_tail": []})
        finally:
            self.job_id, self.state = None, "idle"


def main() -> None:
    """Parse arguments and run one fake worker (or --count of them) until SIGINT/SIGTERM."""
    parser = argparse.ArgumentParser(description="Fake GPU worker(s) for dev mode, tests and load tests.")
    parser.add_argument("--api", default=os.environ.get("API_URL", "http://127.0.0.1:8090"))
    parser.add_argument("--token", default=os.environ.get("WORKER_TOKEN", ""))
    parser.add_argument("--vllm", default=os.environ.get("VLLM_URL", "http://127.0.0.1:8001"),
                        help="the mock vLLM URL; with --count, a comma-separated list used in turn")
    parser.add_argument("--id", default=os.environ.get("WORKER_ID", socket.gethostname()))
    parser.add_argument("--adapter-dir", default=os.environ.get("ADAPTER_DIR", ""))
    parser.add_argument("--steps", type=int, default=5)
    parser.add_argument("--step-s", type=float, default=0.4)
    parser.add_argument("--heartbeat-s", type=float, default=1.0)
    parser.add_argument("--claim-idle-s", type=float, default=0.5, help="wait after an empty claim (real worker: 2)")
    parser.add_argument("--count", type=int, default=None,
                        help="workers in this process, each at <vllm>/w/<id>-NNN (load tests)")
    parser.add_argument("--adapter-mb", type=float, default=0.0, help="size of every uploaded archive (load tests)")
    parser.add_argument("--stats", default="", help="write request timings (JSON) here when stopping")
    args = parser.parse_args()
    adapter_dir = Path(args.adapter_dir or tempfile.mkdtemp(prefix="fake-worker-"))
    big = None
    if args.adapter_mb > 0:  # random bytes do not compress, like real fp32 LoRA weights
        big = make_adapter_archive("base", "fake/adapter", 16, weights=os.urandom(int(args.adapter_mb * 1024 * 1024)))
    timings = Timings()

    async def _main() -> None:
        loop = asyncio.get_running_loop()
        if args.count is None:
            workers = [FakeWorker(args.api, args.token, args.vllm.split(",")[0], args.id, adapter_dir, args.steps,
                                  args.step_s, args.heartbeat_s, claim_idle_s=args.claim_idle_s, big_archive=big,
                                  timings=timings)]
        else:
            headers = {"Authorization": f"Bearer {args.token}"}
            limits = httpx.Limits(max_connections=None, max_keepalive_connections=None)
            # Several API clients: one httpx pool for hundreds of workers would measure httpx, not the API.
            # The real worker's timeouts: archive downloads may wait their turn at the API (ARCHIVE_SENDS).
            api_clients = [httpx.AsyncClient(base_url=args.api.rstrip("/"), headers=headers,
                                             timeout=httpx.Timeout(300.0, connect=5.0), limits=limits)
                           for _ in range(max(1, args.count // 5))]
            vllm_client = httpx.AsyncClient(headers=headers, timeout=60, limits=limits)
            servers = [u.strip().rstrip("/") for u in args.vllm.split(",") if u.strip()]
            workers = []
            for i in range(args.count):
                wid = f"{args.id}-{i + 1:03d}"
                workers.append(FakeWorker(args.api, args.token, f"{servers[i % len(servers)]}/w/{wid}", wid,
                                          adapter_dir / wid, args.steps, args.step_s, args.heartbeat_s,
                                          claim_idle_s=args.claim_idle_s, big_archive=big, timings=timings,
                                          api=api_clients[i % len(api_clients)], vllm=vllm_client))
        for sig in (signal.SIGINT, signal.SIGTERM):
            loop.add_signal_handler(sig, lambda: [w.stop() for w in workers])
        await asyncio.gather(*(w.run() for w in workers))
        if args.stats:
            Path(args.stats).write_text(json.dumps({"requests": timings.dump(),
                                                    "jobs_done": sum(w.jobs_done for w in workers)}, indent=1))

    asyncio.run(_main())


if __name__ == "__main__":
    main()
