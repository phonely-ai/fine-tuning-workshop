"""A minimal GPU worker that speaks the SPEC worker protocol, with a fake trainer. For dev and tests.

The real worker is `workshop_worker`; this one exists so the API can be tested on its own.
It registers, heartbeats, carries out load/unload/cancel commands against a (mock) vLLM,
claims jobs, "trains" for a few seconds while reporting progress, uploads a tiny adapter
archive and loads it into its vLLM.

Run:  python dev/fake_worker.py --api http://127.0.0.1:8090 --token $WORKER_TOKEN \
          --vllm http://127.0.0.1:8001 --id fake-1 [--steps 5 --step-s 0.4]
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
from pathlib import Path
from typing import Any
from urllib.parse import quote

import httpx


def make_adapter_archive(base_model: str, adapter_id: str, rank: int, extra: dict[str, Any] | None = None) -> bytes:
    """A tiny tar.gz shaped like a PEFT adapter directory (``extra`` goes into its config)."""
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
    with tarfile.open(fileobj=buf, mode="w:gz") as tar:
        for name, data in (
            ("adapter_config.json", json.dumps(config).encode()),
            ("adapter_model.safetensors", b"\0" * 64),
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
    ) -> None:
        self.api = httpx.AsyncClient(base_url=api_url.rstrip("/"), headers={"Authorization": f"Bearer {token}"},
                                     timeout=30)
        self.vllm = httpx.AsyncClient(base_url=vllm_url.rstrip("/"), headers={"Authorization": f"Bearer {token}"},
                                      timeout=30)
        self.vllm_url = vllm_url.rstrip("/")
        self.worker_id = worker_id
        self.adapter_dir = adapter_dir
        self.steps = steps
        self.step_s = step_s
        self.heartbeat_s = heartbeat_s
        self.gpu_name = gpu_name
        self.base_model = "base"
        self.job_id: str | None = None
        self.cancelled: set[str] = set()
        self.state = "idle"
        self._stop = asyncio.Event()
        self._registered = asyncio.Event()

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
        await self.api.aclose()
        await self.vllm.aclose()

    async def _sleep(self, seconds: float) -> None:
        with contextlib.suppress(TimeoutError):
            await asyncio.wait_for(self._stop.wait(), timeout=seconds)

    async def _register(self) -> None:
        self._registered.clear()
        body = {"worker_id": self.worker_id, "gpu_name": self.gpu_name, "gpu_mem_gb": 24.0,
                "vllm_url": self.vllm_url, "max_lora_rank": 64}
        while not self._stop.is_set():
            try:
                resp = await self.api.post("/worker/register", json=body)
                if resp.status_code == 200:
                    self.base_model = resp.json().get("base_model", self.base_model)
                    self._registered.set()
                    return
            except httpx.HTTPError:
                pass
            await self._sleep(0.5)

    async def _loaded(self) -> tuple[bool, list[str]]:
        try:
            resp = await self.vllm.get("/v1/models")
            ids = [m["id"] for m in resp.json()["data"] if m.get("parent")]
            return resp.status_code == 200, ids
        except (httpx.HTTPError, ValueError, KeyError):
            return False, []

    async def _heartbeat_loop(self) -> None:
        while not self._stop.is_set():
            healthy, loaded = await self._loaded()
            body = {"worker_id": self.worker_id, "state": self.state, "vllm_healthy": healthy,
                    "loaded_adapters": loaded, "inflight": 0, "gpu_mem_used_gb": 1.0, "job_id": self.job_id}
            try:
                resp = await self.api.post("/worker/heartbeat", json=body)
                if resp.status_code == 404:
                    await self._register()
                    continue
                for cmd in resp.json().get("commands", []):
                    await self._command(cmd)
            except (httpx.HTTPError, ValueError):
                pass
            await self._sleep(self.heartbeat_s)

    async def _command(self, cmd: dict[str, Any]) -> None:
        op = cmd.get("op")
        if op == "cancel_job":
            self.cancelled.add(cmd["job_id"])
        elif op == "load_adapter":
            await self._load_adapter(cmd["adapter"])
        elif op == "unload_adapter":
            await self.vllm.post("/v1/unload_lora_adapter", json={"lora_name": cmd["adapter"]})

    async def _load_adapter(self, adapter_id: str, archive: bytes | None = None) -> None:
        if archive is None:
            resp = await self.api.get(f"/worker/adapters/{quote(adapter_id, safe='')}")
            if resp.status_code != 200:
                return
            archive = resp.content
        target = self.adapter_dir / adapter_id.replace("/", "__")
        target.mkdir(parents=True, exist_ok=True)
        with tarfile.open(fileobj=io.BytesIO(archive), mode="r:gz") as tar:
            tar.extractall(target, filter="data")
        await self.vllm.post("/v1/load_lora_adapter", json={"lora_name": adapter_id, "lora_path": str(target)})

    async def _work_loop(self) -> None:
        while not self._stop.is_set():
            await self._registered.wait()
            try:
                resp = await self.api.post("/worker/jobs/claim", json={"worker_id": self.worker_id})
            except httpx.HTTPError:
                await self._sleep(0.5)
                continue
            if resp.status_code == 404:
                await self._register()
                continue
            if resp.status_code != 200:
                await self._sleep(0.5)
                continue
            await self._train(resp.json()["job"])

    async def _train(self, job: dict[str, Any]) -> None:
        job_id = job["id"]
        ident = {"worker_id": self.worker_id, "attempt": job["attempt"]}  # every report names its attempt
        self.job_id, self.state = job_id, "training"
        try:
            data = await self.api.get(f"/worker/files/{quote(job['file_id'], safe='')}")
            examples = [ln for ln in data.text.splitlines() if ln.strip()]
            extra: dict[str, Any] = {}
            start = job["recipe"].get("init_adapter")
            if start:  # continued training: the starting adapter must be downloadable, as for the real worker
                resp = await self.api.get(f"/worker/adapters/{quote(start, safe='')}")
                if resp.status_code != 200:
                    await self.api.post(f"/worker/jobs/{job_id}/fail", json={
                        **ident, "error": f"could not download the starting adapter {start}", "log_tail": []})
                    return
                extra["init_adapter"] = start
                profile = _learned(examples, resp.content, start)
                if profile is not None:
                    extra["mock_profile"] = profile
            max_steps = int(job["recipe"].get("max_steps") or 0)
            total = min(self.steps, max_steps) if max_steps else self.steps
            for step in range(1, total + 1):
                await self._sleep(self.step_s)
                if self._stop.is_set():
                    return
                loss = round(2.0 / step, 4)
                resp = await self.api.post(
                    f"/worker/jobs/{job_id}/progress",
                    json={**ident, "step": step, "total_steps": total, "loss": loss, "epoch": step / total,
                          "log_lines": [f"step {step}/{total} loss {loss} ({len(examples)} examples)"]},
                )
                if job_id in self.cancelled or resp.status_code != 200 or resp.json().get("cancel"):
                    return
            archive = make_adapter_archive(job.get("base_model", self.base_model), job["adapter_id"],
                                           int(job["recipe"]["lora_rank"]), extra)
            resp = await self.api.post(
                f"/worker/jobs/{job_id}/complete",
                files={"adapter": ("adapter.tar.gz", archive, "application/gzip")},
                data={**{k: str(v) for k, v in ident.items()},
                      "metrics": json.dumps({"final_loss": round(2.0 / total, 4), "examples": len(examples)})},
            )
            if resp.status_code == 200:
                await self._load_adapter(job["adapter_id"], archive)
        except httpx.HTTPError as exc:
            with contextlib.suppress(httpx.HTTPError):
                await self.api.post(f"/worker/jobs/{job_id}/fail",
                                    json={**ident, "error": f"fake trainer: {exc}", "log_tail": []})
        finally:
            self.job_id, self.state = None, "idle"


def main() -> None:
    """Parse arguments and run one fake worker until SIGINT/SIGTERM."""
    parser = argparse.ArgumentParser(description="Fake GPU worker for dev mode and tests.")
    parser.add_argument("--api", default=os.environ.get("API_URL", "http://127.0.0.1:8090"))
    parser.add_argument("--token", default=os.environ.get("WORKER_TOKEN", ""))
    parser.add_argument("--vllm", default=os.environ.get("VLLM_URL", "http://127.0.0.1:8001"))
    parser.add_argument("--id", default=os.environ.get("WORKER_ID", socket.gethostname()))
    parser.add_argument("--adapter-dir", default=os.environ.get("ADAPTER_DIR", ""))
    parser.add_argument("--steps", type=int, default=5)
    parser.add_argument("--step-s", type=float, default=0.4)
    parser.add_argument("--heartbeat-s", type=float, default=1.0)
    args = parser.parse_args()
    adapter_dir = Path(args.adapter_dir or tempfile.mkdtemp(prefix="fake-worker-"))
    worker = FakeWorker(args.api, args.token, args.vllm, args.id, adapter_dir, args.steps, args.step_s,
                        args.heartbeat_s)

    async def _main() -> None:
        loop = asyncio.get_running_loop()
        for sig in (signal.SIGINT, signal.SIGTERM):
            loop.add_signal_handler(sig, worker.stop)
        await worker.run()

    asyncio.run(_main())


if __name__ == "__main__":
    main()
