"""`workshop-worker`: the agent that runs on every GPU machine (SPEC.md, "Worker").

It registers with the coordinator API, heartbeats every 2 s (state, vLLM health, loaded
adapters, in-flight requests, GPU memory), carries out the commands the API sends back
(load_adapter, unload_adapter, cancel_job), and while it has a free training slot claims a
training job, runs the trainer in a subprocess (so all GPU memory is returned after every job),
streams its progress, loads the new adapter into the local vLLM, checks that it answers, then
uploads it. A job whose recipe names `init_adapter` continues training that adapter: the agent downloads its archive from the API, unpacks
it safely into the job's work folder and passes it to the trainer (`--init-adapter`).

Three loops run side by side: heartbeat, work (claim and start training runs) and commands
(adapter loads, one at a time). Each training run is its own task; MAX_CONCURRENT_JOBS (default
1) runs share the GPU, and a second one starts only when enough GPU memory is free. Any API error is retried with exponential backoff; a 401/404 "unknown worker"
makes the agent register again, so it survives API restarts. The list of loaded adapters is
read from vLLM on every heartbeat, so a vLLM restart shows up as "nothing loaded" and the API
asks again for what it needs.
"""

from __future__ import annotations

import asyncio
import contextlib
import hashlib
import json
import os
import random
import shutil
import signal
import sys
import time
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import httpx

from . import logs
from .adapters import (
    WEIGHT_FILES,
    AdapterError,
    AdapterStore,
    find_adapter_root,
    make_tarball,
    safe_extract,
    validate_adapter,
)
from .api import ApiClient, ApiError, JobGone, StaleAttempt, UnknownWorker
from .config import WorkerConfig
from .gpu import GpuInfo, gpu_info
from .vllm import VllmClient, VllmError

LOG_TAIL_LINES = 50
MAX_LINE_CHARS = 500
LOAD_RETRY_AFTER_S = 10.0
VLLM_WAIT_BEFORE_VERIFY_S = 60.0


class Backoff:
    """Exponential backoff with jitter: initial, 2x, 4x ... up to `maximum` seconds."""

    def __init__(self, initial: float = 1.0, maximum: float = 30.0):
        self.initial = initial
        self.maximum = maximum
        self.failures = 0

    def next(self) -> float:
        """The delay before the next attempt (grows with every call until reset)."""
        delay = min(self.maximum, self.initial * (2**self.failures))
        self.failures += 1
        return delay * random.uniform(0.8, 1.0)

    def reset(self) -> None:
        """Back to the initial delay after a success."""
        self.failures = 0


@dataclass
class RunningJob:
    """A training job in progress on this worker."""

    job: dict[str, Any]
    id: str
    adapter_id: str
    attempt: int | None = None
    progress: dict[str, Any] = field(
        default_factory=lambda: {"step": 0, "total_steps": 0, "loss": None, "epoch": 0}
    )
    dirty: bool = True
    new_lines: list[str] = field(default_factory=list)
    tail: deque = field(default_factory=lambda: deque(maxlen=LOG_TAIL_LINES))
    cancel_event: asyncio.Event = field(default_factory=asyncio.Event)
    cancel_reason: str = ""
    result: dict[str, Any] | None = None
    error: str = ""
    proc: asyncio.subprocess.Process | None = None
    stale: bool = False  # the API said another attempt owns this job now
    installed: bool = False  # this attempt's adapter is in the local store (and maybe vLLM)
    started: float = field(default_factory=time.monotonic)
    # True once the trainer reported its first training step: its GPU memory use has grown to
    # about its peak, so free memory measured from then on is what another run can have.
    settled: bool = False

    def add_line(self, line: str) -> None:
        """Keep a line for the log tail and the next progress post."""
        line = line[:MAX_LINE_CHARS]
        self.tail.append(line)
        self.new_lines.append(line)
        if len(self.new_lines) > LOG_TAIL_LINES:
            del self.new_lines[: len(self.new_lines) - LOG_TAIL_LINES]
        self.dirty = True

    def request_cancel(self, reason: str) -> None:
        """Ask the job to stop (the work loop kills the trainer)."""
        if not self.cancel_event.is_set():
            self.cancel_reason = reason
            self.cancel_event.set()


def parse_event(line: str) -> dict[str, Any] | None:
    """A trainer JSON event line ({"event": ...}), or None for any other output."""
    if not line.startswith("{"):
        return None
    try:
        ev = json.loads(line)
    except ValueError:
        return None
    return ev if isinstance(ev, dict) and isinstance(ev.get("event"), str) else None


async def kill_process_group(proc: asyncio.subprocess.Process, grace_s: float = 10.0) -> None:
    """SIGTERM the trainer's whole process group, then SIGKILL if it is still there after `grace_s`."""
    if proc.returncode is not None:
        return
    for sig, wait in ((signal.SIGTERM, grace_s), (signal.SIGKILL, 10.0)):
        try:
            os.killpg(proc.pid, sig)
        except ProcessLookupError:
            return
        except PermissionError:
            proc.send_signal(sig)
        try:
            await asyncio.wait_for(proc.wait(), timeout=wait)
            return
        except TimeoutError:
            continue


class Agent:
    """The worker agent. `run()` until `stop()`."""

    def __init__(
        self,
        cfg: WorkerConfig,
        api_transport: httpx.AsyncBaseTransport | None = None,
        vllm_transport: httpx.AsyncBaseTransport | None = None,
        gpu_probe: Callable[[], GpuInfo | None] = gpu_info,
    ):
        self.cfg = cfg
        self.api = ApiClient(cfg.api_url, cfg.worker_token, transport=api_transport)
        self.vllm = VllmClient(cfg.vllm_url, cfg.worker_token, transport=vllm_transport)
        self.gpu_probe = gpu_probe
        self.store = AdapterStore(cfg.adapter_dir, cfg.max_adapters_on_disk)
        self.heartbeat_s = cfg.heartbeat_s
        self.registered = asyncio.Event()
        self._register_lock = asyncio.Lock()
        self._stop = asyncio.Event()
        # Training runs in progress, by job id (at most cfg.max_concurrent_jobs), in claim order.
        self.running: dict[str, RunningJob] = {}
        self._job_tasks: set[asyncio.Task] = set()
        self._slot_changed = asyncio.Event()  # set when a run ends or settles: maybe claim again
        self._install_lock = asyncio.Lock()  # one finished run at a time installs into the store
        self.vllm_healthy = False
        self.status_known = False
        self.loaded: list[str] = []
        self.loading: set[str] = set()
        self.commands: asyncio.Queue[tuple[str, str]] = asyncio.Queue()
        self.pending: set[tuple[str, str]] = set()
        self.load_failures: dict[str, float] = {}
        self.gpu: GpuInfo | None = None
        self.inflight = 0
        self.registrations = 0

    # ------------------------------------------------------------------ lifecycle

    @property
    def current(self) -> RunningJob | None:
        """The oldest training run in progress, or None when no run is in progress."""
        return next(iter(self.running.values()), None)

    def stop(self) -> None:
        """Ask every loop to finish (a running trainer is killed; the API requeues its job)."""
        self._stop.set()

    async def run(self) -> None:
        """Register, then heartbeat, work and carry out commands until stop()."""
        self.cfg.adapter_dir.mkdir(parents=True, exist_ok=True)
        self.cfg.work_dir.mkdir(parents=True, exist_ok=True)
        logs.info(
            "worker starting",
            worker_id=self.cfg.worker_id,
            api_url=self.cfg.api_url,
            vllm_url=self.cfg.vllm_url,
            trainer=self.cfg.trainer,
            adapters_on_disk=len(self.store.entries),
            max_concurrent_jobs=self.cfg.max_concurrent_jobs,
            chat_template_kwargs=self.cfg.chat_template_kwargs,
        )
        tasks = [
            asyncio.create_task(self._heartbeat_loop(), name="heartbeat"),
            asyncio.create_task(self._work_loop(), name="work"),
            asyncio.create_task(self._command_loop(), name="commands"),
        ]
        try:
            await self._stop.wait()
        finally:
            for t in tasks:
                t.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)
            jobs = list(self._job_tasks)
            for t in jobs:
                t.cancel()
            await asyncio.gather(*jobs, return_exceptions=True)
            for rj in list(self.running.values()):
                if rj.proc:
                    await kill_process_group(rj.proc, grace_s=5.0)
            await self.api.aclose()
            await self.vllm.aclose()
            logs.info("worker stopped", worker_id=self.cfg.worker_id)

    async def _sleep(self, seconds: float) -> None:
        """Sleep, but wake up at once when stop() is called."""
        with contextlib.suppress(TimeoutError):
            await asyncio.wait_for(self._stop.wait(), timeout=max(seconds, 0.0))

    # ------------------------------------------------------------------ registration

    async def ensure_registered(self) -> None:
        """Register with the API, retrying with backoff until it works (or stop())."""
        async with self._register_lock:
            backoff = Backoff(self.cfg.backoff_initial_s, self.cfg.backoff_max_s)
            while not self.registered.is_set() and not self._stop.is_set():
                self.gpu = await asyncio.to_thread(self.gpu_probe)
                vllm_url = await asyncio.to_thread(self.cfg.public_vllm_url)  # may resolve a hostname
                body = {
                    "worker_id": self.cfg.worker_id,
                    "gpu_name": self.gpu.name if self.gpu else "none",
                    "gpu_mem_gb": self.gpu.total_gb if self.gpu else 0.0,
                    "vllm_url": vllm_url,
                    "max_lora_rank": self.cfg.max_lora_rank,
                    "max_jobs": self.cfg.max_concurrent_jobs,
                }
                try:
                    resp = await self.api.register(body)
                except ApiError as e:
                    delay = backoff.next()
                    logs.warning("register failed; retrying", error=str(e), retry_in_s=round(delay, 1))
                    await self._sleep(delay)
                    continue
                self.heartbeat_s = float(resp.get("heartbeat_s") or self.cfg.heartbeat_s)
                base = resp.get("base_model")
                if base and base != self.cfg.base_model:
                    logs.error(
                        "API base model differs from this worker's", api=base, worker=self.cfg.base_model
                    )
                self.registrations += 1
                self.registered.set()
                logs.info(
                    "registered", **body, heartbeat_s=self.heartbeat_s, registrations=self.registrations
                )

    def _lost_registration(self, err: ApiError) -> None:
        if self.registered.is_set():
            logs.warning("API does not know this worker; registering again", error=str(err))
            self.registered.clear()

    # ------------------------------------------------------------------ heartbeat

    def state(self) -> str:
        """idle, training or loading (training wins when both happen)."""
        if self.running:
            return "training"
        if self.loading:
            return "loading"
        return "idle"

    async def collect_status(self) -> None:
        """Refresh vLLM health, loaded adapters, in-flight count and GPU memory."""
        healthy, loaded, load, gpu = await asyncio.gather(
            self.vllm.healthy(),
            self.vllm.loaded_adapters(),
            self.vllm.load(),
            asyncio.to_thread(self.gpu_probe),
        )
        self.vllm_healthy = healthy
        self.loaded = loaded if (healthy and loaded is not None) else []
        self.inflight = load.inflight if healthy else 0
        self.gpu = gpu
        for name in load.active_adapters:
            self.store.touch(name)
        self.status_known = True

    def heartbeat_body(self) -> dict[str, Any]:
        """The heartbeat payload (SPEC.md). `job_id` is the oldest run, `job_ids` all of them."""
        return {
            "worker_id": self.cfg.worker_id,
            "state": self.state(),
            "vllm_healthy": self.vllm_healthy,
            "loaded_adapters": list(self.loaded),
            "inflight": self.inflight,
            "gpu_mem_used_gb": self.gpu.used_gb if self.gpu else None,
            "job_id": self.current.id if self.current else None,
            "job_ids": list(self.running),
        }

    async def _heartbeat_loop(self) -> None:
        backoff = Backoff(self.cfg.backoff_initial_s, min(self.cfg.backoff_max_s, 15.0))
        while not self._stop.is_set():
            if not self.registered.is_set():
                await self.ensure_registered()
                continue
            started = time.monotonic()
            try:
                await self.collect_status()
                commands = await self.api.heartbeat(self.heartbeat_body())
            except UnknownWorker as e:
                self._lost_registration(e)
                continue
            except Exception as e:  # noqa: BLE001 - API errors and surprises alike: back off, keep going
                delay = backoff.next()
                logs.warning("heartbeat failed", error=f"{type(e).__name__}: {e}", retry_in_s=round(delay, 1))
                await self._sleep(delay)
                continue
            backoff.reset()
            for cmd in commands:
                self.dispatch(cmd)
            await self._sleep(self.heartbeat_s - (time.monotonic() - started))

    # ------------------------------------------------------------------ commands

    def dispatch(self, cmd: dict[str, Any]) -> None:
        """Act on one heartbeat command: cancel at once, queue adapter loads/unloads."""
        op = cmd.get("op")
        if op == "cancel_job":
            rj = self.running.get(str(cmd.get("job_id")))
            if rj is not None:
                logs.info("cancel requested by API", job_id=rj.id)
                rj.request_cancel("cancelled")
            return
        if op not in ("load_adapter", "unload_adapter"):
            logs.warning("unknown command ignored", command=cmd)
            return
        adapter = cmd.get("adapter")
        if not isinstance(adapter, str) or not adapter:
            logs.warning("command without adapter ignored", command=cmd)
            return
        if op == "load_adapter":
            if adapter in self.loaded:
                return
            if time.monotonic() - self.load_failures.get(adapter, -1e9) < LOAD_RETRY_AFTER_S:
                return
        key = (op, adapter)
        if key in self.pending:
            return
        self.pending.add(key)
        self.commands.put_nowait(key)

    async def _command_loop(self) -> None:
        while not self._stop.is_set():
            op, adapter = await self.commands.get()
            try:
                if op == "load_adapter":
                    await self.load_from_api(adapter)
                else:
                    await self.unload(adapter)
            except Exception as e:  # noqa: BLE001 - one bad command must not stop the loop
                logs.error("command failed", op=op, adapter=adapter, error=f"{type(e).__name__}: {e}")
            finally:
                self.pending.discard((op, adapter))

    async def load_from_api(self, adapter: str) -> bool:
        """Download an adapter from the API, unpack it and load it into vLLM."""
        self.loading.add(adapter)
        started = time.monotonic()
        try:
            archive = await self.api.get_adapter(adapter)
            path, previous = await asyncio.to_thread(
                self.store.install_archive, adapter, archive, self.cfg.base_model, self.cfg.max_lora_rank
            )
            await self.activate(adapter, path, previous)
        except (ApiError, AdapterError, VllmError) as e:
            self.load_failures[adapter] = time.monotonic()
            logs.error("adapter load failed", adapter=adapter, error=str(e))
            return False
        finally:
            self.loading.discard(adapter)
        logs.info(
            "adapter loaded",
            adapter=adapter,
            path=str(path),
            bytes=len(archive),
            seconds=round(time.monotonic() - started, 2),
        )
        return True

    async def activate(self, adapter: str, path: Path, previous: Path | None) -> None:
        """Point vLLM at a newly installed adapter directory, then tidy old versions and the LRU."""
        try:
            await self.vllm.load_adapter(adapter, str(path), inplace=adapter in self.loaded)
        except VllmError:
            if adapter not in self.loaded:
                self.store.discard(previous)
            raise
        self.load_failures.pop(adapter, None)
        if adapter not in self.loaded:
            self.loaded = sorted([*self.loaded, adapter])
        self.store.discard(previous)
        self.store.touch(adapter)
        await self.evict(keep={adapter})

    async def evict(self, keep: set[str]) -> None:
        """Delete least recently used adapters beyond the disk limit (unloading them from vLLM first)."""
        keep = keep | {rj.adapter_id for rj in self.running.values()}
        for adapter in self.store.eviction_candidates(keep):
            if adapter in self.loaded or self.vllm_healthy:
                try:
                    await self.vllm.unload_adapter(adapter)
                except VllmError as e:
                    logs.warning(
                        "could not unload adapter for eviction; keeping it", adapter=adapter, error=str(e)
                    )
                    continue
            self.store.remove(adapter)
            self.loaded = [a for a in self.loaded if a != adapter]
            logs.info("adapter evicted (least recently used)", adapter=adapter)

    async def unload(self, adapter: str) -> None:
        """Unload from vLLM and delete from disk (the API asked)."""
        try:
            await self.vllm.unload_adapter(adapter)
        except VllmError as e:
            if self.vllm_healthy:
                logs.error("adapter unload failed", adapter=adapter, error=str(e))
                return
        self.loaded = [a for a in self.loaded if a != adapter]
        self.store.remove(adapter)
        logs.info("adapter unloaded", adapter=adapter)

    # ------------------------------------------------------------------ work

    async def claim_blocker(self) -> str | None:
        """Why this worker must not claim another job right now, or None if it may.

        The first run is always allowed (the trainer checks memory itself). Another run needs a
        free slot (MAX_CONCURRENT_JOBS), every running trainer past its start-up (its memory use
        only reaches its peak once training steps begin) and MIN_FREE_GPU_GB free, measured now.
        """
        if not self.running:
            return None
        if len(self.running) >= self.cfg.max_concurrent_jobs:
            return "no free slot"
        now = time.monotonic()
        if any(not rj.settled and now - rj.started < self.cfg.job_settle_s for rj in self.running.values()):
            return "a training run is still starting"
        gpu = await asyncio.to_thread(self.gpu_probe)
        if gpu is not None:
            free = gpu.total_gb - gpu.used_gb
            if free < self.cfg.min_free_gpu_gb:
                return f"only {free:.1f} GB of GPU memory free (MIN_FREE_GPU_GB={self.cfg.min_free_gpu_gb:g})"
        return None

    async def _wait_for_slot(self, seconds: float) -> None:
        """Sleep until a run ends or settles, stop() is called, or `seconds` pass."""
        waiter = asyncio.create_task(self._slot_changed.wait())
        stopper = asyncio.create_task(self._stop.wait())
        try:
            await asyncio.wait({waiter, stopper}, timeout=max(seconds, 0.0), return_when=asyncio.FIRST_COMPLETED)
        finally:
            for t in (waiter, stopper):
                t.cancel()
            await asyncio.gather(waiter, stopper, return_exceptions=True)

    async def _work_loop(self) -> None:
        backoff = Backoff(self.cfg.backoff_initial_s, self.cfg.backoff_max_s)
        last_blocker: str | None = None
        while not self._stop.is_set():
            if not self.registered.is_set():
                await self._sleep(0.2)
                continue
            if self.cfg.claim_requires_vllm and not self.vllm_healthy:
                await self._sleep(self.heartbeat_s)
                continue
            self._slot_changed.clear()  # anything that changes from here on wakes the wait below
            blocker = await self.claim_blocker()
            if blocker is not None:
                if blocker != last_blocker and blocker != "no free slot":
                    logs.info("not claiming another job yet", reason=blocker, running=list(self.running))
                last_blocker = blocker
                await self._wait_for_slot(self.heartbeat_s)
                continue
            last_blocker = None
            try:
                job = await self.api.claim(self.cfg.worker_id, list(self.running))
            except UnknownWorker as e:
                self._lost_registration(e)
                continue
            except Exception as e:  # noqa: BLE001 - API errors and surprises alike: back off, keep going
                delay = backoff.next()
                logs.warning("claim failed", error=f"{type(e).__name__}: {e}", retry_in_s=round(delay, 1))
                await self._sleep(delay)
                continue
            backoff.reset()
            if job is None:
                await self._sleep(self.heartbeat_s)
                continue
            self.start_job(job)

    def start_job(self, job: dict[str, Any]) -> RunningJob:
        """Take a claimed job into a slot and run it in the background."""
        rj = self._new_running_job(job)
        task = asyncio.create_task(self._run(rj), name=f"job {rj.id}")
        self._job_tasks.add(task)
        task.add_done_callback(self._job_tasks.discard)
        return rj

    def _new_running_job(self, job: dict[str, Any]) -> RunningJob:
        job_id = str(job.get("id"))
        adapter_id = job.get("adapter_id") or f"{job.get('owner')}/{job.get('name')}"
        attempt = job.get("attempt")
        rj = RunningJob(
            job=job, id=job_id, adapter_id=adapter_id, attempt=attempt if isinstance(attempt, int) else None
        )
        self.running[job_id] = rj
        return rj

    async def _run(self, rj: RunningJob) -> None:
        job = rj.job
        job_id, adapter_id = rj.id, rj.adapter_id
        workdir = self.cfg.work_dir / job_id.replace("/", "_")
        started = time.monotonic()
        logs.info(
            "job claimed",
            job_id=job_id,
            attempt=rj.attempt,
            adapter=adapter_id,
            owner=job.get("owner"),
            recipe=job.get("recipe"),
            running=len(self.running),
        )
        try:
            shutil.rmtree(workdir, ignore_errors=True)
            workdir.mkdir(parents=True)
            try:
                data = await self.api.get_file(str(job.get("file_id")))
            except ApiError as e:
                await self.report_failure(rj, f"could not download the training file: {e}")
                return
            (workdir / "data.jsonl").write_bytes(data)
            spec = {**job, "base_model": job.get("base_model") or self.cfg.base_model}
            (workdir / "job.json").write_text(json.dumps(spec))
            init_dir = None
            start = (job.get("recipe") or {}).get("init_adapter")
            if start:
                # Continued training: fetch the starting adapter, unpack it safely next to the data
                # (removed with the work folder afterwards) and hand it to the trainer.
                try:
                    archive = await self.api.get_adapter(str(start))
                except ApiError as e:
                    await self.report_failure(rj, f"could not download the starting adapter {start}: {e}")
                    return
                pinned = job.get("init_adapter_sha256")
                if pinned and hashlib.sha256(archive).hexdigest() != pinned:
                    await self.report_failure(
                        rj, f"the starting adapter {start} changed after this run was queued (it was published "
                            "again), so this run did not train. Train again to start from the new version.")
                    return
                try:
                    init_dir = await asyncio.to_thread(self.unpack_start, archive, workdir / "start")
                except AdapterError as e:
                    await self.report_failure(rj, f"the starting adapter {start} is not usable: {e}")
                    return
                rj.add_line(f"starting from {start}")
            out = workdir / "out"
            rc = await self.run_trainer(rj, workdir, out, init_dir=init_dir)
            if rj.cancel_event.is_set():
                logs.info("job stopped", job_id=job_id, reason=rj.cancel_reason)
                return
            if rc != 0 or rj.result is None:
                error = rj.error or f"the trainer exited with status {rc}"
                await self.report_failure(rj, error)
                return
            await self.finish_success(rj, out, time.monotonic() - started)
        except asyncio.CancelledError:
            raise
        except Exception as e:  # noqa: BLE001 - report any surprise as a job failure
            logs.error("job crashed in the agent", job_id=job_id, error=f"{type(e).__name__}: {e}")
            with contextlib.suppress(Exception):
                await self.report_failure(rj, f"worker error: {type(e).__name__}: {e}")
        finally:
            try:
                if rj.proc is not None and rj.proc.returncode is None:
                    await kill_process_group(rj.proc, grace_s=5.0)
                if rj.stale:
                    await self.discard_attempt_adapter(rj)
            finally:
                # The slot is free again whatever happened above.
                self.running.pop(job_id, None)
                self._slot_changed.set()
                shutil.rmtree(workdir, ignore_errors=True)

    def trainer_env(self) -> dict[str, str]:
        """Environment for the trainer subprocess."""
        env = dict(os.environ)
        env["TRAINER"] = self.cfg.trainer
        env["BASE_MODEL"] = self.cfg.base_model
        env["PYTHONUNBUFFERED"] = "1"
        # The trainer renders prompts with the same chat-template settings vLLM serves with.
        env["CHAT_TEMPLATE_KWARGS"] = json.dumps(self.cfg.chat_template_kwargs)
        # The trainer's own start-up memory check uses the agent's threshold unless set apart.
        env.setdefault("TRAIN_MIN_FREE_GPU_GB", f"{self.cfg.min_free_gpu_gb:g}")
        env.setdefault("TOKENIZERS_PARALLELISM", "false")
        # The base model is downloaded at install time; never wait on huggingface.co mid-job.
        env.setdefault("HF_HUB_OFFLINE", "1")
        env.setdefault("PYTORCH_ALLOC_CONF", "expandable_segments:True")
        return env

    def unpack_start(self, archive: bytes, dest: Path) -> Path:
        """Unpack a starting adapter's archive into `dest` (refusing unsafe archives) and check it.

        Returns the directory that holds its adapter_config.json, for the trainer's --init-adapter.
        """
        dest.mkdir(parents=True, exist_ok=True)
        safe_extract(archive, dest)
        root = find_adapter_root(dest)
        validate_adapter(root, self.cfg.base_model, self.cfg.max_lora_rank)
        return root

    async def run_trainer(self, rj: RunningJob, workdir: Path, out: Path, init_dir: Path | None = None) -> int:
        """Start the trainer subprocess, stream its output and progress, enforce cancel and timeout.

        With `init_dir` (an unpacked adapter), training continues from that adapter (--init-adapter).
        """
        cmd = [
            sys.executable,
            "-m",
            "workshop_worker.train",
            "--job",
            str(workdir / "job.json"),
            "--data",
            str(workdir / "data.jsonl"),
            "--out",
            str(out),
            *(["--init-adapter", str(init_dir)] if init_dir is not None else []),
        ]
        rj.proc = await asyncio.create_subprocess_exec(
            *cmd,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.STDOUT,
            stdin=asyncio.subprocess.DEVNULL,
            cwd=str(workdir),
            env=self.trainer_env(),
            start_new_session=True,  # its own process group, so cancel kills every child too
            limit=1024 * 1024,
        )
        logs.info("trainer started", job_id=rj.id, pid=rj.proc.pid, trainer=self.cfg.trainer)
        timeout_s = float(rj.job.get("timeout_s") or 900)
        reader = asyncio.create_task(self._read_trainer(rj))
        sender = asyncio.create_task(self._progress_sender(rj))
        waiter = asyncio.create_task(rj.proc.wait())
        canceller = asyncio.create_task(rj.cancel_event.wait())
        try:
            done, _ = await asyncio.wait(
                {waiter, canceller},
                timeout=timeout_s + self.cfg.job_timeout_grace_s,
                return_when=asyncio.FIRST_COMPLETED,
            )
            if waiter not in done:
                if not rj.cancel_event.is_set():
                    rj.error = (
                        f"training did not finish within the time limit ({int(timeout_s)} s) and was stopped"
                    )
                logs.info("killing trainer", job_id=rj.id, reason=rj.cancel_reason or "timeout")
                await kill_process_group(rj.proc)
            with contextlib.suppress(TimeoutError):
                await asyncio.wait_for(reader, timeout=10)
        finally:
            for t in (canceller, sender, waiter):
                t.cancel()
            await asyncio.gather(sender, canceller, waiter, return_exceptions=True)
            if not reader.done():
                reader.cancel()
        if not rj.cancel_event.is_set():
            # Always send the final state, so the job's progress ends at its last step.
            await self.post_progress(rj, force=True)
        rc = rj.proc.returncode if rj.proc.returncode is not None else -1
        logs.info("trainer exited", job_id=rj.id, returncode=rc)
        return rc

    async def _read_trainer(self, rj: RunningJob) -> None:
        assert rj.proc is not None and rj.proc.stdout is not None
        while True:
            try:
                raw = await rj.proc.stdout.readline()
            except ValueError:  # a line over the 1 MB limit: skip it
                continue
            if not raw:
                return
            line = raw.decode("utf-8", errors="replace").rstrip()
            ev = parse_event(line)
            if ev is None:
                if line.strip():
                    rj.add_line(line)
                continue
            kind = ev["event"]
            if kind == "progress":
                for key in ("step", "total_steps", "loss", "epoch"):
                    if key in ev:
                        rj.progress[key] = ev[key]
                rj.dirty = True
                if not rj.settled and isinstance(ev.get("step"), int) and ev["step"] >= 1:
                    rj.settled = True
                    self._slot_changed.set()
            elif kind == "log":
                rj.add_line(str(ev.get("message", "")))
            elif kind == "done":
                rj.result = ev
            elif kind == "error":
                rj.error = str(ev.get("error") or "training failed")
                rj.add_line(f"error: {rj.error}")

    async def _progress_sender(self, rj: RunningJob) -> None:
        while True:
            await asyncio.sleep(self.cfg.progress_interval_s)
            await self.post_progress(rj)

    async def post_progress(self, rj: RunningJob, force: bool = False) -> None:
        """Send the latest progress and new log lines, and honour a cancel in the answer.

        ``force`` sends even when nothing changed since the last post (the final update)."""
        if not rj.dirty and not force:
            return
        lines, rj.new_lines, rj.dirty = rj.new_lines, [], False
        body = {**rj.progress, "log_lines": lines, "worker_id": self.cfg.worker_id}
        if rj.attempt is not None:
            body["attempt"] = rj.attempt
        try:
            cancel = await self.api.progress(rj.id, body)
        except asyncio.CancelledError:
            # Cancelled mid-send (the periodic sender stops when training ends): keep the update
            # so the final post still carries it.
            rj.new_lines = (lines + rj.new_lines)[-LOG_TAIL_LINES:]
            rj.dirty = True
            raise
        except StaleAttempt as e:
            logs.warning("attempt is stale (job requeued); stopping it", job_id=rj.id, error=str(e))
            rj.stale = True
            rj.request_cancel("stale attempt")
            return
        except JobGone as e:
            logs.warning("job is no longer ours; stopping it", job_id=rj.id, error=str(e))
            rj.request_cancel("job no longer assigned to this worker")
            return
        except ApiError as e:
            if isinstance(e, UnknownWorker):
                self._lost_registration(e)
            rj.new_lines = (lines + rj.new_lines)[-LOG_TAIL_LINES:]
            rj.dirty = True
            return
        if cancel:
            logs.info("cancel requested in progress reply", job_id=rj.id)
            rj.request_cancel("cancelled")

    async def _report(self, what: str, call: Callable[[], Any], rj: RunningJob) -> bool:
        """Retry a final report (complete or fail) while the API is unreachable.

        Returns True if the API accepted it. A stale attempt marks `rj.stale`.
        """
        job_id = rj.id
        backoff = Backoff(self.cfg.backoff_initial_s, self.cfg.backoff_max_s)
        deadline = time.monotonic() + self.cfg.report_retry_s
        while True:
            try:
                await call()
                return True
            except StaleAttempt as e:
                logs.warning(f"{what} refused: stale attempt", job_id=job_id, error=str(e))
                rj.stale = True
                return False
            except JobGone as e:
                logs.warning(f"{what} not accepted: job is gone", job_id=job_id, error=str(e))
                return False
            except ApiError as e:
                if isinstance(e, UnknownWorker):
                    self._lost_registration(e)
                    await self.ensure_registered()
                elif not e.transient or time.monotonic() > deadline:
                    logs.error(f"{what} failed", job_id=job_id, error=str(e))
                    return False
                delay = backoff.next()
                logs.warning(
                    f"{what} failed; retrying", job_id=job_id, error=str(e), retry_in_s=round(delay, 1)
                )
                await self._sleep(delay)
                if self._stop.is_set():
                    return False

    async def report_failure(self, rj: RunningJob, error: str) -> None:
        """Tell the API the job failed, with the last log lines."""
        logs.warning("job failed", job_id=rj.id, error=error)
        tail = list(rj.tail)
        await self._report(
            "fail", lambda: self.api.fail(rj.id, error, tail, self.cfg.worker_id, rj.attempt), rj
        )

    async def discard_attempt_adapter(self, rj: RunningJob) -> None:
        """Unload this attempt's adapter from vLLM and delete it from disk, if it was installed."""
        if rj.installed:
            await self.unload(rj.adapter_id)
            rj.installed = False

    async def wait_for_vllm(self, timeout_s: float) -> bool:
        """True once vLLM answers /health (polls every second for up to `timeout_s`)."""
        deadline = time.monotonic() + timeout_s
        while not await self.vllm.healthy():
            if time.monotonic() > deadline or self._stop.is_set():
                return False
            await self._sleep(1.0)
        return True

    async def finish_success(self, rj: RunningJob, out: Path, wall_s: float) -> None:
        """Check, install, load and test the new adapter locally, then upload it and mark the job complete.

        The adapter is loaded into this worker's vLLM and answers a one-token request before
        `complete` is sent: a job only succeeds with an adapter that is known to serve, and the
        owner's first request needs no download. If that check fails the job is failed instead.
        """
        weights = [w for w in WEIGHT_FILES if (out / w).is_file()]
        if not (out / "adapter_config.json").is_file() or not weights:
            await self.report_failure(
                rj, "the trainer finished but did not write adapter_config.json and weights"
            )
            return
        archive = await asyncio.to_thread(make_tarball, out, ["adapter_config.json", weights[0]])
        metrics = dict(rj.result.get("metrics") or {}) if rj.result else {}
        metrics.update({"worker_id": self.cfg.worker_id, "wall_s": round(wall_s, 1)})
        try:
            if self.cfg.verify_adapter and not await self.wait_for_vllm(VLLM_WAIT_BEFORE_VERIFY_S):
                raise VllmError(
                    f"the local vLLM did not answer /health within {VLLM_WAIT_BEFORE_VERIFY_S:.0f} s"
                )
            async with self._install_lock:  # two runs finishing together install one after the other
                path, previous = await asyncio.to_thread(
                    self.store.install_directory,
                    rj.adapter_id,
                    out,
                    self.cfg.base_model,
                    self.cfg.max_lora_rank,
                )
                rj.installed = True
                await self.activate(rj.adapter_id, path, previous)
            if self.cfg.verify_adapter:
                await self.vllm.probe(rj.adapter_id)
        except (AdapterError, VllmError, OSError) as e:
            if self.cfg.verify_adapter:
                await self.discard_attempt_adapter(rj)
                await self.report_failure(rj, f"the trained adapter could not be served by vLLM: {e}")
                return
            logs.warning(
                "trained adapter not loaded into vLLM", job_id=rj.id, adapter=rj.adapter_id, error=str(e)
            )
        ok = await self._report(
            "complete",
            lambda: self.api.complete(rj.id, archive, metrics, self.cfg.worker_id, rj.attempt),
            rj,
        )
        if ok:
            logs.info(
                "job succeeded",
                job_id=rj.id,
                attempt=rj.attempt,
                adapter=rj.adapter_id,
                bytes=len(archive),
                **{k: v for k, v in metrics.items() if isinstance(v, int | float)},
            )
        else:
            await self.discard_attempt_adapter(rj)  # the API did not take it: do not serve an orphan


def main() -> None:
    """Entry point of the `workshop-worker` command."""
    logs.setup_logging(os.environ.get("LOG_LEVEL", "INFO").upper())
    try:
        cfg = WorkerConfig.from_env()
    except ValueError as e:
        logs.error("bad configuration", error=str(e))
        sys.exit(2)

    async def _run() -> None:
        agent = Agent(cfg)
        loop = asyncio.get_running_loop()
        for sig in (signal.SIGTERM, signal.SIGINT):
            loop.add_signal_handler(sig, agent.stop)
        await agent.run()

    asyncio.run(_run())


if __name__ == "__main__":
    main()
