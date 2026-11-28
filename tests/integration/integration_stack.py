"""Start the real processes (API, mock vLLM, fake workers) on free ports, as dev mode does, for tests."""

from __future__ import annotations

import os
import signal
import socket
import subprocess
import sys
import time
from collections.abc import Callable
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parents[2]
WORKER_TOKEN = "it-worker-token"
ADMIN_TOKEN = "it-admin-token"


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def wait_http(url: str, timeout: float = 20.0) -> None:
    deadline = time.time() + timeout
    while time.time() < deadline:
        try:
            if httpx.get(url, timeout=1).status_code == 200:
                return
        except httpx.HTTPError:
            pass
        time.sleep(0.1)
    raise RuntimeError(f"{url} did not come up")


class Stack:
    """API + mock vLLM + fake workers as subprocesses. Always call stop()."""

    def __init__(self, tmp: Path, *, llm_latency_ms: float = 5, api_env: dict[str, str] | None = None) -> None:
        self.tmp = tmp
        self.logs = tmp / "logs"
        self.logs.mkdir(parents=True, exist_ok=True)
        self.llm_port = free_port()
        self.api_port = free_port()
        self.api_url = f"http://127.0.0.1:{self.api_port}"
        self.llm_url = f"http://127.0.0.1:{self.llm_port}"
        self.llm_latency_ms = llm_latency_ms
        self.api_env = api_env or {}
        self.procs: dict[str, subprocess.Popen[bytes]] = {}

    def _spawn(self, name: str, args: list[str], env: dict[str, str] | None = None) -> subprocess.Popen[bytes]:
        log = open(self.logs / f"{name}.log", "wb")  # noqa: SIM115 - closed with the process
        proc = subprocess.Popen(args, stdout=log, stderr=subprocess.STDOUT, cwd=ROOT,
                                env={**os.environ, **(env or {})})
        self.procs[name] = proc
        return proc

    def start_llm(self) -> Stack:
        self._spawn("mock_llm", [sys.executable, str(ROOT / "dev" / "mock_llm.py"), "--port", str(self.llm_port),
                                 "--api-key", WORKER_TOKEN, "--latency-ms", str(self.llm_latency_ms)])
        wait_http(f"{self.llm_url}/health")
        return self

    def start_api(self) -> Stack:
        env = {
            "API_HOST": "127.0.0.1",
            "API_PORT": str(self.api_port),
            "DATA_DIR": str(self.tmp / "data"),
            "WORKER_TOKEN": WORKER_TOKEN,
            "ADMIN_TOKEN": ADMIN_TOKEN,
            "CLAUDE_BACKEND": "mock",
            "CLAUDE_MOCK_LATENCY_S": "0.02",
            "WORKER_UNHEALTHY_S": "1.5",
            "WORKER_REMOVE_S": "3",
            "REAPER_INTERVAL_S": "0.5",
            "LOG_LEVEL": "WARNING",
            **self.api_env,
        }
        self._spawn("api", [sys.executable, "-m", "workshop_api.main"], env)
        wait_http(f"{self.api_url}/healthz")
        return self

    def start_worker(self, worker_id: str, *, steps: int = 5, step_s: float = 0.3) -> subprocess.Popen[bytes]:
        adapter_dir = self.tmp / f"adapters-{worker_id}"
        proc = self._spawn(worker_id, [
            sys.executable, str(ROOT / "dev" / "fake_worker.py"), "--api", self.api_url, "--token", WORKER_TOKEN,
            "--vllm", self.llm_url, "--id", worker_id, "--adapter-dir", str(adapter_dir),
            "--steps", str(steps), "--step-s", str(step_s), "--heartbeat-s", "0.5",
        ])
        self.wait_for(lambda: any(w["id"] == worker_id and w["healthy"] for w in self.admin_state()["workers"]),
                      f"worker {worker_id} healthy")
        return proc

    def start_agent(self, worker_id: str, *, train_s: float = 0.5) -> subprocess.Popen[bytes]:
        """The real worker agent (workshop_worker) with the mock trainer, as dev mode runs it."""
        proc = self._spawn(worker_id, [sys.executable, "-c", "from workshop_worker.agent import main; main()"], {
            "API_URL": self.api_url, "WORKER_TOKEN": WORKER_TOKEN, "VLLM_URL": self.llm_url,
            "VLLM_PUBLIC_URL": self.llm_url, "WORKER_ID": worker_id, "TRAINER": "mock",
            "ADAPTER_DIR": str(self.tmp / f"adapters-{worker_id}"), "WORK_DIR": str(self.tmp / f"work-{worker_id}"),
            "CLAIM_REQUIRES_VLLM": "1", "HEARTBEAT_S": "0.5", "MOCK_TRAIN_SECONDS": str(train_s),
            "LOG_LEVEL": "WARNING",
        })
        self.wait_for(lambda: any(w["id"] == worker_id and w["healthy"] for w in self.admin_state()["workers"]),
                      f"worker {worker_id} healthy")
        return proc

    def kill(self, name: str) -> None:
        """Kill a process abruptly (SIGKILL), as a crashed machine would disappear."""
        proc = self.procs.pop(name)
        proc.send_signal(signal.SIGKILL)
        proc.wait(timeout=10)

    def admin_state(self) -> dict:
        return httpx.get(f"{self.api_url}/admin/state", headers={"Authorization": f"Bearer {ADMIN_TOKEN}"}).json()

    def mint(self, username: str) -> str:
        resp = httpx.post(f"{self.api_url}/admin/users", json={"username": username},
                          headers={"Authorization": f"Bearer {ADMIN_TOKEN}"})
        resp.raise_for_status()
        return resp.json()["token"]

    def wait_for(self, predicate: Callable[[], bool], what: str, timeout: float = 30.0) -> None:
        deadline = time.time() + timeout
        while time.time() < deadline:
            if predicate():
                return
            time.sleep(0.2)
        raise AssertionError(f"timed out waiting for {what}; logs in {self.logs}")

    def stop(self) -> None:
        for proc in self.procs.values():
            if proc.poll() is None:
                proc.terminate()
        for proc in self.procs.values():
            try:
                proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(timeout=5)
        self.procs.clear()
