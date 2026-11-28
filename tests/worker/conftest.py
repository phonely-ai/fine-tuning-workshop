"""Fixtures for the worker tests: stub API, stub vLLM and an agent wired to both."""

from __future__ import annotations

import asyncio
import json
import sys
import time
from collections.abc import AsyncIterator, Callable
from pathlib import Path

import httpx
import pytest

sys.path.insert(0, str(Path(__file__).parent))

from worker_stubs import BASE_MODEL, TOKEN, ApiState, VllmState, make_api, make_vllm

from workshop_worker.adapters import make_tarball
from workshop_worker.agent import Agent
from workshop_worker.config import WorkerConfig
from workshop_worker.gpu import GpuInfo
from workshop_worker.train import write_empty_safetensors


async def wait_for(cond: Callable[[], bool], timeout: float = 10.0, what: str = "condition") -> None:
    """Poll `cond` until it is true; fail the test after `timeout` seconds."""
    deadline = time.monotonic() + timeout
    while not cond():
        if time.monotonic() > deadline:
            raise AssertionError(f"timed out after {timeout}s waiting for {what}")
        await asyncio.sleep(0.02)


def adapter_archive(
    tmp: Path,
    name: str,
    rank: int = 8,
    base: str = "/home/someone/models/qwen",
    nested: bool = False,
    marker: str = "",
) -> bytes:
    """A small but well-formed LoRA adapter tar.gz (optionally inside one top-level folder)."""
    d = tmp / f"src-{name.replace('/', '_')}-{marker}"
    inner = d / "adapter" if nested else d
    inner.mkdir(parents=True, exist_ok=True)
    (inner / "adapter_config.json").write_text(
        json.dumps(
            {
                "peft_type": "LORA",
                "r": rank,
                "lora_alpha": 2 * rank,
                "base_model_name_or_path": base,
                "marker": marker,
            }
        )
    )
    write_empty_safetensors(inner / "adapter_model.safetensors", {"format": "pt"})
    if nested:
        import io
        import tarfile

        buf = io.BytesIO()
        with tarfile.open(fileobj=buf, mode="w:gz") as tar:
            tar.add(inner, arcname="adapter")
        return buf.getvalue()
    return make_tarball(inner)


TRAIN_LINE = {
    "prompt": [{"role": "user", "content": "hi"}],
    "completion": [{"role": "assistant", "content": "hello"}],
}


def job(
    job_id: str, file_id: str = "file-1", timeout_s: float = 60, name: str = "hindsight", attempt: int = 1
) -> dict:
    """A claimed-job payload as SPEC.md describes it."""
    return {
        "id": job_id,
        "name": name,
        "owner": "07-maria",
        "adapter_id": f"07-maria/{name}",
        "file_id": file_id,
        "recipe": {"lora_rank": 8},
        "base_model": BASE_MODEL,
        "timeout_s": timeout_s,
        "attempt": attempt,
    }


class Harness:
    """An agent plus the two stubs, with helpers to start and stop it."""

    def __init__(self, tmp: Path, **overrides) -> None:
        self.tmp = tmp
        self.api = ApiState()
        self.vllm = VllmState()
        self.api.files["file-1"] = (json.dumps(TRAIN_LINE) + "\n").encode() * 20
        settings = {
            "api_url": "http://api.test",
            "worker_token": TOKEN,
            "vllm_url": "http://vllm.test",
            "vllm_public_url": "http://10.0.0.5:8000",
            "worker_id": "gpu-1",
            "adapter_dir": tmp / "adapters",
            "work_dir": tmp / "work",
            "base_model": BASE_MODEL,
            "trainer": "mock",
            "heartbeat_s": 0.05,
            "job_timeout_grace_s": 2.0,
            "claim_requires_vllm": True,
            "verify_adapter": True,
            "backoff_initial_s": 0.01,
            "backoff_max_s": 0.1,
            "report_retry_s": 2.0,
            "progress_interval_s": 0.05,
        }
        settings.update(overrides)
        self.cfg = WorkerConfig(**settings)
        self.gpu: GpuInfo | None = None  # what the agent's GPU probe reports (None: no GPU)
        self.agent = Agent(
            self.cfg,
            api_transport=httpx.ASGITransport(app=make_api(self.api)),
            vllm_transport=httpx.ASGITransport(app=make_vllm(self.vllm)),
            gpu_probe=lambda: self.gpu,
        )
        self.task: asyncio.Task | None = None

    async def start(self) -> None:
        """Run the agent in the background and wait for its first heartbeat."""
        self.task = asyncio.create_task(self.agent.run())
        await wait_for(lambda: len(self.api.heartbeats) >= 1, what="first heartbeat")

    async def stop(self) -> None:
        """Stop the agent and wait for it to finish."""
        self.agent.stop()
        if self.task:
            await asyncio.wait_for(self.task, timeout=20)

    def last_heartbeat(self) -> dict:
        """The most recent heartbeat body the API received."""
        return self.api.heartbeats[-1]


@pytest.fixture
def mock_env(monkeypatch: pytest.MonkeyPatch) -> pytest.MonkeyPatch:
    """Fast mock training for every agent test."""
    monkeypatch.setenv("MOCK_TRAIN_SECONDS", "0.3")
    monkeypatch.delenv("MOCK_TRAIN_FAIL", raising=False)
    return monkeypatch


@pytest.fixture
async def harness(tmp_path: Path, mock_env) -> AsyncIterator[Harness]:
    """A started agent wired to fresh stubs."""
    h = Harness(tmp_path)
    await h.start()
    try:
        yield h
    finally:
        await h.stop()
