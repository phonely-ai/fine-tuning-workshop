"""Worker settings, read once from the environment."""

from __future__ import annotations

import os
import socket
from dataclasses import dataclass, field
from pathlib import Path

from .data import parse_chat_template_kwargs

DEFAULT_BASE_MODEL = "Qwen/Qwen3-4B-Instruct-2507"
MAX_CONCURRENT_JOBS_LIMIT = 8


def _env(name: str, default: str = "") -> str:
    value = os.environ.get(name, "")
    return value.strip() if value.strip() else default


def _env_bool(name: str, default: bool) -> bool:
    value = os.environ.get(name, "").strip().lower()
    if not value:
        return default
    return value in ("1", "true", "yes", "on")


@dataclass
class WorkerConfig:
    """Everything the agent needs to know. See bootstrap/worker/worker.env.example."""

    api_url: str
    worker_token: str
    vllm_url: str = "http://127.0.0.1:8000"
    # The URL the API uses to reach this worker's vLLM. Empty: work it out from the network
    # interface that reaches the API (right inside one VPC; set it explicitly behind NAT).
    vllm_public_url: str = ""
    # The address vLLM binds (vllm-serve's VLLM_HOST). Loopback (single-machine mode) means the
    # API runs on this machine, so 127.0.0.1 is what to advertise.
    vllm_host: str = "0.0.0.0"
    worker_id: str = ""
    adapter_dir: Path = Path("/opt/workshop/adapters")
    work_dir: Path = Path("/opt/workshop/work")
    base_model: str = DEFAULT_BASE_MODEL
    trainer: str = "real"  # "real" or "mock"
    max_adapters_on_disk: int = 48
    max_lora_rank: int = 64
    heartbeat_s: float = 2.0
    # Extra time past the job's own timeout before the agent kills the trainer itself.
    job_timeout_grace_s: float = 120.0
    # Do not take training jobs until the local vLLM answers /health. A trainer that grabs GPU
    # memory while vLLM is still starting would make vLLM fail its memory check.
    claim_requires_vllm: bool = True
    # Before reporting success: load the new adapter into the local vLLM and run a one-token
    # request against it; if either fails, report the job as failed instead.
    verify_adapter: bool = True
    backoff_initial_s: float = 1.0
    backoff_max_s: float = 30.0
    # How long to keep retrying the final complete/fail call while the API is unreachable.
    report_retry_s: float = 600.0
    # Seconds between progress posts while a job runs.
    progress_interval_s: float = 1.0
    # Training runs at once on this GPU. A second run is claimed only while at least
    # `min_free_gpu_gb` of GPU memory is free (measured) and no run is still starting up.
    max_concurrent_jobs: int = 1
    min_free_gpu_gb: float = 12.0
    # A new run counts as "starting" (its memory use still growing) until it reports its first
    # training step, or for at most this many seconds.
    job_settle_s: float = 120.0
    # Passed to the chat template by the trainer, and to vLLM as --default-chat-template-kwargs
    # (bootstrap/worker/vllm-serve reads the same variable), so training and serving match.
    chat_template_kwargs: dict = field(default_factory=dict)

    @classmethod
    def from_env(cls) -> WorkerConfig:
        """Build the config from environment variables (raises ValueError if one is missing)."""
        api_url = _env("API_URL")
        token = _env("WORKER_TOKEN")
        missing = [n for n, v in (("API_URL", api_url), ("WORKER_TOKEN", token)) if not v]
        if missing:
            raise ValueError(f"missing environment variable(s): {', '.join(missing)}")
        host = _env("VLLM_HOST", "0.0.0.0")
        # Where the agent itself reaches vLLM: loopback unless vLLM binds one specific address.
        local_host = "127.0.0.1" if host in ("0.0.0.0", "::", "127.0.0.1", "localhost", "::1") else host
        default_vllm_url = f"http://{local_host}:{_env('VLLM_PORT', '8000')}"
        trainer = _env("TRAINER", "real").lower()
        if trainer not in ("real", "mock"):
            raise ValueError(f"TRAINER must be 'real' or 'mock', not {trainer!r}")
        max_jobs = int(_env("MAX_CONCURRENT_JOBS", "1"))
        if not 1 <= max_jobs <= MAX_CONCURRENT_JOBS_LIMIT:
            raise ValueError(f"MAX_CONCURRENT_JOBS must be 1..{MAX_CONCURRENT_JOBS_LIMIT}, not {max_jobs}")
        return cls(
            api_url=api_url.rstrip("/"),
            worker_token=token,
            vllm_url=_env("VLLM_URL", default_vllm_url).rstrip("/"),
            vllm_public_url=_env("VLLM_PUBLIC_URL").rstrip("/"),
            vllm_host=host,
            worker_id=_env("WORKER_ID", socket.gethostname()),
            adapter_dir=Path(_env("ADAPTER_DIR", "/opt/workshop/adapters")),
            work_dir=Path(_env("WORK_DIR", "/opt/workshop/work")),
            base_model=_env("BASE_MODEL", DEFAULT_BASE_MODEL),
            trainer=trainer,
            max_adapters_on_disk=int(_env("MAX_ADAPTERS_ON_DISK", "48")),
            max_lora_rank=int(_env("VLLM_MAX_LORA_RANK", "64")),
            heartbeat_s=float(_env("HEARTBEAT_S", "2")),
            job_timeout_grace_s=float(_env("JOB_TIMEOUT_GRACE_S", "120")),
            # In mock mode there is usually no vLLM at all (dev laptops), so do not wait for one.
            claim_requires_vllm=_env_bool("CLAIM_REQUIRES_VLLM", trainer == "real"),
            # The mock trainer's fake adapter has no weights a real vLLM could load, and dev
            # laptops have no vLLM: verification is on for real training only, unless set.
            verify_adapter=_env_bool("VERIFY_ADAPTER", trainer == "real"),
            backoff_max_s=float(_env("BACKOFF_MAX_S", "30")),
            max_concurrent_jobs=max_jobs,
            min_free_gpu_gb=float(_env("MIN_FREE_GPU_GB", "12")),
            job_settle_s=float(_env("JOB_SETTLE_S", "120")),
            chat_template_kwargs=parse_chat_template_kwargs(os.environ.get("CHAT_TEMPLATE_KWARGS")),
        )

    def public_vllm_url(self) -> str:
        """The vLLM URL to advertise to the API at registration."""
        if self.vllm_public_url:
            return self.vllm_public_url
        port = self.vllm_url.rsplit(":", 1)[-1].split("/")[0]
        port = port if port.isdigit() else "8000"
        if self.vllm_host in ("127.0.0.1", "localhost", "::1"):
            return f"http://127.0.0.1:{port}"
        return f"http://{_local_ip_towards(self.api_url)}:{port}"


def _local_ip_towards(url: str) -> str:
    """The local IP address this machine uses to reach `url` (no packet is sent)."""
    host = url.split("://", 1)[-1].split("/", 1)[0].rsplit(":", 1)[0].strip("[]") or "127.0.0.1"
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
            s.connect((host, 9))
            return s.getsockname()[0]
    except OSError:
        return socket.gethostbyname(socket.gethostname())
