"""Service configuration, read once from the environment (see SPEC.md, "Configuration")."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path


def _env_float(name: str, default: float) -> float:
    raw = os.environ.get(name, "").strip()
    return float(raw) if raw else default


def _env_token_ids(name: str, default: tuple[int, ...]) -> tuple[int, ...]:
    """Comma-separated token ids; "none" or empty turns the setting off."""
    raw = os.environ.get(name)
    if raw is None:
        return default
    raw = raw.strip().lower()
    if raw in ("", "none"):
        return ()
    return tuple(int(x) for x in raw.split(",") if x.strip())


def _env_coefficients(name: str, default: tuple[float, float, float]) -> tuple[float, float, float]:
    """Three comma-separated numbers "a,b,c" for ms = a + b * prompt_tokens + c * completion_tokens."""
    raw = os.environ.get(name)
    if not raw:
        return default
    parts = [float(x) for x in raw.split(",")]
    if len(parts) != 3:
        raise SystemExit(f"{name} must be three numbers a,b,c (got {raw!r}).")
    return (parts[0], parts[1], parts[2])


# <|endoftext|>, <|im_start|>, <|im_end|> in each tokenizer family (read from the tokenizer files).
# Qwen3 (Qwen3-0.6B, -1.7B, -4B-Instruct-2507...) share one vocabulary; Qwen3.5 has a larger one,
# where 151643-151645 are ordinary text tokens, so Qwen3's ids would cut its replies short.
QWEN3_STOP_TOKEN_IDS = (151643, 151644, 151645)
QWEN3_5_STOP_TOKEN_IDS = (248044, 248045, 248046)


def default_stop_token_ids(base_model: str) -> tuple[int, ...]:
    """The turn-ending token ids for BASE_MODEL's tokenizer (VLLM_STOP_TOKEN_IDS overrides)."""
    name = base_model.rstrip("/").rsplit("/", 1)[-1].lower()
    if name.startswith(("qwen3.5", "qwen3_5")):
        return QWEN3_5_STOP_TOKEN_IDS
    return QWEN3_STOP_TOKEN_IDS


# Model time on a GPU of its own, ms = a + b * prompt_tokens + c * completion_tokens, for the base
# model and for an adapter: least squares over single requests from simulated calls on an idle
# RTX PRO 4500 Blackwell with vLLM 0.34 (residuals 1 to 11 ms). For another GPU or model, fit the
# same way and set VLLM_MODEL_MS_BASE/_ADAPTER. A model not listed here gets the 4B's numbers.
Coefficients = tuple[float, float, float]
MODEL_MS: dict[str, tuple[Coefficients, Coefficients]] = {
    "qwen3-4b-instruct-2507": ((3.0, 0.0066, 11.2), (17.0, 0.0017, 14.2)),
    "qwen3-1.7b": ((1.95, 0.00974, 5.34), (0.81, 0.00961, 7.331)),
    "qwen3-0.6b": ((0.37, 0.0039, 2.344), (1.38, 0.00489, 4.121)),
}


def default_model_ms(base_model: str) -> tuple[Coefficients, Coefficients]:
    """(base, adapter) model-time coefficients for BASE_MODEL (VLLM_MODEL_MS_* override them)."""
    name = base_model.rstrip("/").rsplit("/", 1)[-1].lower()
    return MODEL_MS.get(name, MODEL_MS["qwen3-4b-instruct-2507"])


def _env_list(name: str, default: tuple[str, ...]) -> tuple[str, ...]:
    """Comma-separated values; "none" or empty turns the setting off."""
    raw = os.environ.get(name)
    if raw is None:
        return default
    if raw.strip().lower() in ("", "none"):
        return ()
    return tuple(v.strip() for v in raw.split(",") if v.strip())


def _env_int(name: str, default: int) -> int:
    raw = os.environ.get(name, "").strip()
    return int(raw) if raw else default


@dataclass
class Settings:
    """Everything the coordinator needs to run. Defaults match SPEC.md."""

    host: str = "0.0.0.0"
    port: int = 8090
    data_dir: Path = Path("/var/lib/workshop")
    base_model: str = "Qwen/Qwen3-4B-Instruct-2507"
    worker_token: str = ""
    admin_token: str = ""

    # Claude on Bedrock.
    bedrock_model_id: str = "global.anthropic.claude-haiku-5-5"
    aws_region: str = "us-west-2"
    claude_backend: str = "bedrock"  # bedrock | mock
    claude_thinking: str = "off"  # off | on
    claude_max_concurrency: int = 48
    claude_per_user: int = 4
    claude_wait_s: float = 30.0
    # Haiku 5.5 rejects non-default temperature/top_p, so by default they are only used for the
    # cache decision and not sent to Bedrock. "send" forwards them (for models that accept them).
    claude_sampling: str = "drop"  # drop | send
    claude_default_max_tokens: int = 1024
    claude_max_tokens: int = 1024
    claude_mock_latency_s: float = 0.0

    # Training jobs.
    job_timeout_s: float = 900.0
    # Wait estimates assume a run takes this long until a few runs have finished (then their median).
    train_estimate_s: float = 180.0
    # Identical training requests (same base model, settings and data) train once and are shared.
    cache_training: bool = True

    # Prediction question ids the room may answer. Empty: any well-formed id is accepted.
    prediction_questions: tuple[str, ...] = ()
    # Calls per test set the notebooks run (shown in /v1/status): 12 on a laptop; the hub install sets 50.
    event_calls: int = 12

    # Worker liveness (seconds). Tests shorten these.
    worker_unhealthy_s: float = 15.0
    worker_remove_s: float = 60.0
    reaper_interval_s: float = 2.0
    heartbeat_s: float = 2.0

    # Chat routing.
    user_inflight_cap: int = 16
    # Requests one worker's vLLM holds at once; the rest wait here, in arrival order. One event GPU peaks at
    # about 25 model turns a second with 16 or 32 in flight and slows to about 21 at 64 (E14, 2026-11-29).
    worker_inflight_cap: int = 32
    capacity_wait_s: float = 30.0
    adapter_load_wait_s: float = 90.0
    vllm_timeout_s: float = 300.0
    max_loaded_adapters: int = 48  # above this, least-recently-used adapters are unloaded
    # Shared adapters every attendee evaluates: kept loaded on every healthy worker (asked at its heartbeats
    # once the adapter exists), so the room's first calls to them do not all land on one GPU.
    preload_adapters: tuple[str, ...] = ("shared/live", "shared/e10-r-s2", "shared/e10-rh-s2")  # only published ones

    # Chat to base and adapters: output length (tokens) by default and at most.
    chat_default_max_tokens: int = 512
    chat_max_tokens: int = 1024
    # Tokens that end a reply: <|endoftext|>, <|im_start|> and <|im_end|>. A lightly trained adapter
    # sometimes skips <|im_end|> and starts the next turn itself; this stops it there. The ids
    # depend on the tokenizer: from_env picks them from BASE_MODEL (default_stop_token_ids).
    vllm_stop_token_ids: tuple[int, ...] = (151643, 151644, 151645)
    # Model time on a GPU of its own (see MODEL_MS): from_env picks them from BASE_MODEL.
    vllm_model_ms_base: tuple[float, float, float] = MODEL_MS["qwen3-4b-instruct-2507"][0]
    vllm_model_ms_adapter: tuple[float, float, float] = MODEL_MS["qwen3-4b-instruct-2507"][1]

    # Request size limits (bytes) and stored uploads per person.
    max_upload_request_bytes: int = 25 * 1024 * 1024
    max_json_request_bytes: int = 2 * 1024 * 1024
    upload_quota_bytes: int = 200 * 1024 * 1024

    # People: POST /admin/users refuses new usernames beyond this.
    max_users: int = 300

    # Leaderboard: the metric that ranks entries (higher is better). Every entry must have it.
    leaderboard_metric: str = "dollars_per_call"

    @property
    def files_dir(self) -> Path:
        return self.data_dir / "files"

    @property
    def adapters_dir(self) -> Path:
        return self.data_dir / "adapters"

    @property
    def db_path(self) -> Path:
        return self.data_dir / "workshop.db"

    @classmethod
    def from_env(cls) -> Settings:
        """Build settings from the environment variables listed in SPEC.md (plus a few tuning knobs)."""
        d = cls()
        ms_base, ms_adapter = default_model_ms(os.environ.get("BASE_MODEL", d.base_model))
        return cls(
            host=os.environ.get("API_HOST", d.host),
            port=_env_int("API_PORT", d.port),
            data_dir=Path(os.environ.get("DATA_DIR", str(d.data_dir))),
            base_model=os.environ.get("BASE_MODEL", d.base_model),
            worker_token=os.environ.get("WORKER_TOKEN", ""),
            admin_token=os.environ.get("ADMIN_TOKEN", ""),
            bedrock_model_id=os.environ.get("BEDROCK_MODEL_ID", d.bedrock_model_id),
            aws_region=os.environ.get("AWS_REGION", os.environ.get("AWS_DEFAULT_REGION", d.aws_region)),
            claude_backend=os.environ.get("CLAUDE_BACKEND", d.claude_backend).lower(),
            claude_thinking=os.environ.get("CLAUDE_THINKING", d.claude_thinking).lower(),
            claude_max_concurrency=_env_int("CLAUDE_MAX_CONCURRENCY", d.claude_max_concurrency),
            claude_sampling=os.environ.get("CLAUDE_SAMPLING", d.claude_sampling).lower(),
            claude_mock_latency_s=_env_float("CLAUDE_MOCK_LATENCY_S", d.claude_mock_latency_s),
            job_timeout_s=_env_float("JOB_TIMEOUT_S", d.job_timeout_s),
            train_estimate_s=_env_float("TRAIN_ESTIMATE_S", d.train_estimate_s),
            cache_training=os.environ.get("CACHE_TRAINING", "1").strip().lower() not in ("0", "false", "no", "off"),
            prediction_questions=tuple(
                q.strip() for q in os.environ.get("PREDICTION_QUESTIONS", "").split(",") if q.strip()
            ),
            worker_unhealthy_s=_env_float("WORKER_UNHEALTHY_S", d.worker_unhealthy_s),
            worker_remove_s=_env_float("WORKER_REMOVE_S", d.worker_remove_s),
            reaper_interval_s=_env_float("REAPER_INTERVAL_S", d.reaper_interval_s),
            adapter_load_wait_s=_env_float("ADAPTER_LOAD_WAIT_S", d.adapter_load_wait_s),
            capacity_wait_s=_env_float("CAPACITY_WAIT_S", d.capacity_wait_s),
            worker_inflight_cap=_env_int("WORKER_INFLIGHT_CAP", d.worker_inflight_cap),
            leaderboard_metric=os.environ.get("LEADERBOARD_METRIC", d.leaderboard_metric),
            preload_adapters=_env_list("PRELOAD_ADAPTERS", d.preload_adapters),
            max_users=_env_int("MAX_USERS", d.max_users),
            event_calls=_env_int("EVENT_CALLS", d.event_calls),
            vllm_stop_token_ids=_env_token_ids(
                "VLLM_STOP_TOKEN_IDS", default_stop_token_ids(os.environ.get("BASE_MODEL", d.base_model))
            ),
            vllm_model_ms_base=_env_coefficients("VLLM_MODEL_MS_BASE", ms_base),
            vllm_model_ms_adapter=_env_coefficients("VLLM_MODEL_MS_ADAPTER", ms_adapter),
        )

    def validate(self) -> None:
        """Refuse to start with settings that would make the service unsafe or broken."""
        if not self.worker_token or not self.admin_token:
            raise SystemExit("WORKER_TOKEN and ADMIN_TOKEN must both be set.")
        if self.worker_token == self.admin_token:
            raise SystemExit("WORKER_TOKEN and ADMIN_TOKEN must differ.")
        if self.claude_backend not in ("bedrock", "mock"):
            raise SystemExit("CLAUDE_BACKEND must be 'bedrock' or 'mock'.")
        if self.claude_thinking not in ("on", "off"):
            raise SystemExit("CLAUDE_THINKING must be 'on' or 'off'.")
        if self.claude_sampling not in ("drop", "send"):
            raise SystemExit("CLAUDE_SAMPLING must be 'drop' or 'send'.")
