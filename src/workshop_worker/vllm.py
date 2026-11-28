"""Async client for the local vLLM server: health, loaded adapters, load/unload, load metrics.

Endpoints checked against vLLM 0.34.0 (vllm/entrypoints/serve/lora/, .../openai/models/serving.py):
`POST /v1/load_lora_adapter {lora_name, lora_path, load_inplace}` and
`POST /v1/unload_lora_adapter {lora_name}` exist when VLLM_ALLOW_RUNTIME_LORA_UPDATING=True;
`GET /v1/models` lists the base names and every registered adapter (adapters have a `parent`);
`/health` and `/metrics` need no API key, `/v1/*` does.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

import httpx


class VllmError(Exception):
    """vLLM refused or did not answer."""


@dataclass
class VllmLoad:
    """Requests in flight and the adapters vLLM is using right now (from /metrics)."""

    inflight: int = 0
    active_adapters: set[str] = field(default_factory=set)


_SAMPLE = re.compile(r"^(?P<name>[a-zA-Z_:][a-zA-Z0-9_:]*)(?:\{(?P<labels>.*)\})?\s+(?P<value>\S+)")
_LABEL = re.compile(r'(\w+)="((?:[^"\\]|\\.)*)"')


def parse_metrics(text: str) -> VllmLoad:
    """Read running+waiting request counts and the active LoRA adapters from Prometheus text."""
    load = VllmLoad()
    best_ts = -1.0
    for line in text.splitlines():
        if not line or line.startswith("#"):
            continue
        m = _SAMPLE.match(line)
        if not m:
            continue
        name, value = m.group("name"), m.group("value")
        try:
            v = float(value)
        except ValueError:
            continue
        if name in ("vllm:num_requests_running", "vllm:num_requests_waiting"):
            load.inflight += int(v)
        elif name == "vllm:lora_requests_info" and v >= best_ts:
            # One series per label set; the value is the time it was last set, so the newest wins.
            best_ts = v
            labels = dict(_LABEL.findall(m.group("labels") or ""))
            names = ",".join(
                [labels.get("running_lora_adapters", ""), labels.get("waiting_lora_adapters", "")]
            )
            load.active_adapters = {n for n in names.split(",") if n}
    return load


class VllmClient:
    """Talks to vLLM on this machine with the worker token as its API key."""

    def __init__(self, base_url: str, token: str, transport: httpx.AsyncBaseTransport | None = None):
        self.http = httpx.AsyncClient(
            base_url=base_url,
            headers={"Authorization": f"Bearer {token}"},
            timeout=httpx.Timeout(5.0, connect=2.0),
            transport=transport,
        )

    async def aclose(self) -> None:
        """Close the connection pool."""
        await self.http.aclose()

    async def healthy(self) -> bool:
        """True if GET /health answers 200."""
        try:
            return (await self.http.get("/health", timeout=3.0)).status_code == 200
        except httpx.HTTPError:
            return False

    async def loaded_adapters(self) -> list[str] | None:
        """Adapter names vLLM has registered, or None if vLLM did not answer."""
        try:
            resp = await self.http.get("/v1/models", timeout=3.0)
            resp.raise_for_status()
            data = resp.json().get("data", [])
        except (httpx.HTTPError, ValueError, AttributeError):
            return None
        return sorted(m["id"] for m in data if isinstance(m, dict) and m.get("parent") and "id" in m)

    async def load(self) -> VllmLoad:
        """In-flight requests and active adapters (zero/empty if /metrics does not answer)."""
        try:
            resp = await self.http.get("/metrics", timeout=3.0)
            resp.raise_for_status()
        except httpx.HTTPError:
            return VllmLoad()
        return parse_metrics(resp.text)

    async def load_adapter(self, name: str, path: str, inplace: bool = False) -> None:
        """Register (or, with inplace, replace) a LoRA adapter. Raises VllmError on refusal."""
        body = {"lora_name": name, "lora_path": path, "load_inplace": inplace}
        try:
            resp = await self.http.post("/v1/load_lora_adapter", json=body, timeout=120.0)
        except httpx.HTTPError as e:
            raise VllmError(f"load {name}: {type(e).__name__}: {e}") from None
        if resp.status_code == 400 and "already been loaded" in resp.text and not inplace:
            return await self.load_adapter(name, path, inplace=True)
        if resp.status_code != 200:
            raise VllmError(f"load {name}: HTTP {resp.status_code} {resp.text[:300]}")

    async def probe(self, model: str, timeout: float = 120.0) -> None:
        """One chat completion of a single token with `model`; raises VllmError if it fails.

        Proves the adapter really serves (weights load onto the GPU, shapes match the base).
        """
        body = {
            "model": model,
            "messages": [{"role": "user", "content": "Hello"}],
            "max_tokens": 1,
            "temperature": 0,
        }
        try:
            resp = await self.http.post("/v1/chat/completions", json=body, timeout=timeout)
        except httpx.HTTPError as e:
            raise VllmError(f"test request to {model}: {type(e).__name__}: {e}") from None
        if resp.status_code != 200:
            raise VllmError(f"test request to {model}: HTTP {resp.status_code} {resp.text[:300]}")
        try:
            choices = resp.json()["choices"]
        except (ValueError, KeyError, TypeError):
            choices = None
        if not choices:
            raise VllmError(f"test request to {model}: answer has no choices: {resp.text[:200]}")

    async def unload_adapter(self, name: str) -> None:
        """Unregister an adapter; an adapter vLLM does not know is not an error."""
        try:
            resp = await self.http.post("/v1/unload_lora_adapter", json={"lora_name": name}, timeout=30.0)
        except httpx.HTTPError as e:
            raise VllmError(f"unload {name}: {type(e).__name__}: {e}") from None
        if resp.status_code not in (200, 404):
            raise VllmError(f"unload {name}: HTTP {resp.status_code} {resp.text[:300]}")
