"""Route `base` and adapter chat requests to a GPU worker's vLLM (SPEC.md, "Chat routing")."""

from __future__ import annotations

import asyncio
import time
from collections import defaultdict
from typing import Any

import httpx

from .config import Settings
from .db import Database
from .errors import APIError, RecentErrors
from .identity import User, adapter_owner, can_use_adapter
from .timing import Timing
from .workers import Worker, WorkerRegistry

NO_GPU = "no GPU is available right now"


# httpx connection pools slow down sharply with hundreds of concurrent requests on one client,
# so each worker gets a few clients of its own and requests are spread over them.
CLIENTS_PER_WORKER = 4


class Router:
    """Chooses a worker, enforces the in-flight caps and forwards the request with httpx."""

    def __init__(self, settings: Settings, db: Database, workers: WorkerRegistry, recent_errors: RecentErrors,
                 transport: httpx.AsyncBaseTransport | None = None) -> None:
        self.settings = settings
        self.db = db
        self.workers = workers
        self.recent_errors = recent_errors
        self.transport = transport  # tests inject a fake vLLM here
        self.user_inflight: dict[str, int] = defaultdict(int)
        self._clients: dict[str, list[httpx.AsyncClient]] = {}
        self._turn = 0

    def _new_client(self) -> httpx.AsyncClient:
        return httpx.AsyncClient(
            timeout=httpx.Timeout(self.settings.vllm_timeout_s, connect=5.0, pool=30.0),
            limits=httpx.Limits(max_connections=256, max_keepalive_connections=64, keepalive_expiry=30),
            headers={"Authorization": f"Bearer {self.settings.worker_token}"},
            transport=self.transport,
        )

    def client_for(self, worker: Worker) -> httpx.AsyncClient:
        """One of this worker's pooled clients, in turn."""
        pool = self._clients.get(worker.vllm_url)
        if pool is None:
            pool = self._clients[worker.vllm_url] = [self._new_client() for _ in range(CLIENTS_PER_WORKER)]
        self._turn += 1
        return pool[self._turn % len(pool)]

    async def close(self) -> None:
        for pool in self._clients.values():
            for client in pool:
                await client.aclose()
        self._clients.clear()

    # ----- access --------------------------------------------------------------------------

    def check_model(self, user: User, model: str) -> None:
        """Raise 403/404 unless `model` is `base` or an existing adapter this user may use."""
        if model == "base":
            return
        if adapter_owner(model) is None:
            raise APIError(
                404, "model_not_found", f"Unknown model '{model}'. Use 'base', 'claude', or an id from ws.adapters()."
            )
        if not can_use_adapter(user, model):
            raise APIError(403, "forbidden", f"You cannot use '{model}': it belongs to another table.")
        if not self.db.one("SELECT id FROM adapters WHERE id = ?", (model,)):
            raise APIError(404, "model_not_found", f"There is no adapter called '{model}' (yet).")

    def served_as(self, model: str) -> str:
        """The name vLLM serves `model` under. An adapter from the training cache shares another
        adapter's archive, so requests for it go to that adapter: one LoRA slot per archive."""
        if model == "base":
            return model
        target = self.db.scalar("SELECT serve_id FROM adapters WHERE id = ?", (model,))
        return str(target) if target else model

    # ----- forwarding ----------------------------------------------------------------------

    async def forward(self, user: User, body: dict[str, Any]) -> tuple[dict[str, Any], Timing]:
        """Send the request to a worker. Returns vLLM's response (with `model` set back) and its timing:
        `service_ms` is the upstream vLLM call, `wait_ms` the time spent in our own queues."""
        model = body["model"]
        self.check_model(user, model)
        served = self.served_as(model)
        body = self.limit_params(body)
        timing = Timing()
        if self.user_inflight[user.username] >= self.settings.user_inflight_cap:
            waited = time.perf_counter()
            await self._wait_for(lambda: self.user_inflight[user.username] < self.settings.user_inflight_cap,
                                 self.settings.capacity_wait_s,
                                 APIError(429, "too_many_requests",
                                          f"You already have {self.settings.user_inflight_cap} requests in flight. "
                                          "Wait for some to finish.", retry_after=2))
            timing.add_wait(waited)
        self.user_inflight[user.username] += 1
        try:
            tried: set[str] = set()
            for attempt in range(2):
                try:
                    worker = await self._pick(served, exclude=tried, timing=timing)
                except APIError as err:
                    raise _renamed(err, served, model) from None
                tried.add(worker.id)
                try:
                    data = await self._send(worker, served, body, timing)
                    data["model"] = model
                    return data, timing
                except APIError as err:
                    raise _renamed(err, served, model) from None
                except _Retryable as exc:
                    if not exc.worker_at_fault:
                        tried.discard(worker.id)
                    if attempt == 1 or not any(w.id not in tried for w in self.workers.healthy()):
                        raise APIError(503, "gpu_error", f"The GPU did not answer ({exc}). Retrying helps.",
                                       retry_after=2) from None
            raise AssertionError("unreachable")
        finally:
            self.user_inflight[user.username] -= 1
            if self.user_inflight[user.username] <= 0:
                del self.user_inflight[user.username]
            await self.workers.notify()

    def limit_params(self, body: dict[str, Any]) -> dict[str, Any]:
        """Keep one request to one bounded answer: n=1, max_tokens default 512 and at most 1024,
        no best_of and no logprobs (each multiplies the GPU work one request can cause)."""
        payload = {k: v for k, v in body.items() if k not in ("best_of", "logprobs", "top_logprobs")}
        payload["n"] = 1
        requested = payload.pop("max_completion_tokens", None) or payload.get("max_tokens")
        if requested is None:
            requested = self.settings.chat_default_max_tokens
        if isinstance(requested, bool) or not isinstance(requested, (int, float)) or requested < 1:
            raise APIError(400, "invalid_request", "'max_tokens' must be a positive whole number.")
        payload["max_tokens"] = min(int(requested), self.settings.chat_max_tokens)
        if self.settings.vllm_stop_token_ids:
            # vLLM extension: end the reply at any turn boundary, not only at the model's EOS.
            payload["stop_token_ids"] = list(self.settings.vllm_stop_token_ids)
        return payload

    async def _send(self, worker: Worker, model: str, body: dict[str, Any], timing: Timing) -> dict[str, Any]:
        payload = dict(body)
        payload["model"] = self.settings.base_model if model == "base" else model
        worker.inflight += 1
        if model != "base":
            worker.last_used[model] = time.monotonic()
        sent = time.perf_counter()
        try:
            resp = await self.client_for(worker).post(f"{worker.vllm_url}/v1/chat/completions", json=payload)
            timing.service_ms = int((time.perf_counter() - sent) * 1000)
        except httpx.TimeoutException:
            self.recent_errors.add("router", f"timeout from {worker.id}")
            raise APIError(504, "gpu_timeout", "The GPU took too long to answer.", retry_after=2) from None
        except httpx.HTTPError as exc:
            self.recent_errors.add("router", f"{worker.id}: {type(exc).__name__}: {exc}")
            raise _Retryable(type(exc).__name__) from None
        finally:
            worker.inflight -= 1
        if resp.status_code >= 500:
            self.recent_errors.add("router", f"{worker.id}: HTTP {resp.status_code}: {resp.text[:200]}")
            raise _Retryable(f"HTTP {resp.status_code}")
        try:
            data = resp.json()
        except ValueError:
            raise _Retryable("invalid JSON from vLLM") from None
        if resp.status_code >= 400:
            message = _vllm_message(data) or f"HTTP {resp.status_code}"
            if resp.status_code == 404 and model != "base":
                # The worker no longer has it (restarted, evicted): forget it so the next call reloads.
                worker.loaded_adapters.discard(model)
                raise _Retryable("adapter not loaded", worker_at_fault=False)
            raise APIError(400 if resp.status_code < 500 else 502, "model_error", f"The model rejected the request: {message}")
        data["model"] = model
        usage = data.get("usage") or {}
        a, b, c = self.settings.vllm_model_ms_base if model == "base" else self.settings.vllm_model_ms_adapter
        prompt, completion = usage.get("prompt_tokens"), usage.get("completion_tokens")
        if isinstance(prompt, int) and isinstance(completion, int):
            timing.model_ms = round(a + b * prompt + c * completion)
        return data

    async def _pick(self, model: str, exclude: set[str], timing: Timing) -> Worker:
        """Choose a worker for `model`, loading the adapter on another worker when needed.

        - A worker holding the model with room (fewest in flight) is used at once.
        - If no healthy worker holds the adapter, or every one that does is full while another
          healthy worker has room, the least-loaded healthy worker without it (pending loads count
          as load) is asked to load it, and the request waits for whichever frees up first.
        - 429 only when every healthy worker is full; 503 when no worker is healthy or a needed
          load does not finish in time.
        """
        start = time.perf_counter()
        load_deadline = time.monotonic() + self.settings.adapter_load_wait_s
        capacity_deadline = time.monotonic() + self.settings.capacity_wait_s
        cap = self.settings.worker_inflight_cap
        try:
            while True:
                healthy = [w for w in self.workers.healthy() if w.id not in exclude]
                if not healthy:
                    raise APIError(503, "no_gpu", NO_GPU, retry_after=10)
                candidates = healthy if model == "base" else [w for w in healthy if model in w.loaded_adapters]
                open_ = [w for w in candidates if w.inflight < cap]
                if open_:
                    return min(open_, key=lambda w: (w.inflight, w.id))
                now = time.monotonic()
                if model != "base":
                    lacking = [w for w in healthy if model not in w.loaded_adapters]
                    spare = [w for w in lacking if w.inflight < cap]
                    if lacking and (spare or not candidates):
                        pool = spare or lacking
                        if not any(model in w.pending_loads for w in pool):
                            target = min(pool, key=lambda w: (w.inflight + len(w.pending_loads),
                                                              len(w.loaded_adapters), w.id))
                            self.workers.request_load(target, model)
                        if now < load_deadline:
                            await self._wait(load_deadline - now)
                            continue
                        if not candidates:
                            raise APIError(
                                503, "adapter_not_loaded",
                                f"The adapter '{model}' could not be loaded on a GPU in time. Try again in a minute.",
                                retry_after=10)
                # Every healthy worker that could take it is full.
                if now >= capacity_deadline:
                    raise APIError(429, "gpus_busy", "Every GPU is at capacity right now; retrying shortly.",
                                   retry_after=2)
                await self._wait(capacity_deadline - now)
        finally:
            timing.add_wait(start)

    async def _wait(self, timeout: float) -> None:
        """Sleep until the worker registry changes (heartbeat, finished request) or the timeout."""
        cond = self.workers.changed
        async with cond:
            try:
                await asyncio.wait_for(cond.wait(), timeout=min(max(timeout, 0.01), 5.0))
            except TimeoutError:
                pass

    async def _wait_for(self, predicate: Any, timeout: float, error: APIError) -> None:
        deadline = time.monotonic() + timeout
        while not predicate():
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise error
            await self._wait(remaining)


class _Retryable(Exception):
    """A worker-side failure worth trying once more (on another worker if this one is at fault)."""

    def __init__(self, message: str, *, worker_at_fault: bool = True) -> None:
        super().__init__(message)
        self.worker_at_fault = worker_at_fault


def _renamed(err: APIError, served: str, model: str) -> APIError:
    """The same error, naming the model the person asked for rather than the shared adapter behind it."""
    if served != model:
        err.message = err.message.replace(served, model)
        err.args = (err.message,)
    return err


def _vllm_message(data: Any) -> str | None:
    if isinstance(data, dict):
        err = data.get("error")
        if isinstance(err, dict):
            return str(err.get("message") or "")[:300] or None
        if isinstance(err, str):
            return err[:300]
        if data.get("message"):
            return str(data["message"])[:300]
    return None
