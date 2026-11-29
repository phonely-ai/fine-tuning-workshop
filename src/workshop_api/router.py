"""Route `base` and adapter chat requests to a GPU worker's vLLM (SPEC.md, "Chat routing")."""

from __future__ import annotations

import asyncio
import heapq
import json
import time
from collections import defaultdict
from typing import Any

import aiohttp
import httpx

from .config import Settings
from .db import Database
from .errors import APIError, RecentErrors
from .identity import User, adapter_owner, can_use_adapter
from .timing import Timing
from .workers import Worker, WorkerRegistry

NO_GPU = "no GPU is available right now"
SHARED_PREFIX = "shared/"
# Spreading a busy shared adapter to more GPUs (Router._spread): when its least busy holder has this many
# requests in flight and another GPU has at least SPREAD_MARGIN fewer, load it there; at most
# SPREAD_PARALLEL loads of one adapter at a time, and at most one new load every SPREAD_EVERY_S.
SPREAD_AT = 8
SPREAD_MARGIN = 4
SPREAD_PARALLEL = 16
SPREAD_EVERY_S = 0.1


class Router:
    """Chooses a worker, enforces the in-flight caps and forwards the request to its vLLM.

    Requests go out through one aiohttp session: its connection pool hands out an idle connection
    without scanning the others, and its HTTP parser is compiled. (httpx's pool checked every pooled
    connection, polling each socket, on every request: under load that was most of the API's CPU.)
    Tests inject a fake vLLM as an httpx transport (`transport`), which switches to httpx.
    """

    def __init__(self, settings: Settings, db: Database, workers: WorkerRegistry, recent_errors: RecentErrors,
                 transport: httpx.AsyncBaseTransport | None = None) -> None:
        self.settings = settings
        self.db = db
        self.workers = workers
        self.recent_errors = recent_errors
        self.transport = transport  # tests inject a fake vLLM here (then requests go through httpx)
        self.user_inflight: dict[str, int] = defaultdict(int)
        self._session: aiohttp.ClientSession | None = None
        self._test_client: httpx.AsyncClient | None = None
        # Waiting requests (see "waiting" below): key -> heap of (arrival, ticket, future).
        self._waiting: dict[str, list[Any]] = {}
        self._user_waiting: dict[str, list[Any]] = {}
        self._arrivals = 0
        self._ticket = 0
        self._spread_at: dict[str, float] = {}  # shared adapter -> when it last asked a GPU to load it
        workers.on_change(self.wake_all)

    def _http(self) -> aiohttp.ClientSession:
        """The session for every worker's vLLM (created on first use, inside the running event loop)."""
        if self._session is None or self._session.closed:
            self._session = aiohttp.ClientSession(
                # No pool limit: the router's own caps bound the requests to each worker. Idle connections
                # are dropped after 4 s, before vLLM's server closes them (5 s), so a request never goes out
                # on a connection the server is closing.
                connector=aiohttp.TCPConnector(limit=0, keepalive_timeout=4.0),
                timeout=aiohttp.ClientTimeout(total=self.settings.vllm_timeout_s, sock_connect=5.0),
                headers={"Authorization": f"Bearer {self.settings.worker_token}"},
            )
        return self._session

    async def _post(self, url: str, payload: dict[str, Any]) -> tuple[int, bytes]:
        """POST JSON to a vLLM; returns (status, body). Raises TimeoutError, or aiohttp/httpx errors."""
        if self.transport is not None:
            if self._test_client is None or self._test_client._transport is not self.transport:
                self._test_client = httpx.AsyncClient(
                    timeout=httpx.Timeout(self.settings.vllm_timeout_s, connect=5.0), transport=self.transport,
                    headers={"Authorization": f"Bearer {self.settings.worker_token}"})
            try:
                resp = await self._test_client.post(url, json=payload)
            except httpx.TimeoutException as exc:
                raise TimeoutError(str(exc)) from None
            return resp.status_code, resp.content
        async with self._http().post(url, json=payload) as resp:
            return resp.status, await resp.read()

    async def close(self) -> None:
        if self._session is not None:
            await self._session.close()
            self._session = None
        if self._test_client is not None:
            await self._test_client.aclose()
            self._test_client = None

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
            arrival = self._arrival()
            deadline = time.monotonic() + self.settings.capacity_wait_s
            while self.user_inflight[user.username] >= self.settings.user_inflight_cap:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise APIError(429, "too_many_requests",
                                   f"You already have {self.settings.user_inflight_cap} requests in flight. "
                                   "Wait for some to finish.", retry_after=2)
                await self._wait(self._user_waiting, user.username, arrival, remaining)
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
            self._wake_key(self._user_waiting, user.username)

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
            status, raw = await self._post(f"{worker.vllm_url}/v1/chat/completions", payload)
            timing.service_ms = int((time.perf_counter() - sent) * 1000)
        except TimeoutError:
            self.recent_errors.add("router", f"timeout from {worker.id}")
            raise APIError(504, "gpu_timeout", "The GPU took too long to answer.", retry_after=2) from None
        except (aiohttp.ClientError, httpx.HTTPError, OSError) as exc:
            self.recent_errors.add("router", f"{worker.id}: {type(exc).__name__}: {exc}")
            raise _Retryable(type(exc).__name__) from None
        finally:
            worker.inflight -= 1
            # One slot freed: wake the longest-waiting request this worker can serve (not all of them).
            self._wake_first(self._waiting, lambda m: m == "base" or m in worker.loaded_adapters)
        if status >= 500:
            self.recent_errors.add("router", f"{worker.id}: HTTP {status}: {raw[:200].decode(errors='replace')}")
            raise _Retryable(f"HTTP {status}")
        try:
            data = json.loads(raw)
        except ValueError:
            raise _Retryable("invalid JSON from vLLM") from None
        if status >= 400:
            message = _vllm_message(data) or f"HTTP {status}"
            if status == 404 and model != "base":
                # The worker no longer has it (restarted, evicted): forget it so the next call reloads.
                worker.loaded_adapters.discard(model)
                raise _Retryable("adapter not loaded", worker_at_fault=False)
            if status == 429:  # the GPU is overloaded: the SDK waits and tries again
                raise APIError(429, "gpus_busy", "The GPU is overloaded right now; retrying shortly.", retry_after=2)
            raise APIError(400, "model_error", f"The model rejected the request: {message}")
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
        - A waiting request keeps its place: requests are woken oldest first (see `_wait`).
        """
        start = time.perf_counter()
        load_deadline = time.monotonic() + self.settings.adapter_load_wait_s
        capacity_deadline = time.monotonic() + self.settings.capacity_wait_s
        cap = self.settings.worker_inflight_cap
        arrival: int | None = None
        try:
            while True:
                healthy = [w for w in self.workers.healthy() if w.id not in exclude]
                if not healthy:
                    raise APIError(503, "no_gpu", NO_GPU, retry_after=10)
                candidates = healthy if model == "base" else [w for w in healthy if model in w.loaded_adapters]
                open_ = [w for w in candidates if w.inflight < cap]
                # A request arriving while others wait for this model queues behind them (no overtaking).
                if open_ and (arrival is not None or not self._has_waiters(model)):
                    chosen = min(open_, key=lambda w: (w.inflight, w.id))
                    if model.startswith(SHARED_PREFIX) and chosen.inflight >= SPREAD_AT:
                        self._spread(model, healthy, chosen.inflight)
                    return chosen
                now = time.monotonic()
                if open_:  # free room, but earlier requests for this model are about to take it
                    arrival = self._arrival()
                    await self._wait(self._waiting, model, arrival, capacity_deadline - now)
                    continue
                if model.startswith(SHARED_PREFIX):  # every holder is full: load it on more GPUs, several at once
                    self._spread(model, healthy, cap)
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
                            arrival = arrival if arrival is not None else self._arrival()
                            await self._wait(self._waiting, model, arrival, load_deadline - now)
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
                arrival = arrival if arrival is not None else self._arrival()
                await self._wait(self._waiting, model, arrival, capacity_deadline - now)
        finally:
            timing.add_wait(start)

    def _spread(self, model: str, healthy: list[Worker], busiest: int) -> None:
        """A shared adapter (everyone evaluates it) whose least busy holder has SPREAD_AT requests or more
        is loaded on the least busy worker without it, when that worker is clearly less busy: a few loads
        at a time, at most every SPREAD_EVERY_S. The request itself does not wait for the load. Without
        this a shared adapter moved to another GPU only when its holders were full (the per-worker cap), so
        with a GPU per person the whole room's calls to it piled onto a dozen GPUs while the rest idled.
        A person's own adapter stays on the GPU that trained it."""
        now = time.monotonic()
        if now - self._spread_at.get(model, 0.0) < SPREAD_EVERY_S:
            return
        self._spread_at[model] = now
        pending = 0
        target: Worker | None = None
        for w in healthy:
            if model in w.pending_loads:
                pending += 1
            elif model not in w.loaded_adapters and (target is None or (w.inflight + len(w.pending_loads), w.id) <
                                                      (target.inflight + len(target.pending_loads), target.id)):
                target = w
        if target is not None and pending < SPREAD_PARALLEL and target.inflight + SPREAD_MARGIN <= busiest:
            self.workers.request_load(target, model)

    # ----- waiting ---------------------------------------------------------------------------
    # Requests that cannot go yet wait in queues ordered by arrival: `_waiting` per model they need
    # ("base" or an adapter), `_user_waiting` per person over their in-flight cap. A finished request
    # wakes the one oldest waiter it made room for; a change to the pool (a worker joins, leaves, loads
    # an adapter or becomes healthy) wakes them all to look again. Waking every waiter on every finished
    # request instead costs (waiters x requests per second) wake-ups: with 12 GPUs and a full room that
    # is more than one event loop can do.

    def _arrival(self) -> int:
        self._arrivals += 1
        return self._arrivals

    async def _wait(self, queues: dict[str, list[Any]], key: str, arrival: int, timeout: float) -> None:
        """Sleep until woken or `timeout` (at most 5 s, so every waiter looks again now and then)."""
        future: asyncio.Future[None] = asyncio.get_running_loop().create_future()
        self._ticket += 1
        heapq.heappush(queues.setdefault(key, []), (arrival, self._ticket, future))
        try:
            await asyncio.wait_for(future, timeout=min(max(timeout, 0.01), 5.0))
        except TimeoutError:
            pass

    @staticmethod
    def _wake_first(queues: dict[str, list[Any]], eligible: Any) -> None:
        """Wake the oldest live waiter among the queues whose key is `eligible(key)`."""
        best_key, best = None, None
        for key in list(queues):
            heap = queues[key]
            while heap and heap[0][2].done():  # timed out or already woken
                heapq.heappop(heap)
            if not heap:
                del queues[key]
                continue
            if eligible(key) and (best is None or heap[0][:2] < best[:2]):
                best_key, best = key, heap[0]
        if best_key is not None:
            heapq.heappop(queues[best_key])[2].set_result(None)

    @staticmethod
    def _wake_key(queues: dict[str, list[Any]], key: str) -> None:
        """Wake the oldest live waiter in one queue."""
        heap = queues.get(key)
        while heap:
            future = heapq.heappop(heap)[2]
            if not future.done():
                future.set_result(None)
                break
        if heap is not None and not heap:
            del queues[key]

    def _has_waiters(self, model: str) -> bool:
        """True while earlier requests for this model are waiting (then a new one queues behind them)."""
        return any(not entry[2].done() for entry in self._waiting.get(model, ()))

    def wake_all(self) -> None:
        """The pool changed: every request waiting for a worker looks again, oldest first (each keeps its place).
        People over their own in-flight cap are not woken: only their own finished requests make room."""
        entries = sorted(e for heap in self._waiting.values() for e in heap if not e[2].done())
        self._waiting.clear()
        for _, _, future in entries:
            future.set_result(None)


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
