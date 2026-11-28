"""Model "claude": Bedrock Converse (or a mock), with a temperature-0 cache and concurrency limits."""

from __future__ import annotations

import asyncio
import functools
import hashlib
import json
import time
from collections import OrderedDict, defaultdict
from concurrent.futures import ThreadPoolExecutor
from typing import Any

from .config import Settings
from .converse import (
    TranslationError,
    converse_to_openai,
    openai_to_converse,
    reasoning_blocks,
    reinsert_reasoning,
)
from .db import Database, dumps
from .errors import APIError, RecentErrors
from .timeutil import now_iso
from .timing import Timing

# Stored with a cached answer: Claude's service time the first time (milliseconds), i.e. the model
# call only, without time spent waiting in our own limiter.
ORIGINAL_LATENCY_KEY = "_workshop_original_latency_ms"


class CachedAnswer(dict):
    """A cached (or shared single-flight) OpenAI response. ``original_latency_ms`` is Claude's service
    time on the original call, so a simulated caller's patience treats Claude the same for everyone,
    not only the first person."""

    original_latency_ms: int | None = None


# Request fields that change Claude's answer; everything else (user, stream_options, ...) is ignored.
_CACHE_FIELDS = (
    "messages",
    "tools",
    "tool_choice",
    "temperature",
    "top_p",
    "max_tokens",
    "max_completion_tokens",
    "stop",
)


def cache_key(body: dict[str, Any], model_id: str, thinking: str, backend: str = "bedrock") -> str:
    """A stable hash of everything that determines the answer, including the backend and model id."""
    material = {k: body.get(k) for k in _CACHE_FIELDS if body.get(k) is not None}
    material["_backend"] = backend
    material["_model"] = model_id
    material["_thinking"] = thinking
    return hashlib.sha256(dumps(material).encode()).hexdigest()


def is_cacheable(body: dict[str, Any]) -> bool:
    """Only requests that explicitly ask for temperature 0 are cached (SPEC.md)."""
    temp = body.get("temperature")
    return isinstance(temp, (int, float)) and not isinstance(temp, bool) and float(temp) == 0.0


class ThinkingStore:
    """Reasoning blocks Claude produced before its tool calls, keyed by tool call id (bounded LRU)."""

    def __init__(self, size: int = 20_000) -> None:
        self._items: OrderedDict[str, list[dict[str, Any]]] = OrderedDict()
        self._size = size

    def put(self, tool_use_ids: list[str], blocks: list[dict[str, Any]]) -> None:
        if not blocks or not tool_use_ids:
            return
        self._items[tool_use_ids[0]] = blocks
        while len(self._items) > self._size:
            self._items.popitem(last=False)

    def get(self, tool_use_id: str) -> list[dict[str, Any]] | None:
        return self._items.get(tool_use_id)


class _Limiter:
    """A room-wide cap plus a per-user cap, with a bounded wait."""

    def __init__(self, room: int, per_user: int) -> None:
        self.room = asyncio.Semaphore(room)
        self.per_user = per_user
        self.users: dict[str, asyncio.Semaphore] = defaultdict(lambda: asyncio.Semaphore(self.per_user))
        self.in_flight = 0

    async def acquire(self, user: str, wait_s: float) -> None:
        deadline = time.monotonic() + wait_s
        user_sem = self.users[user]
        try:
            await asyncio.wait_for(user_sem.acquire(), timeout=max(0.0, deadline - time.monotonic()))
        except TimeoutError:
            raise APIError(
                429,
                "too_many_requests",
                f"You already have {self.per_user} Claude requests in flight. Wait for them to finish.",
                retry_after=2,
            ) from None
        try:
            await asyncio.wait_for(self.room.acquire(), timeout=max(0.0, deadline - time.monotonic()))
        except TimeoutError:
            user_sem.release()
            raise APIError(
                429, "claude_busy", "Claude is busy for the whole room right now; retrying shortly helps.", retry_after=3
            ) from None
        self.in_flight += 1

    def release(self, user: str) -> None:
        self.in_flight -= 1
        self.room.release()
        self.users[user].release()


@functools.cache
def _load_mock_policy() -> Any:
    try:
        from bankdesk import mock_policy  # type: ignore[attr-defined]

        return mock_policy.respond
    except Exception:  # noqa: BLE001 - any import problem means "no policy yet"
        return None


def mock_reply(model: str, messages: list[dict[str, Any]], tools: list[dict[str, Any]] | None) -> dict[str, Any]:
    """Assistant message from `bankdesk.mock_policy.respond`, or a short canned reply."""
    respond = _load_mock_policy()
    if respond is not None:
        message = dict(respond(model, messages, tools))
        message.setdefault("role", "assistant")
        return message
    last_user = next((m for m in reversed(messages) if m.get("role") == "user"), None)
    heard = last_user.get("content") if last_user else ""
    heard = heard if isinstance(heard, str) else "(non-text content)"
    return {"role": "assistant", "content": f"[mock {model}] I heard: {heard[:200]}"}


class ClaudeService:
    """Handles `model: claude` requests."""

    def __init__(self, settings: Settings, db: Database, recent_errors: RecentErrors) -> None:
        self.settings = settings
        self.db = db
        self.recent_errors = recent_errors
        self.limiter = _Limiter(settings.claude_max_concurrency, settings.claude_per_user)
        self.thinking = ThinkingStore()
        self._executor = ThreadPoolExecutor(max_workers=settings.claude_max_concurrency, thread_name_prefix="bedrock")
        self._client: Any = None
        self._flights: dict[str, asyncio.Future[tuple[dict[str, Any], int]]] = {}
        self.last_error: str | None = None

    def close(self) -> None:
        self._executor.shutdown(wait=False, cancel_futures=True)

    # ----- public --------------------------------------------------------------------------

    @property
    def available(self) -> bool:
        return self.settings.claude_backend == "mock" or self._bedrock_client_or_none() is not None

    def cache_entries(self) -> int:
        return int(self.db.scalar("SELECT COUNT(*) FROM claude_cache") or 0)

    def usage(self) -> list[dict[str, Any]]:
        return self.db.all("SELECT * FROM claude_usage ORDER BY requests DESC")

    def usage_totals(self) -> dict[str, int]:
        row = self.db.one(
            "SELECT COALESCE(SUM(requests),0) AS requests, COALESCE(SUM(cache_hits),0) AS cache_hits,"
            " COALESCE(SUM(input_tokens),0) AS input_tokens, COALESCE(SUM(output_tokens),0) AS output_tokens,"
            " COALESCE(SUM(errors),0) AS errors FROM claude_usage"
        )
        return {k: int(v) for k, v in (row or {}).items()}

    async def complete(self, user: str, body: dict[str, Any]) -> tuple[dict[str, Any], bool, Timing]:
        """Answer an OpenAI chat request with Claude. Returns (OpenAI response, cache hit, timing).

        Identical cacheable requests (temperature 0) are answered from the cache, and when several
        arrive while the first is still being answered they share that one backend call.
        """
        thinking = self.settings.claude_thinking == "on"
        try:
            request = openai_to_converse(
                body,
                model_id=self.settings.bedrock_model_id,
                thinking=thinking,
                send_sampling=self.settings.claude_sampling == "send",
                default_max_tokens=self.settings.claude_default_max_tokens,
                max_tokens_cap=self.settings.claude_max_tokens,
            )
        except TranslationError as exc:
            raise APIError(400, "invalid_request", str(exc)) from None

        key = None
        if is_cacheable(body):
            key = cache_key(body, self.settings.bedrock_model_id, self.settings.claude_thinking,
                            self.settings.claude_backend)
            cached = self.db.one("SELECT response FROM claude_cache WHERE key = ?", (key,))
            if cached is not None:
                self._count(user, cache_hit=True)
                answer = CachedAnswer(json.loads(cached["response"]))
                answer.original_latency_ms = answer.pop(ORIGINAL_LATENCY_KEY, None)
                return answer, True, Timing(service_ms=answer.original_latency_ms)
            leader = self._flights.get(key)
            if leader is not None:
                # The same request is being answered right now: share that answer.
                response, service_ms = await asyncio.shield(leader)
                self._count(user, cache_hit=True)
                shared = CachedAnswer(json.loads(json.dumps(response)))
                shared.original_latency_ms = service_ms
                return shared, True, Timing(service_ms=service_ms)
            flight: asyncio.Future[tuple[dict[str, Any], int]] = asyncio.get_running_loop().create_future()
            self._flights[key] = flight
        try:
            response, timing = await self._call(user, body, request, thinking)
        except BaseException as exc:
            if key is not None:
                self._flights.pop(key, None)
                # Requests sharing this call get the same error (or a retryable one if it was cancelled).
                shared_error = exc if isinstance(exc, Exception) else APIError(
                    503, "claude_unavailable", "Claude did not answer; please retry.", retry_after=1)
                flight.set_exception(shared_error)
                flight.exception()  # mark as retrieved, so asyncio does not warn when nobody was waiting
            raise
        usage = response.get("usage") or {}
        self._count(user, input_tokens=usage.get("prompt_tokens", 0), output_tokens=usage.get("completion_tokens", 0))
        if key is not None:
            self._flights.pop(key, None)
            flight.set_result((response, timing.service_ms or 0))
            if response["choices"][0].get("finish_reason") != "length":
                stored = {**response, ORIGINAL_LATENCY_KEY: timing.service_ms}
                self.db.run(
                    "INSERT OR REPLACE INTO claude_cache(key, response, created_at) VALUES (?,?,?)",
                    (key, dumps(stored), now_iso()),
                )
        return response, False, timing

    async def _call(self, user: str, body: dict[str, Any], request: dict[str, Any],
                    thinking: bool) -> tuple[dict[str, Any], Timing]:
        """Wait for a slot in our limiter (counted as wait), then call the backend (counted as service)."""
        timing = Timing()
        waited = time.perf_counter()
        await self.limiter.acquire(user, self.settings.claude_wait_s)
        timing.add_wait(waited)
        try:
            started = time.perf_counter()
            if self.settings.claude_backend == "mock":
                response = await self._mock(body)
                timing.service_ms = int((time.perf_counter() - started) * 1000)
            else:
                if thinking:
                    reinsert_reasoning(request, self.thinking.get)
                raw, timing.service_ms = await self._bedrock(request, user)
                blocks, ids = reasoning_blocks(raw)
                self.thinking.put(ids, blocks)
                response = converse_to_openai(raw, model="claude")
        finally:
            self.limiter.release(user)
        return response, timing

    # ----- backends ------------------------------------------------------------------------

    async def _mock(self, body: dict[str, Any]) -> dict[str, Any]:
        if self.settings.claude_mock_latency_s > 0:
            await asyncio.sleep(self.settings.claude_mock_latency_s)
        message = mock_reply("claude", body["messages"], body.get("tools"))
        finish = "tool_calls" if message.get("tool_calls") else "stop"
        prompt_tokens = sum(len(str(m.get("content") or "")) // 4 for m in body["messages"])
        completion_tokens = len(str(message.get("content") or "")) // 4 + 1
        return {
            "id": f"chatcmpl-mock-{int(time.time() * 1000)}",
            "object": "chat.completion",
            "created": int(time.time()),
            "model": "claude",
            "choices": [{"index": 0, "message": message, "finish_reason": finish}],
            "usage": {
                "prompt_tokens": prompt_tokens,
                "completion_tokens": completion_tokens,
                "total_tokens": prompt_tokens + completion_tokens,
            },
        }

    def _bedrock_client_or_none(self) -> Any:
        if self._client is None:
            try:
                import boto3
                from botocore.config import Config

                self._client = boto3.client(
                    "bedrock-runtime",
                    region_name=self.settings.aws_region,
                    config=Config(
                        max_pool_connections=self.settings.claude_max_concurrency + 4,
                        retries={"max_attempts": 3, "mode": "adaptive"},
                        connect_timeout=10,
                        read_timeout=180,
                    ),
                )
            except Exception as exc:  # noqa: BLE001
                self.last_error = f"cannot create Bedrock client: {exc}"
                return None
        return self._client

    async def _bedrock(self, request: dict[str, Any], user: str) -> tuple[dict[str, Any], int]:
        """Call Bedrock Converse in a thread. Returns (response, milliseconds the call took)."""
        client = self._bedrock_client_or_none()
        if client is None:
            raise APIError(503, "claude_unavailable", "Claude is not available right now.", retry_after=10)
        loop = asyncio.get_running_loop()

        def timed_call() -> tuple[dict[str, Any], int]:
            # Timed inside the thread, so a busy thread pool is not counted as Claude's time.
            started = time.perf_counter()
            result = client.converse(**request)
            return result, int((time.perf_counter() - started) * 1000)

        try:
            return await loop.run_in_executor(self._executor, timed_call)
        except Exception as exc:  # noqa: BLE001 - botocore errors are mapped below
            self._count(user, error=True)
            raise self._map_error(exc, user) from None

    def _map_error(self, exc: Exception, user: str) -> APIError:
        code = ""
        message = str(exc)
        response = getattr(exc, "response", None)
        if isinstance(response, dict):
            code = (response.get("Error") or {}).get("Code", "")
            message = (response.get("Error") or {}).get("Message", message)
        self.last_error = f"{code or type(exc).__name__}: {message}"
        self.recent_errors.add("bedrock", self.last_error, user)
        if code in ("ThrottlingException", "ServiceQuotaExceededException", "TooManyRequestsException"):
            return APIError(429, "claude_throttled", "Claude is rate-limited right now; retrying shortly.", retry_after=5)
        if code == "ValidationException":
            return APIError(400, "invalid_request", f"Claude rejected the request: {message}")
        if code in ("ModelNotReadyException", "ServiceUnavailableException", "ModelTimeoutException"):
            return APIError(503, "claude_unavailable", "Claude is temporarily unavailable; retrying.", retry_after=5)
        if code in ("AccessDeniedException", "UnrecognizedClientException", "ResourceNotFoundException"):
            return APIError(502, "claude_misconfigured", "The workshop cannot reach Claude (an organiser must fix access).")
        return APIError(502, "claude_error", f"Claude request failed: {message[:200]}")

    def _count(self, user: str, *, cache_hit: bool = False, input_tokens: int = 0, output_tokens: int = 0,
               error: bool = False) -> None:
        self.db.run(
            """INSERT INTO claude_usage(user, requests, cache_hits, input_tokens, output_tokens, errors)
               VALUES (?, ?, ?, ?, ?, ?)
               ON CONFLICT(user) DO UPDATE SET requests = requests + excluded.requests,
                   cache_hits = cache_hits + excluded.cache_hits,
                   input_tokens = input_tokens + excluded.input_tokens,
                   output_tokens = output_tokens + excluded.output_tokens,
                   errors = errors + excluded.errors""",
            (user, 0 if error else 1, int(cache_hit), int(input_tokens), int(output_tokens), int(error)),
        )
