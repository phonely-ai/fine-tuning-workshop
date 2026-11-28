"""ClaudeService with a stand-in Bedrock client: request shape, cache, limits, errors, thinking blocks."""

from __future__ import annotations

import asyncio
import threading
import time
from pathlib import Path
from typing import Any

import pytest
from api_test_helpers import make_settings
from botocore.exceptions import ClientError

from workshop_api.claude import ClaudeService, cache_key, is_cacheable
from workshop_api.db import Database
from workshop_api.errors import APIError, RecentErrors

TOOLS = [{"type": "function", "function": {"name": "transfer", "parameters": {"type": "object", "properties": {}}}}]


class FakeBedrock:
    """Records converse() calls and answers with a canned response (or raises)."""

    def __init__(self, delay_s: float = 0.0) -> None:
        self.calls: list[dict[str, Any]] = []
        self.delay_s = delay_s
        self.error: Exception | None = None
        self.response: dict[str, Any] = {
            "output": {"message": {"role": "assistant", "content": [{"text": "Hello from Claude"}]}},
            "stopReason": "end_turn",
            "usage": {"inputTokens": 12, "outputTokens": 4, "totalTokens": 16},
        }
        self._lock = threading.Lock()

    def converse(self, **kwargs: Any) -> dict[str, Any]:
        with self._lock:
            self.calls.append(kwargs)
        if self.delay_s:
            time.sleep(self.delay_s)
        if self.error is not None:
            raise self.error
        return self.response


def service(tmp_path: Path, fake: FakeBedrock, **overrides: Any) -> ClaudeService:
    settings = make_settings(tmp_path, claude_backend="bedrock", **overrides)
    settings.data_dir.mkdir(parents=True, exist_ok=True)
    svc = ClaudeService(settings, Database(settings.db_path), RecentErrors())
    svc._client = fake
    return svc


def body(**extra: Any) -> dict[str, Any]:
    return {"model": "claude", "messages": [{"role": "user", "content": "hi"}], **extra}


def test_cacheable_only_at_temperature_zero() -> None:
    assert is_cacheable({"temperature": 0}) and is_cacheable({"temperature": 0.0})
    assert not is_cacheable({}) and not is_cacheable({"temperature": 0.5}) and not is_cacheable({"temperature": False})
    assert cache_key(body(temperature=0), "m", "off") == cache_key(body(temperature=0, user="x"), "m", "off")
    assert cache_key(body(temperature=0), "m", "off") != cache_key(body(temperature=0), "m", "on")


def test_cache_key_includes_backend_and_model_id() -> None:
    b = body(temperature=0)
    assert cache_key(b, "m", "off", "mock") != cache_key(b, "m", "off", "bedrock")
    assert cache_key(b, "m1", "off", "bedrock") != cache_key(b, "m2", "off", "bedrock")


async def test_mock_answers_are_not_served_to_bedrock(tmp_path: Path) -> None:
    """A cache filled in dev mode (mock) must not answer real Claude requests on the same DATA_DIR."""
    fake = FakeBedrock()
    mock = service(tmp_path, fake)
    mock.settings.claude_backend = "mock"
    await mock.complete("u", body(temperature=0))
    mock.settings.claude_backend = "bedrock"
    _, hit, _ = await mock.complete("u", body(temperature=0))
    assert not hit and len(fake.calls) == 1
    mock.close()


async def test_identical_requests_in_flight_share_one_call(tmp_path: Path) -> None:
    fake = FakeBedrock(delay_s=0.3)
    svc = service(tmp_path, fake)
    results = await asyncio.gather(*(svc.complete(f"u{i}", body(temperature=0)) for i in range(5)))
    assert len(fake.calls) == 1
    hits = [hit for _, hit, _ in results]
    assert hits.count(False) == 1 and hits.count(True) == 4
    assert all(r[0]["choices"] == results[0][0]["choices"] for r in results)
    assert all(t.service_ms >= 300 for _, _, t in results)  # followers report the original service time
    # Not shared at other temperatures.
    await asyncio.gather(*(svc.complete(f"u{i}", body(temperature=1)) for i in range(3)))
    assert len(fake.calls) == 4
    svc.close()


async def test_shared_call_error_reaches_every_waiter(tmp_path: Path) -> None:
    fake = FakeBedrock(delay_s=0.2)
    fake.error = ClientError({"Error": {"Code": "ThrottlingException", "Message": "slow down"}}, "Converse")
    svc = service(tmp_path, fake)
    results = await asyncio.gather(*(svc.complete(f"u{i}", body(temperature=0)) for i in range(3)),
                                   return_exceptions=True)
    assert len(fake.calls) == 1 and all(isinstance(r, APIError) and r.status == 429 for r in results)
    assert not svc._flights
    svc.close()


async def test_latency_is_service_time_not_limiter_wait(tmp_path: Path) -> None:
    fake = FakeBedrock(delay_s=0.3)
    svc = service(tmp_path, fake, claude_max_concurrency=1, claude_wait_s=5)
    (_, _, first), (_, _, second) = await asyncio.gather(svc.complete("a", body()), svc.complete("b", body()))
    waits = sorted([first.wait_ms, second.wait_ms])
    assert waits[0] < 100 and waits[1] >= 250  # the second waited for the first in our limiter
    assert 250 <= first.service_ms < 600 and 250 <= second.service_ms < 600  # but its service time is its own
    # A cached answer reports the original service time, not the wait.
    await svc.complete("c", body(temperature=0))
    _, hit, cached = await svc.complete("d", body(temperature=0))
    assert hit and 250 <= cached.service_ms < 600 and cached.wait_ms == 0
    svc.close()


async def test_claude_max_tokens_is_capped(tmp_path: Path) -> None:
    fake = FakeBedrock()
    svc = service(tmp_path, fake)
    await svc.complete("u", body(max_tokens=50_000))
    await svc.complete("u", body())
    assert [c["inferenceConfig"]["maxTokens"] for c in fake.calls] == [1024, 1024]
    svc.close()


async def test_bedrock_request_and_response(tmp_path: Path) -> None:
    fake = FakeBedrock()
    svc = service(tmp_path, fake)
    resp, hit, _ = await svc.complete("07-maria", body(temperature=0, max_tokens=50))
    assert not hit
    assert resp["choices"][0]["message"] == {"role": "assistant", "content": "Hello from Claude"}
    assert resp["usage"] == {"prompt_tokens": 12, "completion_tokens": 4, "total_tokens": 16}
    call = fake.calls[0]
    assert call["modelId"] == "global.anthropic.claude-haiku-5-5"
    assert call["additionalModelRequestFields"] == {"thinking": {"type": "disabled"}}
    assert call["inferenceConfig"] == {"maxTokens": 50}  # sampling fields are not sent by default
    # Same request again at temperature 0: served from the cache without calling Bedrock.
    again, hit, _ = await svc.complete("07-bob", body(temperature=0, max_tokens=50))
    assert hit and again == resp and len(fake.calls) == 1
    # Not cached at other temperatures.
    await svc.complete("07-maria", body(temperature=1, max_tokens=50))
    await svc.complete("07-maria", body(temperature=1, max_tokens=50))
    assert len(fake.calls) == 3
    totals = svc.usage_totals()
    assert totals["requests"] == 4 and totals["cache_hits"] == 1 and totals["input_tokens"] == 36
    svc.close()


async def test_truncated_answers_are_not_cached(tmp_path: Path) -> None:
    fake = FakeBedrock()
    fake.response = {**fake.response, "stopReason": "max_tokens"}
    svc = service(tmp_path, fake)
    await svc.complete("u", body(temperature=0))
    _, hit, _ = await svc.complete("u", body(temperature=0))
    assert not hit and svc.cache_entries() == 0
    svc.close()


@pytest.mark.parametrize(
    ("code", "status"),
    [("ThrottlingException", 429), ("ValidationException", 400), ("ServiceUnavailableException", 503),
     ("AccessDeniedException", 502), ("InternalServerException", 502)],
)
async def test_bedrock_errors_are_mapped(tmp_path: Path, code: str, status: int) -> None:
    fake = FakeBedrock()
    fake.error = ClientError({"Error": {"Code": code, "Message": "nope"}}, "Converse")
    svc = service(tmp_path, fake)
    with pytest.raises(APIError) as err:
        await svc.complete("u", body())
    assert err.value.status == status
    assert svc.recent_errors.list() and svc.usage_totals()["errors"] == 1
    svc.close()


async def test_room_limit_waits_then_429(tmp_path: Path) -> None:
    fake = FakeBedrock(delay_s=0.6)
    svc = service(tmp_path, fake, claude_max_concurrency=1, claude_wait_s=0.2)
    results = await asyncio.gather(svc.complete("a", body()), svc.complete("b", body()), return_exceptions=True)
    errors = [r for r in results if isinstance(r, APIError)]
    assert len(errors) == 1 and errors[0].status == 429 and errors[0].retry_after
    svc.close()


async def test_room_limit_wait_succeeds_when_slot_frees(tmp_path: Path) -> None:
    fake = FakeBedrock(delay_s=0.2)
    svc = service(tmp_path, fake, claude_max_concurrency=1, claude_wait_s=2)
    results = await asyncio.gather(*(svc.complete(f"u{i}", body()) for i in range(3)))
    assert len(results) == 3 and len(fake.calls) == 3
    svc.close()


async def test_per_user_limit(tmp_path: Path) -> None:
    fake = FakeBedrock(delay_s=0.5)
    svc = service(tmp_path, fake, claude_wait_s=0.1)
    results = await asyncio.gather(*(svc.complete("same", body()) for _ in range(5)), return_exceptions=True)
    errors = [r for r in results if isinstance(r, APIError)]
    assert len(errors) == 1 and errors[0].code == "too_many_requests"
    svc.close()


async def test_thinking_blocks_are_replayed_before_tool_calls(tmp_path: Path) -> None:
    fake = FakeBedrock()
    reasoning = {"reasoningContent": {"reasoningText": {"text": "plan", "signature": "sig"}}}
    fake.response = {
        "output": {"message": {"role": "assistant", "content": [
            reasoning, {"toolUse": {"toolUseId": "tu_1", "name": "transfer", "input": {}}}]}},
        "stopReason": "tool_use",
        "usage": {"inputTokens": 1, "outputTokens": 1, "totalTokens": 2},
    }
    svc = service(tmp_path, fake, claude_thinking="on")
    first, _, _ = await svc.complete("u", body(tools=TOOLS))
    call = first["choices"][0]["message"]["tool_calls"][0]
    assert call["id"] == "tu_1" and first["choices"][0]["finish_reason"] == "tool_calls"
    assert fake.calls[0]["additionalModelRequestFields"] == {"thinking": {"type": "adaptive"}}
    follow_up = body(tools=TOOLS)
    follow_up["messages"] += [
        {"role": "assistant", "content": None, "tool_calls": [call]},
        {"role": "tool", "tool_call_id": "tu_1", "content": "transferred"},
    ]
    await svc.complete("u", follow_up)
    replayed = fake.calls[1]["messages"][1]["content"]
    assert replayed[0] == reasoning and "toolUse" in replayed[1]
    svc.close()


async def test_mock_backend_uses_canned_reply_and_latency(tmp_path: Path) -> None:
    settings = make_settings(tmp_path, claude_mock_latency_s=0.05)
    settings.data_dir.mkdir(parents=True, exist_ok=True)
    svc = ClaudeService(settings, Database(settings.db_path), RecentErrors())
    started = time.perf_counter()
    resp, _, _ = await svc.complete("u", body())
    assert time.perf_counter() - started >= 0.05
    message = resp["choices"][0]["message"]
    assert message["role"] == "assistant" and (message.get("content") or message.get("tool_calls"))
    svc.close()
