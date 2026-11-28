"""Load: 150 attendees chatting at once through the API to the mock vLLM. Every request must succeed."""

from __future__ import annotations

import asyncio
import statistics
import time
from pathlib import Path

import httpx
from integration_stack import ADMIN_TOKEN, Stack

USERS = 150
REQUESTS_PER_USER = 6
CLAUDE_EVERY = 3  # every third request of a user goes to Claude (mock backend)
USERS_PER_CLIENT = 10


async def _mint_all(api_url: str) -> list[str]:
    async with httpx.AsyncClient(base_url=api_url, headers={"Authorization": f"Bearer {ADMIN_TOKEN}"}) as admin:
        names = [f"{1 + i // 4:02d}-user{i}" for i in range(USERS)]  # tables of four
        resps = await asyncio.gather(*(admin.post("/admin/users", json={"username": n}) for n in names))
        return [r.json()["token"] for r in resps]


async def _attendee(client: httpx.AsyncClient, token: str, latencies: list[float], failures: list[str]) -> None:
    headers = {"Authorization": f"Bearer {token}"}
    for i in range(REQUESTS_PER_USER):
        model = "claude" if i % CLAUDE_EVERY == CLAUDE_EVERY - 1 else "base"
        body = {"model": model, "messages": [{"role": "system", "content": "You are a bank agent."},
                                             {"role": "user", "content": f"turn {i}: I lost my card"}],
                "temperature": 0.7}
        started = time.perf_counter()
        resp = await client.post("/v1/chat/completions", json=body, headers=headers)
        latencies.append(time.perf_counter() - started)
        if resp.status_code != 200:
            failures.append(f"{resp.status_code} {resp.text[:200]}")


async def _run(api_url: str) -> tuple[float, list[float], list[str]]:
    tokens = await _mint_all(api_url)
    latencies: list[float] = []
    failures: list[str] = []
    # Each attendee runs in their own JupyterLab, so connections are spread over many clients here too
    # (one httpx client shared by 150 concurrent callers would measure httpx, not the API).
    clients = [httpx.AsyncClient(base_url=api_url, timeout=120) for _ in range(USERS // USERS_PER_CLIENT)]
    try:
        started = time.perf_counter()
        await asyncio.gather(*(_attendee(clients[i % len(clients)], t, latencies, failures)
                               for i, t in enumerate(tokens)))
        elapsed = time.perf_counter() - started
    finally:
        for client in clients:
            await client.aclose()
    return elapsed, latencies, failures


def test_150_concurrent_users(tmp_path: Path) -> None:
    stack = Stack(tmp_path, llm_latency_ms=50)
    try:
        stack.start_llm().start_api()
        stack.start_worker("gpu-1")
        stack.start_worker("gpu-2")
        elapsed, latencies, failures = asyncio.run(_run(stack.api_url))
    finally:
        stack.stop()
    total = USERS * REQUESTS_PER_USER
    assert not failures, failures[:5]
    assert len(latencies) == total
    latencies.sort()
    p50 = statistics.median(latencies)
    p95 = latencies[int(0.95 * len(latencies)) - 1]
    print(
        f"\nload test: {USERS} users x {REQUESTS_PER_USER} requests = {total} chats "
        f"(1 in {CLAUDE_EVERY} to mock Claude, the rest to mock vLLM with ~50 ms latency, 2 workers) "
        f"in {elapsed:.2f} s -> {total / elapsed:.0f} requests/s; latency p50 {p50 * 1000:.0f} ms, "
        f"p95 {p95 * 1000:.0f} ms"
    )
