"""End to end through the SDK: API + mock vLLM + fake workers as real processes on free ports."""

from __future__ import annotations

from collections.abc import Callable

import httpx
import pytest
from integration_stack import Stack

import workshop as ws

ROWS = [{"prompt": [{"role": "system", "content": "You are a bank agent."},
                    {"role": "user", "content": f"I lost my card {i}"}],
         "completion": [{"role": "assistant", "content": "I can help with that."}]} for i in range(12)]

Login = Callable[[Stack, str], None]


def test_upload_train_wait_chat_submit_leaderboard(stack: Stack, login: Login) -> None:
    login(stack, "05-ana")
    file_id = ws.upload(ROWS)
    job = ws.train("hindsight", file_id, recipe={"lora_rank": 8, "epochs": 2})
    adapter = job.wait(progress=False, poll_s=1)
    assert adapter == "05-ana/hindsight"
    info = job.info()
    assert info["status"] == "succeeded" and info["worker"] == "gpu-1" and info["recipe"]["lora_alpha"] == 16

    # The worker loads the new adapter itself (reported at its next heartbeat), so no load is needed.
    stack.wait_for(lambda: adapter in stack.admin_state()["workers"][0]["loaded_adapters"], "adapter loaded")
    reply = ws.chat(adapter, [{"role": "user", "content": "hello"}])
    assert reply["model"] == adapter and reply["choices"][0]["message"]["role"] == "assistant"
    base = ws.chat("base", [{"role": "user", "content": "hello"}])
    assert base["model"] == "base"

    # A tablemate may use it through the OpenAI client; another table may not.
    login(stack, "05-ben")
    out = ws.client().chat.completions.create(model=adapter, messages=[{"role": "user", "content": "hi"}])
    assert out.choices[0].message.role == "assistant"
    login(stack, "06-cy")
    with pytest.raises(ws.WorkshopError, match="another table"):
        ws.chat(adapter, [{"role": "user", "content": "hi"}])

    login(stack, "05-ana")
    entry = ws.submit(adapter, {"dollars_per_call": 6.5, "accuracy": 0.9}, "hindsight", notes="first try")
    assert entry["table"] == 5
    board = ws.leaderboard()
    assert board.iloc[0]["dollars_per_call"] == 6.5
    page = httpx.get(f"{stack.api_url}/services/workshop/leaderboard")
    assert page.status_code == 200 and "Table 5" in page.text and "hindsight" in page.text


def test_adapter_unknown_to_a_worker_is_loaded_on_demand(stack: Stack, login: Login) -> None:
    login(stack, "05-ana")
    adapters = [a["id"] for a in ws.adapters()]
    assert "05-ana/hindsight" in adapters
    # Unload it behind the API's back (as a vLLM restart would): the next request must reload it.
    httpx.post(f"{stack.llm_url}/v1/unload_lora_adapter", json={"lora_name": "05-ana/hindsight"},
               headers={"Authorization": "Bearer it-worker-token"})
    reply = ws.chat("05-ana/hindsight", [{"role": "user", "content": "again"}])
    assert reply["model"] == "05-ana/hindsight"


def test_claude_mock_caching(stack: Stack, login: Login) -> None:
    login(stack, "05-ana")
    messages = [{"role": "user", "content": "what is my balance?"}]
    first = ws.chat("claude", messages, temperature=0)
    second = ws.chat("claude", messages, temperature=0)
    hot = ws.chat("claude", messages, temperature=0.8)
    assert (first["workshop"]["cache"], second["workshop"]["cache"], hot["workshop"]["cache"]) == ("miss", "hit", "miss")
    assert first["choices"] == second["choices"]
    assert ws.status()["claude"]["cache_entries"] >= 1


def test_cancel_running_job(stack: Stack, login: Login) -> None:
    login(stack, "07-dan")
    job = ws.train("slow", ROWS)
    stack.wait_for(lambda: job.status() == "running", "job running")
    assert job.cancel()["status"] == "cancelled"
    with pytest.raises(ws.WorkshopError, match="cancelled"):
        job.wait(progress=False, poll_s=1)
    # The worker stops and is free for the next run.
    stack.wait_for(lambda: stack.admin_state()["workers"][0]["state"] == "idle", "worker idle")
    second = ws.train("after-cancel", ROWS)
    assert second.wait(progress=False, poll_s=1) == "07-dan/after-cancel"
    assert "07-dan/slow" not in [a["id"] for a in ws.adapters()]


def test_no_workers_gives_friendly_503(fresh_stack: Stack, login: Login) -> None:
    fresh_stack.start_api()
    login(fresh_stack, "01-eve")
    ws.configure(retries=0)  # the API says Retry-After: 10; do not wait for it here
    with pytest.raises(ws.WorkshopError) as err:
        ws.chat("base", [{"role": "user", "content": "hi"}])
    assert str(err.value) == "no GPU is available right now" and err.value.status == 503
    # Claude still works without any GPU.
    assert ws.chat("claude", [{"role": "user", "content": "hi"}])["model"] == "claude"


def test_worker_killed_mid_job_is_requeued_and_finished_elsewhere(fresh_stack: Stack, login: Login) -> None:
    s = fresh_stack
    s.start_llm().start_api()
    s.start_worker("gpu-a", steps=30, step_s=0.3)
    login(s, "02-fay")
    job = ws.train("resilient", ROWS)
    s.wait_for(lambda: (job.info()["progress"]["step"] or 0) >= 2, "training under way on gpu-a")
    assert job.info()["worker"] == "gpu-a"

    s.kill("gpu-a")
    s.start_worker("gpu-b", steps=4, step_s=0.2)
    adapter = job.wait(progress=False, poll_s=1)
    info = job.info()
    assert adapter == "02-fay/resilient" and info["worker"] == "gpu-b"
    assert any("gpu-a stopped responding" in line for line in info["log_tail"])
    assert [w["id"] for w in s.admin_state()["workers"]] == ["gpu-b"]
    assert ws.chat(adapter, [{"role": "user", "content": "hi"}])["model"] == adapter
