"""Routes: authentication, the /services/workshop prefix, errors, chat routing to workers, Claude, admin."""

from __future__ import annotations

import json
import threading
import time
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import httpx
import pytest
from api_test_helpers import ADMIN, WORKER, ApiHarness, adapter_tar, make_settings
from fastapi.testclient import TestClient

from workshop_api.app import create_app

CHAT = {"messages": [{"role": "user", "content": "hello"}]}


class FakeVLLM:
    """An httpx transport standing in for every worker's vLLM; records what it was sent."""

    def __init__(self) -> None:
        self.requests: list[tuple[str, dict[str, Any]]] = []
        self.fail_hosts: set[str] = set()
        self.status = 200
        self.delay_s = 0.0

    def handler(self, request: httpx.Request) -> httpx.Response:
        host = request.url.host
        if host in self.fail_hosts:
            raise httpx.ConnectError("refused", request=request)
        body = json.loads(request.content)
        self.requests.append((host, body))
        if self.delay_s:
            time.sleep(self.delay_s)
        assert request.headers["authorization"] == "Bearer test-worker-token"
        if self.status != 200:
            return httpx.Response(self.status, json={"error": {"message": "context too long"}})
        return httpx.Response(200, json={
            "id": "x", "object": "chat.completion", "model": body["model"],
            "choices": [{"index": 0, "message": {"role": "assistant", "content": f"from {host}"},
                         "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
        })


@pytest.fixture
def vllm() -> FakeVLLM:
    return FakeVLLM()


@pytest.fixture
def api(tmp_path: Path, vllm: FakeVLLM) -> Iterator[ApiHarness]:
    settings = make_settings(tmp_path, reaper_interval_s=1000, adapter_load_wait_s=3.0)
    with TestClient(create_app(settings)) as client:
        harness = ApiHarness(client)
        harness.svc.router.transport = httpx.MockTransport(vllm.handler)
        yield harness


def chat(api: ApiHarness, headers: dict, model: str, **extra: Any) -> httpx.Response:
    return api.c.post("/v1/chat/completions", headers=headers, json={"model": model, **CHAT, **extra})


def make_adapter(api: ApiHarness, owner_headers: dict, name: str, worker: str = "trainer") -> str:
    job = api.train(owner_headers, name).json()
    api.register(worker, vllm_url=f"http://{worker}:8000")
    assert api.claim(worker)["id"] == job["id"]
    assert api.complete(job["id"]).status_code == 200
    return f"{job['owner']}/{name}"


# ----- auth and plumbing --------------------------------------------------------------------


def test_auth_is_required_and_checked(api: ApiHarness) -> None:
    assert api.c.get("/v1/me").status_code == 401
    assert api.c.get("/v1/me", headers={"Authorization": "Bearer nope"}).json()["error"]["code"] == "unauthorized"
    h = api.user("07-maria")
    assert api.c.get("/v1/me", headers=h).json() == {"user": "07-maria", "table": 7, "name": "maria"}
    # User tokens cannot act as workers or admins, and vice versa.
    assert api.c.post("/worker/register", headers=h, json={}).status_code == 401
    assert api.c.post("/admin/users", headers=h, json={"username": "07-bob"}).status_code == 401
    assert api.c.post("/admin/users", headers=WORKER, json={"username": "07-bob"}).status_code == 401
    assert api.c.get("/v1/me", headers=ADMIN).status_code == 401


def test_admin_users_is_idempotent_and_validates(api: ApiHarness) -> None:
    first = api.c.post("/admin/users", headers=ADMIN, json={"username": "07-maria"}).json()
    again = api.c.post("/admin/users", headers=ADMIN, json={"username": "07-maria"}).json()
    assert first == again and first["table"] == 7
    bad = api.c.post("/admin/users", headers=ADMIN, json={"username": "maria"})
    assert bad.status_code == 400 and bad.json()["error"]["code"] == "invalid_username"


def test_every_route_also_under_services_prefix(api: ApiHarness) -> None:
    h = api.user("07-maria")
    assert api.c.get("/services/workshop/v1/me", headers=h).json()["user"] == "07-maria"
    assert api.c.get("/services/workshop/healthz").json() == {"ok": True}
    page = api.c.get("/services/workshop/leaderboard")
    assert page.status_code == 200 and "Room view" in page.text


def test_admin_page_and_state(api: ApiHarness) -> None:
    api.user("07-maria")
    assert api.c.get("/admin").status_code == 401
    page = api.c.get("/admin?token=test-admin-token")
    assert page.status_code == 200 and "Workshop admin" in page.text and "<script" not in page.text
    state = api.c.get("/admin/state", headers=ADMIN).json()
    for key in ("workers", "queue_length", "running_jobs", "users", "jobs", "claude", "recent_errors"):
        assert key in state
    assert state["users"]["count"] == 1


def test_error_format_for_unknown_routes_and_bad_bodies(api: ApiHarness) -> None:
    h = api.user("07-maria")
    assert api.c.get("/v1/nope", headers=h).json()["error"]["code"] == "not_found"
    bad = api.c.post("/v1/chat/completions", headers=h, content=b"not json")
    assert bad.status_code == 400 and bad.json()["error"]["code"] == "invalid_request"
    assert chat(api, h, "base", stream=True).json()["error"]["code"] == "streaming_not_supported"
    missing = api.c.post("/v1/training/jobs", headers=h, json={"name": "x"})
    assert missing.status_code == 400 and "file_id" in missing.json()["error"]["message"]


def test_upload_route(api: ApiHarness) -> None:
    h = api.user("07-maria")
    file_id = api.upload(h)
    files = api.c.get("/v1/files", headers=h).json()["data"]
    assert [f["id"] for f in files] == [file_id] and files[0]["lines"] == 1
    bad = api.c.post("/v1/files", headers=h, files={"file": ("x.jsonl", b"nope\n")})
    assert bad.status_code == 400 and "Line 1" in bad.json()["error"]["message"]
    assert api.c.get("/v1/files", headers=api.user("07-bob")).json()["data"] == []


# ----- chat routing -------------------------------------------------------------------------


def test_no_healthy_worker_gives_503_message(api: ApiHarness) -> None:
    h = api.user("07-maria")
    resp = chat(api, h, "base")
    assert resp.status_code == 503 and resp.headers["retry-after"]
    assert resp.json()["error"]["message"] == "no GPU is available right now"
    api.register("w1")
    api.heartbeat("w1", vllm_healthy=False)
    assert chat(api, h, "base").status_code == 503


def test_base_is_forwarded_with_model_rewritten(api: ApiHarness, vllm: FakeVLLM) -> None:
    h = api.user("07-maria")
    api.register("w1", vllm_url="http://w1:8000")
    api.heartbeat("w1")
    resp = chat(api, h, "base", temperature=0.2)
    assert resp.status_code == 200, resp.text
    assert resp.json()["model"] == "base" and int(resp.headers["x-workshop-latency-ms"]) >= 0
    host, body = vllm.requests[-1]
    assert host == "w1" and body["model"] == "Qwen/Qwen3-4B-Instruct-2507" and body["temperature"] == 0.2


def test_vllm_client_errors_pass_through_as_400(api: ApiHarness, vllm: FakeVLLM) -> None:
    h = api.user("07-maria")
    api.register("w1", vllm_url="http://w1:8000")
    api.heartbeat("w1")
    vllm.status = 400
    resp = chat(api, h, "base")
    assert resp.status_code == 400 and "context too long" in resp.json()["error"]["message"]
    vllm.status = 429  # an overloaded GPU: the SDK must wait and try again, not give up
    resp = chat(api, h, "base")
    assert resp.status_code == 429 and resp.headers["retry-after"] and resp.json()["error"]["code"] == "gpus_busy"


def test_connection_error_retries_on_another_worker(api: ApiHarness, vllm: FakeVLLM) -> None:
    h = api.user("07-maria")
    for w in ("w1", "w2"):
        api.register(w, vllm_url=f"http://{w}:8000")
        api.heartbeat(w)
    vllm.fail_hosts = {"w1"}
    resp = chat(api, h, "base")
    assert resp.status_code == 200 and resp.json()["choices"][0]["message"]["content"] == "from w2"


def test_adapter_routing_prefers_worker_with_adapter_loaded(api: ApiHarness, vllm: FakeVLLM) -> None:
    maria = api.user("07-maria")
    adapter = make_adapter(api, maria, "hindsight", worker="w1")
    api.register("w2", vllm_url="http://w2:8000")
    api.heartbeat("w1", loaded_adapters=[])
    api.heartbeat("w2", loaded_adapters=[adapter])
    resp = chat(api, maria, adapter)
    assert resp.status_code == 200 and resp.json()["model"] == adapter
    host, body = vllm.requests[-1]
    assert host == "w2" and body["model"] == adapter


def test_missing_adapter_is_loaded_through_heartbeat(api: ApiHarness, vllm: FakeVLLM) -> None:
    maria = api.user("07-maria")
    adapter = make_adapter(api, maria, "hindsight", worker="w1")
    api.heartbeat("w1")
    result: dict[str, Any] = {}

    def call() -> None:
        result["resp"] = chat(api, api.user("07-bob"), adapter)  # a tablemate's first request

    t = threading.Thread(target=call)
    t.start()
    commands: list[dict] = []
    deadline = time.time() + 3
    while not commands and time.time() < deadline:
        time.sleep(0.05)
        commands = api.heartbeat("w1")
    assert commands == [{"op": "load_adapter", "adapter": adapter}]
    api.heartbeat("w1", loaded_adapters=[adapter])
    t.join(timeout=5)
    assert result["resp"].status_code == 200, result["resp"].text
    assert vllm.requests[-1][1]["model"] == adapter


def test_adapter_load_timeout_gives_503(api: ApiHarness) -> None:
    maria = api.user("07-maria")
    adapter = make_adapter(api, maria, "hindsight", worker="w1")
    api.heartbeat("w1")
    api.svc.settings.adapter_load_wait_s = 0.3
    resp = chat(api, maria, adapter)
    assert resp.status_code == 503 and resp.json()["error"]["code"] == "adapter_not_loaded"


def test_adapter_visibility_for_chat(api: ApiHarness) -> None:
    maria, zed = api.user("07-maria"), api.user("08-zed")
    adapter = make_adapter(api, maria, "hindsight", worker="w1")
    resp = chat(api, zed, adapter)
    assert resp.status_code == 403 and "another table" in resp.json()["error"]["message"]
    assert chat(api, maria, "07-maria/nothere").status_code == 404
    assert chat(api, maria, "gpt-4").status_code == 404


def test_full_workers_are_skipped(api: ApiHarness, vllm: FakeVLLM) -> None:
    h = api.user("07-maria")
    for w in ("w1", "w2"):
        api.register(w, vllm_url=f"http://{w}:8000")
        api.heartbeat(w)
    api.svc.workers.get("w1").inflight = api.svc.settings.worker_inflight_cap
    assert chat(api, h, "base").json()["choices"][0]["message"]["content"] == "from w2"
    api.svc.workers.get("w2").inflight = api.svc.settings.worker_inflight_cap
    full = chat(api, h, "base")
    assert full.status_code == 429 and full.headers["retry-after"]


def test_per_user_inflight_cap(api: ApiHarness) -> None:
    h = api.user("07-maria")
    api.register("w1", vllm_url="http://w1:8000")
    api.heartbeat("w1")
    api.svc.router.user_inflight["07-maria"] = api.svc.settings.user_inflight_cap
    resp = chat(api, h, "base")
    assert resp.status_code == 429 and resp.json()["error"]["code"] == "too_many_requests"
    api.svc.router.user_inflight["07-maria"] = 0
    assert chat(api, h, "base").status_code == 200


def test_lru_adapters_are_unloaded_above_limit(api: ApiHarness) -> None:
    api.register("w1")
    api.svc.settings.max_loaded_adapters = 2
    worker = api.svc.workers.get("w1")
    worker.last_used = {"07-a1/x": 3.0, "07-a1/y": 1.0, "07-a1/z": 2.0}
    commands = api.heartbeat("w1", loaded_adapters=["07-a1/x", "07-a1/y", "07-a1/z"])
    assert commands == [{"op": "unload_adapter", "adapter": "07-a1/y"}]


# ----- Claude, models, leaderboard, shared adapters ------------------------------------------


def test_claude_mock_cache_hit_and_miss(api: ApiHarness) -> None:
    h = api.user("07-maria")
    first = chat(api, h, "claude", temperature=0)
    second = chat(api, h, "claude", temperature=0)
    warm = chat(api, h, "claude", temperature=0.7)
    assert first.headers["x-workshop-cache"] == "miss" and second.headers["x-workshop-cache"] == "hit"
    assert warm.headers["x-workshop-cache"] == "miss"
    assert first.json()["choices"] == second.json()["choices"]
    assert api.c.get("/v1/status", headers=h).json()["claude"] == {"available": True, "backend": "mock",
                                                                    "cache_entries": 1}
    usage = api.c.get("/admin/state", headers=ADMIN).json()["claude"]["totals"]
    assert usage["requests"] == 3 and usage["cache_hits"] == 1


def test_claude_rejects_untranslatable_request(api: ApiHarness) -> None:
    h = api.user("07-maria")
    resp = api.c.post("/v1/chat/completions", headers=h, json={
        "model": "claude", "messages": [{"role": "user", "content": [{"type": "image_url", "image_url": {}}]}]})
    assert resp.status_code == 400


def test_models_lists_what_the_user_may_use(api: ApiHarness) -> None:
    maria, zed = api.user("07-maria"), api.user("08-zed")
    make_adapter(api, maria, "hindsight")
    api.c.post("/admin/adapters", headers=ADMIN, data={"name": "baseline"},
               files={"adapter": ("a.tar.gz", adapter_tar(), "application/gzip")})
    ids = [m["id"] for m in api.c.get("/v1/models", headers=maria).json()["data"]]
    assert ids[:2] == ["base", "claude"] and set(ids[2:]) == {"07-maria/hindsight", "shared/baseline"}
    zed_ids = [m["id"] for m in api.c.get("/v1/models", headers=zed).json()["data"]]
    assert zed_ids == ["base", "claude", "shared/baseline"]


def test_shared_adapter_upload_and_replace(api: ApiHarness) -> None:
    h = api.user("07-maria")
    first = adapter_tar()
    up = api.c.post("/admin/adapters", headers=ADMIN, data={"name": "baseline"},
                    files={"adapter": ("a.tar.gz", first, "application/gzip")})
    assert up.json() == {"id": "shared/baseline", "unchanged": False}
    assert [a["id"] for a in api.c.get("/v1/adapters", headers=h).json()["data"]] == ["shared/baseline"]
    api.register("w1")
    api.register("w2")
    api.heartbeat("w1", loaded_adapters=["shared/baseline"])
    api.heartbeat("w2")
    api.svc.workers.request_load(api.svc.workers.get("w2"), "shared/baseline")
    assert api.heartbeat("w2") == [{"op": "load_adapter", "adapter": "shared/baseline"}]  # downloading it now
    # The same archive again (prepare run twice): nothing changes on the workers, nothing is fetched again.
    again = api.c.post("/admin/adapters", headers=ADMIN, data={"name": "baseline"},
                       files={"adapter": ("a.tar.gz", first, "application/gzip")})
    assert again.json() == {"id": "shared/baseline", "unchanged": True}
    assert api.heartbeat("w1", loaded_adapters=["shared/baseline"]) == []
    assert "shared/baseline" in api.svc.workers.get("w1").loaded_adapters
    assert "shared/baseline" in api.svc.workers.get("w2").pending_loads  # its download goes on
    # A changed archive: every worker holding the old copy drops it (the next request loads the new one).
    changed = api.c.post("/admin/adapters", headers=ADMIN, data={"name": "baseline"},
                         files={"adapter": ("a.tar.gz", adapter_tar({"README": b"v2"}), "application/gzip")})
    assert changed.json() == {"id": "shared/baseline", "unchanged": False}
    assert {"op": "unload_adapter", "adapter": "shared/baseline"} in api.heartbeat(
        "w1", loaded_adapters=["shared/baseline"])
    bad = api.c.post("/admin/adapters", headers=ADMIN, data={"name": "x"},
                     files={"adapter": ("a.tar.gz", b"junk", "application/gzip")})
    assert bad.status_code == 400


def test_leaderboard_routes(api: ApiHarness) -> None:
    maria, zed = api.user("07-maria"), api.user("08-zed")
    adapter = make_adapter(api, maria, "hindsight")
    entry = api.c.post("/v1/leaderboard", headers=maria, json={
        "model": adapter, "recipe": "hindsight", "metrics": {"dollars_per_call": 4.5}, "notes": "first"}).json()
    assert entry["user"] == "07-maria" and entry["table"] == 7 and entry["metrics"] == {"dollars_per_call": 4.5}
    api.c.post("/v1/leaderboard", headers=zed, json={"model": "claude", "recipe": "prompt",
                                                       "metrics": {"dollars_per_call": 3.0}})
    forbidden = api.c.post("/v1/leaderboard", headers=zed, json={
        "model": adapter, "recipe": "x", "metrics": {"dollars_per_call": 1}})
    assert forbidden.status_code == 403
    assert len(api.c.get("/v1/leaderboard", headers=zed).json()["data"]) == 2
    assert [e["user"] for e in api.c.get("/v1/leaderboard?table=8", headers=zed).json()["data"]] == ["08-zed"]
    page = api.c.get("/leaderboard").text
    assert "Table 7" in page and "Table 8" in page and "4.50" in page


# ----- output limits, timing headers, placement under load -----------------------------------


def test_chat_params_are_bounded_for_vllm(api: ApiHarness, vllm: FakeVLLM) -> None:
    h = api.user("07-maria")
    api.register("w1", vllm_url="http://w1:8000")
    api.heartbeat("w1")
    chat(api, h, "base", n=5, best_of=4, logprobs=True, top_logprobs=5)
    sent = vllm.requests[-1][1]
    assert sent["n"] == 1 and sent["max_tokens"] == 512
    assert not {"best_of", "logprobs", "top_logprobs"} & set(sent)
    # Replies end at any Qwen turn boundary (seen on the real GPU: an adapter skipped <|im_end|>).
    assert sent["stop_token_ids"] == [151643, 151644, 151645]


def test_model_time_comes_from_token_counts_not_the_room(api: ApiHarness, vllm: FakeVLLM) -> None:
    """Callers' patience uses the model's time on a GPU of its own: a + b*prompt + c*completion."""
    h = api.user("07-maria")
    api.register("w1", vllm_url="http://w1:8000")
    api.heartbeat("w1")
    resp = chat(api, h, "base")  # the fake vLLM reports 1 prompt token and 1 completion token
    assert resp.headers["x-workshop-model-ms"] == str(round(3.0 + 0.0066 + 11.2))
    claude = chat(api, h, "claude")
    assert claude.headers["x-workshop-model-ms"] == claude.headers["x-workshop-latency-ms"]
    chat(api, h, "base", max_tokens=5000)
    assert vllm.requests[-1][1]["max_tokens"] == 1024
    chat(api, h, "base", max_completion_tokens=100)
    assert vllm.requests[-1][1]["max_tokens"] == 100 and "max_completion_tokens" not in vllm.requests[-1][1]
    assert chat(api, h, "base", max_tokens=0).status_code == 400


def test_timing_headers_for_vllm(api: ApiHarness, vllm: FakeVLLM) -> None:
    h = api.user("07-maria")
    api.register("w1", vllm_url="http://w1:8000")
    api.heartbeat("w1")
    vllm.delay_s = 0.2
    resp = chat(api, h, "base")
    latency, wait, total = (int(resp.headers[f"x-workshop-{k}-ms"]) for k in ("latency", "wait", "total"))
    assert 200 <= latency <= total and wait < 100
    assert resp.headers["x-workshop-backend"] == "vllm" and "x-workshop-cache" not in resp.headers


def test_timing_headers_for_claude(api: ApiHarness) -> None:
    h = api.user("07-maria")
    resp = chat(api, h, "claude")
    assert resp.headers["x-workshop-backend"] == "mock"
    assert int(resp.headers["x-workshop-latency-ms"]) <= int(resp.headers["x-workshop-total-ms"])
    assert int(resp.headers["x-workshop-wait-ms"]) >= 0


def test_full_adapter_holders_trigger_a_load_elsewhere(api: ApiHarness, vllm: FakeVLLM) -> None:
    """Every worker holding the adapter is full, another healthy worker has room: load it there."""
    maria = api.user("07-maria")
    adapter = make_adapter(api, maria, "hindsight", worker="w1")
    api.register("w2", vllm_url="http://w2:8000")
    api.heartbeat("w1", loaded_adapters=[adapter])
    api.heartbeat("w2")
    api.svc.settings.capacity_wait_s = 0.2  # must not matter: w2 has room
    api.svc.workers.get("w1").inflight = api.svc.settings.worker_inflight_cap
    result: dict[str, Any] = {}
    t = threading.Thread(target=lambda: result.update(resp=chat(api, maria, adapter)))
    t.start()
    commands: list[dict] = []
    deadline = time.time() + 3
    while not commands and time.time() < deadline:
        time.sleep(0.05)
        commands = api.heartbeat("w2")
    assert commands == [{"op": "load_adapter", "adapter": adapter}]
    time.sleep(0.4)  # longer than the capacity wait: still no 429
    assert t.is_alive()
    api.heartbeat("w2", loaded_adapters=[adapter])
    t.join(timeout=5)
    assert result["resp"].status_code == 200, result["resp"].text
    assert vllm.requests[-1][0] == "w2"


def test_pending_loads_count_when_placing(api: ApiHarness) -> None:
    for w in ("w1", "w2"):
        api.register(w)
        api.heartbeat(w)
    w1 = api.svc.workers.get("w1")
    api.svc.workers.request_load(w1, "07-maria/one")
    api.svc.workers.request_load(w1, "07-maria/two")
    maria = api.user("07-maria")
    adapter = make_adapter(api, maria, "three", worker="trainer")
    api.heartbeat("trainer", vllm_healthy=False)
    api.svc.settings.adapter_load_wait_s = 0.2
    chat(api, maria, adapter)  # times out (nobody reports it loaded), but the load was placed
    assert adapter in api.svc.workers.get("w2").pending_loads
    assert adapter not in w1.pending_loads


def test_admin_promotes_a_trained_adapter_to_shared(api: ApiHarness) -> None:
    owner = api.user("00-hindsight")
    source = make_adapter(api, owner, "hindsight-1")
    resp = api.c.post("/admin/adapters/promote", headers=ADMIN, json={"source": source, "name": "hindsight"})
    assert resp.status_code == 200 and resp.json() == {"id": "shared/hindsight", "source": source, "unchanged": False}
    # Promoting the same weights again (prepare reruns and the live model comes from the training cache): the
    # workers keep their copy.
    api.register("w1")
    api.heartbeat("w1", loaded_adapters=["shared/hindsight"])
    again = api.c.post("/admin/adapters/promote", headers=ADMIN, json={"source": source, "name": "hindsight"})
    assert again.json()["unchanged"] is True and api.heartbeat("w1", loaded_adapters=["shared/hindsight"]) == []
    # Anyone, at any table, can now use it.
    other = api.user("12-ana")
    ids = [m["id"] for m in api.c.get("/v1/models", headers=other).json()["data"]]
    assert "shared/hindsight" in ids
    # Unknown source and bad name are refused; only admins may promote.
    assert api.c.post("/admin/adapters/promote", headers=ADMIN,
                      json={"source": "00-x/nope", "name": "x1"}).status_code == 404
    assert api.c.post("/admin/adapters/promote", headers=ADMIN,
                      json={"source": source, "name": "Bad Name"}).status_code in (400, 422)
    assert api.c.post("/admin/adapters/promote", headers=other,
                      json={"source": source, "name": "mine"}).status_code in (401, 403)


def test_status_carries_the_events_call_count(api: ApiHarness, monkeypatch) -> None:
    h = api.user("07-maria")
    assert api.c.get("/v1/status", headers=h).json()["event_calls"] == 12  # the laptop default
    from workshop_api.config import Settings

    monkeypatch.setenv("EVENT_CALLS", "50")
    assert Settings.from_env().event_calls == 50  # the hub install writes EVENT_CALLS=50
    install = (Path(__file__).resolve().parents[2] / "bootstrap" / "hub" / "install.sh").read_text()
    assert "EVENT_CALLS=$(resolve EVENT_CALLS 50)" in install
