"""Training cache: identical training requests (same base model, settings and data) train once.

Cache hits, single-flight followers (success, failure, cancel), serving an alias through the adapter
vLLM already holds, visibility of aliases, and turning the cache off.
"""

from __future__ import annotations

import json
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import httpx
import pytest
from api_test_helpers import WORKER, ApiHarness, example, make_settings
from fastapi.testclient import TestClient

from workshop_api.app import create_app

ROWS = [example(100), example(101), example(102)]
CHAT = {"messages": [{"role": "user", "content": "hello"}]}


class RecordingVLLM:
    """Stands in for every worker's vLLM: answers chat requests and records the model names it was sent."""

    def __init__(self) -> None:
        self.models: list[str] = []

    def handler(self, request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        self.models.append(body["model"])
        return httpx.Response(200, json={
            "id": "x", "object": "chat.completion", "model": body["model"],
            "choices": [{"index": 0, "message": {"role": "assistant", "content": "hi"}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
        })


def _harness(tmp_path: Path, vllm: RecordingVLLM, **overrides: Any) -> Iterator[ApiHarness]:
    settings = make_settings(tmp_path, reaper_interval_s=1000, **overrides)
    with TestClient(create_app(settings)) as client:
        harness = ApiHarness(client)
        harness.svc.router.transport = httpx.MockTransport(vllm.handler)
        yield harness


@pytest.fixture
def vllm() -> RecordingVLLM:
    return RecordingVLLM()


@pytest.fixture
def api(tmp_path: Path, vllm: RecordingVLLM) -> Iterator[ApiHarness]:
    yield from _harness(tmp_path, vllm)


def job(api: ApiHarness, headers: dict, job_id: str) -> dict[str, Any]:
    return api.c.get(f"/v1/training/jobs/{job_id}", headers=headers).json()


def train_same(api: ApiHarness, headers: dict, name: str, recipe: dict | None = None) -> dict[str, Any]:
    resp = api.train(headers, name, recipe or {"lora_rank": 8}, rows=ROWS)
    assert resp.status_code == 200, resp.text
    return resp.json()


def visible(api: ApiHarness, headers: dict) -> list[str]:
    return sorted(a["id"] for a in api.c.get("/v1/adapters", headers=headers).json()["data"])


# ----- cache hits ----------------------------------------------------------------------------


def test_identical_request_after_success_is_ready_at_once_with_own_name(api: ApiHarness) -> None:
    maria, bob = api.user("07-maria"), api.user("08-bob")
    first = train_same(api, maria, "hindsight")
    assert first["cached"] is False and first["shared_run"] is False and len(first["train_key"]) == 64
    api.register("w1")
    assert api.claim("w1")["id"] == first["id"]
    assert api.complete(first["id"]).status_code == 200

    # Same data and settings (defaults written out make no difference), another person, another table.
    second = train_same(api, bob, "mine", {"lora_rank": 8, "lora_alpha": 16, "learning_rate": 0.0002})
    assert second["status"] == "succeeded" and second["cached"] is True
    assert second["adapter"] == "08-bob/mine" and second["train_key"] == first["train_key"]
    assert second["position"] is None and second["finished_at"]
    assert any("already trained" in line for line in second["log_tail"])
    assert api.claim("w1") is None  # nothing to train

    # The alias shares the archive: no copy on disk, and the worker download is the same bytes.
    rows = {r["id"]: r for r in api.svc.db.all("SELECT * FROM adapters")}
    assert rows["08-bob/mine"]["path"] == rows["07-maria/hindsight"]["path"]
    assert rows["08-bob/mine"]["serve_id"] == "07-maria/hindsight" and rows["07-maria/hindsight"]["serve_id"] is None
    assert not (api.svc.settings.adapters_dir / "08-bob").exists()
    a = api.c.get("/worker/adapters/07-maria/hindsight", headers=WORKER)
    b = api.c.get("/worker/adapters/08-bob/mine", headers=WORKER)
    assert a.status_code == b.status_code == 200 and a.content == b.content

    # A third person aliasing the alias still points at the original adapter.
    third = train_same(api, api.user("09-cy"), "copy")
    assert third["cached"] is True
    assert api.svc.db.scalar("SELECT serve_id FROM adapters WHERE id = '09-cy/copy'") == "07-maria/hindsight"


def test_different_data_or_settings_train_again(api: ApiHarness) -> None:
    maria, bob = api.user("07-maria"), api.user("08-bob")
    first = train_same(api, maria, "a")
    api.register("w1")
    api.claim("w1")
    api.complete(first["id"])
    other_recipe = train_same(api, bob, "b", {"lora_rank": 8, "seed": 1})
    assert other_recipe["status"] == "queued" and other_recipe["cached"] is False
    api.c.post(f"/v1/training/jobs/{other_recipe['id']}/cancel", headers=bob)
    other_data = api.train(bob, "c", {"lora_rank": 8}, rows=[*ROWS, example(103)]).json()
    assert other_data["status"] == "queued" and other_data["train_key"] != first["train_key"]


def test_cache_off_trains_every_request(tmp_path: Path, vllm: RecordingVLLM) -> None:
    for api in _harness(tmp_path, vllm, cache_training=False):
        maria, bob = api.user("07-maria"), api.user("08-bob")
        first = train_same(api, maria, "a")
        second = train_same(api, bob, "b")
        assert second["status"] == "queued" and second["shared_run"] is False and second["position"] == 2
        api.register("w1")
        api.register("w2")
        assert api.claim("w1")["id"] == first["id"]
        assert api.claim("w2")["id"] == second["id"]
        api.complete(first["id"])
        third = train_same(api, api.user("09-cy"), "c")
        assert third["status"] == "queued" and third["cached"] is False
        assert third["train_key"] == first["train_key"]  # the key is still recorded


def test_cache_setting_comes_from_the_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    from workshop_api.config import Settings

    assert Settings.from_env().cache_training is True
    monkeypatch.setenv("CACHE_TRAINING", "0")
    assert Settings.from_env().cache_training is False


# ----- single-flight followers ---------------------------------------------------------------


def test_follower_mirrors_the_running_run_and_gets_its_own_adapter(api: ApiHarness) -> None:
    maria, bob, ann = api.user("07-maria"), api.user("08-bob"), api.user("08-ann")
    lead = train_same(api, maria, "hindsight")
    follower = train_same(api, bob, "mine")
    assert follower["status"] == "queued" and follower["position"] == 1 and follower["shared_run"] is True
    assert api.svc.status()["queue_length"] == 1  # one real run queued

    api.register("w1")
    api.register("w2")
    assert api.claim("w1")["id"] == lead["id"]
    assert api.claim("w2") is None  # followers are never handed to a worker
    api.progress(lead["id"], step=4, total_steps=10, loss=0.9)
    seen = job(api, bob, follower["id"])
    assert seen["status"] == "running" and seen["progress"]["step"] == 4 and seen["worker"] == "w1"
    # One run per person still holds while following.
    again = api.train(bob, "other", rows=ROWS)
    assert again.status_code == 409 and again.json()["error"]["code"] == "job_already_active"

    assert api.complete(lead["id"]).status_code == 200
    done = job(api, bob, follower["id"])
    assert done["status"] == "succeeded" and done["adapter"] == "08-bob/mine"
    assert done["cached"] is False and done["shared_run"] is True and done["progress"]["step"] == 10
    assert visible(api, bob) == visible(api, ann) == ["08-bob/mine"]
    assert visible(api, maria) == ["07-maria/hindsight"]


def test_follower_fails_with_the_same_error(api: ApiHarness) -> None:
    maria, bob, cy = api.user("07-maria"), api.user("08-bob"), api.user("09-cy")
    lead = train_same(api, maria, "a")
    f1 = train_same(api, bob, "b")
    f2 = train_same(api, cy, "c")
    api.register("w1")
    api.claim("w1")
    assert api.fail(lead["id"], error="CUDA out of memory\ntraceback...").status_code == 200
    for headers, f in ((bob, f1), (cy, f2)):
        out = job(api, headers, f["id"])
        assert out["status"] == "failed" and out["error"] == "CUDA out of memory" and out["adapter"] is None
    # After a failure the same request trains again for real.
    retry = train_same(api, bob, "b2")
    assert retry["status"] == "queued" and retry["shared_run"] is False


def test_followers_survive_a_requeue_of_the_run_they_share(api: ApiHarness) -> None:
    maria, bob = api.user("07-maria"), api.user("08-bob")
    lead = train_same(api, maria, "a")
    follower = train_same(api, bob, "b")
    api.register("w1")
    api.claim("w1")
    api.svc.workers.get("w1").last_seen -= 1000
    for worker in api.svc.workers.remove_dead():
        api.svc.jobs.on_worker_removed(worker)
    assert job(api, bob, follower["id"])["status"] == "queued"
    api.register("w2")
    assert api.claim("w2")["id"] == lead["id"]
    api.complete(lead["id"], worker_id="w2", attempt=2)
    assert job(api, bob, follower["id"])["adapter"] == "08-bob/b"


def test_cancelling_a_follower_never_cancels_the_run_it_follows(api: ApiHarness) -> None:
    maria, bob = api.user("07-maria"), api.user("08-bob")
    lead = train_same(api, maria, "a")
    follower = train_same(api, bob, "b")
    api.register("w1")
    api.claim("w1")
    out = api.c.post(f"/v1/training/jobs/{follower['id']}/cancel", headers=bob).json()
    assert out["status"] == "cancelled"
    assert job(api, maria, lead["id"])["status"] == "running"
    assert not any(c["op"] == "cancel_job" for c in api.heartbeat("w1", job_id=lead["id"], state="training"))
    api.complete(lead["id"])
    assert job(api, bob, follower["id"])["status"] == "cancelled"
    assert "08-bob/b" not in visible(api, bob)


def test_cancelled_leader_hands_its_place_to_the_oldest_follower(api: ApiHarness) -> None:
    maria, bob, cy, dan = api.user("07-maria"), api.user("08-bob"), api.user("09-cy"), api.user("10-dan")
    other = api.train(dan, "unrelated").json()  # queued behind the shared run
    lead = train_same(api, maria, "a")
    f1 = train_same(api, bob, "b")
    f2 = train_same(api, cy, "c")
    assert job(api, bob, f1["id"])["position"] == 2

    api.c.post(f"/v1/training/jobs/{lead['id']}/cancel", headers=maria)
    heir = job(api, bob, f1["id"])
    assert heir["status"] == "queued" and heir["position"] == 2 and heir["shared_run"] is False
    assert any("trains on its own" in line for line in heir["log_tail"])
    assert job(api, cy, f2["id"])["status"] == "queued"  # now follows the heir

    api.register("w1")
    assert api.claim("w1")["id"] == other["id"]
    api.register("w2")
    assert api.claim("w2")["id"] == f1["id"]
    api.complete(f1["id"], worker_id="w2", attempt=1)
    assert job(api, cy, f2["id"])["adapter"] == "09-cy/c"
    assert api.svc.db.scalar("SELECT serve_id FROM adapters WHERE id = '09-cy/c'") == "08-bob/b"


def test_cancelling_a_running_leader_puts_the_follower_at_the_front(api: ApiHarness) -> None:
    maria, bob, dan = api.user("07-maria"), api.user("08-bob"), api.user("10-dan")
    lead = train_same(api, maria, "a")
    follower = train_same(api, bob, "b")
    api.train(dan, "unrelated")
    api.register("w1")
    api.claim("w1")
    api.c.post(f"/v1/training/jobs/{lead['id']}/cancel", headers=maria)
    assert any(c == {"op": "cancel_job", "job_id": lead["id"]} for c in api.heartbeat("w1"))
    assert job(api, bob, follower["id"])["position"] == 1


def test_housekeeping_settles_followers_left_behind(api: ApiHarness) -> None:
    maria, bob = api.user("07-maria"), api.user("08-bob")
    lead = train_same(api, maria, "a")
    follower = train_same(api, bob, "b")
    # Simulate a leader that finished without settling its followers (e.g. a crash in between).
    api.svc.db.run("UPDATE jobs SET status='failed', error='boom', queue_seq=NULL WHERE id=?", (lead["id"],))
    api.svc.jobs.sweep()
    out = job(api, bob, follower["id"])
    assert out["status"] == "failed" and out["error"] == "boom"


# ----- serving an alias ------------------------------------------------------------------------


def _shared_pair(api: ApiHarness) -> tuple[dict, dict, dict]:
    maria, bob, zed = api.user("07-maria"), api.user("08-bob"), api.user("07-zed")
    lead = train_same(api, maria, "hindsight")
    api.register("trainer", vllm_url="http://trainer:8000")
    api.claim("trainer")
    api.complete(lead["id"], worker_id="trainer")
    assert train_same(api, bob, "mine")["cached"] is True
    return maria, bob, zed


def test_alias_is_served_by_the_adapter_the_worker_already_holds(api: ApiHarness, vllm: RecordingVLLM) -> None:
    _, bob, _ = _shared_pair(api)
    api.heartbeat("trainer", loaded_adapters=["07-maria/hindsight"])
    resp = api.c.post("/v1/chat/completions", headers=bob, json={"model": "08-bob/mine", **CHAT})
    assert resp.status_code == 200, resp.text
    assert resp.json()["model"] == "08-bob/mine"  # the person sees their own name
    assert vllm.models == ["07-maria/hindsight"]  # vLLM gets the adapter it holds: no second LoRA slot
    # Using it for a leaderboard entry works like any adapter of theirs.
    entry = api.c.post("/v1/leaderboard", headers=bob, json={"model": "08-bob/mine", "recipe": "hindsight",
                                                              "metrics": {"dollars_per_call": 3.0}})
    assert entry.status_code == 200


def test_alias_not_loaded_anywhere_asks_a_worker_to_load_the_original(api: ApiHarness, vllm: RecordingVLLM) -> None:
    _, bob, _ = _shared_pair(api)
    assert api.heartbeat("trainer") == []  # nothing loaded, nothing asked yet
    api.svc.settings.adapter_load_wait_s = 0.3
    resp = api.c.post("/v1/chat/completions", headers=bob, json={"model": "08-bob/mine", **CHAT})
    assert resp.status_code == 503
    assert "08-bob/mine" in resp.json()["error"]["message"]
    assert "07-maria" not in resp.json()["error"]["message"]  # never names the other person's adapter
    assert {"op": "load_adapter", "adapter": "07-maria/hindsight"} in api.heartbeat("trainer")


def test_alias_visibility_follows_its_owner(api: ApiHarness) -> None:
    _, bob, zed = _shared_pair(api)
    api.heartbeat("trainer", loaded_adapters=["07-maria/hindsight"])
    # Maria's tablemate sees Maria's adapter but not Bob's alias (another table), and vice versa.
    assert visible(api, zed) == ["07-maria/hindsight"]
    assert visible(api, bob) == ["08-bob/mine"]
    forbidden = api.c.post("/v1/chat/completions", headers=zed, json={"model": "08-bob/mine", **CHAT})
    assert forbidden.status_code == 403
    forbidden = api.c.post("/v1/chat/completions", headers=bob, json={"model": "07-maria/hindsight", **CHAT})
    assert forbidden.status_code == 403
    models = [m["id"] for m in api.c.get("/v1/models", headers=bob).json()["data"]]
    assert "08-bob/mine" in models and "07-maria/hindsight" not in models
