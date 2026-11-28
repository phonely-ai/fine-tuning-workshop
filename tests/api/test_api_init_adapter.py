"""Continued training (``init_adapter`` in the recipe): validation, LoRA shape, cache keys and lineage."""

from __future__ import annotations

import hashlib
import json

from api_test_helpers import ADMIN, WORKER, ApiHarness, adapter_tar, example, jsonl

from workshop_api.jobs import training_key
from workshop_api.recipes import normalize_recipe

ROWS = [example(200), example(201)]
LIVE_CONFIG = {"base_model_name_or_path": "Qwen/Qwen3-4B-Instruct-2507", "peft_type": "LORA", "r": 16,
               "lora_alpha": 32}


def publish(api: ApiHarness, name: str = "live", marker: str = "") -> bytes:
    """Upload an organiser's shared adapter (its rank and alpha live only in its adapter_config.json)."""
    archive = adapter_tar({"adapter_config.json": json.dumps({**LIVE_CONFIG, "marker": marker}).encode()})
    resp = api.c.post("/admin/adapters", headers=ADMIN, data={"name": name},
                      files={"adapter": ("a.tar.gz", archive, "application/gzip")})
    assert resp.status_code == 200, resp.text
    return archive


def train(api: ApiHarness, headers: dict, name: str, recipe: dict) -> dict:
    resp = api.train(headers, name, recipe, rows=ROWS)
    assert resp.status_code == 200, resp.text
    return resp.json()


def finish(api: ApiHarness, job_id: str) -> None:
    claimed = api.claim()
    assert claimed is not None and claimed["id"] == job_id
    assert api.complete(job_id).status_code == 200


def error(resp) -> tuple[int, str, str]:
    body = resp.json()["error"]
    return resp.status_code, body["code"], body["message"]


def test_the_starting_adapter_must_exist_and_be_usable_like_in_chat(api: ApiHarness) -> None:
    maria, ana, bo = api.user("07-maria"), api.user("07-ana"), api.user("08-bo")
    publish(api)
    for bad in ("base", "claude", "live", "shared/", "Shared/Live", 5):
        status, code, message = error(api.train(maria, "fix", {"init_adapter": bad}))
        assert (status, code) == (400, "invalid_recipe") and "adapter id such as 'shared/live'" in message, bad
    status, code, message = error(api.train(maria, "fix", {"init_adapter": "shared/nope"}))
    assert (status, code) == (404, "adapter_not_found") and "no adapter called 'shared/nope'" in message
    # A tablemate's adapter is fine, another table's is not, and nothing is queued for refused runs.
    ana_job = train(api, ana, "first", {})
    api.register("w1")
    finish(api, ana_job["id"])
    status, code, message = error(api.train(bo, "fix", {"init_adapter": "07-ana/first"}))
    assert (status, code) == (403, "forbidden") and "belongs to another table" in message
    status, code, _ = error(api.train(maria, "fix", {"init_adapter": "07-maria/not-trained-yet"}))
    assert (status, code) == (404, "adapter_not_found")
    assert api.c.get("/v1/training/jobs", headers=bo).json()["data"] == []
    assert train(api, maria, "from-ana", {"init_adapter": "07-ana/first"})["status"] == "queued"
    # A start whose rank no worker takes is refused at once instead of waiting in the queue forever.
    huge = adapter_tar({"adapter_config.json": json.dumps({**LIVE_CONFIG, "r": 128, "lora_alpha": 256}).encode()})
    assert api.c.post("/admin/adapters", headers=ADMIN, data={"name": "huge"},
                      files={"adapter": ("a.tar.gz", huge, "application/gzip")}).status_code == 200
    status, code, message = error(api.train(ana, "fix", {"init_adapter": "shared/huge"}))
    assert (status, code) == (400, "invalid_recipe") and "rank from 4 to 64" in message


def test_a_continued_run_keeps_the_starting_adapters_rank_and_alpha(api: ApiHarness) -> None:
    maria = api.user("07-maria")
    publish(api)
    job = train(api, maria, "fix-impostor", {"init_adapter": "shared/live", "lora_rank": 8, "lora_alpha": 8,
                                             "batch_size": 4, "learning_rate": 2e-4})
    assert job["recipe"]["init_adapter"] == "shared/live"
    assert (job["recipe"]["lora_rank"], job["recipe"]["lora_alpha"]) == (16, 32)  # the start's, not the request's
    assert job["log_tail"][0] == "continues training shared/live (keeping its LoRA rank 16 and alpha 32)"
    api.register("w1")
    claimed = api.claim()
    assert claimed["recipe"]["init_adapter"] == "shared/live" and claimed["recipe"]["batch_size"] == 4
    # The worker downloads the start through the worker API.
    resp = api.c.get("/worker/adapters/shared%2Flive", headers={"Authorization": "Bearer test-worker-token"})
    assert resp.status_code == 200 and resp.content.startswith(b"\x1f\x8b")


def test_the_cache_key_names_the_start_so_same_start_hits_and_different_starts_never_collide(api: ApiHarness) -> None:
    maria, ana = api.user("07-maria"), api.user("07-ana")
    archive = publish(api)
    plain = train(api, maria, "plain", {"batch_size": 4})
    # Without a start the key is exactly what it always was (so pre-trained designs still hit the cache).
    data = hashlib.sha256(jsonl(ROWS)).hexdigest()
    assert plain["train_key"] == training_key("Qwen/Qwen3-4B-Instruct-2507", normalize_recipe({"batch_size": 4}), data)
    api.register("w1")
    finish(api, plain["id"])

    first = train(api, maria, "fix", {"init_adapter": "shared/live", "batch_size": 4, "lora_rank": 8})
    assert first["train_key"] not in (plain["train_key"], None)
    expected = training_key("Qwen/Qwen3-4B-Instruct-2507",
                            {**normalize_recipe({"batch_size": 4, "lora_rank": 16, "lora_alpha": 32}),
                             "init_adapter": "sha256:" + hashlib.sha256(archive).hexdigest()}, data)
    assert first["train_key"] == expected  # the shared adapter is named by its archive's checksum
    finish(api, first["id"])

    # Same start, data and settings (a different requested rank changes nothing): ready at once.
    again = train(api, ana, "fix", {"init_adapter": "shared/live", "batch_size": 4, "lora_rank": 32})
    assert again["cached"] is True and again["status"] == "succeeded" and again["adapter"] == "07-ana/fix"
    assert again["train_key"] == first["train_key"]

    # Another start with the same data and settings trains for real, and so does continuing from it.
    other = train(api, ana, "fix-2", {"init_adapter": "07-maria/plain", "batch_size": 4})
    assert other["cached"] is False and other["train_key"] != first["train_key"]
    plain_row = api.svc.db.one("SELECT train_key FROM adapters WHERE id = '07-maria/plain'")
    assert other["train_key"] == training_key(
        "Qwen/Qwen3-4B-Instruct-2507", {**normalize_recipe({"batch_size": 4, "lora_rank": 16, "lora_alpha": 32}),
                                        "init_adapter": f"train:{plain_row['train_key']}"}, data)

    # Republishing the shared adapter with other weights makes it a different start.
    publish(api, marker="new weights")
    fresh = train(api, maria, "fix-new", {"init_adapter": "shared/live", "batch_size": 4})
    assert fresh["cached"] is False and fresh["train_key"] != first["train_key"]


def test_the_new_adapter_records_its_parent_and_the_listing_shows_it(api: ApiHarness) -> None:
    maria, ana = api.user("07-maria"), api.user("07-ana")
    publish(api)
    job = train(api, maria, "fix", {"init_adapter": "shared/live"})
    api.register("w1")
    finish(api, job["id"])
    alias = train(api, ana, "fix", {"init_adapter": "shared/live"})  # from the training cache
    assert alias["cached"] is True
    chained = train(api, maria, "fix-twice", {"init_adapter": "07-maria/fix"})
    finish(api, chained["id"])
    listing = {a["id"]: a for a in api.c.get("/v1/adapters", headers=maria).json()["data"]}
    assert listing["07-maria/fix"]["parent"] == "shared/live"
    assert listing["07-ana/fix"]["parent"] == "shared/live"
    assert listing["07-maria/fix-twice"]["parent"] == "07-maria/fix"
    assert listing["shared/live"]["parent"] is None
    # Promoting a fix keeps its lineage.
    resp = api.c.post("/admin/adapters/promote", headers=ADMIN, json={"source": "07-maria/fix", "name": "fixed"})
    assert resp.status_code == 200
    assert {a["id"]: a for a in api.c.get("/v1/adapters", headers=maria).json()["data"]}["shared/fixed"]["parent"] \
        == "shared/live"


def test_a_run_pins_the_checksum_of_its_start_when_queued(api: ApiHarness) -> None:
    maria, ana = api.user("07-maria"), api.user("07-ana")
    first = publish(api, marker="v1")
    queued = train(api, maria, "fix", {"init_adapter": "shared/live"})
    publish(api, marker="v2")  # republished while the run waits
    api.register("w1")
    claimed = api.claim()
    assert claimed["id"] == queued["id"]
    # The worker gets the checksum of the archive as it was when the run was queued, not the new one.
    assert claimed["init_adapter_sha256"] == hashlib.sha256(first).hexdigest()
    now = api.c.get("/worker/adapters/shared%2Flive", headers=WORKER)
    assert now.status_code == 200 and hashlib.sha256(now.content).hexdigest() != claimed["init_adapter_sha256"]
    # A run from a trained adapter pins that adapter's archive too; a new adapter pins nothing.
    assert api.complete(claimed["id"]).status_code == 200
    plain = train(api, ana, "plain", {})
    assert api.claim()["init_adapter_sha256"] is None and plain["id"]
