"""Scheduler rules, driven through the HTTP routes: FIFO, one active run per user, claims, progress,
completion, cancel, requeue after a worker dies, timeouts and visibility of jobs and adapters."""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

import pytest
from api_test_helpers import WORKER, ApiHarness, adapter_tar, make_settings
from fastapi.testclient import TestClient

from workshop_api.app import create_app


@pytest.fixture
def api(tmp_path: Path) -> Iterator[ApiHarness]:
    # Housekeeping is driven by hand in these tests, so its loop is made very slow.
    settings = make_settings(tmp_path, reaper_interval_s=1000)
    with TestClient(create_app(settings)) as client:
        yield ApiHarness(client)


def test_fifo_across_users_and_positions(api: ApiHarness) -> None:
    users = [api.user(f"0{i}-user{i}") for i in range(1, 4)]
    ids = [api.train(h, "run").json()["id"] for h in users]
    positions = [api.c.get(f"/v1/training/jobs/{i}", headers=h).json()["position"] for i, h in zip(ids, users)]
    assert positions == [1, 2, 3]
    api.register("w1")
    api.register("w2")
    assert api.claim("w1")["id"] == ids[0]
    assert api.claim("w2")["id"] == ids[1]
    job = api.c.get(f"/v1/training/jobs/{ids[2]}", headers=users[2]).json()
    assert job["position"] == 1 and job["status"] == "queued"


def test_one_active_run_per_user(api: ApiHarness) -> None:
    h = api.user("07-maria")
    first = api.train(h, "one").json()
    second = api.train(h, "two")
    assert second.status_code == 409
    body = second.json()
    assert body["error"]["code"] == "job_already_active"
    assert "still queued (position 1)" in body["error"]["message"]
    assert body["job"]["id"] == first["id"]
    # Cancelling frees the slot.
    assert api.c.post(f"/v1/training/jobs/{first['id']}/cancel", headers=h).json()["status"] == "cancelled"
    assert api.train(h, "two").status_code == 200


def test_claim_progress_complete_and_adapter_visibility(api: ApiHarness) -> None:
    maria, bob, zed = api.user("07-maria"), api.user("07-bob"), api.user("08-zed")
    job = api.train(maria, "hindsight", {"lora_rank": 8}).json()
    assert job["recipe"]["lora_rank"] == 8 and job["recipe"]["lora_alpha"] == 16
    api.register("w1")
    claimed = api.claim("w1")
    assert claimed == {
        "id": job["id"], "name": "hindsight", "owner": "07-maria", "adapter_id": "07-maria/hindsight",
        "file_id": job["file_id"], "recipe": job["recipe"], "base_model": "Qwen/Qwen3-4B-Instruct-2507",
        "timeout_s": 900, "attempt": 1, "init_adapter_sha256": None,
    }
    data = api.c.get(f"/worker/files/{job['file_id']}", headers=WORKER)
    assert data.status_code == 200 and b"question" in data.content

    resp = api.progress(job["id"], step=3, total_steps=10, loss=1.25, epoch=0.3, log_lines=["step 3"])
    assert resp.json() == {"ok": True, "cancel": False}
    running = api.c.get(f"/v1/training/jobs/{job['id']}", headers=maria).json()
    assert running["status"] == "running" and running["worker"] == "w1" and running["position"] is None
    assert running["progress"] == {"step": 3, "total_steps": 10, "loss": 1.25, "epoch": 0.3}
    assert "step 3" in running["log_tail"]

    assert api.complete(job["id"]).json() == {"ok": True}
    done = api.c.get(f"/v1/training/jobs/{job['id']}", headers=maria).json()
    assert done["status"] == "succeeded" and done["adapter"] == "07-maria/hindsight" and done["finished_at"]
    assert done["progress"]["step"] == 10

    def visible(h: dict) -> list[str]:
        return [a["id"] for a in api.c.get("/v1/adapters", headers=h).json()["data"]]

    assert visible(maria) == ["07-maria/hindsight"]
    assert visible(bob) == ["07-maria/hindsight"]  # tablemate
    assert visible(zed) == []
    assert "07-maria/hindsight" in [m["id"] for m in api.c.get("/v1/models", headers=bob).json()["data"]]
    # The archive can be fetched by workers, by URL-encoded id.
    tar = api.c.get("/worker/adapters/07-maria%2Fhindsight", headers=WORKER)
    assert tar.status_code == 200 and tar.content[:2] == b"\x1f\x8b"
    # Jobs: tablemates may look, other tables may not; only the owner may cancel.
    assert api.c.get(f"/v1/training/jobs/{job['id']}", headers=bob).status_code == 200
    assert api.c.get(f"/v1/training/jobs/{job['id']}", headers=zed).status_code == 403
    assert api.c.post(f"/v1/training/jobs/{job['id']}/cancel", headers=bob).status_code == 403
    # The name is now taken.
    again = api.train(maria, "hindsight")
    assert again.status_code == 409 and again.json()["error"]["code"] == "name_taken"


def test_cancel_running_reaches_worker_via_heartbeat_and_progress(api: ApiHarness) -> None:
    h = api.user("07-maria")
    job = api.train(h, "x").json()
    api.register("w1")
    api.claim("w1")
    assert api.c.post(f"/v1/training/jobs/{job['id']}/cancel", headers=h).json()["status"] == "cancelled"
    commands = api.heartbeat("w1", state="training", job_id=job["id"])
    assert {"op": "cancel_job", "job_id": job["id"]} in commands
    # Reports for a cancelled job are refused as stale, which tells the worker to stop.
    progress = api.progress(job["id"], step=1)
    assert progress.status_code == 409 and progress.json()["error"]["code"] == "stale_attempt"
    # A late completion is refused and does not create an adapter.
    assert api.complete(job["id"]).status_code == 409
    assert api.c.get("/v1/adapters", headers=h).json()["data"] == []
    assert api.fail(job["id"], error="x").status_code == 409
    assert api.c.get(f"/v1/training/jobs/{job['id']}", headers=h).json()["status"] == "cancelled"


def test_fail_records_first_line_of_error(api: ApiHarness) -> None:
    h = api.user("07-maria")
    job = api.train(h, "x").json()
    api.register("w1")
    api.claim("w1")
    resp = api.fail(job["id"], error="CUDA out of memory.\nTraceback ...", log_tail=["boom"])
    assert resp.json() == {"ok": True}
    failed = api.c.get(f"/v1/training/jobs/{job['id']}", headers=h).json()
    assert failed["status"] == "failed" and failed["error"] == "CUDA out of memory."
    assert "boom" in failed["log_tail"]
    assert api.train(h, "y").status_code == 200  # a failed run frees the slot


def test_dead_worker_job_is_requeued_once_at_front(api: ApiHarness) -> None:
    a, b = api.user("01-anna"), api.user("02-ben")
    job_a = api.train(a, "x").json()
    job_b = api.train(b, "y").json()
    api.register("w1")
    assert api.claim("w1")["id"] == job_a["id"]

    svc = api.svc
    svc.workers.get("w1").last_seen -= 1000
    for worker in svc.workers.remove_dead():
        svc.jobs.on_worker_removed(worker)
    requeued = api.c.get(f"/v1/training/jobs/{job_a['id']}", headers=a).json()
    assert requeued["status"] == "queued" and requeued["position"] == 1 and requeued["worker"] is None
    assert any("back at the front" in line for line in requeued["log_tail"])
    assert api.c.get(f"/v1/training/jobs/{job_b['id']}", headers=b).json()["position"] == 2

    # The heartbeat of a removed worker is refused so that it registers again.
    gone = api.c.post("/worker/heartbeat", headers=WORKER, json={"worker_id": "w1"})
    assert gone.status_code == 404 and gone.json()["error"]["code"] == "unknown_worker"

    api.register("w2")
    assert api.claim("w2")["id"] == job_a["id"]
    svc.workers.get("w2").last_seen -= 1000
    for worker in svc.workers.remove_dead():
        svc.jobs.on_worker_removed(worker)
    failed = api.c.get(f"/v1/training/jobs/{job_a['id']}", headers=a).json()
    assert failed["status"] == "failed" and "twice" in failed["error"]


def test_restarted_worker_requeues_its_job(api: ApiHarness) -> None:
    h = api.user("07-maria")
    job = api.train(h, "x").json()
    api.register("w1")
    api.claim("w1")
    api.register("w1")  # the agent restarted
    assert api.c.get(f"/v1/training/jobs/{job['id']}", headers=h).json()["status"] == "queued"


def test_orphaned_running_job_is_requeued_by_sweep(api: ApiHarness) -> None:
    """After an API restart the registry is empty; a running job whose worker never returns is requeued."""
    h = api.user("07-maria")
    job = api.train(h, "x").json()
    api.register("w1")
    api.claim("w1")
    svc = api.svc
    del svc.workers.workers["w1"]
    svc.jobs.started -= 1000
    svc.db.run("UPDATE jobs SET updated_at = updated_at - 1000 WHERE id = ?", (job["id"],))
    svc.jobs.sweep()
    assert api.c.get(f"/v1/training/jobs/{job['id']}", headers=h).json()["status"] == "queued"


def test_job_timeout_fails_and_cancels(api: ApiHarness) -> None:
    h = api.user("07-maria")
    job = api.train(h, "x").json()
    api.register("w1")
    api.claim("w1")
    api.svc.settings.job_timeout_s = 0
    api.svc.db.run("UPDATE jobs SET started_at = '2020-01-01T00:00:00Z' WHERE id = ?", (job["id"],))
    api.svc.jobs.sweep()
    failed = api.c.get(f"/v1/training/jobs/{job['id']}", headers=h).json()
    assert failed["status"] == "failed" and "limit" in failed["error"]
    assert {"op": "cancel_job", "job_id": job["id"]} in api.heartbeat("w1", job_id=job["id"])


def test_worker_skips_jobs_above_its_max_rank(api: ApiHarness) -> None:
    a, b = api.user("01-anna"), api.user("02-ben")
    big = api.train(a, "big", {"lora_rank": 64}).json()
    small = api.train(b, "small", {"lora_rank": 8}).json()
    api.register("small-gpu", rank=16)
    assert api.claim("small-gpu")["id"] == small["id"]
    api.register("big-gpu", rank=64)
    assert api.claim("big-gpu")["id"] == big["id"]


def test_jobs_a_worker_cannot_run_never_hide_runnable_ones(api: ApiHarness) -> None:
    # More rank-64 runs than one claim looks at (50), all ahead of one rank-8 run.
    for i in range(55):
        assert api.train(api.user(f"01-u{i:02d}x"), "big", {"lora_rank": 64}).status_code == 200
    small = api.train(api.user("02-ben"), "small", {"lora_rank": 8}).json()
    api.register("small-gpu", rank=16)
    assert api.claim("small-gpu")["id"] == small["id"]


def test_heartbeat_with_stale_job_gets_cancel(api: ApiHarness) -> None:
    api.register("w1")
    assert api.heartbeat("w1", job_id="job-doesnotexist") == [{"op": "cancel_job", "job_id": "job-doesnotexist"}]


def test_bad_adapter_archives_are_refused(api: ApiHarness) -> None:
    h = api.user("07-maria")
    job = api.train(h, "x").json()
    api.register("w1")
    api.claim("w1")
    assert api.complete(job["id"], b"not a tarball").status_code == 400
    assert api.complete(job["id"], adapter_tar(with_config=False)).status_code == 400
    assert api.complete(job["id"], adapter_tar({"../evil": b"x"})).status_code == 400
    assert api.c.get(f"/v1/training/jobs/{job['id']}", headers=h).json()["status"] == "running"
    assert api.complete(job["id"]).status_code == 200


def test_training_requires_own_well_formed_file(api: ApiHarness) -> None:
    maria, bob = api.user("07-maria"), api.user("07-bob")
    bad = api.c.post("/v1/files", headers=maria, files={"file": ("d.jsonl", b'{"messages": []}\n')}).json()["id"]
    resp = api.c.post("/v1/training/jobs", headers=maria, json={"name": "x", "file_id": bad})
    assert resp.status_code == 400 and resp.json()["error"]["code"] == "invalid_training_data"
    good = api.upload(maria)
    resp = api.c.post("/v1/training/jobs", headers=bob, json={"name": "x", "file_id": good})
    assert resp.status_code == 404
    resp = api.c.post("/v1/training/jobs", headers=maria, json={"name": "Bad Name", "file_id": good})
    assert resp.status_code == 400 and resp.json()["error"]["code"] == "invalid_name"
    resp = api.c.post("/v1/training/jobs", headers=maria, json={"name": "x", "file_id": good,
                                                              "recipe": {"lora_rank": 128}})
    assert resp.status_code == 400 and "lora_rank" in resp.json()["error"]["message"]


def test_jobs_list_is_own_newest_first(api: ApiHarness) -> None:
    h = api.user("07-maria")
    first = api.train(h, "a").json()
    api.c.post(f"/v1/training/jobs/{first['id']}/cancel", headers=h)
    second = api.train(h, "b").json()
    ids = [j["id"] for j in api.c.get("/v1/training/jobs", headers=h).json()["data"]]
    assert ids == [second["id"], first["id"]]
    assert api.c.get("/v1/training/jobs", headers=api.user("07-bob")).json()["data"] == []
