"""Several training runs per worker: `max_jobs` at registration, `running_jobs` on claim, `job_ids` on
heartbeat, and the attempt, cancel and requeue rules applied to each run on its own."""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

import pytest
from api_test_helpers import WORKER, ApiHarness, make_settings
from fastapi.testclient import TestClient

from workshop_api.app import create_app


@pytest.fixture
def api(tmp_path: Path) -> Iterator[ApiHarness]:
    settings = make_settings(tmp_path, reaper_interval_s=1000)
    with TestClient(create_app(settings)) as client:
        yield ApiHarness(client)


def register(api: ApiHarness, worker_id: str = "w1", max_jobs: int | None = 2) -> None:
    body = {"worker_id": worker_id, "gpu_name": "RTX", "gpu_mem_gb": 32, "vllm_url": "http://vllm.invalid:8000",
            "max_lora_rank": 64}
    if max_jobs is not None:
        body["max_jobs"] = max_jobs
    resp = api.c.post("/worker/register", headers=WORKER, json=body)
    assert resp.status_code == 200, resp.text


def claim(api: ApiHarness, running: list[str] | None, worker_id: str = "w1") -> dict | None:
    body: dict = {"worker_id": worker_id}
    if running is not None:
        body["running_jobs"] = running
    resp = api.c.post("/worker/jobs/claim", headers=WORKER, json=body)
    assert resp.status_code in (200, 204), resp.text
    if resp.status_code == 204:
        return None
    job = resp.json()["job"]
    api.claims[job["id"]] = {"worker_id": worker_id, "attempt": job["attempt"]}
    return job


def queue_jobs(api: ApiHarness, n: int) -> list[tuple[str, dict[str, str]]]:
    out = []
    for i in range(n):
        h = api.user(f"0{i + 1}-user{i + 1}")
        out.append((api.train(h, "run").json()["id"], h))
    return out


def status(api: ApiHarness, job_id: str, headers: dict[str, str]) -> str:
    return api.c.get(f"/v1/training/jobs/{job_id}", headers=headers).json()["status"]


def test_worker_holds_up_to_max_jobs(api: ApiHarness) -> None:
    (a, ha), (b, hb), (c, hc) = queue_jobs(api, 3)
    register(api, max_jobs=2)
    assert claim(api, [])["id"] == a
    assert claim(api, [a])["id"] == b
    assert claim(api, [a, b]) is None  # both slots taken: the third waits in the queue
    assert status(api, c, hc) == "queued"
    worker = api.c.get("/v1/status", headers=ha).json()["workers"][0]
    assert worker["max_jobs"] == 2 and worker["running_jobs"] == 2
    # One run finishes: its slot is free again.
    assert api.complete(a).status_code == 200
    assert claim(api, [b])["id"] == c
    assert status(api, b, hb) == "running"


def test_default_is_one_job_per_worker(api: ApiHarness) -> None:
    (a, _), (b, hb) = queue_jobs(api, 2)
    register(api, max_jobs=None)
    assert claim(api, [])["id"] == a
    assert claim(api, [a]) is None
    assert status(api, b, hb) == "queued"


def test_max_jobs_is_capped(api: ApiHarness) -> None:
    register(api, max_jobs=50)
    assert api.svc.workers.get("w1").max_jobs == 8
    register(api, "w2", max_jobs=0)
    assert api.svc.workers.get("w2").max_jobs == 1


def test_claim_requeues_only_runs_the_worker_no_longer_has(api: ApiHarness) -> None:
    (a, ha), (b, _), _ = queue_jobs(api, 3)
    register(api, max_jobs=3)
    claim(api, [])
    claim(api, [a])
    # The worker says only `a` is still going: `b` was lost (e.g. its trainer died without a report).
    assert claim(api, [a])["id"] == b  # requeued at the front, claimed again as attempt 2
    assert api.claims[b]["attempt"] == 2
    assert status(api, a, ha) == "running"
    # A stale report from the lost attempt is refused; the current attempt is accepted.
    assert api.progress(b, attempt=1, step=1).status_code == 409
    assert api.progress(b, step=1).status_code == 200


def test_claim_without_running_list_means_nothing_runs(api: ApiHarness) -> None:
    """A one-job worker (no `running_jobs`) claims only when idle, so its running jobs were lost."""
    (a, ha), _ = queue_jobs(api, 2)
    register(api, max_jobs=2)
    claim(api, [])
    assert claim(api, None)["id"] == a  # `a` went back to the front and is claimed again
    assert api.claims[a]["attempt"] == 2
    assert status(api, a, ha) == "running"


def test_cancel_and_heartbeat_reports_are_per_run(api: ApiHarness) -> None:
    (a, ha), (b, hb) = queue_jobs(api, 2)
    register(api, max_jobs=2)
    claim(api, [])
    claim(api, [a])
    assert api.c.post(f"/v1/training/jobs/{b}/cancel", headers=hb).json()["status"] == "cancelled"
    commands = api.heartbeat("w1", state="training", job_id=a, job_ids=[a, b])
    assert commands == [{"op": "cancel_job", "job_id": b}]
    assert api.heartbeat("w1", state="training", job_id=a, job_ids=[a]) == []
    assert status(api, a, ha) == "running"
    # A run the worker still reports after it was cancelled is cancelled again at every heartbeat.
    assert {"op": "cancel_job", "job_id": b} in api.heartbeat("w1", job_id=a, job_ids=[a, b])


def test_restart_requeues_every_run(api: ApiHarness) -> None:
    (a, ha), (b, hb) = queue_jobs(api, 2)
    register(api, max_jobs=2)
    claim(api, [])
    claim(api, [a])
    register(api, max_jobs=2)  # the agent restarted: both runs are gone
    assert status(api, a, ha) == "queued" and status(api, b, hb) == "queued"
