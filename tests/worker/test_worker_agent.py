"""The worker agent against an in-process stub API and stub vLLM, with the mock trainer."""

from __future__ import annotations

import asyncio
import hashlib
import io
import itertools
import json
import tarfile
import time
from pathlib import Path

from conftest import Harness, adapter_archive, job, wait_for
from worker_stubs import BASE_MODEL

from workshop_worker.agent import Backoff, parse_event
from workshop_worker.gpu import GpuInfo

ADAPTER = "07-maria/hindsight"


def archive_files(archive: bytes) -> dict[str, bytes]:
    with tarfile.open(fileobj=io.BytesIO(archive), mode="r:gz") as tar:
        return {m.name: tar.extractfile(m).read() for m in tar.getmembers() if m.isfile()}


# ---------------------------------------------------------------- register and heartbeat


async def test_register_and_heartbeat_report_status(harness: Harness):
    await wait_for(lambda: len(harness.api.heartbeats) >= 3, what="three heartbeats")
    reg = harness.api.registrations[0]
    assert reg == {
        "worker_id": "gpu-1",
        "gpu_name": "none",
        "gpu_mem_gb": 0.0,
        "vllm_url": "http://10.0.0.5:8000",
        "max_lora_rank": 64,
        "max_jobs": 1,
    }
    hb = harness.last_heartbeat()
    assert hb == {
        "worker_id": "gpu-1",
        "state": "idle",
        "vllm_healthy": True,
        "loaded_adapters": [],
        "inflight": 3,
        "gpu_mem_used_gb": None,
        "job_id": None,
        "job_ids": [],
    }


async def test_reregisters_after_api_restart(harness: Harness):
    assert len(harness.api.registrations) == 1
    harness.api.restart()
    await wait_for(lambda: len(harness.api.registrations) == 2, what="second registration")
    n = len(harness.api.heartbeats)
    await wait_for(lambda: len(harness.api.heartbeats) > n + 2, what="heartbeats after re-register")


async def test_survives_api_errors_with_backoff(harness: Harness):
    harness.api.heartbeat_errors = 4
    await wait_for(lambda: harness.api.heartbeat_errors == 0, what="errors consumed")
    n = len(harness.api.heartbeats)
    await wait_for(lambda: len(harness.api.heartbeats) > n + 2, what="heartbeats after errors")


def test_backoff_grows_and_resets():
    b = Backoff(1.0, 8.0)
    delays = [b.next() for _ in range(6)]
    assert 0.8 <= delays[0] <= 1.0
    assert 6.4 <= delays[-1] <= 8.0
    assert all(later >= earlier * 0.8 for earlier, later in itertools.pairwise(delays))
    b.reset()
    assert b.next() <= 1.0


def test_parse_event_ignores_library_output():
    assert parse_event('{"event": "progress", "step": 1}') == {"event": "progress", "step": 1}
    assert parse_event("Loading checkpoint shards: 100%") is None
    assert parse_event('{"not": "an event"}') is None


# ---------------------------------------------------------------- adapter commands


async def test_load_adapter_command_downloads_unpacks_and_loads(harness: Harness, tmp_path: Path):
    harness.api.adapters[ADAPTER] = adapter_archive(tmp_path, ADAPTER)
    harness.api.commands.append({"op": "load_adapter", "adapter": ADAPTER})
    await wait_for(lambda: ADAPTER in harness.vllm.loras, what="adapter in vLLM")
    path = Path(harness.vllm.loras[ADAPTER])
    assert path.parent == harness.cfg.adapter_dir
    config = json.loads((path / "adapter_config.json").read_text())
    assert config["base_model_name_or_path"] == BASE_MODEL  # a local path was rewritten to the hub id
    assert (path / "adapter_model.safetensors").is_file()
    await wait_for(
        lambda: harness.last_heartbeat()["loaded_adapters"] == [ADAPTER], what="heartbeat lists it"
    )


async def test_load_adapter_from_nested_archive(harness: Harness, tmp_path: Path):
    harness.api.adapters["shared/starter"] = adapter_archive(tmp_path, "shared/starter", nested=True)
    harness.api.commands.append({"op": "load_adapter", "adapter": "shared/starter"})
    await wait_for(lambda: "shared/starter" in harness.vllm.loras, what="nested adapter loaded")
    assert (Path(harness.vllm.loras["shared/starter"]) / "adapter_config.json").is_file()


async def test_new_version_reloads_in_place_from_a_new_path(harness: Harness, tmp_path: Path):
    harness.api.adapters[ADAPTER] = adapter_archive(tmp_path, ADAPTER, marker="v1")
    harness.api.commands.append({"op": "load_adapter", "adapter": ADAPTER})
    await wait_for(lambda: ADAPTER in harness.vllm.loras, what="v1 loaded")
    old = Path(harness.vllm.loras[ADAPTER])
    await wait_for(lambda: ADAPTER in harness.agent.loaded, what="agent sees v1")
    harness.api.adapters[ADAPTER] = adapter_archive(tmp_path, ADAPTER, marker="v2")
    await harness.agent.load_from_api(ADAPTER)  # what a repeated load_adapter command does
    new = Path(harness.vllm.loras[ADAPTER])
    assert new != old and not old.exists()
    assert harness.vllm.loads[-1]["load_inplace"] is True
    assert json.loads((new / "adapter_config.json").read_text())["marker"] == "v2"


async def test_unload_adapter_command(harness: Harness, tmp_path: Path):
    harness.api.adapters[ADAPTER] = adapter_archive(tmp_path, ADAPTER)
    harness.api.commands.append({"op": "load_adapter", "adapter": ADAPTER})
    await wait_for(lambda: ADAPTER in harness.vllm.loras, what="loaded")
    path = Path(harness.vllm.loras[ADAPTER])
    harness.api.commands.append({"op": "unload_adapter", "adapter": ADAPTER})
    await wait_for(lambda: ADAPTER not in harness.vllm.loras, what="unloaded")
    await wait_for(lambda: not path.exists(), what="deleted from disk")
    await wait_for(lambda: harness.last_heartbeat()["loaded_adapters"] == [], what="heartbeat empty")


async def test_bad_adapter_is_reported_not_fatal(harness: Harness, tmp_path: Path):
    harness.api.adapters["07-maria/huge"] = adapter_archive(tmp_path, "07-maria/huge", rank=128)
    harness.api.commands.append({"op": "load_adapter", "adapter": "07-maria/huge"})
    harness.api.commands.append({"op": "load_adapter", "adapter": "07-maria/missing"})
    await wait_for(lambda: len(harness.agent.load_failures) == 2, what="both loads fail")
    assert harness.vllm.loras == {}
    n = len(harness.api.heartbeats)
    await wait_for(lambda: len(harness.api.heartbeats) > n + 1, what="agent still heartbeating")


async def test_vllm_restart_then_reload_on_demand(harness: Harness, tmp_path: Path):
    harness.api.adapters[ADAPTER] = adapter_archive(tmp_path, ADAPTER)
    harness.api.commands.append({"op": "load_adapter", "adapter": ADAPTER})
    await wait_for(lambda: harness.last_heartbeat()["loaded_adapters"] == [ADAPTER], what="loaded")
    harness.vllm.healthy = False
    await wait_for(lambda: harness.last_heartbeat()["vllm_healthy"] is False, what="unhealthy reported")
    assert harness.last_heartbeat()["loaded_adapters"] == []
    harness.vllm.restart()
    harness.vllm.healthy = True
    await wait_for(lambda: harness.last_heartbeat()["vllm_healthy"] is True, what="healthy again")
    assert harness.last_heartbeat()["loaded_adapters"] == []
    harness.api.commands.append({"op": "load_adapter", "adapter": ADAPTER})  # the API asks again
    await wait_for(lambda: harness.last_heartbeat()["loaded_adapters"] == [ADAPTER], what="reloaded")


async def test_lru_keeps_at_most_n_adapters(tmp_path: Path, mock_env):
    h = Harness(tmp_path, max_adapters_on_disk=2)
    await h.start()
    try:
        for i in range(3):
            name = f"07-maria/a{i}"
            h.api.adapters[name] = adapter_archive(tmp_path, name)
            assert await h.agent.load_from_api(name)
            await asyncio.sleep(0.01)  # distinct last-used times
        assert sorted(h.vllm.loras) == ["07-maria/a1", "07-maria/a2"]
        assert "07-maria/a0" in h.vllm.unloads
        assert sorted(h.agent.store.entries) == ["07-maria/a1", "07-maria/a2"]
        dirs = [p for p in h.cfg.adapter_dir.iterdir() if p.is_dir()]
        assert len(dirs) == 2
    finally:
        await h.stop()


# ---------------------------------------------------------------- training jobs


async def test_job_success_streams_progress_uploads_and_loads(harness: Harness):
    harness.api.queue.append(job("job-1"))
    await wait_for(
        lambda: any(hb["state"] == "training" and hb["job_id"] == "job-1" for hb in harness.api.heartbeats),
        what="a heartbeat saying training job-1",
    )
    await wait_for(lambda: "job-1" in harness.api.completed, what="job completed")
    progress = harness.api.progress["job-1"]
    assert progress[-1]["step"] == progress[-1]["total_steps"] == 3  # 20 examples, batch 8
    assert any(p["log_lines"] for p in progress)
    assert all(set(p) >= {"step", "total_steps", "loss", "epoch", "log_lines"} for p in progress)
    done = harness.api.completed["job-1"]
    files = archive_files(done["archive"])
    assert set(files) == {"adapter_config.json", "adapter_model.safetensors"}
    assert json.loads(files["adapter_config.json"])["base_model_name_or_path"] == BASE_MODEL
    assert done["metrics"]["worker_id"] == "gpu-1" and done["metrics"]["steps"] == 3
    assert ADAPTER in harness.vllm.loras  # loaded before "complete", so the first request is instant
    await wait_for(lambda: harness.last_heartbeat()["state"] == "idle", what="idle again")
    assert harness.last_heartbeat()["loaded_adapters"] == [ADAPTER]
    assert not any(harness.cfg.work_dir.iterdir())  # job folder cleaned up


async def test_job_failure_reports_error_and_log_tail(harness: Harness, mock_env):
    mock_env.setenv("MOCK_TRAIN_FAIL", "1")
    harness.api.queue.append(job("job-2"))
    await wait_for(lambda: "job-2" in harness.api.failed, what="failure reported")
    failed = harness.api.failed["job-2"]
    assert "mock failure" in failed["error"]
    assert failed["log_tail"] and any("mock trainer" in line for line in failed["log_tail"])
    assert "job-2" not in harness.api.completed


async def test_bad_training_data_fails_with_line_number(harness: Harness):
    harness.api.files["file-bad"] = b'{"prompt": [{"role": "user", "content": "hi"}], "completion": []}\n'
    harness.api.queue.append(job("job-3", file_id="file-bad"))
    await wait_for(lambda: "job-3" in harness.api.failed, what="failure reported")
    assert "line 1" in harness.api.failed["job-3"]["error"]
    assert "completion" in harness.api.failed["job-3"]["error"]


async def test_missing_training_file_fails_the_job(harness: Harness):
    harness.api.queue.append(job("job-4", file_id="file-nope"))
    await wait_for(lambda: "job-4" in harness.api.failed, what="failure reported")
    assert "training file" in harness.api.failed["job-4"]["error"]


async def test_cancel_by_heartbeat_command_kills_trainer(harness: Harness, mock_env):
    mock_env.setenv("MOCK_TRAIN_SECONDS", "60")
    harness.api.queue.append(job("job-5"))
    await wait_for(lambda: harness.api.progress.get("job-5"), what="first progress")
    started = time.monotonic()
    harness.api.commands.append({"op": "cancel_job", "job_id": "job-5"})
    await wait_for(lambda: harness.agent.current is None, timeout=15, what="job stopped")
    assert time.monotonic() - started < 12
    assert "job-5" not in harness.api.completed and "job-5" not in harness.api.failed
    # The worker goes back to work.
    mock_env.setenv("MOCK_TRAIN_SECONDS", "0.2")
    harness.api.queue.append(job("job-6", name="second"))
    await wait_for(lambda: "job-6" in harness.api.completed, what="next job done")


async def test_cancel_by_progress_reply(harness: Harness, mock_env):
    mock_env.setenv("MOCK_TRAIN_SECONDS", "60")
    harness.api.cancel_on_progress.add("job-7")
    harness.api.queue.append(job("job-7"))
    await wait_for(lambda: harness.api.progress.get("job-7"), what="first progress")
    await wait_for(lambda: harness.agent.current is None, timeout=15, what="job stopped")
    assert "job-7" not in harness.api.completed and "job-7" not in harness.api.failed


async def test_job_timeout_fails_with_clear_message(harness: Harness, mock_env):
    mock_env.setenv("MOCK_TRAIN_SECONDS", "60")
    harness.api.queue.append(job("job-8", timeout_s=1))
    await wait_for(lambda: "job-8" in harness.api.failed, timeout=15, what="timeout reported")
    assert "time limit" in harness.api.failed["job-8"]["error"]


async def test_job_gone_at_complete_unloads_orphan(harness: Harness):
    harness.api.reject_complete.add("job-9")
    harness.api.queue.append(job("job-9", name="orphan"))
    await wait_for(lambda: "07-maria/orphan" in harness.vllm.unloads, what="orphan unloaded")
    assert "07-maria/orphan" not in harness.vllm.loras
    await wait_for(lambda: harness.agent.current is None, what="job finished")
    assert "07-maria/orphan" not in harness.agent.store.entries


async def test_job_gone_mid_training_stops_it(harness: Harness, mock_env):
    mock_env.setenv("MOCK_TRAIN_SECONDS", "60")
    harness.api.gone_jobs.add("job-11")  # e.g. requeued to another worker after a long network cut
    harness.api.queue.append(job("job-11"))
    await wait_for(lambda: harness.agent.current is not None, what="job started")
    await wait_for(lambda: harness.agent.current is None, timeout=15, what="job stopped")
    assert "job-11" not in harness.api.completed and "job-11" not in harness.api.failed


async def test_does_not_claim_until_vllm_is_healthy(tmp_path: Path, mock_env):
    h = Harness(tmp_path)
    h.vllm.healthy = False
    await h.start()
    try:
        h.api.queue.append(job("job-10"))
        await wait_for(lambda: len(h.api.heartbeats) >= 5, what="heartbeats")
        assert h.api.claims == 0 and h.api.queue
        h.vllm.healthy = True
        await wait_for(lambda: "job-10" in h.api.completed, what="job done once vLLM is up")
    finally:
        await h.stop()


# ---------------------------------------------------------------- attempts and stale attempts


async def test_reports_carry_worker_id_and_attempt(harness: Harness, mock_env):
    harness.api.queue.append(job("job-20", attempt=3))
    await wait_for(lambda: "job-20" in harness.api.completed, what="job completed")
    assert all(p["worker_id"] == "gpu-1" and p["attempt"] == 3 for p in harness.api.progress["job-20"])
    done = harness.api.completed["job-20"]
    assert done["worker_id"] == "gpu-1" and done["attempt"] == 3
    mock_env.setenv("MOCK_TRAIN_FAIL", "1")
    harness.api.queue.append(job("job-21", attempt=2))
    await wait_for(lambda: "job-21" in harness.api.failed, what="failure reported")
    assert harness.api.failed["job-21"]["worker_id"] == "gpu-1"
    assert harness.api.failed["job-21"]["attempt"] == 2


async def test_stale_attempt_on_progress_kills_trainer_and_goes_idle(harness: Harness, mock_env):
    mock_env.setenv("MOCK_TRAIN_SECONDS", "60")
    harness.api.stale["job-22"] = {"progress", "complete", "fail"}
    harness.api.queue.append(job("job-22"))
    await wait_for(lambda: ("job-22", "progress") in harness.api.stale_refusals, what="stale answer")
    await wait_for(lambda: harness.agent.current is None, timeout=15, what="trainer stopped")
    assert "job-22" not in harness.api.completed and "job-22" not in harness.api.failed
    assert ("job-22", "fail") not in harness.api.stale_refusals  # nothing reported for a stale attempt
    assert "07-maria/hindsight" not in harness.vllm.loras
    await wait_for(lambda: harness.last_heartbeat()["state"] == "idle", what="idle")
    mock_env.setenv("MOCK_TRAIN_SECONDS", "0.2")
    harness.api.queue.append(job("job-23", name="next"))
    await wait_for(lambda: "job-23" in harness.api.completed, what="next job done")


async def test_stale_attempt_on_complete_discards_adapter(harness: Harness):
    harness.api.stale["job-24"] = {"complete"}
    harness.api.queue.append(job("job-24", name="late"))
    await wait_for(lambda: ("job-24", "complete") in harness.api.stale_refusals, what="stale complete")
    await wait_for(lambda: harness.agent.current is None, what="job finished")
    assert "07-maria/late" not in harness.vllm.loras and "07-maria/late" in harness.vllm.unloads
    assert "07-maria/late" not in harness.agent.store.entries
    assert not [p for p in harness.cfg.adapter_dir.iterdir() if "late" in p.name]
    assert "job-24" not in harness.api.failed
    await wait_for(lambda: harness.last_heartbeat()["state"] == "idle", what="idle")


async def test_stale_attempt_on_fail_goes_idle(harness: Harness, mock_env):
    mock_env.setenv("MOCK_TRAIN_FAIL", "1")
    harness.api.stale["job-25"] = {"fail"}
    harness.api.queue.append(job("job-25"))
    await wait_for(lambda: ("job-25", "fail") in harness.api.stale_refusals, what="stale fail")
    await wait_for(lambda: harness.agent.current is None, what="job finished")
    n = len(harness.api.stale_refusals)
    await wait_for(lambda: len(harness.api.heartbeats) > 5, what="more heartbeats")
    assert len(harness.api.stale_refusals) == n  # not retried


# ---------------------------------------------------------------- verify before complete


async def test_adapter_is_loaded_and_probed_before_complete(harness: Harness):
    harness.api.queue.append(job("job-26", name="probed"))
    await wait_for(lambda: "job-26" in harness.api.completed, what="job completed")
    probes = [c for c in harness.vllm.chats if c["model"] == "07-maria/probed"]
    assert len(probes) == 1 and probes[0]["max_tokens"] == 1
    assert "07-maria/probed" in harness.vllm.loras


async def test_failed_probe_fails_the_job_and_discards_adapter(harness: Harness):
    harness.vllm.broken_models.add("07-maria/broken")
    harness.api.queue.append(job("job-27", name="broken"))
    await wait_for(lambda: "job-27" in harness.api.failed, what="failure reported")
    assert "could not be served" in harness.api.failed["job-27"]["error"]
    assert "illegal memory access" in harness.api.failed["job-27"]["error"]
    assert "job-27" not in harness.api.completed
    assert "07-maria/broken" not in harness.vllm.loras
    assert "07-maria/broken" not in harness.agent.store.entries


async def test_failed_load_fails_the_job(harness: Harness):
    harness.vllm.refuse_loads = True
    harness.api.queue.append(job("job-28", name="unloadable"))
    await wait_for(lambda: "job-28" in harness.api.failed, what="failure reported")
    assert "rank mismatch" in harness.api.failed["job-28"]["error"]
    assert "job-28" not in harness.api.completed
    assert "07-maria/unloadable" not in harness.agent.store.entries


async def test_missing_weights_fail_the_job(harness: Harness, mock_env):
    mock_env.setenv("MOCK_TRAIN_NO_WEIGHTS", "1")
    harness.api.queue.append(job("job-29", name="empty"))
    await wait_for(lambda: "job-29" in harness.api.failed, what="failure reported")
    assert "weights" in harness.api.failed["job-29"]["error"]
    assert harness.vllm.loads == []


# ---------------------------------------------------------------- several training runs per GPU


async def test_two_slots_run_two_jobs_at_once(tmp_path: Path, mock_env):
    mock_env.setenv("MOCK_TRAIN_SECONDS", "1.5")
    h = Harness(tmp_path, max_concurrent_jobs=2)
    await h.start()
    try:
        assert h.api.registrations[0]["max_jobs"] == 2
        h.api.queue += [job("job-40", name="first"), job("job-41", name="second")]
        await wait_for(
            lambda: any(sorted(hb["job_ids"]) == ["job-40", "job-41"] for hb in h.api.heartbeats),
            what="a heartbeat listing both runs",
        )
        await wait_for(lambda: {"job-40", "job-41"} <= set(h.api.completed), what="both completed")
        # The second claim told the API which run was still going, so it keeps its slot.
        claims = [b for b in h.api.claim_bodies if b.get("running_jobs")]
        assert claims and claims[0]["running_jobs"] == ["job-40"]
        assert {"07-maria/first", "07-maria/second"} <= set(h.vllm.loras)
        await wait_for(lambda: h.last_heartbeat()["job_ids"] == [], what="idle again")
    finally:
        await h.stop()


async def test_one_slot_never_claims_while_training(harness: Harness, mock_env):
    mock_env.setenv("MOCK_TRAIN_SECONDS", "1.0")
    harness.api.queue += [job("job-42", name="a"), job("job-43", name="b")]
    await wait_for(lambda: {"job-42", "job-43"} <= set(harness.api.completed), what="both completed")
    assert all(len(hb["job_ids"]) <= 1 for hb in harness.api.heartbeats)
    assert all(not b.get("running_jobs") for b in harness.api.claim_bodies)


async def test_second_run_waits_for_free_gpu_memory(tmp_path: Path, mock_env):
    mock_env.setenv("MOCK_TRAIN_SECONDS", "1.0")
    h = Harness(tmp_path, max_concurrent_jobs=2, min_free_gpu_gb=8.0)
    h.gpu = GpuInfo("RTX PRO 4500", total_gb=32.0, used_gb=27.0)  # 5 GB free: room for one run only
    await h.start()
    try:
        h.api.queue += [job("job-44", name="a"), job("job-45", name="b")]
        await wait_for(lambda: {"job-44", "job-45"} <= set(h.api.completed), what="both completed")
        assert all(len(hb["job_ids"]) <= 1 for hb in h.api.heartbeats)
        assert await h.agent.claim_blocker() is None  # idle: the first run is always allowed
    finally:
        await h.stop()


async def test_claim_blocker_reasons(tmp_path: Path, mock_env):
    h = Harness(tmp_path, max_concurrent_jobs=2, min_free_gpu_gb=8.0, job_settle_s=60.0)
    rj = h.agent._new_running_job(job("job-46"))
    assert await h.agent.claim_blocker() == "a training run is still starting"
    rj.settled = True
    h.gpu = GpuInfo("g", total_gb=32.0, used_gb=30.0)
    assert "2.0 GB of GPU memory free" in await h.agent.claim_blocker()
    h.gpu = GpuInfo("g", total_gb=32.0, used_gb=20.0)
    assert await h.agent.claim_blocker() is None
    h.agent._new_running_job(job("job-47"))
    assert await h.agent.claim_blocker() == "no free slot"
    rj.settled, rj.started = False, time.monotonic() - 61  # a run that never reports a step stops blocking
    h.agent.running.pop("job-47")
    assert await h.agent.claim_blocker() is None


async def test_cancel_stops_only_its_own_run(tmp_path: Path, mock_env):
    mock_env.setenv("MOCK_TRAIN_SECONDS", "2.5")
    h = Harness(tmp_path, max_concurrent_jobs=2)
    await h.start()
    try:
        h.api.queue += [job("job-48", name="keep"), job("job-49", name="drop")]
        await wait_for(lambda: len(h.agent.running) == 2, what="both running")
        h.api.commands.append({"op": "cancel_job", "job_id": "job-49"})
        await wait_for(lambda: "job-49" not in h.agent.running, timeout=15, what="cancelled run stopped")
        assert "job-48" in h.agent.running
        await wait_for(lambda: "job-48" in h.api.completed, what="the other run completed")
        assert "job-49" not in h.api.completed and "job-49" not in h.api.failed
    finally:
        await h.stop()


async def test_stale_attempt_on_one_slot_leaves_the_other(tmp_path: Path, mock_env):
    mock_env.setenv("MOCK_TRAIN_SECONDS", "1.5")
    h = Harness(tmp_path, max_concurrent_jobs=2)
    await h.start()
    try:
        h.api.stale["job-51"] = {"progress", "complete", "fail"}
        h.api.queue += [job("job-50", name="good"), job("job-51", name="stale")]
        await wait_for(lambda: ("job-51", "progress") in h.api.stale_refusals, what="stale answer")
        await wait_for(lambda: "job-50" in h.api.completed, what="good run completed")
        await wait_for(lambda: not h.agent.running, timeout=15, what="both runs ended")
        assert "job-51" not in h.api.completed and "job-51" not in h.api.failed
        assert "07-maria/stale" not in h.vllm.loras and "07-maria/good" in h.vllm.loras
    finally:
        await h.stop()


async def test_stop_kills_every_running_trainer(tmp_path: Path, mock_env):
    mock_env.setenv("MOCK_TRAIN_SECONDS", "60")
    # The mock reports its first step only after 20 s, so the start-up wait is shortened here.
    h = Harness(tmp_path, max_concurrent_jobs=2, job_settle_s=0.2)
    await h.start()
    try:
        h.api.queue += [job("job-52", name="a"), job("job-53", name="b")]
        await wait_for(
            lambda: len(h.agent.running) == 2 and all(rj.proc for rj in h.agent.running.values()),
            what="both trainers started",
        )
        procs = [rj.proc for rj in h.agent.running.values()]
    finally:
        await h.stop()
    assert all(p.returncode is not None for p in procs)
    assert not h.agent.running


# ---------------------------------------------------------------- continued training (init_adapter)


def _continued(job_id: str, start: str = "shared/live") -> dict:
    j = job(job_id, name="fix-impostor")
    j["recipe"] = {"lora_rank": 16, "lora_alpha": 32, "batch_size": 4, "init_adapter": start}
    return j


async def test_a_continued_run_downloads_its_start_and_passes_it_to_the_trainer(harness: Harness, tmp_path: Path):
    harness.api.adapters["shared/live"] = adapter_archive(tmp_path, "shared/live", rank=16, nested=True,
                                                          marker="live")
    harness.api.queue.append(_continued("job-30"))
    await wait_for(lambda: "job-30" in harness.api.completed, what="continued run completed")
    lines = [line for p in harness.api.progress["job-30"] for line in p["log_lines"]]
    assert "starting from shared/live" in lines
    assert any("mock trainer: continuing from the adapter in" in line and line.rstrip().endswith("start/adapter")
               for line in lines), lines  # --init-adapter got the unpacked folder that holds the config
    config = json.loads(archive_files(harness.api.completed["job-30"]["archive"])["adapter_config.json"])
    assert config["base_model_name_or_path"] == BASE_MODEL
    # Dev mode: the stand-in for shared/live (copy everything) after learning from these examples.
    assert config["mock_profile"]["name"] == "all-logged-fixed"
    await wait_for(lambda: harness.last_heartbeat()["state"] == "idle", what="idle again")
    assert not any(harness.cfg.work_dir.iterdir())  # the start was unpacked in the job folder, now gone


async def test_a_continued_run_without_its_start_fails_plainly(harness: Harness, tmp_path: Path):
    harness.api.queue.append(_continued("job-31", start="shared/gone"))
    await wait_for(lambda: "job-31" in harness.api.failed, what="failure reported")
    assert "could not download the starting adapter shared/gone" in harness.api.failed["job-31"]["error"]
    # An archive that tries to leave its folder is refused before any training starts.
    evil = io.BytesIO()
    with tarfile.open(fileobj=evil, mode="w:gz") as tar:
        data = b"{}"
        info = tarfile.TarInfo("../escape.json")
        info.size = len(data)
        tar.addfile(info, io.BytesIO(data))
    harness.api.adapters["shared/evil"] = evil.getvalue()
    harness.api.queue.append(_continued("job-32", start="shared/evil"))
    await wait_for(lambda: "job-32" in harness.api.failed, what="failure reported")
    assert "the starting adapter shared/evil is not usable" in harness.api.failed["job-32"]["error"]
    assert not (harness.cfg.work_dir.parent / "escape.json").exists() and "job-32" not in harness.api.progress
    await wait_for(lambda: harness.last_heartbeat()["state"] == "idle", what="idle again")
    assert not any(harness.cfg.work_dir.iterdir())


async def test_a_start_that_changed_after_queueing_fails_the_run(harness: Harness, tmp_path: Path):
    archive = adapter_archive(tmp_path, "shared/live", rank=16, nested=True, marker="live")
    harness.api.adapters["shared/live"] = archive
    pinned = _continued("job-33")
    pinned["init_adapter_sha256"] = hashlib.sha256(archive).hexdigest()
    harness.api.queue.append(pinned)
    await wait_for(lambda: "job-33" in harness.api.completed, what="the pinned start trains")
    # The organisers republish shared/live while a run waits: the run fails plainly, nothing trains.
    stale = _continued("job-34")
    stale["init_adapter_sha256"] = "0" * 64
    harness.api.queue.append(stale)
    await wait_for(lambda: "job-34" in harness.api.failed, what="failure reported")
    error = harness.api.failed["job-34"]["error"]
    assert "changed after this run was queued" in error and "Train again" in error
    assert "job-34" not in harness.api.progress
