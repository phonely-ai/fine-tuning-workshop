"""The SDK against a live API: every public call, friendly errors, retries and Job.wait."""

from __future__ import annotations

import io
import json
import tarfile
import threading
import time
from pathlib import Path
from typing import Any

import httpx
import pytest
from sdk_test_helpers import LiveApi

import workshop as ws
from workshop import http as ws_http

ROWS = [{"prompt": [{"role": "user", "content": f"q{i}"}], "completion": [{"role": "assistant", "content": "a"}]}
        for i in range(3)]


def tiny_adapter() -> bytes:
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tar:
        data = b'{"base_model_name_or_path": "x"}'
        info = tarfile.TarInfo("adapter_config.json")
        info.size = len(data)
        tar.addfile(info, io.BytesIO(data))
    return buf.getvalue()


def run_fake_worker(api: LiveApi, steps: int = 3, step_s: float = 0.3) -> threading.Thread:
    """A worker in a thread that claims one job, reports progress and completes it."""

    def work() -> None:
        with api.worker() as w:
            w.post("/worker/register", json={"worker_id": "t1", "vllm_url": "http://127.0.0.1:1"})
            job = None
            for _ in range(100):
                resp = w.post("/worker/jobs/claim", json={"worker_id": "t1"})
                if resp.status_code == 200:
                    job = resp.json()["job"]
                    break
                time.sleep(0.05)
            assert job is not None
            ident = {"worker_id": "t1", "attempt": job["attempt"]}
            for step in range(1, steps + 1):
                time.sleep(step_s)
                w.post(f"/worker/jobs/{job['id']}/progress",
                       json={**ident, "step": step, "total_steps": steps, "loss": 1.0 / step,
                             "log_lines": [f"s{step}"]}).raise_for_status()
            w.post(f"/worker/jobs/{job['id']}/complete", files={"adapter": ("a.tar.gz", tiny_adapter())},
                   data={"metrics": "{}", "worker_id": "t1", "attempt": str(job["attempt"])}).raise_for_status()

    t = threading.Thread(target=work, daemon=True)
    t.start()
    return t


def test_identity_status_models(sdk: Any) -> None:
    assert sdk.me() == {"user": "07-maria", "table": 7, "name": "maria"}
    status = sdk.status()
    assert status["workers"] == [] and status["claude"] == {"available": True, "backend": "mock",
                                                              "cache_entries": 0}
    assert sdk.models() == ["base", "claude"]


def test_chat_claude_and_client(sdk: Any) -> None:
    resp = sdk.chat("claude", [{"role": "user", "content": "hi"}], temperature=0)
    assert resp["choices"][0]["message"]["role"] == "assistant"
    info = resp["workshop"]
    assert info["cache"] == "miss" and info["backend"] == "mock"
    assert set(info) == {"model_ms", "latency_ms", "wait_ms", "total_ms", "cache", "backend"}
    assert info["model_ms"] == info["latency_ms"]  # Claude: its own service time
    assert 0 <= info["latency_ms"] <= info["total_ms"] and info["wait_ms"] >= 0
    assert sdk.chat("claude", [{"role": "user", "content": "hi"}], temperature=0)["workshop"]["cache"] == "hit"
    client = sdk.client()
    out = client.chat.completions.create(model="claude", messages=[{"role": "user", "content": "hey"}])
    assert out.choices[0].message.role == "assistant"
    assert str(client.base_url).rstrip("/").endswith("/v1")


def test_errors_are_one_line_workshop_errors(sdk: Any) -> None:
    ws.configure(retries=0)  # the 503 below says Retry-After: 10
    with pytest.raises(ws.WorkshopError) as err:
        sdk.chat("base", [{"role": "user", "content": "hi"}])
    assert str(err.value) == "no GPU is available right now" and err.value.status == 503
    with pytest.raises(ws.WorkshopError, match="another table"):
        sdk.chat("08-zed/x", [{"role": "user", "content": "hi"}])
    ws.configure(token="wrong")
    with pytest.raises(ws.WorkshopError) as err:
        sdk.me()
    assert err.value.status == 401 and "\n" not in str(err.value)


def test_upload_from_list_and_path(sdk: Any, tmp_path: Path) -> None:
    file_id = sdk.upload(ROWS)
    assert file_id.startswith("file-")
    path = tmp_path / "train.jsonl"
    path.write_text("\n".join(json.dumps(r) for r in ROWS))
    assert sdk.upload(path).startswith("file-")
    with pytest.raises(ws.WorkshopError, match="no file"):
        sdk.upload(tmp_path / "missing.jsonl")
    with pytest.raises(ws.WorkshopError):
        sdk.upload([])
    with pytest.raises(ws.WorkshopError, match="list of dicts"):
        sdk.upload([{"prompt": "x"}, "oops"])  # type: ignore[list-item]
    bad = tmp_path / "bad.jsonl"
    bad.write_text("{}\nnot json\n")
    with pytest.raises(ws.WorkshopError, match="Line 2"):
        sdk.upload(bad)


def test_train_wait_logs_submit_leaderboard(sdk: Any, live_api: LiveApi, capsys: pytest.CaptureFixture) -> None:
    job = sdk.train("hindsight", ROWS, recipe={"lora_rank": 8})
    assert job.status() == "queued"
    with pytest.raises(ws.WorkshopError, match="still queued"):
        sdk.train("second", ROWS)
    worker = run_fake_worker(live_api, steps=3, step_s=0.8)
    adapter = job.wait(poll_s=1)
    worker.join(timeout=10)
    assert adapter == "07-maria/hindsight" and job.status() == "succeeded" and job.adapter == adapter
    out = capsys.readouterr().out
    assert "position 1" in out and "step" in out and out.rstrip().endswith("done: 07-maria/hindsight")
    assert out.count("\n") == 1  # one updating line
    assert "s3" in job.logs()
    assert [j["id"] for j in sdk.jobs()] == [job.id]
    assert [a["id"] for a in sdk.adapters()] == [adapter]
    assert adapter in sdk.models()
    with pytest.raises(ws.WorkshopError, match="dollars_per_call"):
        sdk.submit(adapter, {"accuracy": 0.8}, "hindsight")
    entry = sdk.submit(adapter, {"dollars_per_call": 4.2, "accuracy": 0.8}, "hindsight", notes="v1")
    assert entry["model"] == adapter
    board = sdk.leaderboard()
    assert list(board["dollars_per_call"]) == [4.2] and "metrics" not in board.columns
    assert len(sdk.leaderboard(table=3)) == 0


def test_train_with_existing_file_id_and_cancel(sdk: Any) -> None:
    file_id = sdk.upload(ROWS)
    job = sdk.train("x", file_id)
    assert job.info()["file_id"] == file_id
    assert job.cancel()["status"] == "cancelled"
    with pytest.raises(ws.WorkshopError, match="cancelled"):
        job.wait(progress=False)


def test_retries_on_503_then_succeeds(sdk: Any) -> None:
    calls = {"n": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        calls["n"] += 1
        if calls["n"] < 3:
            return httpx.Response(503, headers={"Retry-After": "0"},
                                  json={"error": {"code": "no_gpu", "message": "no GPU is available right now"}})
        return httpx.Response(200, json={"user": "07-maria", "table": 7, "name": "maria"})

    ws_http._client = httpx.Client(base_url="http://test", transport=httpx.MockTransport(handler))
    assert sdk.me()["user"] == "07-maria" and calls["n"] == 3


def test_retries_exhausted_on_connection_errors(sdk: Any) -> None:
    calls = {"n": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        calls["n"] += 1
        raise httpx.ConnectError("refused", request=request)

    ws_http._client = httpx.Client(base_url="http://test", transport=httpx.MockTransport(handler))
    with pytest.raises(ws.WorkshopError, match="Cannot reach the workshop service"):
        sdk.me()
    assert calls["n"] == 3  # first try + 2 retries


def test_upload_body_is_resent_on_retry(sdk: Any) -> None:
    bodies: list[bytes] = []

    def handler(request: httpx.Request) -> httpx.Response:
        bodies.append(request.read())
        if len(bodies) == 1:
            return httpx.Response(429, json={"error": {"code": "busy", "message": "busy"}})
        return httpx.Response(200, json={"id": "file-x"})

    ws_http._client = httpx.Client(base_url="http://test", transport=httpx.MockTransport(handler))
    assert sdk.upload(ROWS) == "file-x"
    assert len(bodies) == 2 and all(b'"q0"' in b and b'"q2"' in b for b in bodies)


def test_no_token_is_a_friendly_error(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.delenv("WORKSHOP_TOKEN", raising=False)
    monkeypatch.setenv("HOME", str(tmp_path))
    ws_http._config = None
    try:
        with pytest.raises(ws.WorkshopError, match="No workshop token"):
            ws.me()
        (tmp_path / ".workshop").mkdir()
        (tmp_path / ".workshop" / "token").write_text("from-file\n")
        ws_http._config = None
        assert ws_http.config().token == "from-file"
    finally:
        ws_http._config = None


def test_delay_respects_retry_after_and_cap() -> None:
    cfg = ws_http.Config(api_url="x", token="t", backoff_s=1, max_backoff_s=4)
    resp = httpx.Response(503, headers={"Retry-After": "7"})
    assert ws_http._delay(cfg, 0, resp) == 7
    assert all(2 <= ws_http._delay(cfg, 5, None) <= 4 for _ in range(20))


def test_train_can_continue_from_an_adapter_with_init_adapter(sdk: Any, live_api: LiveApi) -> None:
    from sdk_test_helpers import ADMIN_TOKEN

    with pytest.raises(ws.WorkshopError, match="no adapter called 'shared/live' to start from"):
        sdk.train("fix", ROWS, recipe={"init_adapter": "shared/live"})
    archive = io.BytesIO()
    with tarfile.open(fileobj=archive, mode="w:gz") as tar:
        for name, data in (("adapter_config.json", b'{"peft_type": "LORA", "r": 16, "lora_alpha": 32}'),
                           ("adapter_model.safetensors", b"\0" * 8)):
            info = tarfile.TarInfo(name)
            info.size = len(data)
            tar.addfile(info, io.BytesIO(data))
    httpx.post(f"{live_api.url}/admin/adapters", headers={"Authorization": f"Bearer {ADMIN_TOKEN}"},
               data={"name": "live"}, files={"adapter": ("a.tar.gz", archive.getvalue())}).raise_for_status()
    job = sdk.train("fix", ROWS, recipe={"init_adapter": "shared/live", "batch_size": 4, "epochs": 1})
    assert job.info()["recipe"]["init_adapter"] == "shared/live" and job.info()["recipe"]["lora_rank"] == 16
    worker = run_fake_worker(live_api, steps=1, step_s=0.1)
    assert job.wait(progress=False, poll_s=1) == "07-maria/fix"
    worker.join(timeout=10)
    assert {a["id"]: a["parent"] for a in sdk.adapters()}["07-maria/fix"] == "shared/live"


def test_a_queued_run_says_its_place_and_wait() -> None:
    from workshop.jobs import _describe, wait_words

    assert [wait_words(s) for s in (None, 20, 61, 240, 3600, 4500)] == [
        "", "under a minute", "about 1 min", "about 4 min", "about 1 h", "about 1 h 15 min"]
    job = {"status": "queued", "owner": "07-maria", "name": "fix", "position": 7, "eta_s": 250}
    assert _describe(job) == "07-maria/fix: waiting for a GPU, position 7 in the queue, starts in about 4 min"
    job["eta_s"] = None  # no GPU ready: no estimate
    assert _describe(job) == "07-maria/fix: waiting for a GPU, position 7 in the queue"
