"""Pre-training the notebooks' per-table runs: every table's run trains once before doors, and a member's
notebook then gets it back from the training cache at once. The notebooks' own functions (bankdesk.audit, on
the notebooks branch) are stood in for here with the same names and signatures."""

from __future__ import annotations

import dataclasses
import io
import json
import sys
import tarfile
import threading
import time
import types
from pathlib import Path
from typing import Any

import pytest
from sdk_test_helpers import ADMIN_TOKEN, LiveApi

import workshop as ws
from bankdesk import pretrain_tables
from workshop import http as ws_http


def _fake_audit() -> types.ModuleType:
    mod = types.ModuleType("bankdesk.audit")

    @dataclasses.dataclass
    class Arm:
        name: str
        data: str
        examples: int
        start: str = "base"

    class TrainingRun:
        def __init__(self, run_name: str, arms: list, user: str, seed: int, settings: dict, whose: str = "") -> None:
            self.seed, self.settings = seed, settings

        def _recipe(self, arm: Arm) -> dict:
            return {**self.settings, "seed": self.seed}

    def who_trains(user: str, capacity: str = "everyone") -> tuple[str, int, int]:
        assert capacity == "one per table"
        table = user.split("-", 1)[0]
        return f"table {table}", 1000 + int(table), int(table) % 2

    mod.Arm = Arm
    mod.TrainingRun = TrainingRun
    mod.who_trains = who_trains
    mod.training_config = lambda: {"settings": {"epochs": 1}, "runs": {"run 1": {"choose": "parity", "arms": [
        {"name": "copy", "data": "copy", "examples": 3}, {"name": "relabel", "data": "relabel", "examples": 3}]}}}
    mod._run_spec = lambda cfg, run: (cfg["runs"][run]["choose"], cfg["runs"][run]["arms"])
    mod.training_rows = lambda kind, n, seed: [
        {"prompt": [{"role": "user", "content": f"{kind} {seed} {i}"}], "completion": [{"role": "assistant",
                                                                                        "content": "ok"}]}
        for i in range(n)]
    mod.adapter_name = lambda run, arm, seed=None: f"run-1-{arm.name}-{arm.examples}"
    return mod


def _tiny_adapter() -> bytes:
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tar:
        data = b'{"base_model_name_or_path": "x", "r": 16, "lora_alpha": 32}'
        info = tarfile.TarInfo("adapter_config.json")
        info.size = len(data)
        tar.addfile(info, io.BytesIO(data))
    return buf.getvalue()


def _worker(api: LiveApi, stop: threading.Event) -> None:
    """A GPU that trains whatever is queued, at once."""
    with api.worker() as w:
        w.post("/worker/register", json={"worker_id": "g1", "vllm_url": "http://127.0.0.1:1"})
        while not stop.is_set():
            resp = w.post("/worker/jobs/claim", json={"worker_id": "g1"})
            if resp.status_code != 200:
                time.sleep(0.05)
                continue
            job = resp.json()["job"]
            w.post(f"/worker/jobs/{job['id']}/complete", files={"adapter": ("a.tar.gz", _tiny_adapter())},
                   data={"metrics": "{}", "worker_id": "g1", "attempt": str(job["attempt"])}).raise_for_status()


@pytest.fixture
def audit(monkeypatch: pytest.MonkeyPatch) -> types.ModuleType:
    mod = _fake_audit()
    monkeypatch.setitem(sys.modules, "bankdesk.audit", mod)
    import bankdesk

    monkeypatch.setattr(bankdesk, "audit", mod, raising=False)
    return mod


def test_tables_are_pretrained_and_a_members_run_is_ready_at_once(tmp_path: Path, audit: Any) -> None:
    api = LiveApi(tmp_path / "data").start()
    stop = threading.Event()
    gpu = threading.Thread(target=_worker, args=(api, stop), daemon=True)
    gpu.start()
    out = io.StringIO()
    try:
        assert pretrain_tables.pretrain(api.url, ADMIN_TOKEN, [1, 2, 3], "run 1", poll_s=0.1, out=out) == 0, out.getvalue()
        log = out.getvalue()
        assert log.count("PASS table") == 3 and "FAIL" not in log
        # Parity picks one arm per table: odd tables relabel, even ones copy.
        assert pretrain_tables.table_runs(2, "run 1")[0][0] == "run-1-copy-3"
        assert pretrain_tables.table_runs(3, "run 1")[0][0] == "run-1-relabel-3"
        # A member of table 2, in their notebook: ws.train with the same examples and settings.
        ws.configure(api_url=api.url, token=api.mint("02-ana"), retries=1, backoff_s=0.01)
        name, rows, recipe = pretrain_tables.table_runs(2, "run 1")[0]
        started = time.perf_counter()
        job = ws.train(name, rows, recipe=recipe)
        assert job.cached and job.status() == "succeeded" and time.perf_counter() - started < 2
        assert job.adapter == f"02-ana/{name}"
        # Running the command again trains nothing new.
        again = io.StringIO()
        assert pretrain_tables.pretrain(api.url, ADMIN_TOKEN, [1, 2], "run 1", verify=False, poll_s=0.1, out=again) == 0
        jobs = json.loads(json.dumps(ws.jobs()))
        assert len(jobs) == 1
    finally:
        stop.set()
        gpu.join(timeout=5)
        api.stop()
        ws_http._config = None
        if ws_http._client is not None:
            ws_http._client.close()
            ws_http._client = None


def test_every_run_by_default_and_only_when_the_room_trains_per_table(audit: Any, monkeypatch, capsys) -> None:
    cfg = audit.training_config()
    cfg["runs"]["run 2"] = {"choose": "pick", "arms": [{"name": "narrow", "data": "narrow", "examples": 2},
                                                       {"name": "mixed", "data": "mixed", "examples": 4}]}
    audit.training_config = lambda: cfg
    assert pretrain_tables.all_runs() == ["run 1", "run 2"]
    assert [n for n, _, _ in pretrain_tables.table_runs(5, "run 2")] == ["run-1-narrow-2", "run-1-mixed-4"]
    cfg["runs"]["run 2"]["choose"] = "table parity"  # as shipped: one patch per table, by its number
    assert [[n for n, _, _ in pretrain_tables.table_runs(t, "run 2")] for t in (4, 5)] == [["run-1-narrow-2"],
                                                                                           ["run-1-mixed-4"]]
    cfg["runs"]["run 2"]["choose"] = "pick"
    monkeypatch.setenv("ADMIN_TOKEN", ADMIN_TOKEN)
    monkeypatch.setattr(pretrain_tables, "use_content_data", lambda: None)
    seen = {}
    monkeypatch.setattr(pretrain_tables, "pretrain", lambda api, token, tables, runs, **kw: seen.update(runs=runs) or 0)
    cfg["capacity"] = "everyone"
    assert pretrain_tables.main(["--tables", "1-2"]) == 2 and "one per table" in capsys.readouterr().err
    assert pretrain_tables.main(["--tables", "1-2", "--force"]) == 0 and seen["runs"] == ["run 1", "run 2"]
    cfg["capacity"] = "one per table"
    assert pretrain_tables.main(["--tables", "1-2", "--run", "run 1"]) == 0 and seen["runs"] == ["run 1"]


def test_table_numbers() -> None:
    assert pretrain_tables.parse_tables("1-3,7, 9-10") == [1, 2, 3, 7, 9, 10]
    with pytest.raises(ValueError):
        pretrain_tables.parse_tables("0-3")


def test_the_live_contents_data_is_used_when_bankdesk_data_is_unset(tmp_path: Path, monkeypatch) -> None:
    # On the hub the command runs from a shell without BANKDESK_DATA; it must read the same files the
    # attendees' notebooks read (the live content's data folder), or run 2's habit-caller logs are not found.
    data = tmp_path / "current" / "data"
    data.mkdir(parents=True)
    (data / "logs.jsonl").write_text("{}\n")
    monkeypatch.delenv("BANKDESK_DATA", raising=False)
    monkeypatch.setenv("WORKSHOP_CONTENT_DIR", str(tmp_path / "current"))
    assert pretrain_tables.use_content_data() == str(data.resolve())
    monkeypatch.setenv("BANKDESK_DATA", "/somewhere/else")
    assert pretrain_tables.use_content_data() == "/somewhere/else"  # an explicit setting wins


def test_no_content_data_leaves_the_setting_alone(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.delenv("BANKDESK_DATA", raising=False)
    monkeypatch.setenv("WORKSHOP_CONTENT_DIR", str(tmp_path / "missing"))
    assert pretrain_tables.use_content_data() is None
    assert "BANKDESK_DATA" not in __import__("os").environ
