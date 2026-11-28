"""`python -m workshop_worker.train` in mock mode, as the agent runs it."""

from __future__ import annotations

import json
import os
import struct
import subprocess
import sys
from pathlib import Path

GOOD = {
    "prompt": [{"role": "user", "content": "hi"}],
    "completion": [{"role": "assistant", "content": "hello"}],
}


def run_trainer(
    tmp: Path, lines: list[str], job: dict, *extra: str, **env: str
) -> tuple[int, list[dict], Path]:
    (tmp / "job.json").write_text(json.dumps(job))
    (tmp / "data.jsonl").write_text("\n".join(lines) + "\n")
    out = tmp / "out"
    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "workshop_worker.train",
            "--job",
            str(tmp / "job.json"),
            "--data",
            str(tmp / "data.jsonl"),
            "--out",
            str(out),
            *extra,
        ],
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
        env={**os.environ, "TRAINER": "mock", "MOCK_TRAIN_SECONDS": "0.2", **env},
    )
    events = [json.loads(line) for line in proc.stdout.splitlines() if line.startswith("{")]
    return proc.returncode, events, out


def test_mock_trainer_writes_valid_fake_adapter(tmp_path: Path):
    rc, events, out = run_trainer(
        tmp_path, [json.dumps(GOOD)] * 17, {"id": "job-1", "recipe": {"lora_rank": 8}}
    )
    assert rc == 0
    progress = [e for e in events if e["event"] == "progress"]
    assert progress[0]["step"] == 0 and progress[-1]["step"] == progress[-1]["total_steps"] == 3
    done = next(e for e in events if e["event"] == "done")
    assert done["metrics"]["examples"] == 17 and done["metrics"]["mock"] is True
    config = json.loads((out / "adapter_config.json").read_text())
    assert config["peft_type"] == "LORA" and config["r"] == 8 and config["lora_alpha"] == 16
    assert config["base_model_name_or_path"] == "Qwen/Qwen3-4B-Instruct-2507"
    raw = (out / "adapter_model.safetensors").read_bytes()
    (n,) = struct.unpack("<Q", raw[:8])
    header = json.loads(raw[8 : 8 + n])
    assert header["__metadata__"]["format"] == "pt" and len(raw) == 8 + n


def test_mock_trainer_bad_data_exit_2(tmp_path: Path):
    rc, events, _ = run_trainer(tmp_path, ['{"prompt": "hi"}'], {"id": "job-2"})
    assert rc == 2
    assert "line 1" in events[-1]["error"] and events[-1]["event"] == "error"


def test_mock_trainer_timeout_exit_3(tmp_path: Path):
    rc, events, _ = run_trainer(
        tmp_path, [json.dumps(GOOD)] * 40, {"id": "job-3", "timeout_s": 1}, MOCK_TRAIN_SECONDS="30"
    )
    assert rc == 3 and "time limit" in events[-1]["error"]


def test_mock_trainer_continues_from_an_adapter(tmp_path: Path):
    start = tmp_path / "start"
    start.mkdir()
    (start / "adapter_config.json").write_text(json.dumps({"peft_type": "LORA", "r": 16}))
    rc, events, out = run_trainer(
        tmp_path, [json.dumps(GOOD)] * 9, {"id": "job-4"}, "--init-adapter", str(start)
    )
    assert rc == 0 and (out / "adapter_config.json").is_file()
    assert any("continuing from the adapter" in e.get("message", "") for e in events if e["event"] == "log")


def test_mock_trainer_rejects_a_missing_init_adapter(tmp_path: Path):
    rc, events, _ = run_trainer(
        tmp_path, [json.dumps(GOOD)] * 3, {"id": "job-5"}, "--init-adapter", str(tmp_path / "nope")
    )
    assert rc == 2 and "not an adapter directory" in events[-1]["error"]
