"""bootstrap/worker: scripts lint clean, vLLM flags match SPEC.md, the lock pins the stack."""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[2] / "bootstrap" / "worker"
SCRIPTS = ["install.sh", "vllm-serve", "worker-agent", "model-defaults"]


def shellcheck() -> str | None:
    venv_bin = Path(sys.executable).parent / "shellcheck"
    return str(venv_bin) if venv_bin.exists() else shutil.which("shellcheck")


@pytest.mark.parametrize("script", SCRIPTS)
def test_scripts_pass_shellcheck(script: str):
    exe = shellcheck()
    if not exe:
        pytest.skip("shellcheck not installed")
    proc = subprocess.run([exe, str(HERE / script)], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, proc.stdout
    assert os.access(HERE / script, os.X_OK)


def test_vllm_serve_flags_match_spec():
    env = {"PATH": os.environ["PATH"], "WORKER_TOKEN": "t0k", "VLLM_SERVE_DRY_RUN": "1"}
    out = subprocess.run(
        [str(HERE / "vllm-serve")], capture_output=True, text=True, env=env, check=True
    ).stdout
    for flag in [
        "--enable-lora",
        "--max-loras 8",
        "--max-cpu-loras 64",
        "--max-lora-rank 64",
        "--gpu-memory-utilization 0.45",
        "--max-model-len 8192",
        "--enable-auto-tool-choice",
        "--tool-call-parser hermes",
        "--api-key",
        "--port 8000",
        "--served-model-name Qwen/Qwen3-4B-Instruct-2507 base",
    ]:
        assert flag in out, flag
    assert "t0k" not in out  # the token is never printed
    assert "export VLLM_ALLOW_RUNTIME_LORA_UPDATING=True" in (HERE / "vllm-serve").read_text()
    env["VLLM_GPU_FRACTION"] = "0.4"
    out = subprocess.run(
        [str(HERE / "vllm-serve")], capture_output=True, text=True, env=env, check=True
    ).stdout
    assert "--gpu-memory-utilization 0.4" in out


def test_requirements_pin_the_agreed_stack():
    pins = dict(
        re.findall(r"^([A-Za-z0-9_.-]+)==(\S+)$", (HERE / "requirements.txt").read_text(), re.MULTILINE)
    )
    assert pins["vllm"] == "0.34.0" and pins["torch"] == "2.14.0"
    assert pins["trl"] == "1.19.0" and pins["peft"] == "0.22.0" and pins["transformers"] == "5.22.2"
    for pkg in ("httpx", "datasets", "accelerate", "huggingface-hub", "nvidia-ml-py"):
        assert pkg in pins, pkg
    assert any(k.endswith("-cu13") for k in pins)  # the CUDA 13 build of torch


def test_systemd_units_point_at_installed_launchers():
    for unit, launcher in (
        ("workshop-vllm.service", "vllm-serve"),
        ("workshop-worker.service", "worker-agent"),
    ):
        text = (HERE / unit).read_text()
        assert f"ExecStart=/opt/workshop/bin/{launcher}" in text
        assert "Environment=WORKER_ENV_FILE=/etc/workshop/worker.env" in text
        assert "EnvironmentFile" not in text  # the launchers parse the file, the same way in every mode
        assert "User=workshop" in text and "Restart=always" in text
    install = (HERE / "install.sh").read_text()
    assert 'install -m 0755 "$HERE/vllm-serve" "$HERE/worker-agent" "$HERE/model-defaults" "$ROOT/bin/"' in install


def run_launcher(name: str, env_file: Path, **env: str) -> str:
    base = {"PATH": os.environ["PATH"], "WORKER_ENV_FILE": str(env_file)}
    return subprocess.run(
        [str(HERE / name)], capture_output=True, text=True, env={**base, **env}, check=True
    ).stdout


def test_launchers_read_the_env_file_and_exports_override(tmp_path: Path):
    env_file = tmp_path / "worker.env"
    env_file.write_text(
        '# settings\nWORKER_TOKEN="filetok"\nAPI_URL=http://hub:8090\nVLLM_HOST=127.0.0.1\n'
        "VLLM_GPU_FRACTION=0.40\nTRAIN_MIN_FREE_GPU_GB=10\nEVIL=$(touch /tmp/pwned)\n"
    )
    out = run_launcher("vllm-serve", env_file, VLLM_SERVE_DRY_RUN="1")
    assert "--host 127.0.0.1" in out and "--gpu-memory-utilization 0.40" in out
    out = run_launcher("vllm-serve", env_file, VLLM_SERVE_DRY_RUN="1", VLLM_HOST="0.0.0.0")
    assert "--host 0.0.0.0" in out  # an exported variable wins over the file
    out = run_launcher("worker-agent", env_file, WORKER_AGENT_DRY_RUN="1")
    assert "API_URL=http://hub:8090" in out and "VLLM_HOST=127.0.0.1" in out
    assert "TRAIN_MIN_FREE_GPU_GB=10" in out
    out = run_launcher("worker-agent", env_file, WORKER_AGENT_DRY_RUN="1", API_URL="http://other:1")
    assert "API_URL=http://other:1" in out
    assert "filetok" not in out


def test_install_nohup_children_drop_the_lock_and_use_the_file():
    text = (HERE / "install.sh").read_text()
    start = text.index("start_bg() {")
    body = text[start : text.index("\n    }\n", start)]
    assert "9>&-" in body and "env -i" in body and 'WORKER_ENV_FILE="$ENV_FILE"' in body
    restart = text[text.index('if [ "$RESTART" = 1 ]; then') :][:200]
    assert "stop_bg worker" in restart and "stop_bg vllm" in restart
    assert "VLLM_HOST" in text[text.index("for key in API_URL") :][:200]


def vllm_serve_args(**env: str) -> list[str]:
    """The `vllm serve` command line vllm-serve would run with these settings."""
    import shlex

    full = {"PATH": os.environ["PATH"], "WORKER_TOKEN": "t0k", "VLLM_SERVE_DRY_RUN": "1",
            "WORKER_ENV_FILE": "/nonexistent", **env}
    out = subprocess.run([str(HERE / "vllm-serve")], capture_output=True, text=True, env=full, check=True).stdout
    return shlex.split(out)


def flag(args: list[str], name: str) -> str | None:
    return args[args.index(name) + 1] if name in args else None


def test_vllm_serve_chat_template_kwargs_and_model_family_defaults():
    # Qwen3-4B-Instruct (today's model): nothing new on the command line.
    args = vllm_serve_args()
    assert flag(args, "--tool-call-parser") == "hermes"
    assert "--default-chat-template-kwargs" not in args and "--language-model-only" not in args
    assert "--default-chat-template-kwargs" not in vllm_serve_args(CHAT_TEMPLATE_KWARGS="{}")
    # Qwen3 hybrid: the same JSON the trainer reads, passed through untouched.
    args = vllm_serve_args(BASE_MODEL="Qwen/Qwen3-1.7B", CHAT_TEMPLATE_KWARGS='{"enable_thinking": false}')
    assert json.loads(flag(args, "--default-chat-template-kwargs")) == {"enable_thinking": False}
    assert flag(args, "--tool-call-parser") == "hermes"
    # Qwen3.5: XML tool calls and no vision encoder, unless set otherwise.
    args = vllm_serve_args(BASE_MODEL="Qwen/Qwen3.5-2B")
    assert flag(args, "--tool-call-parser") == "qwen3_coder" and "--language-model-only" in args
    args = vllm_serve_args(BASE_MODEL="Qwen/Qwen3.5-2B", VLLM_EXTRA_ARGS="", VLLM_TOOL_CALL_PARSER="qwen3_xml")
    assert flag(args, "--tool-call-parser") == "qwen3_xml" and "--language-model-only" not in args
    args = vllm_serve_args(VLLM_EXTRA_ARGS="--enforce-eager --max-num-seqs 64")
    assert args[-3:] == ["--enforce-eager", "--max-num-seqs", "64"]


def test_vllm_serve_reads_chat_template_kwargs_from_worker_env(tmp_path: Path):
    env_file = tmp_path / "worker.env"
    env_file.write_text('BASE_MODEL=Qwen/Qwen3-0.6B\nCHAT_TEMPLATE_KWARGS={"enable_thinking": false}\n')
    args = vllm_serve_args(WORKER_ENV_FILE=str(env_file))
    assert args[2] == "Qwen/Qwen3-0.6B"
    assert json.loads(flag(args, "--default-chat-template-kwargs")) == {"enable_thinking": False}


def test_install_writes_the_new_settings_into_worker_env():
    install = (HERE / "install.sh").read_text()
    for key in ("CHAT_TEMPLATE_KWARGS", "MAX_CONCURRENT_JOBS", "MIN_FREE_GPU_GB", "VLLM_TOOL_CALL_PARSER",
                "VLLM_EXTRA_ARGS"):
        assert key in install.split("for key in API_URL", 1)[1].split("; do", 1)[0], key


def model_defaults(model: str) -> dict[str, str]:
    out = subprocess.run([str(HERE / "model-defaults"), model], capture_output=True, text=True, check=True).stdout
    return dict(line.split("=", 1) for line in out.splitlines())


def test_model_defaults_follow_the_base_model():
    # Today's model: the launchers' own defaults, written out.
    args = vllm_serve_args()
    assert flag(args, "--gpu-memory-utilization") == "0.45"
    assert "--default-chat-template-kwargs" not in args
    # A Qwen3 hybrid gets thinking off and its own memory share from BASE_MODEL alone.
    args = vllm_serve_args(BASE_MODEL="Qwen/Qwen3-1.7B")
    assert json.loads(flag(args, "--default-chat-template-kwargs")) == {"enable_thinking": False}
    assert flag(args, "--gpu-memory-utilization") == "0.30"
    # Anything set explicitly wins, including an explicit "{}".
    args = vllm_serve_args(BASE_MODEL="Qwen/Qwen3-1.7B", VLLM_GPU_FRACTION="0.40", CHAT_TEMPLATE_KWARGS="{}")
    assert flag(args, "--gpu-memory-utilization") == "0.40"
    assert "--default-chat-template-kwargs" not in args
    # A model with no entry gets nothing new.
    args = vllm_serve_args(BASE_MODEL="someorg/some-model")
    assert flag(args, "--gpu-memory-utilization") == "0.45"
    assert "--default-chat-template-kwargs" not in args
    assert model_defaults("someorg/some-model") == {}


def test_worker_agent_takes_the_same_model_defaults(tmp_path: Path):
    env_file = tmp_path / "worker.env"
    env_file.write_text("WORKER_TOKEN=t\nAPI_URL=http://hub:8090\nBASE_MODEL=Qwen/Qwen3-1.7B\n")
    out = run_launcher("worker-agent", env_file, WORKER_AGENT_DRY_RUN="1")
    got = dict(line.split("=", 1) for line in out.splitlines())
    want = model_defaults("Qwen/Qwen3-1.7B")
    # The trainer must render prompts exactly as vLLM serves them.
    assert json.loads(got["CHAT_TEMPLATE_KWARGS"]) == json.loads(want["CHAT_TEMPLATE_KWARGS"]) == {"enable_thinking": False}
    assert got["MAX_CONCURRENT_JOBS"] == want.get("MAX_CONCURRENT_JOBS", "")
    env_file.write_text(env_file.read_text() + "MAX_CONCURRENT_JOBS=2\n")
    out = run_launcher("worker-agent", env_file, WORKER_AGENT_DRY_RUN="1")
    assert "MAX_CONCURRENT_JOBS=2" in out.splitlines()  # an explicit setting wins


def test_model_defaults_are_valid_settings():
    from workshop_worker.data import parse_chat_template_kwargs

    for model in ("Qwen/Qwen3-4B-Instruct-2507", "Qwen/Qwen3-1.7B", "Qwen/Qwen3-0.6B", "Qwen/Qwen3-8B"):
        d = model_defaults(model)
        assert set(d) <= {"CHAT_TEMPLATE_KWARGS", "VLLM_GPU_FRACTION", "MAX_CONCURRENT_JOBS", "MIN_FREE_GPU_GB"}, model
        if "CHAT_TEMPLATE_KWARGS" in d:
            assert parse_chat_template_kwargs(d["CHAT_TEMPLATE_KWARGS"]) == {"enable_thinking": False}
        if "VLLM_GPU_FRACTION" in d:
            assert 0.1 <= float(d["VLLM_GPU_FRACTION"]) <= 0.9
        if "MAX_CONCURRENT_JOBS" in d:
            assert 1 <= int(d["MAX_CONCURRENT_JOBS"]) <= 8
    # The 2507 instruct model has no thinking mode: no template setting.
    assert "CHAT_TEMPLATE_KWARGS" not in model_defaults("Qwen/Qwen3-4B-Instruct-2507")
    install = (HERE / "install.sh").read_text()
    assert '"$HERE/model-defaults" "$ROOT/bin/"' in install
