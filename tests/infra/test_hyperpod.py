"""bootstrap/hyperpod: the pod manifest runs single-machine mode on one GPU; connect.sh lints clean."""

import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]
HERE = REPO / "bootstrap" / "hyperpod"
MANIFEST = HERE / "workshop-pod.yaml"
CONNECT = HERE / "connect.sh"
BIN = Path(sys.executable).parent


def container() -> dict:
    yaml = pytest.importorskip("yaml")
    pod = yaml.safe_load(MANIFEST.read_text())
    assert pod["kind"] == "Pod"
    assert pod["spec"]["restartPolicy"] == "Never"  # a failed install must keep its log
    (only,) = pod["spec"]["containers"]
    return only


def test_pod_takes_one_gpu_on_ubuntu_24():
    c = container()
    assert c["resources"]["limits"] == {"nvidia.com/gpu": 1}
    assert c["image"].endswith("ubuntu:24.04")  # the installers need Python 3.12 from apt


def test_pod_runs_single_machine_mode_and_then_reports_ready():
    c = container()
    (script,) = c["args"]
    assert c["command"] == ["bash", "-c"]
    assert "bootstrap/single.sh --no-systemd" in script
    # Ready only after the install: the marker is written after single.sh and read by the probe.
    marker = c["readinessProbe"]["exec"]["command"][-1]
    assert script.index("single.sh") < script.index(f"touch {marker}")
    # Kubernetes expands $(VAR) in args; the script must leave its variables to bash.
    assert "$(" not in script
    assert {"name": "WORKSHOP_REF", "value": "main"} in c["env"]
    r = subprocess.run(["bash", "-n"], input=script, capture_output=True, text=True, check=False)
    assert r.returncode == 0, r.stderr


def test_connect_passes_shellcheck():
    exe = BIN / "shellcheck"
    found = str(exe) if exe.exists() else shutil.which("shellcheck")
    if not found:
        pytest.skip("shellcheck not installed")
    r = subprocess.run([found, str(CONNECT)], capture_output=True, text=True, check=False)
    assert r.returncode == 0, r.stdout + r.stderr
    assert os.access(CONNECT, os.X_OK)


def test_connect_help_and_username_check_need_no_cluster():
    env = {"PATH": "/usr/bin:/bin", "HOME": str(REPO)}  # no kubectl here: neither path may reach it
    r = subprocess.run(["bash", str(CONNECT), "--help"], capture_output=True, text=True, env=env, check=False)
    assert r.returncode == 0
    assert "Usage: bootstrap/hyperpod/connect.sh [NN-name]" in r.stdout
    assert "WAIT_S" in r.stdout  # the whole header, down to the settings
    r = subprocess.run(["bash", str(CONNECT), "Maria"], capture_output=True, text=True, env=env, check=False)
    assert r.returncode == 1
    assert "not a workshop username" in r.stderr
