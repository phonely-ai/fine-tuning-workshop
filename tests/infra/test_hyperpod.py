"""bootstrap/hyperpod: the pod manifest runs single-machine mode and prepare on one GPU; the scripts lint clean."""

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
START = HERE / "start.sh"
POD_SCRIPT = HERE / "pod.sh"
AGENTS = HERE / "agents.sh"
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
    # Ubuntu 24.04 (the installers need Python 3.12 from apt) with the build tools preinstalled, pinned
    assert "/buildpack-deps:noble@sha256:" in c["image"]


def test_pod_runs_single_machine_mode_and_prepare_then_reports_ready():
    c = container()
    (script,) = c["args"]
    assert c["command"] == ["bash", "-c"]
    assert "bash /src/bootstrap/hyperpod/pod.sh" in script
    # Ready only after the install and prepare: the marker is written after pod.sh and read by the probe.
    marker = c["readinessProbe"]["exec"]["command"][-1]
    assert script.index("pod.sh") < script.index(f"touch {marker}")
    # Kubernetes expands $(VAR) in args; the script must leave its variables to bash.
    assert "$(" not in script
    env = {e["name"]: e.get("value") for e in c["env"]}
    assert env["WORKSHOP_REF"] == "main"  # start.sh sets the checkout's commit
    assert env["ADAPTERS_URL"].startswith("https://github.com/phonely-ai/fine-tuning-workshop/releases/download/")
    # The Ubuntu mirror is tried before the first apt-get, and only if it answers.
    assert script.index("APT_MIRROR") < script.index("apt-get -q update")
    r = subprocess.run(["bash", "-n"], input=script, capture_output=True, text=True, check=False)
    assert r.returncode == 0, r.stderr


def test_pod_script_installs_then_fetches_the_adapters_then_prepares():
    text = POD_SCRIPT.read_text()
    single = text.index('bootstrap/single.sh" --no-systemd')
    fetch = text.index('"$ADAPTERS_URL/$file"')
    prepare = text.index("workshop_hub.ops prepare --adapters")
    assert single < fetch < prepare
    # The archives' names come from the sha256 list prepare checks them against.
    assert "event_adapters.sha256" in text
    sums = (REPO / "src" / "workshop_hub" / "event_adapters.sha256").read_text().split()
    assert len(sums) == 12  # six archives: sha256 and name


@pytest.mark.parametrize("script", [CONNECT, START, POD_SCRIPT, AGENTS], ids=lambda p: p.name)
def test_scripts_pass_shellcheck(script):
    exe = BIN / "shellcheck"
    found = str(exe) if exe.exists() else shutil.which("shellcheck")
    if not found:
        pytest.skip("shellcheck not installed")
    r = subprocess.run([found, str(script)], capture_output=True, text=True, check=False)
    assert r.returncode == 0, r.stdout + r.stderr
    assert os.access(script, os.X_OK)


def test_start_checks_its_argument_before_any_cluster():
    env = {"PATH": "/usr/bin:/bin", "HOME": str(REPO)}  # no kubectl here: neither path may reach it
    r = subprocess.run(["bash", str(START), "--help"], capture_output=True, text=True, env=env, check=False)
    assert r.returncode == 0
    assert "Usage: bootstrap/hyperpod/start.sh NN-name" in r.stdout
    for bad in ([], ["Maria"], ["07-maria", "extra"]):
        r = subprocess.run(["bash", str(START), *bad], capture_output=True, text=True, env=env, check=False)
        assert r.returncode == 1, bad
        assert "07-maria" in r.stderr, bad


def test_start_puts_the_commit_into_the_manifest():
    """The awk line in start.sh turns WORKSHOP_REF's value into the commit, and nothing else."""
    text = START.read_text()
    line = next(x for x in text.splitlines() if x.strip().startswith("awk -v ref="))
    program = line.split("'")[1]
    ref = "0123456789abcdef0123456789abcdef01234567"
    r = subprocess.run(["awk", "-v", f"ref={ref}", program, str(MANIFEST)], capture_output=True, text=True,
                       check=True)
    yaml = pytest.importorskip("yaml")
    pod = yaml.safe_load(r.stdout)
    env = {e["name"]: e.get("value") for e in pod["spec"]["containers"][0]["env"]}
    assert env["WORKSHOP_REF"] == ref
    before = yaml.safe_load(MANIFEST.read_text())
    before["spec"]["containers"][0]["env"] = [e for e in before["spec"]["containers"][0]["env"]
                                              if e["name"] != "WORKSHOP_REF"]
    pod["spec"]["containers"][0]["env"] = [e for e in pod["spec"]["containers"][0]["env"]
                                           if e["name"] != "WORKSHOP_REF"]
    assert pod == before


def test_connect_help_and_username_check_need_no_cluster():
    env = {"PATH": "/usr/bin:/bin", "HOME": str(REPO)}  # no kubectl here: neither path may reach it
    r = subprocess.run(["bash", str(CONNECT), "--help"], capture_output=True, text=True, env=env, check=False)
    assert r.returncode == 0
    assert "Usage: bootstrap/hyperpod/connect.sh [NN-name]" in r.stdout
    assert "WAIT_S" in r.stdout  # the whole header, down to the settings
    r = subprocess.run(["bash", str(CONNECT), "Maria"], capture_output=True, text=True, env=env, check=False)
    assert r.returncode == 1
    assert "not a workshop username" in r.stderr


def run_agents(home: Path, *args: str, **env: str) -> subprocess.CompletedProcess[str]:
    base = {"PATH": "/usr/bin:/bin", "HOME": str(home)}
    return subprocess.run(["bash", str(AGENTS), *args], capture_output=True, text=True, env=base | env, check=False)


def fake_installer(path: Path, command: str) -> str:
    """A stand-in for a vendor's installer: it puts an executable in ~/.local/bin, as theirs do."""
    path.write_text(f'mkdir -p "$HOME/.local/bin"\nprintf "#!/bin/sh\\n" >"$HOME/.local/bin/{command}"\n'
                    f'chmod +x "$HOME/.local/bin/{command}"\n')
    return path.as_uri()


def test_agents_installs_both_once_and_puts_them_on_the_path(tmp_path):
    home = tmp_path / "home"
    home.mkdir()
    urls = {"CLAUDE_INSTALL_URL": fake_installer(tmp_path / "claude.sh", "claude"),
            "CODEX_INSTALL_URL": fake_installer(tmp_path / "codex.sh", "codex")}
    r = run_agents(home, **urls)
    assert r.returncode == 0, r.stdout + r.stderr
    assert os.access(home / ".local/bin/claude", os.X_OK)
    assert os.access(home / ".local/bin/codex", os.X_OK)
    assert "AGENTS.md" in r.stdout
    bashrc = (home / ".bashrc").read_text()
    assert bashrc.count(".local/bin") == 1
    # Again: nothing is downloaded (the URLs are gone) and .bashrc gets no second line.
    r = run_agents(home, CLAUDE_INSTALL_URL="file:///nonexistent", CODEX_INSTALL_URL="file:///nonexistent")
    assert r.returncode == 0
    assert r.stdout.count("installed already") == 2
    assert (home / ".bashrc").read_text() == bashrc


def test_agents_never_fails_the_caller_and_can_be_skipped(tmp_path):
    """connect.sh runs it: an installer that cannot be fetched, or that fails, is a warning."""
    broken = tmp_path / "broken.sh"
    broken.write_text("echo no network >&2\nexit 7\n")
    r = run_agents(tmp_path, CLAUDE_INSTALL_URL="file:///nonexistent", CODEX_INSTALL_URL=broken.as_uri())
    assert r.returncode == 0
    assert r.stdout.count("could not install it") == 2
    assert "no network" in r.stdout
    assert not (tmp_path / ".local").exists()
    assert not (tmp_path / ".bashrc").exists()
    # One only, and none (as INSTALL_AGENTS=none in front of start.sh or connect.sh).
    r = run_agents(tmp_path, "codex", CLAUDE_INSTALL_URL="file:///nonexistent", CODEX_INSTALL_URL=broken.as_uri())
    assert "Claude Code" not in r.stdout
    r = run_agents(tmp_path, INSTALL_AGENTS="none", CODEX_INSTALL_URL=broken.as_uri())
    assert (r.returncode, r.stdout) == (0, "")
    r = run_agents(tmp_path, "--help")
    assert r.returncode == 0
    assert "CODEX_INSTALL_URL" in r.stdout  # the whole header, down to the settings
    assert run_agents(tmp_path, "cursor").returncode == 2


def test_agents_md_is_what_both_agents_read_and_connect_installs_them():
    assert (REPO / "CLAUDE.md").is_symlink()
    assert os.readlink(REPO / "CLAUDE.md") == "AGENTS.md"
    assert "bootstrap/hyperpod/connect.sh" in (REPO / "AGENTS.md").read_text()
    text = CONNECT.read_text()
    # After the notebook environment, before the wait for the pod, and never fatal.
    assert text.index("ipykernel install") < text.index('"$HERE/agents.sh" || true') < text.index("2. the pod")


def test_start_defaults_to_the_prepared_image_and_empty_keeps_the_manifest():
    text = START.read_text()
    image = next(x.split("=", 1)[1] for x in text.splitlines() if x.startswith("PREPARED_IMAGE="))
    assert "/fine-tuning-workshop@sha256:" in image  # pinned by digest, as build.sh prints it
    # Unset takes the prepared image; set to empty (WORKSHOP_IMAGE=) keeps the manifest's image.
    assert "WORKSHOP_IMAGE=${WORKSHOP_IMAGE-$PREPARED_IMAGE}" in text
