"""bootstrap/hyperpod: the pod manifest runs single-machine mode and prepare on one GPU; the scripts lint clean."""

import atexit
import functools
import hashlib
import io
import os
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]
HERE = REPO / "bootstrap" / "hyperpod"
MANIFEST = HERE / "workshop-pod.yaml"
CONNECT = HERE / "connect.sh"
START = HERE / "start.sh"
POD_SCRIPT = HERE / "pod.sh"
AGENTS = HERE / "agents.sh"
PREFETCH = HERE / "prefetch.sh"
IMAGE = REPO / "bootstrap" / "image"
FAST_PULL = IMAGE / "fast-pull.sh"
INPUTS = IMAGE / "payload-inputs.sh"
LOCK = IMAGE / "payload.lock"
BIN = Path(sys.executable).parent


@functools.cache
def tools_dir() -> Path:
    """Commands the pod's base image has and a bare macOS PATH (/usr/bin:/bin) lacks: GNU timeout, python3."""
    d = Path(tempfile.mkdtemp(prefix="ftw-tools-"))
    atexit.register(shutil.rmtree, d, ignore_errors=True)
    timeout = shutil.which("timeout", path="/usr/bin:/bin") or shutil.which("timeout") or shutil.which("gtimeout")
    if timeout:
        (d / "timeout").symlink_to(timeout)
    (d / "python3").symlink_to(sys.executable)
    return d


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


def test_pod_script_prefetches_then_installs_then_fetches_the_adapters_then_prepares():
    text = POD_SCRIPT.read_text()
    prefetch = text.index('bootstrap/hyperpod/prefetch.sh"')
    single = text.index('bootstrap/single.sh" --no-systemd')
    fetch = text.index('"$ADAPTERS_URL/$file"')
    prepare = text.index("workshop_hub.ops prepare --adapters")
    assert prefetch < single < fetch < prepare
    # The archives' names come from the sha256 list prepare checks them against.
    assert "event_adapters.sha256" in text
    sums = (REPO / "src" / "workshop_hub" / "event_adapters.sha256").read_text().split()
    assert len(sums) == 12  # six archives: sha256 and name
    # The step can be turned off in the manifest, like ADAPTERS_URL, and is on by default.
    env = {e["name"]: e.get("value") for e in container()["env"]}
    assert env["PAYLOAD_PREFETCH"] == "on"


SCRIPTS = [CONNECT, START, POD_SCRIPT, AGENTS, PREFETCH, FAST_PULL, INPUTS]


@pytest.mark.parametrize("script", SCRIPTS, ids=lambda p: p.name)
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
    base = {"PATH": f"{tools_dir()}:/usr/bin:/bin", "HOME": str(home)}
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


# ---- the prebuilt install from the public bucket (prefetch.sh), against a bucket that is a directory ----------

TAG = "84630b031450-nomodel"
BUCKET = "fine-tuning-workshop-921432330840-usw2"
REGION = "us-west-2"
BASE_MODEL = "Qwen/Qwen3-4B-Instruct-2507"
MODEL = "models--Qwen--Qwen3-4B-Instruct-2507"
REV = "cdbee75f17c01a7cc42f958dc650907174af0554"
FALLBACK = "standard install follows"  # the log line an attendee's agent looks for (AGENTS.md)

# curl stand-in: the bucket is $BUCKET_DIR; STUB_CURL_MODE=403|dns|connect|timeout, STUB_FAIL_KEY=<part> break it.
CURL_STUB = r"""#!/bin/bash
echo "curl $*" >>"$STUB_LOG"
out="" fmt="" url="" fail=0
while [ $# -gt 0 ]; do
  case $1 in
    -o) out=$2; shift ;;
    -w) fmt=$2; shift ;;
    --connect-timeout | --max-time | --retry | --retry-delay) shift ;;
    -*) case $1 in *f*) fail=1 ;; esac ;;
    *) url=$1 ;;
  esac
  shift
done
case ${STUB_CURL_MODE:-} in dns) exit 6 ;; connect) exit 7 ;; timeout) exit 28 ;; esac
prefix=https://$STUB_BUCKET.s3.us-west-2.amazonaws.com/
case $url in "$prefix"*) key=${url#"$prefix"} ;; *) exit 22 ;; esac
case $url in *"${STUB_FAIL_KEY:-@none@}"*) exit 22 ;; esac
code=200
[ -f "$BUCKET_DIR/$key" ] || code=404
[ "${STUB_CURL_MODE:-}" != 403 ] || code=403
if [ "$code" = 200 ]; then [ -z "$out" ] || cp "$BUCKET_DIR/$key" "$out"; fi
if [ -n "$fmt" ]; then printf '%s' "$code"; exit 0; fi
[ "$code" = 200 ] || [ "$fail" = 0 ] || exit 22
"""

# s5cmd stand-in for "--no-sign-request [--numworkers N] cp [--concurrency N] [--part-size N] <s3 url or url/*> <dir>/".
S5CMD_STUB = r"""#!/bin/bash
echo "s5cmd $* (AWS_ACCESS_KEY_ID=${AWS_ACCESS_KEY_ID:-})" >>"$STUB_LOG"
[ -z "${STUB_S5CMD_FAIL:-}" ] || { echo "ERROR: AccessDenied (stub)" >&2; exit 1; }
args=()
while [ $# -gt 0 ]; do
  case $1 in
    --no-sign-request | cp) ;;
    --numworkers | --concurrency | --part-size) shift ;;
    *) args+=("$1") ;;
  esac
  shift
done
src=${args[0]} dst=${args[1]}
key=${src#s3://"$STUB_BUCKET"/}
case $key in
  hf/*) if [ -n "${STUB_S5CMD_FAIL_MODEL:-}" ]; then
      mkdir -p "$dst/blobs"; echo partial >"$dst/blobs/partial"
      echo "ERROR: connection reset (stub)" >&2; exit 1
    fi ;;
esac
case $key in
  *'*')
    prefix=${key%\*}
    (cd "$BUCKET_DIR/$prefix" && find . -type f | while read -r f; do mkdir -p "$dst/$(dirname "$f")"; cp "$f" "$dst/$f"; done) ;;
  *) cp "$BUCKET_DIR/$key" "$dst/$(basename "$key")" ;;
esac
"""


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def tar_gz(files: dict[str, tuple[bytes, int]]) -> bytes:
    """A gzip tar of {path relative to /: (content, mode)}, as the payload's parts are."""
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tar:
        for name, (data, mode) in files.items():
            info = tarfile.TarInfo(name)
            info.size, info.mode, info.mtime = len(data), mode, 1_700_000_000
            tar.addfile(info, io.BytesIO(data))
    return buf.getvalue()


class Pod:
    """A pod in a directory: its filesystem root, a copy of the scripts it runs, and the public bucket as a directory
    that the stubbed curl and s5cmd serve. Nothing here touches the network."""

    COPIED = (
        "bootstrap/hyperpod/prefetch.sh", "bootstrap/image/fast-pull.sh", "bootstrap/image/payload-inputs.sh",
        "bootstrap/image/Dockerfile", "bootstrap/worker/install.sh", "bootstrap/worker/requirements.txt",
        "bootstrap/hub/install.sh", "pyproject.toml", "src/workshop_hub/event_adapters.sha256",
    )  # fmt: skip

    def __init__(self, tmp: Path):
        self.tmp = tmp
        self.root, self.bucket, self.bin, self.repo = tmp / "root", tmp / "bucket", tmp / "bin", tmp / "repo"
        self.log = tmp / "calls.log"
        tmp.mkdir(parents=True, exist_ok=True)
        self.log.touch()
        self.root.mkdir()
        self.bin.mkdir()
        for rel in self.COPIED:
            (self.repo / rel).parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(REPO / rel, self.repo / rel)
        self.add_tool("curl", CURL_STUB)
        self.add_tool("s5cmd", S5CMD_STUB)
        self.requirements_sha = sha256((self.repo / "bootstrap/worker/requirements.txt").read_bytes())
        hub = (self.repo / "bootstrap/hub/install.sh").read_text()
        versions = " ".join(re.search(rf"^{k}=(\S+)$", hub, re.MULTILINE).group(1)
                            for k in ("JUPYTERHUB_VERSION", "SYSTEMDSPAWNER_VERSION", "JUPYTERLAB_VERSION"))
        self.deps_sha = sha256((self.repo / "pyproject.toml").read_bytes() + f"{versions}\n".encode())
        self.inputs_sha = subprocess.run(["bash", str(self.repo / "bootstrap/image/payload-inputs.sh")],
                                         capture_output=True, text=True, check=True).stdout.strip()
        self.model_files()

    def add_tool(self, name: str, text: str) -> None:
        (self.bin / name).write_text(text)
        (self.bin / name).chmod(0o755)

    def put(self, key: str, data: bytes) -> None:
        (self.bucket / key).parent.mkdir(parents=True, exist_ok=True)
        (self.bucket / key).write_bytes(data)

    def model_files(self) -> None:
        base = f"hf/hub/{MODEL}"
        self.put(f"{base}/refs/main", REV.encode())
        links = ""
        for rel, blob, data in [("config.json", "b1", b"{}"), ("tokenizer.json", "b2", b"{}"),
                                ("model.safetensors", "b3", b"weights" * 1000)]:
            self.put(f"{base}/blobs/{blob}", data)
            links += f"{REV}\t{rel}\t{blob}\n"
        self.put(f"{base}/snapshot-links.tsv", links.encode())

    def parts(self) -> dict[str, bytes]:
        installed = {
            "opt/workshop/venv/.workshop-requirements.sha256": (f"{self.requirements_sha}\n".encode(), 0o644),
            "opt/workshop/hub-venv/bin/python": (b"#!/bin/sh\n", 0o755),
            "opt/workshop/hub-venv/.workshop-deps.sha256": (f"{self.deps_sha}\n".encode(), 0o644),
            "opt/workshop/user-venv/bin/python": (b"#!/bin/sh\n", 0o755),
            "opt/workshop/user-venv/.workshop-deps.sha256": (f"{self.deps_sha}\n".encode(), 0o644),
        }
        return {
            "01-base.tar.gz": tar_gz({"opt/workshop/venv/bin/vllm": (b"#!/bin/sh\n", 0o755),
                                      "opt/workshop/order.txt": (b"01\n", 0o644)}),
            "02-env.tar.gz": tar_gz({"opt/workshop/order.txt": (b"02\n", 0o644)} | installed),
        }

    def publish(self, *, parts=None, tamper=None, manifest=True, manifest_sha=None, extracted=10_000_000,
                inputs=None, s5cmd=True) -> None:
        """Put the payload into the bucket and write the lock that pins it. tamper: a part whose bytes in the bucket
        differ from the manifest's line for it."""
        parts = self.parts() if parts is None else parts
        for name, data in parts.items():
            self.put(f"payload/{TAG}/{name}", b"tampered" if name == tamper else data)
        text = "".join(f"{sha256(data)}  {name}\n" for name, data in parts.items())
        if manifest:
            self.put(f"payload/{TAG}/manifest.txt", text.encode())
        lock = {
            "PAYLOAD_BUCKET": BUCKET, "PAYLOAD_REGION": REGION, "PAYLOAD_TAG": TAG,
            "PAYLOAD_BASE_DIGEST": "sha256:" + "0" * 64,
            "PAYLOAD_MANIFEST_SHA256": manifest_sha or sha256(text.encode()),
            "PAYLOAD_COMPRESSED_BYTES": str(sum(map(len, parts.values()))),
            "PAYLOAD_EXTRACTED_BYTES": str(extracted),
            "PAYLOAD_INPUTS_SHA256": inputs or self.inputs_sha,
        }  # fmt: skip
        (self.repo / "bootstrap/image/payload.lock").write_text("# test lock\n" + "".join(f"{k}={v}\n" for k, v in lock.items()))
        if not s5cmd:
            (self.bin / "s5cmd").unlink(missing_ok=True)

    def mark_installed(self) -> None:
        """What the installers leave behind and look for: the worker and both hub environments."""
        for rel, data in {
            "venv/bin/vllm": b"x", "venv/.workshop-requirements.sha256": f"{self.requirements_sha}\n".encode(),
            "hub-venv/bin/python": b"x", "hub-venv/.workshop-deps.sha256": f"{self.deps_sha}\n".encode(),
            "user-venv/bin/python": b"x", "user-venv/.workshop-deps.sha256": f"{self.deps_sha}\n".encode(),
        }.items():  # fmt: skip
            path = self.root / "opt/workshop" / rel
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(data)
            path.chmod(0o755 if rel.endswith(("vllm", "python")) else 0o644)

    def place_model(self) -> None:
        """A model the installer accepts: its marker and the files its offline check wants."""
        hf = self.root / "opt/workshop/hf"
        snap = hf / "hub" / MODEL / "snapshots" / REV
        snap.mkdir(parents=True)
        (hf / "hub" / MODEL / "refs").mkdir()
        (hf / "hub" / MODEL / "refs/main").write_text(REV)
        for name in ("config.json", "tokenizer.json", "model.safetensors"):
            (snap / name).write_bytes(b"x")
        (hf / ".workshop-model-complete").write_text(BASE_MODEL + "\n")

    def run(self, **env: str) -> subprocess.CompletedProcess[str]:
        base = {
            "PATH": f"{self.bin}:{tools_dir()}:/usr/bin:/bin", "HOME": str(self.tmp), "TMPDIR": str(self.tmp),
            "STUB_LOG": str(self.log), "BUCKET_DIR": str(self.bucket), "STUB_BUCKET": BUCKET,
            "PAYLOAD_ROOT": str(self.root),
        }  # fmt: skip
        return subprocess.run(["bash", str(self.repo / "bootstrap/hyperpod/prefetch.sh")], capture_output=True,
                              text=True, env=base | env, check=False)

    def calls(self) -> str:
        return self.log.read_text()

    def files(self) -> set[str]:
        return {str(p.relative_to(self.root)) for p in self.root.rglob("*") if p.is_file() or p.is_symlink()}

    def unpacked(self) -> bool:
        return any((self.root / "opt/workshop" / p).exists() for p in ("order.txt", "venv/bin/vllm"))


def fallback_lines(r: subprocess.CompletedProcess[str]) -> list[str]:
    return [line for line in r.stdout.splitlines() if FALLBACK in line]


def test_prefetch_unpacks_the_parts_in_manifest_order_fetches_the_model_and_a_second_run_does_nothing(tmp_path):
    pod = Pod(tmp_path)
    pod.publish()
    r = pod.run()
    assert r.returncode == 0, r.stdout + r.stderr
    assert fallback_lines(r) == []
    # One line each for the seconds spent, in the order the work happens.
    order = [re.search(p, r.stdout) for p in (r"payload: downloaded in \d+ s", r"payload: verified in \d+ s",
                                              r"payload: unpacked in \d+ s")]
    assert all(order), r.stdout
    assert [m.start() for m in order] == sorted(m.start() for m in order)
    assert re.search(r"model: \d+\.\d GB in \d+ s", r.stdout), r.stdout
    # 02 overwrites 01's file: the parts went in manifest order. Modes survive the unpack.
    assert (pod.root / "opt/workshop/order.txt").read_text() == "02\n"
    assert os.access(pod.root / "opt/workshop/venv/bin/vllm", os.X_OK)
    assert not (pod.root / "opt/workshop/.prefetch").exists()  # the parts are deleted
    # The model is in the Hugging Face layout the installer reads, with its marker.
    hf = pod.root / "opt/workshop/hf"
    assert (hf / "hub" / MODEL / "snapshots" / REV / "config.json").is_symlink()
    assert (hf / "hub" / MODEL / "snapshots" / REV / "model.safetensors").read_bytes() == b"weights" * 1000
    assert (hf / ".workshop-model-complete").read_text() == BASE_MODEL + "\n"
    assert not (hf / ".prefetch").exists()
    # Anonymous, the proven s5cmd settings, a short limit on the first request.
    calls = pod.calls()
    assert calls.count("s5cmd --no-sign-request --numworkers 256 cp --concurrency 32 --part-size 64") >= 3
    assert "AWS_ACCESS_KEY_ID=)" in calls
    assert re.search(r"curl .*--max-time 10 .*payload/.*/manifest\.txt", calls)
    # Everything is installed now: a second run (a pod that restarts its script) fetches and unpacks nothing.
    before = pod.calls()
    r = pod.run()
    assert r.returncode == 0
    assert "nothing to download" in r.stdout
    assert pod.calls() == before


@pytest.mark.parametrize(
    ("name", "setup", "env", "cause"),
    [
        ("403", {}, {"STUB_CURL_MODE": "403"}, "HTTP 403"),
        ("404", {"manifest": False}, {}, "HTTP 404"),
        ("dns", {}, {"STUB_CURL_MODE": "dns"}, "DNS lookup of the bucket failed"),
        ("connect", {}, {"STUB_CURL_MODE": "connect"}, "cannot connect to the bucket"),
        ("timeout", {}, {"STUB_CURL_MODE": "timeout"}, "did not answer within 10 s"),
        ("s5cmd-fails", {}, {"STUB_S5CMD_FAIL": "1"}, "failed (exit 1: ERROR: AccessDenied"),
        ("no-s5cmd-and-curl-fails", {"s5cmd": False}, {"STUB_FAIL_KEY": "02-env"}, "s5cmd is not available either"),
        ("manifest-hash", {"manifest_sha": "0" * 64}, {}, "manifest.txt does not match PAYLOAD_MANIFEST_SHA256"),
        ("part-hash", {"tamper": "02-env.tar.gz"}, {}, "part 02-env.tar.gz does not match its sha256"),
    ],
)  # fmt: skip
def test_prefetch_falls_back_to_the_standard_install_with_one_line_and_unpacks_nothing(tmp_path, name, setup, env, cause):
    pod = Pod(tmp_path)
    pod.publish(**setup)
    r = pod.run(**env)
    assert r.returncode == 0, r.stdout + r.stderr
    (line,) = fallback_lines(r)
    assert cause in line, line
    # Nothing of the payload, not even the part that was fine: every part is checked before the first is unpacked.
    assert not pod.unpacked()
    assert not (pod.root / "opt/workshop/.prefetch").exists()


def test_prefetch_gives_up_before_any_download_when_the_lock_is_unfilled_stale_or_the_disk_too_small(tmp_path):
    cases = [
        ({"manifest_sha": "PENDING"}, "pins no published payload yet"),
        ({"inputs": "1" * 64}, "stale for this checkout"),
        ({"extracted": 10**15}, "not enough free disk"),
    ]
    for i, (setup, cause) in enumerate(cases):
        pod = Pod(tmp_path / str(i))
        pod.publish(**setup)
        if setup.get("manifest_sha"):  # an unfilled lock, as before the first publish
            lock = pod.repo / "bootstrap/image/payload.lock"
            lock.write_text(lock.read_text().replace("PAYLOAD_COMPRESSED_BYTES=", "PAYLOAD_COMPRESSED_BYTES=PENDING"))
        r = pod.run()
        assert r.returncode == 0, r.stdout + r.stderr
        (line,) = fallback_lines(r)
        assert cause in line, line
        assert not pod.unpacked()
        assert "manifest.txt" not in pod.calls() or "stale" in cause  # a stale lock still lets the model come
        assert "payload/" not in pod.calls()


def test_a_tar_failure_after_the_hashes_matched_stops_the_pod_and_unpacks_no_further_part(tmp_path):
    pod = Pod(tmp_path)
    parts = pod.parts()
    parts["01-base.tar.gz"] = b"not a gzip tar, but the manifest holds its sha256"
    pod.publish(parts=parts)
    r = pod.run()
    assert r.returncode == 1
    assert "ERROR: tar failed on 01-base.tar.gz" in r.stdout
    assert fallback_lines(r) == []  # not the "standard install follows" path: the installers must not run
    assert not (pod.root / "opt/workshop/order.txt").exists()  # 02 was not unpacked over the broken tree


def test_prefetch_downloads_nothing_the_installers_already_have(tmp_path):
    # The packages installed (a pod from WORKSHOP_IMAGE): no payload call; the model still comes.
    pod = Pod(tmp_path / "a")
    pod.publish()
    pod.mark_installed()
    r = pod.run()
    assert r.returncode == 0, r.stdout + r.stderr
    assert "payload: the packages are installed already" in r.stdout
    assert "payload/" not in pod.calls()
    assert "hf/hub/" in pod.calls()
    assert not (pod.root / "opt/workshop/order.txt").exists()
    # The model accepted (marker, config, tokenizer, a shard): no model call; the payload still comes.
    pod = Pod(tmp_path / "b")
    pod.publish()
    pod.place_model()
    r = pod.run()
    assert r.returncode == 0, r.stdout + r.stderr
    assert "hf/" not in pod.calls()
    assert (pod.root / "opt/workshop/order.txt").read_text() == "02\n"
    # An empty config.json fails the installer's offline check, so the model is fetched again.
    pod = Pod(tmp_path / "c")
    pod.publish()
    pod.place_model()
    (pod.root / "opt/workshop/hf/hub" / MODEL / "snapshots" / REV / "config.json").write_bytes(b"")
    assert pod.run().returncode == 0
    assert "hf/hub/" in pod.calls()
    # Both: no network call at all.
    pod = Pod(tmp_path / "d")
    pod.publish()
    pod.mark_installed()
    pod.place_model()
    r = pod.run()
    assert r.returncode == 0
    assert pod.calls() == ""


def test_the_off_switch_does_nothing_at_all(tmp_path):
    pod = Pod(tmp_path)
    pod.publish()
    for value in ("off", "0"):
        r = pod.run(PAYLOAD_PREFETCH=value)
        assert r.returncode == 0, r.stdout + r.stderr
        assert "switched off" in r.stdout
    assert pod.calls() == ""
    assert pod.files() == set()


def test_a_model_fetch_that_fails_leaves_nothing_the_installer_would_take_for_a_model(tmp_path):
    pod = Pod(tmp_path)
    pod.publish()
    r = pod.run(STUB_S5CMD_FAIL_MODEL="1")
    assert r.returncode == 0, r.stdout + r.stderr
    assert "model: could not fetch it" in r.stdout
    assert "the installer downloads it from Hugging Face" in r.stdout
    assert (pod.root / "opt/workshop/order.txt").read_text() == "02\n"  # the payload is not held back by it
    hf = pod.root / "opt/workshop/hf"
    assert not (hf / ".workshop-model-complete").exists()
    assert not (hf / "hub").exists()
    assert not (hf / ".prefetch").exists()
    # bootstrap/worker/install.sh takes a model as done only through this marker and its offline check,
    # and removes the marker before it downloads.
    install = (REPO / "bootstrap/worker/install.sh").read_text()
    assert 'elif [ -f "$MODEL_MARKER" ] && [ "$(cat "$MODEL_MARKER")" = "$BASE_MODEL" ] && where=$(hf_model verify' in install
    assert 'rm -f "$MODEL_MARKER"' in install


def test_without_s5cmd_the_parts_come_by_curl_and_the_model_is_left_to_the_installer(tmp_path):
    pod = Pod(tmp_path)
    pod.publish(s5cmd=False)
    r = pod.run()
    assert r.returncode == 0, r.stdout + r.stderr
    assert fallback_lines(r) == []
    assert (pod.root / "opt/workshop/order.txt").read_text() == "02\n"
    assert "model: s5cmd is not available" in r.stdout
    assert not (pod.root / "opt/workshop/hf/hub").exists()
    assert "s5cmd --no-sign-request" not in pod.calls()
    assert "01-base.tar.gz" in pod.calls()


def read_lock() -> dict[str, str]:
    lines = [x for x in LOCK.read_text().splitlines() if x and not x.startswith("#")]
    return dict(line.split("=", 1) for line in lines)


def test_the_lock_pins_a_payload_that_matches_this_checkouts_installers():
    lock = read_lock()
    out = subprocess.run(["bash", str(INPUTS)], capture_output=True, text=True, check=True).stdout
    assert re.fullmatch(r"[0-9a-f]{64}\n", out)
    assert lock["PAYLOAD_INPUTS_SHA256"] == out.strip(), "the installers changed: publish the payload again, update the lock"
    assert (lock["PAYLOAD_BUCKET"], lock["PAYLOAD_REGION"], lock["PAYLOAD_TAG"]) == (BUCKET, REGION, TAG)
    assert re.fullmatch(r"[0-9a-f]{64}", lock["PAYLOAD_MANIFEST_SHA256"])
    assert int(lock["PAYLOAD_COMPRESSED_BYTES"]) > 0
    assert int(lock["PAYLOAD_EXTRACTED_BYTES"]) > 0


def test_the_pod_and_the_payload_start_from_the_same_base_image():
    digest = read_lock()["PAYLOAD_BASE_DIGEST"]
    assert re.fullmatch(r"sha256:[0-9a-f]{64}", digest)
    assert container()["image"].endswith(f"@{digest}")
    dockerfile = (IMAGE / "Dockerfile").read_text()
    assert re.search(rf"^FROM \S+@{digest}$", dockerfile, re.MULTILINE)


def test_the_agents_guide_names_the_log_line_that_means_the_standard_install_runs():
    assert FALLBACK in (REPO / "AGENTS.md").read_text()
    assert FALLBACK in PREFETCH.read_text()


FAKE_KUBECTL = r"""#!/usr/bin/env bash
# A stand-in for kubectl: the pod's state is files in $FAKE_STATE; every call is appended to calls.
S=$FAKE_STATE
echo "$*" >>"$S/calls"
case "$*" in
  "get nodes"*allocatable*) echo 1 ;;
  "get nodes"*) ;;
  *"jsonpath={.status.phase}"*) [ -f "$S/deleted" ] && exit 1; cat "$S/phase" ;;
  *Ready*) cat "$S/ready" 2>/dev/null ;;
  *WORKSHOP_REF*) cat "$S/ref" ;;
  "get pod workshop") [ ! -f "$S/deleted" ] ;;
  "logs workshop --tail=1") echo "the last line" ;;
  "logs workshop") cat "$S/logs" ;;
  "exec workshop"*) [ -f "$S/exec_ok" ] ;;
  "delete pod workshop"*) touch "$S/deleted" ;;
  *) exit 1 ;;
esac
"""

FAILED_LOG = ("03:33:11 [prefetch] payload: unpacked in 88 s\n"
              "[install] ERROR: vLLM did not answer http://127.0.0.1:8000/health within 15 minutes\n")


def fake_cluster(tmp_path: Path, phase: str, logs: str = "", ref: str = "main") -> tuple[dict[str, str], Path]:
    """connect.sh's environment with a fake kubectl and uv (step 1 then only checks the real .venv)."""
    if not (REPO / ".venv/bin/python").exists():
        pytest.skip("needs the checkout's .venv (make venv)")
    state, fake_bin, home = tmp_path / "state", tmp_path / "bin", tmp_path / "home"
    for d in (state, fake_bin, home):
        d.mkdir()
    (state / "phase").write_text(phase)
    (state / "logs").write_text(logs)
    (state / "ref").write_text(ref)
    (fake_bin / "kubectl").write_text(FAKE_KUBECTL)
    (fake_bin / "uv").write_text("#!/bin/sh\nexit 0\n")
    for f in fake_bin.iterdir():
        f.chmod(0o755)
    env = {"PATH": f"{fake_bin}:{tools_dir()}:/usr/bin:/bin", "HOME": str(home), "FAKE_STATE": str(state),
           "INSTALL_AGENTS": "none", "REPO_URL": (tmp_path / "no-github").as_uri()}
    return env, state


def head_commit() -> str:
    return subprocess.run(["git", "-C", str(REPO), "rev-parse", "HEAD"], capture_output=True, text=True,
                          check=True).stdout.strip()


def test_connect_restarts_a_vllm_that_saw_no_gpu_while_it_waits(tmp_path):
    env, state = fake_cluster(tmp_path, "Running")
    (state / "exec_ok").touch()  # the pod's check found the crash and restarted vLLM
    r = subprocess.run(["bash", str(CONNECT), "07-maria"], capture_output=True, text=True,
                       env=env | {"WAIT_S": "10"}, check=False)
    out = r.stdout + r.stderr
    assert "started vLLM again (1 of 2)" in out, out
    calls = (state / "calls").read_text()
    assert "Failed to infer device type" in calls and "ldconfig" in calls
    assert "delete" not in calls


def test_connect_leaves_a_healthy_vllm_alone(tmp_path):
    env, _state = fake_cluster(tmp_path, "Running")  # no exec_ok: the pod's check finds nothing to do
    r = subprocess.run(["bash", str(CONNECT), "07-maria"], capture_output=True, text=True,
                       env=env | {"WAIT_S": "10"}, check=False)
    assert r.returncode == 1
    assert "started vLLM again" not in r.stdout + r.stderr
    assert "not ready after 10 s" in r.stderr


def test_connect_without_a_terminal_only_says_how_to_replace_a_pod_that_failed_this_way(tmp_path):
    env, state = fake_cluster(tmp_path, "Failed", FAILED_LOG, ref="main")
    r = subprocess.run(["bash", str(CONNECT), "07-maria"], capture_output=True, text=True, env=env,
                       stdin=subprocess.DEVNULL, check=False)
    out = r.stdout + r.stderr
    assert r.returncode == 1
    assert "holds nothing to lose" in out
    assert "kubectl delete pod workshop; bootstrap/hyperpod/start.sh 07-maria" in out
    assert not (state / "deleted").exists()


def test_connect_does_not_offer_a_new_pod_from_the_commit_that_failed(tmp_path):
    env, state = fake_cluster(tmp_path, "Failed", FAILED_LOG, ref=head_commit())
    r = subprocess.run(["bash", str(CONNECT), "07-maria"], capture_output=True, text=True, env=env, check=False)
    assert r.returncode == 1
    assert "would fail the same way" in r.stdout + r.stderr
    assert not (state / "deleted").exists()


def test_connect_does_not_offer_a_new_pod_for_other_failures(tmp_path):
    env, state = fake_cluster(tmp_path, "Failed", "[install] ERROR: something else\n")
    r = subprocess.run(["bash", str(CONNECT), "07-maria"], capture_output=True, text=True, env=env, check=False)
    assert r.returncode == 1
    assert "holds nothing to lose" not in r.stdout + r.stderr
    assert "The pod stopped (Failed)" in r.stderr
    assert not (state / "deleted").exists()


@pytest.mark.parametrize("answer, replaced", [("y", True), ("n", False)])
def test_connect_replaces_a_pod_that_failed_this_way_when_asked(tmp_path, answer, replaced):
    script = shutil.which("script")
    if not script or sys.platform != "linux":
        pytest.skip("needs util-linux script for a terminal")
    env, state = fake_cluster(tmp_path, "Failed", FAILED_LOG, ref="main")
    r = subprocess.run([script, "-qec", f"bash {CONNECT} 07-maria", "/dev/null"], input=f"{answer}\n",
                       capture_output=True, text=True, env=env, check=False)
    out = r.stdout + r.stderr
    assert "Replace it with a new pod" in out
    assert (state / "deleted").exists() == replaced
    if replaced:
        # start.sh took over: it found no pod and checked GitHub for this checkout's commit (absent here).
        assert "deleting the pod 'workshop'" in out
        assert "GitHub does not have this checkout's commit" in out
    else:
        assert "The pod stopped (Failed)" in out
