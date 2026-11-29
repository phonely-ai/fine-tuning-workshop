"""Drive ./workshop with a fake `aws` on PATH, under macOS's bash 3.2 when it is there."""

import json
import os
import subprocess
import sys
import tarfile
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]
FAKE = Path(__file__).with_name("fake_aws")
BASH = "/bin/bash" if Path("/bin/bash").exists() else "bash"  # bash 3.2 on macOS


@pytest.fixture
def cli(tmp_path):
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    aws = bin_dir / "aws"
    aws.write_text(f'#!/bin/sh\nexec "{sys.executable}" "{FAKE}" "$@"\n')
    aws.chmod(0o755)
    state = tmp_path / "state"
    env = {
        "PATH": f"{bin_dir}:/usr/bin:/bin:/usr/sbin:/sbin",
        "HOME": str(tmp_path),
        "TMPDIR": str(tmp_path),
        "WORKSHOP_ENV": str(tmp_path / "workshop.env"),
        "WORKSHOP_SSM_POLL_SECONDS": "0",
        "WORKSHOP_WAIT_POLL_SECONDS": "0",
        "FAKE_AWS_STATE": str(state),
    }

    def run(*args, fail="", stdin=None, script=REPO / "workshop", extra_env=None):
        result = subprocess.run(
            [BASH, str(script), *args],
            env={**env, "FAKE_AWS_FAIL": fail, **(extra_env or {})},
            check=False, capture_output=True,
            text=True,
            input=stdin,
            timeout=120,
        )
        result.all = result.stdout + result.stderr
        return result

    run.env_file = tmp_path / "workshop.env"
    run.env_path = env["PATH"]
    run.state = state
    run.tmp = tmp_path

    def calls():
        path = state / "calls.jsonl"
        return [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []

    run.calls = calls
    return run


def stacks(cli):
    return json.loads((cli.state / "stacks.json").read_text())


def test_help(cli):
    r = cli("help")
    assert r.returncode == 0 and "deploy" in r.stdout and "scale N" in r.stdout


def test_init_writes_tokens_and_refuses_to_overwrite(cli):
    r = cli("init", "--region", "us-west-2")
    assert r.returncode == 0, r.all
    text = cli.env_file.read_text()
    assert "AWS_REGION=us-west-2" in text
    tokens = [line.split("=", 1)[1] for line in text.splitlines() if line.startswith(("ADMIN_TOKEN=", "WORKER_TOKEN="))]
    assert len(tokens) == 2 and all(len(t) == 48 for t in tokens) and tokens[0] != tokens[1]
    assert oct(cli.env_file.stat().st_mode)[-3:] == "600"
    r = cli("init")
    assert r.returncode != 0 and "already exists" in r.all
    assert cli.calls() == []  # init never calls AWS


def test_preflight_passes(cli):
    cli("init")
    r = cli("preflight")
    assert r.returncode == 0, r.all
    assert "FAIL" not in r.stdout
    for check in ("identity", "region", "network", "gpu-quota", "hub-image", "worker-image", "bedrock"):
        assert f"PASS {check}" in r.stdout, check
    # g7 is offered in 2a and 2b only, so workers go to those two subnets.
    assert "worker subnets subnet-0aaa,subnet-0bbb" in r.stdout
    # 128 quota, 16 used by another team, 2 x 16 needed.
    assert "16 in use" in r.stdout


def test_preflight_fails_on_low_gpu_quota(cli):
    cli("init")
    r = cli("preflight", fail="gpu-quota")
    assert r.returncode == 1
    assert "FAIL gpu-quota" in r.stdout and "L-DB2E81BA" in r.stdout


def test_preflight_stops_without_credentials(cli):
    cli("init")
    r = cli("preflight", fail="sts")
    assert r.returncode == 1 and "FAIL identity" in r.stdout and "ExpiredToken" in r.stdout


def test_deploy_scale_status_destroy(cli):
    cli("init")
    r = cli("deploy")
    assert r.returncode == 0, r.all
    assert "https://d111111abcdef8.cloudfront.net/services/workshop/leaderboard" in r.stdout
    s = stacks(cli)
    assert set(s) == {"phonely-workshop-base", "phonely-workshop"}
    main = s["phonely-workshop"]["params"]
    assert main["HubReleaseKey"] == main["WorkerReleaseKey"]
    assert main["WorkerSubnetIds"] == "subnet-0aaa,subnet-0bbb"
    assert main["HubSubnetId"] == "subnet-0aaa" and main["VpcId"] == "vpc-0abc"
    assert main["WorkerCount"] == "2"
    env_text = cli.env_file.read_text()
    assert main["AdminToken"] in env_text and main["WorkerToken"] in env_text

    # The release tarball has code, content and RELEASE, and no secrets or local state.
    key = main["HubReleaseKey"]
    tar_path = cli.state / "s3" / f"phonely-workshop-123456789012-us-west-2/{key}"
    with tarfile.open(tar_path) as tar:
        names = tar.getnames()
    assert "./RELEASE" in names or "RELEASE" in names
    assert any(n.endswith("bootstrap/hub/install.sh") for n in names)
    assert any(n.endswith("src/workshop_hub/jupyterhub_config.py") for n in names)
    assert not any(".venv" in n or "workshop.env" in n or "/.git/" in n or "__pycache__" in n for n in names)

    # A second deploy updates the stack and keeps the hub's release.
    first_hub_release = main["HubReleaseKey"]
    import time

    time.sleep(1.1)  # release names have one-second resolution
    r = cli("deploy")
    assert r.returncode == 0, r.all
    assert "update-hub" in r.all
    main = stacks(cli)["phonely-workshop"]["params"]
    assert main["HubReleaseKey"] == first_hub_release
    assert main["WorkerReleaseKey"] != first_hub_release

    r = cli("scale", "150")  # one GPU per person at the top of the range
    assert r.returncode == 0, r.all
    assert (cli.state / "desired").read_text() == "150"
    r = cli("scale", "7")
    assert r.returncode == 0, r.all
    assert (cli.state / "desired").read_text() == "7"
    assert "WORKER_COUNT=7" in cli.env_file.read_text()
    assert cli("scale", "201").returncode != 0

    r = cli("status")
    assert r.returncode == 0, r.all
    assert "Main stack phonely-workshop: UPDATE_COMPLETE" in r.stdout
    assert "7 wanted" in r.stdout
    assert "workers: 2 registered" in r.stdout
    cmd = [json.loads(x) for x in (cli.state / "ssm-commands.jsonl").read_text().splitlines()][-1]
    assert cmd["instance"] == "i-0hub0000000000001"
    assert any("workshop_hub.ops status" in line for line in cmd["commands"])
    assert not any(main["AdminToken"] in line for line in cmd["commands"])  # no secrets in SSM history

    r = cli("destroy")  # no --yes and no terminal: refuses
    assert r.returncode != 0 and "--yes" in r.all
    assert "phonely-workshop" in stacks(cli)
    r = cli("destroy", "--all", "--yes")
    assert r.returncode == 0, r.all
    assert stacks(cli) == {}


def test_content_smoke_export_reset(cli):
    cli("init")
    assert cli("deploy").returncode == 0
    r = cli("content")
    assert r.returncode == 0, r.all
    r = cli("smoke", "--quick")
    assert r.returncode == 0, r.all
    r = cli("reset-password", "07-maria")
    assert r.returncode == 0, r.all
    assert cli("reset-password", "maria").returncode != 0
    # The fake hub cannot make an export, so the download step fails with a clear message.
    r = cli("export", str(cli.tmp / "exports"))
    assert r.returncode != 0 and "still in s3://" in r.all
    commands = [json.loads(x) for x in (cli.state / "ssm-commands.jsonl").read_text().splitlines()]
    joined = ["\n".join(c["commands"]) for c in commands]
    assert "--content-only" in joined[0] and "aws s3 cp" in joined[0]
    assert "workshop_hub.ops smoke --quick" in joined[1]
    assert "reset-password 07-maria" in joined[2]
    assert "workshop_hub.ops export" in joined[3]


def test_prepare_and_release_notebooks_run_on_the_hub(cli):
    cli("init")
    assert cli("deploy").returncode == 0
    r = cli("prepare", "--adapters", "/opt/workshop/adapters")
    assert r.returncode == 0, r.all
    r = cli("prepare")
    assert r.returncode == 0, r.all
    assert cli("prepare", "--adapters", "s3://b/x;rm").returncode != 0
    assert cli("prepare", "--sizes", "300").returncode != 0
    r = cli("release-notebooks")
    assert r.returncode == 0, r.all
    assert "ws.update_notebooks()" in r.all
    assert cli("release-notebooks", "now").returncode != 0
    joined = ["\n".join(c["commands"]) for c in ssm_commands(cli)]
    assert joined[-3].rstrip().endswith("workshop_hub.ops prepare --adapters /opt/workshop/adapters")
    assert "workshop_hub.ops prepare --adapters s3://" in joined[-2] and joined[-2].rstrip().endswith("/adapters/")
    assert "workshop_hub.ops release" in joined[-1]
    assert "release-notebooks" in cli("help").stdout and "upload-adapters DIR" in cli("help").stdout
    # How long prepare waits for every GPU to hold the preloaded adapters: passed on, and the SSM time grows with it.
    assert cli("prepare", "--preload-timeout", "10m").returncode != 0
    r = cli("prepare", "--preload-timeout", "1200")
    assert r.returncode == 0, r.all
    last = ssm_commands(cli)[-1]
    assert "\n".join(last["commands"]).rstrip().endswith("/adapters/ --preload-timeout 1200")
    assert last["executionTimeout"] == ["4800"]


def test_upload_adapters_checks_every_archive_then_uploads_it(cli):
    import hashlib

    cli("init")
    assert cli("deploy").returncode == 0
    folder = cli.tmp / "archives"
    folder.mkdir()
    (folder / "e10-r-s2.tar.gz").write_bytes(b"weights of r")
    (folder / "e10-rh-s2.tar.gz").write_bytes(b"weights of rh")
    sums = cli.tmp / "sums"
    sums.write_text("".join(f"{hashlib.sha256((folder / n).read_bytes()).hexdigest()}  {n}\n"
                            for n in ("e10-r-s2.tar.gz", "e10-rh-s2.tar.gz")) + f"{'0' * 64}  e10-r-s1.tar.gz\n")
    r = cli("upload-adapters", str(folder), extra_env={"WORKSHOP_ADAPTER_SUMS": str(sums)})
    assert r.returncode == 0, r.all
    assert "e10-r-s1.tar.gz: not in" in r.all and "e10-rh-s2.tar.gz: checked and uploaded" in r.all
    copies = [c for c in cli.calls() if c[:2] == ["s3", "cp"]]
    assert [c[-1].split("/adapters/")[-1] for c in copies if "/adapters/" in c[-1]] == ["e10-r-s2.tar.gz",
                                                                                         "e10-rh-s2.tar.gz"]
    # A file whose sha256 does not match is refused, and nothing is uploaded.
    (folder / "e10-rh-s2.tar.gz").write_bytes(b"other weights")
    before = len(cli.calls())
    r = cli("upload-adapters", str(folder), extra_env={"WORKSHOP_ADAPTER_SUMS": str(sums)})
    assert r.returncode != 0 and "refused, nothing uploaded" in r.all
    assert not [c for c in cli.calls()[before:] if c[:2] == ["s3", "cp"]]
    # The repository's own checksums are the default.
    r = cli("upload-adapters", str(folder))
    assert r.returncode != 0 and "event_adapters.sha256" in r.all


def test_deploy_failure_reports_reason(cli):
    cli("init")
    r = cli("deploy", fail="deploy-main")
    assert r.returncode != 0
    assert "Received FAILURE signal" in r.all
    # Re-running tells the operator to delete the failed stack first.
    r = cli("deploy")
    assert r.returncode != 0 and "ROLLBACK_COMPLETE" in r.all and "destroy" in r.all


def test_commands_need_config(cli):
    r = cli("status")
    assert r.returncode != 0 and "./workshop init" in r.all


def test_bad_config_value_is_named(cli):
    cli("init")
    text = cli.env_file.read_text().replace("WORKER_COUNT=2", "WORKER_COUNT=lots")
    cli.env_file.write_text(text)
    r = cli("preflight")
    assert r.returncode != 0 and "WORKER_COUNT" in r.all


@pytest.mark.skipif(not os.path.exists("/bin/bash"), reason="needs /bin/bash")
def test_cli_parses_under_bash_32():
    out = subprocess.run(["/bin/bash", "--version"], check=False, capture_output=True, text=True).stdout
    r = subprocess.run(["/bin/bash", "-n", str(REPO / "workshop")], check=False, capture_output=True, text=True)
    assert r.returncode == 0, (out, r.stderr)


def set_env(cli, **values):
    lines = cli.env_file.read_text().splitlines()
    for key, value in values.items():
        lines = [f"{key}={value}" if ln.startswith(f"{key}=") else ln for ln in lines]
    cli.env_file.write_text("\n".join(lines) + "\n")


def ssm_commands(cli):
    return [json.loads(x) for x in (cli.state / "ssm-commands.jsonl").read_text().splitlines()]


def test_status_and_wait_check_worker_count(cli):
    cli("init")
    r = cli("deploy", "--wait-workers")
    assert r.returncode == 0, r.all
    assert "Waiting until 2 GPU worker(s)" in r.all
    assert "token=" not in r.all  # never a token in a URL
    cmd = "\n".join(ssm_commands(cli)[-1]["commands"])
    assert "--expect 2 --instances 'i-0w1,i-0w2'" in cmd
    main = stacks(cli)["phonely-workshop"]["params"]
    assert main["WorkerAmiId"] == "ami-0gpu"  # resolved by the CLI from the public SSM parameter
    r = cli("status")
    assert r.returncode == 0, r.all
    assert "--expect 2" in "\n".join(ssm_commands(cli)[-1]["commands"])


def test_worker_ami_id_skips_ssm_parameter(cli):
    cli("init")
    set_env(cli, WORKER_AMI_ID="ami-0c0ffee")
    assert cli("preflight").returncode == 0
    assert cli("deploy").returncode == 0
    assert stacks(cli)["phonely-workshop"]["params"]["WorkerAmiId"] == "ami-0c0ffee"
    names = [c[c.index("--name") + 1] for c in cli.calls() if c[:2] == ["ssm", "get-parameter"]]
    assert names and not any("deeplearning" in n for n in names)


def test_preflight_checks_each_worker_subnet(cli):
    cli("init")
    set_env(cli, WORKER_SUBNET_IDS="subnet-0aaa,subnet-0ddd")
    r = cli("preflight")
    assert r.returncode == 0, r.all
    assert "PASS worker-subnet: subnet-0aaa in vpc-0abc, us-west-2a, reaches the internet through igw-0123" in r.stdout
    assert "PASS worker-subnet: subnet-0ddd in vpc-0abc, us-west-2b, reaches the internet through nat-0123" in r.stdout
    set_env(cli, WORKER_SUBNET_IDS="subnet-0aaa,subnet-0eee")
    r = cli("preflight")
    assert r.returncode == 1 and "not in VPC vpc-0abc: subnet-0eee (vpc-0other)" in r.stdout


def test_preflight_capacity_reservation_must_match_every_subnet(cli):
    cli("init")
    set_env(cli, CAPACITY_RESERVATION_ID="cr-0abc", WORKER_SUBNET_IDS="subnet-0aaa,subnet-0bbb")
    r = cli("preflight")
    assert r.returncode == 1 and "every worker subnet must be in us-west-2b" in r.stdout
    set_env(cli, WORKER_SUBNET_IDS="")
    r = cli("preflight")  # default subnets are narrowed to the reservation's AZ
    assert r.returncode == 0, r.all
    assert "PASS capacity: cr-0abc active" in r.stdout


def mini_repo(tmp_path):
    """A copy of the CLI and templates plus files that must never be released."""
    import shutil

    root = tmp_path / "repo"
    (root / "infra").mkdir(parents=True)
    shutil.copy(REPO / "workshop", root / "workshop")
    for name in ("base.yaml", "workshop.yaml"):
        shutil.copy(REPO / "infra" / name, root / "infra" / name)
    for rel in ("content/notebooks/a.ipynb", "src/pkg/m.py", "pyproject.toml", "workshop.env", "exports/x/e.tgz",
                "dev/.state/chp/x.js", ".venv/bin/python", "src/pkg/__pycache__/m.pyc", "scratch.txt"):
        (root / rel).parent.mkdir(parents=True, exist_ok=True)
        (root / rel).write_text("x")
    return root


def released_names(cli):
    key = stacks(cli)["phonely-workshop"]["params"]["WorkerReleaseKey"]
    with tarfile.open(cli.state / "s3" / f"phonely-workshop-123456789012-us-west-2/{key}") as tar:
        return sorted(n.removeprefix("./") for n in tar.getnames())


FORBIDDEN = ("workshop.env", "exports/", "dev/.state/", ".venv/", "__pycache__")


def test_release_allow_list_outside_git(cli, tmp_path):
    root = mini_repo(tmp_path)
    cli("init")
    r = cli("deploy", script=root / "workshop")
    assert r.returncode == 0, r.all
    assert "allow-list" in r.all and "Packing" in r.all
    names = released_names(cli)
    assert "content/notebooks/a.ipynb" in names and "src/pkg/m.py" in names and "RELEASE" in names
    assert "scratch.txt" not in names  # not on the allow-list
    assert not any(f in n for n in names for f in FORBIDDEN), names


def test_release_uses_git_and_gitignore(cli, tmp_path):
    root = mini_repo(tmp_path)
    (root / ".gitignore").write_text("scratch.txt\n")
    git = ["git", "-C", str(root)]
    subprocess.run([*git, "init", "-q"], check=True)
    subprocess.run([*git, "add", "-f", "workshop.env", "pyproject.toml"], check=True)  # even if tracked
    cli("init")
    r = cli("deploy", script=root / "workshop")
    assert r.returncode == 0, r.all
    assert "git tracks" in r.all
    names = released_names(cli)
    assert "pyproject.toml" in names and "content/notebooks/a.ipynb" in names and ".gitignore" in names
    assert "scratch.txt" not in names
    assert not any(f in n for n in names for f in FORBIDDEN), names


def test_release_never_ships_the_settings_file_in_use_or_any_env_file(cli, tmp_path):
    root = mini_repo(tmp_path)
    for rel in ("config/event-tokens.txt", "bootstrap/worker/worker.env", "bootstrap/worker/worker.env.example",
                "secrets/.env", "hub.env.local"):
        (root / rel).parent.mkdir(parents=True, exist_ok=True)
        (root / rel).write_text("x")
    # WORKSHOP_ENV points at a file inside the repo with an unusual name, tracked by git.
    active = root / "config" / "event-tokens.txt"
    subprocess.run(["git", "-C", str(root), "init", "-q"], check=True)
    subprocess.run(["git", "-C", str(root), "add", "-f", "config/event-tokens.txt"], check=True)
    env = {"WORKSHOP_ENV": str(active)}
    active.unlink()  # still in git's index; init writes the real one where WORKSHOP_ENV points
    r = cli("init", extra_env=env)
    assert r.returncode == 0, r.all
    r = cli("deploy", script=root / "workshop", extra_env=env)
    assert r.returncode == 0, r.all
    names = released_names(cli)
    assert "config/event-tokens.txt" not in names
    assert "bootstrap/worker/worker.env" not in names and "secrets/.env" not in names
    assert "hub.env.local" not in names
    assert "bootstrap/worker/worker.env.example" in names


@pytest.mark.parametrize("flavour", ["native", "gnu"])
def test_release_headers_carry_no_local_owner(cli, tmp_path, flavour):
    root = mini_repo(tmp_path)
    extra = {}
    if flavour == "gnu":
        # A stand-in for GNU tar: says it is GNU tar, records its arguments, maps GNU's owner flags
        # onto the local tar and runs it. It proves the CLI passes GNU's flags on Linux.
        shim_dir = tmp_path / "gnubin"
        shim_dir.mkdir()
        log = tmp_path / "tar-args.log"
        shim = shim_dir / "tar"
        shim.write_text(
            "#!/bin/bash\n"
            'if [ "$1" = --version ]; then echo "tar (GNU tar) 1.35"; exit 0; fi\n'
            f'echo "$*" >>"{log}"\n'
            "args=()\n"
            'for a in "$@"; do case $a in\n'
            '  --owner=root:0) args+=(--uid 0 --uname root) ;;\n'
            '  --group=root:0) args+=(--gid 0 --gname root) ;;\n'
            '  *) args+=("$a") ;;\n'
            "esac; done\n"
            'exec /usr/bin/tar "${args[@]}"\n'
        )
        shim.chmod(0o755)
        extra = {"PATH": f"{shim_dir}:{cli.env_path}"}
    cli("init")
    r = cli("deploy", script=root / "workshop", extra_env=extra)
    assert r.returncode == 0, r.all
    key = stacks(cli)["phonely-workshop"]["params"]["WorkerReleaseKey"]
    with tarfile.open(cli.state / "s3" / f"phonely-workshop-123456789012-us-west-2/{key}") as tar:
        members = tar.getmembers()
    assert members
    for m in members:
        assert (m.uid, m.gid, m.uname, m.gname) == (0, 0, "root", "root"), m.name
    if flavour == "gnu":
        logged = (tmp_path / "tar-args.log").read_text()
        assert "--owner=root:0" in logged and "--group=root:0" in logged
