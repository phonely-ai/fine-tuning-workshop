"""CloudFormation templates lint clean; the user-data scripts inside them pass shellcheck."""

import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest
from cfnlint.decode import cfn_yaml

REPO = Path(__file__).resolve().parents[2]
BIN = Path(sys.executable).parent
TEMPLATES = [REPO / "infra" / "base.yaml", REPO / "infra" / "workshop.yaml"]
SCRIPTS = [REPO / "workshop", REPO / "bootstrap" / "single.sh", REPO / "bootstrap" / "hub" / "install.sh"]


def tool(name):
    path = BIN / name
    if path.exists():
        return str(path)
    found = shutil.which(name)
    if not found:
        pytest.skip(f"{name} not installed")
    return found


@pytest.mark.parametrize("template", TEMPLATES, ids=lambda p: p.name)
def test_cfn_lint(template):
    r = subprocess.run([tool("cfn-lint"), str(template)], check=False, capture_output=True, text=True)
    assert r.returncode == 0, r.stdout + r.stderr


@pytest.mark.parametrize("script", SCRIPTS, ids=lambda p: p.name)
def test_shellcheck(script):
    r = subprocess.run([tool("shellcheck"), str(script)], check=False, capture_output=True, text=True)
    assert r.returncode == 0, r.stdout + r.stderr


def user_data_scripts():
    """(name, script) for each UserData in workshop.yaml, with ${...} replaced by dummy values."""
    template = cfn_yaml.load(str(REPO / "infra" / "workshop.yaml"))
    resources = template["Resources"]
    hub = resources["HubInstance"]["Properties"]["UserData"]["Fn::Base64"]["Fn::Sub"]
    worker = resources["WorkerLaunchTemplate"]["Properties"]["LaunchTemplateData"]["UserData"]["Fn::Base64"]["Fn::Sub"]
    worker = worker[0]
    out = []
    for name, text in (("hub", hub), ("worker", worker)):
        out.append((name, re.sub(r"\$\{[A-Za-z0-9:.]+\}", "X0", str(text))))
    return out


@pytest.mark.parametrize("name,script", user_data_scripts(), ids=lambda v: v if isinstance(v, str) and len(v) < 10 else "")
def test_user_data_is_valid_bash(name, script, tmp_path):
    # Shell variables must be written $name, not ${name}, or Fn::Sub would try to resolve them.
    path = tmp_path / f"{name}-user-data.sh"
    path.write_text(script)
    r = subprocess.run(["bash", "-n", str(path)], check=False, capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    r = subprocess.run([tool("shellcheck"), "-s", "bash", str(path)], check=False, capture_output=True, text=True)
    assert r.returncode == 0, r.stdout


def test_template_essentials():
    t = cfn_yaml.load(str(REPO / "infra" / "workshop.yaml"))
    p, r = t["Parameters"], t["Resources"]
    assert p["AdminToken"]["NoEcho"] and p["WorkerToken"]["NoEcho"]
    assert p["HubInstanceType"]["Default"] == "m7i.8xlarge"
    assert p["WorkerInstanceType"]["Default"] == "g7.4xlarge"
    assert p["WorkerCount"]["MinValue"] == 0 and p["WorkerCount"]["MaxValue"] == 200
    # The group's ceiling, the parameter's and the CLI's are one number (a larger WorkerCount would fail the update).
    assert r["WorkerGroup"]["Properties"]["MaxSize"] == "200"
    assert "MAX_WORKERS=200" in (REPO / "workshop").read_text()
    hub_ingress = r["HubSecurityGroup"]["Properties"]["SecurityGroupIngress"]
    assert [(i["FromPort"], "SourcePrefixListId" in i) for i in hub_ingress] == [(8000, True)]
    assert r["HubApiFromWorkers"]["Properties"]["FromPort"] == 8090
    assert r["WorkerVllmFromHub"]["Properties"]["FromPort"] == 8000
    assert "SecurityGroupIngress" not in r["WorkerSecurityGroup"]["Properties"]
    for res in r.values():  # no SSH anywhere
        for rule in res.get("Properties", {}).get("SecurityGroupIngress", []) or []:
            assert rule["FromPort"] != 22
    assert r["HubInstance"]["Properties"]["MetadataOptions"]["HttpTokens"] == "required"
    assert r["WorkerLaunchTemplate"]["Properties"]["LaunchTemplateData"]["MetadataOptions"]["HttpTokens"] == "required"
    assert r["HubInstance"]["CreationPolicy"]["ResourceSignal"]["Count"] == 1
    assert set(t["Outputs"]) >= {"HubUrl", "LeaderboardUrl", "AdminUrl", "BucketName"}
