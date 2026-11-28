"""bootstrap/hub/install.sh's content step, run for real (its install_content function) in a temporary
folder: a content refresh or hub reinstall keeps the event's own results in place of the shipped file."""

from __future__ import annotations

import json
import re
import subprocess
from pathlib import Path

INSTALL = Path(__file__).resolve().parents[2] / "bootstrap" / "hub" / "install.sh"

# Stand-ins for what needs root or GNU coreutils; everything else is the script's own code.
HARNESS = r"""
set -euo pipefail
say() { printf '%s\n' "$*"; }
die() { say "ERROR: $*"; exit 1; }
chown() { :; }
mv() { if [ "$1" = -T ]; then shift; rm -f "$2"; command mv "$1" "$2"; else command mv "$@"; fi; }
CONTENT_ROOT=$1/content
RESULTS_DIR=$1/results
RELEASE_DIR=$2
VERSION=$3
"""


def install_content(root: Path, release: Path, version: str) -> str:
    text = INSTALL.read_text()
    func = re.search(r"^install_content\(\) \{\n.*?^\}\n", text, re.DOTALL | re.MULTILINE)
    assert func, "install_content not found in install.sh"
    root.mkdir(parents=True, exist_ok=True)
    script = root.parent / "harness.sh"
    script.write_text(HARNESS + func.group(0) + "install_content\n")
    out = subprocess.run(["bash", str(script), str(root), str(release), version],
                         capture_output=True, text=True, check=True)
    return out.stdout


def release_with(path: Path, baselines: dict) -> Path:
    (path / "content" / "data").mkdir(parents=True)
    (path / "content" / "notebooks").mkdir()
    (path / "content" / "notebooks" / "00.ipynb").write_text("{}")
    (path / "content" / "data" / "baselines.json").write_text(json.dumps(baselines))
    return path


def test_a_content_refresh_keeps_the_events_results(tmp_path):
    root = tmp_path / "opt"
    shipped = {"backend": "scripted models (laptop mode and tests)", "models": {"x": {}}}
    out = install_content(root, release_with(tmp_path / "r1", shipped), "v1")
    current = root / "content" / "current" / "data" / "baselines.json"
    assert json.loads(current.read_text()) == shipped  # before prepare: the shipped file
    assert "Keeping" not in out

    # prepare publishes the event's results; the next content version (or a reinstall) carries them.
    real = {"backend": "real models", "event": "ev1", "models": {"y": {}}}
    (root / "results").mkdir()
    (root / "results" / "baselines.json").write_text(json.dumps(real))
    out = install_content(root, release_with(tmp_path / "r2", shipped), "v2")
    assert "Keeping this event's results" in out
    assert json.loads(current.read_text()) == real
    assert (root / "content" / "current").resolve().name == "v2"
    assert json.loads((root / "results" / "baselines.json").read_text()) == real  # never replaced
