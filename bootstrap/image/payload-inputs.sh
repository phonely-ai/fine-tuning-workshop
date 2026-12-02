#!/usr/bin/env bash
# bootstrap/image/payload-inputs.sh: print one line, the sha256 of the files that decide what the prebuilt
# install ("payload", bootstrap/image/payload.lock) contains and whether the installers accept it as done.
# No arguments; run it from anywhere, it reads the checkout it lives in.
#
# The files: the Dockerfile that builds the payload's image, both installers (their "already installed"
# conditions and pinned versions), the worker's requirements.txt, pyproject.toml (the hub environments'
# dependencies) and the list of the organisers' adapter archives. When one of them changes, the payload
# no longer matches this checkout: publish it again (RUNBOOK.md, "HyperPod mode") and put the printed
# line into payload.lock as PAYLOAD_INPUTS_SHA256. prefetch.sh compares this output with the lock before
# it downloads anything; bootstrap/image/publish-payload.sh prints it with the other lock lines.
set -euo pipefail

ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
FILES=(
  bootstrap/image/Dockerfile
  bootstrap/worker/install.sh
  bootstrap/worker/requirements.txt
  bootstrap/hub/install.sh
  pyproject.toml
  src/workshop_hub/event_adapters.sha256
)

sha256_of() {
  if command -v sha256sum >/dev/null 2>&1; then sha256sum | cut -d' ' -f1; else shasum -a 256 | cut -d' ' -f1; fi
}

cd "$ROOT"
for f in "${FILES[@]}"; do
  [ -f "$f" ] || { echo "payload-inputs: $f not found" >&2; exit 1; }
  printf '%s  %s\n' "$(sha256_of <"$f")" "$f"
done | sha256_of
