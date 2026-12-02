#!/usr/bin/env bash
# bootstrap/hyperpod/pod.sh: what the workshop pod runs once this repo is unpacked in it
# (bootstrap/hyperpod/workshop-pod.yaml). Run as root.
#
#   0. bootstrap/hyperpod/prefetch.sh: downloads the already-installed packages and the base model from our public
#      S3 bucket (no credentials), checked against bootstrap/image/payload.lock, so step 1 finds its work done.
#      The log prints the seconds spent on each ("payload: downloaded in N s", "verified", "unpacked", "model: ...").
#      If the bucket cannot be used the log says "the standard install follows" and step 1 installs everything
#      as before, just slower: that is not an error. Skipped when the packages are installed already (a pod
#      started from WORKSHOP_IMAGE) and by PAYLOAD_PREFETCH=off.
#   1. bootstrap/single.sh --no-systemd: the API, vLLM and one GPU worker, all on 127.0.0.1
#   2. the organisers' adapter archives (src/workshop_hub/event_adapters.sha256) from the GitHub release
#      at ADAPTERS_URL into /opt/workshop/adapters
#   3. workshop_hub.ops prepare: checks each archive against its sha256 and publishes it, trains the live
#      model, checks that every model the notebooks run answers, waits until the GPU holds the preloaded ones
#
# Settings: ADAPTERS_URL (default: this repo's release event-adapters-v1); PAYLOAD_PREFETCH (on, or off to
# skip step 0).
set -euo pipefail

say() { printf '%s [pod] %s\n' "$(date -u +%H:%M:%S)" "$*"; }
die() { say "ERROR: $*"; exit 1; }

HERE=$(cd "$(dirname "$0")" && pwd)
ROOT=$(cd "$HERE/../.." && pwd)
ADAPTERS_URL=${ADAPTERS_URL:-https://github.com/phonely-ai/fine-tuning-workshop/releases/download/event-adapters-v1}
SUMS=$ROOT/src/workshop_hub/event_adapters.sha256
DEST=/opt/workshop/adapters
[ -f "$SUMS" ] || die "$SUMS not found"
began=$(date +%s)

say "Step 0 of 3: prebuilt install from the public bucket (bootstrap/hyperpod/prefetch.sh; PAYLOAD_PREFETCH=${PAYLOAD_PREFETCH:-on})"
bash "$ROOT/bootstrap/hyperpod/prefetch.sh"

say "Step 1 of 3: single-machine mode (bootstrap/single.sh --no-systemd)"
bash "$ROOT/bootstrap/single.sh" --no-systemd

say "Step 2 of 3: the organisers' adapters from $ADAPTERS_URL"
mkdir -p "$DEST"
while read -r sum file; do
  file=${file#\*}
  [ -n "$file" ] || continue
  if [ -f "$DEST/$file" ] && [ "$(sha256sum "$DEST/$file" | cut -d' ' -f1)" = "$sum" ]; then
    say "    $file (already here)"
    continue
  fi
  if curl -fsSL --retry 5 --retry-delay 3 -o "$DEST/$file.part" "$ADAPTERS_URL/$file"; then
    mv "$DEST/$file.part" "$DEST/$file"
    say "    $file"
  else
    rm -f "$DEST/$file.part"
    say "    could not download $file (prepare refuses to go on without a required one)"
  fi
done <"$SUMS"

say "Step 3 of 3: prepare (checks and publishes the adapters, trains the live model, checks every model)"
set -a
# shellcheck disable=SC1091  # written by bootstrap/hub/install.sh
. /etc/workshop/hub.env
set +a
/opt/workshop/hub-venv/bin/python -m workshop_hub.ops prepare --adapters "$DEST"

say "Done in $((($(date +%s) - began) / 60)) minutes. Connect the notebooks: bootstrap/hyperpod/connect.sh NN-name"
