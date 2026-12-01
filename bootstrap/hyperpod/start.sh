#!/usr/bin/env bash
# bootstrap/hyperpod/start.sh: start the workshop pod on your cluster's GPU node with the code of this
# checkout, then connect the notebooks to it (connect.sh). Run it first thing, in Code Editor's terminal.
#
# Usage: bootstrap/hyperpod/start.sh NN-name
#
#   NN-name   your workshop username: table number and first name, for example 07-maria
#
# The pod installs this checkout's commit from GitHub, so both sides run the same code (git pull first:
# the commit must be on GitHub). Its first start takes 20 to 30 minutes; this script waits for it and
# prints progress. If the pod exists already, it is left alone and only connect.sh runs.
#
# Settings: POD (workshop), NAMESPACE (kubectl's current one), REPO_URL (this repo on GitHub), and
# connect.sh's (LOCAL_PORT, WAIT_S, WORKSHOP_STATE_DIR).
set -euo pipefail

say() { printf '%s [hyperpod] %s\n' "$(date -u +%H:%M:%S)" "$*"; }
die() { say "ERROR: $*" >&2; exit 1; }

HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
ROOT=$(cd "$HERE/../.." && pwd)
POD=${POD:-workshop}
REPO_URL=${REPO_URL:-https://github.com/phonely-ai/fine-tuning-workshop}

case ${1:-} in
  -h | --help) sed -n '2,15p' "$0"; exit 0 ;;
esac
[ $# -eq 1 ] || die "Usage: bootstrap/hyperpod/start.sh NN-name (your table number and first name, for example 07-maria)"
[[ $1 =~ ^[0-9]{2}-[a-z][a-z0-9]{1,15}$ ]] ||
  die "'$1' is not a workshop username. Use your table number, a dash and your first name in lowercase, for example 07-maria."
command -v kubectl >/dev/null 2>&1 || die "kubectl not found"
command -v git >/dev/null 2>&1 || die "git not found"

kc() { kubectl ${NAMESPACE:+-n "$NAMESPACE"} "$@"; }

if kc get pod "$POD" >/dev/null 2>&1; then
  say "The pod '$POD' exists already: not starting another (to start over: kubectl delete pod $POD)"
else
  ref=$(git -C "$ROOT" rev-parse HEAD)
  curl -fsIL -o /dev/null --max-time 30 "$REPO_URL/archive/$ref.tar.gz" ||
    die "GitHub does not have this checkout's commit $ref. Run git pull (and drop local commits), then this again."
  say "Starting the pod '$POD' with commit ${ref:0:12} on the GPU node"
  # The manifest's WORKSHOP_REF (main) becomes this commit.
  awk -v ref="$ref" '/name: WORKSHOP_REF/ { print; getline; sub(/value: .*/, "value: \"" ref "\"") } { print }' \
    "$HERE/workshop-pod.yaml" | kc apply -f -
fi

exec "$HERE/connect.sh" "$1"
