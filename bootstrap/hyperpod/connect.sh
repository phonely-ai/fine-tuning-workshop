#!/usr/bin/env bash
# bootstrap/hyperpod/connect.sh: connect this checkout's notebooks to the workshop pod
# (bootstrap/hyperpod/workshop-pod.yaml). Run it where the notebooks run and kubectl reaches the
# cluster, for example a SageMaker Studio space.
#
# Usage: bootstrap/hyperpod/connect.sh [NN-name]
#
#   NN-name   your workshop username: table number and first name (default 01-attendee)
#
# What it does (safe to run again; run it again whenever notebooks cannot reach the API):
#   1. creates .venv in this checkout (Python 3.12, with uv) holding what the notebooks import, and
#      installs the coding agents (agents.sh: Claude Code and Codex; INSTALL_AGENTS=none skips them)
#   2. waits until the pod is ready (its first start installs everything and prepares the models:
#      about 12 minutes on the event GPU; bootstrap/hyperpod/start.sh starts it)
#   3. forwards http://127.0.0.1:8090 to the API in the pod (kubectl port-forward, kept running)
#   4. gets your workshop token from the API and saves it to ~/.workshop/token
#
# Settings: POD (workshop), NAMESPACE (kubectl's current one), LOCAL_PORT (8090, the SDK's
# default), WAIT_S (2700: how long to wait for the pod), WORKSHOP_STATE_DIR (~/.workshop).
set -euo pipefail

say() { printf '%s [hyperpod] %s\n' "$(date -u +%H:%M:%S)" "$*"; }
die() { say "ERROR: $*" >&2; exit 1; }

HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
ROOT=$(cd "$HERE/../.." && pwd)
POD=${POD:-workshop}
LOCAL_PORT=${LOCAL_PORT:-8090}
WAIT_S=${WAIT_S:-2700}
STATE=${WORKSHOP_STATE_DIR:-$HOME/.workshop}
API_URL="http://127.0.0.1:$LOCAL_PORT"
USERNAME=01-attendee
KERNEL=fine-tuning-workshop

while [ $# -gt 0 ]; do
  case $1 in
    -h | --help) sed -n '2,19p' "$0"; exit 0 ;;
    -*) die "unknown argument: $1 (see --help)" ;;
    *) USERNAME=$1 ;;
  esac
  shift
done
[[ $USERNAME =~ ^[0-9]{2}-[a-z][a-z0-9]{1,15}$ ]] ||
  die "'$USERNAME' is not a workshop username. Use your table number, a dash and your first name in lowercase, for example 07-maria."
command -v kubectl >/dev/null 2>&1 || die "kubectl not found"
command -v curl >/dev/null 2>&1 || die "curl not found"

kc() { kubectl ${NAMESPACE:+-n "$NAMESPACE"} "$@"; }
api_answers() { curl -fsS -o /dev/null --max-time 3 "$API_URL/healthz" 2>/dev/null; }

# ---------------------------------------------------------------- 1. the notebook environment

# First, while the pod installs: it needs only this checkout.
say "Step 1 of 4: the notebook environment ($ROOT/.venv)"
kc get pod "$POD" >/dev/null 2>&1 ||
  die "No pod '$POD' here. Start it first: bootstrap/hyperpod/start.sh $USERNAME"
if ! command -v uv >/dev/null 2>&1; then
  say "    uv missing: installing it with pip"
  python3 -m pip install -q uv || die "Could not install uv. Install it (https://docs.astral.sh/uv/) and run this again."
fi
# pip may put uv outside PATH (~/.local/bin); the module works either way.
run_uv() { if command -v uv >/dev/null 2>&1; then uv "$@"; else python3 -m uv "$@"; fi; }
PY=$ROOT/.venv/bin/python
[ -x "$PY" ] || run_uv venv "$ROOT/.venv" --python 3.12
run_uv pip install --python "$PY" -q -e "$ROOT" pandas matplotlib ipywidgets ipykernel
"$PY" -c 'import workshop, bankdesk' || die "The workshop packages do not import from $ROOT/.venv"
# A named kernel: Code Editor's kernel picker lists it under "Jupyter Kernel..." whichever folder is open
# (its Python list shows a .venv only when the checkout is the open folder, and recommends conda).
"$PY" -m ipykernel install --user --name "$KERNEL" --display-name "$KERNEL (.venv)" >/dev/null
# Coding agents for whoever wants help. Never fatal: the workshop does not need one.
"$HERE/agents.sh" || true

# ---------------------------------------------------------------- 2. the pod

# A pod whose prebuilt install replaced the NVIDIA toolkit's /etc/ld.so.cache (pods from commits before
# prefetch.sh ran ldconfig): torch sees no GPU, vLLM exits seconds after it starts ("Failed to infer device
# type") and the installer waits 15 minutes for it before the pod fails. rescue_vllm rebuilds the cache and
# starts vLLM again as bootstrap/worker/install.sh does; the waiting installer then goes on. Exit 0 only
# when it restarted vLLM; it does nothing unless vLLM has exited with that error.
rescue_vllm() {
  # shellcheck disable=SC2016  # expanded by the shell in the pod
  kc exec "$POD" -- bash -c '
    pidf=/opt/workshop/run/vllm.pid log=/opt/workshop/logs/vllm.log
    [ -f "$pidf" ] && ! kill -0 "$(cat "$pidf")" 2>/dev/null || exit 1
    tail -n 40 "$log" | grep -q "Failed to infer device type" || exit 1
    ldconfig || exit 1
    echo "--- started again by connect.sh at $(date -u +%T), after ldconfig" >>"$log"
    cd /
    env -i PATH=/opt/workshop/venv/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin \
      HOME=/root LANG=C.UTF-8 WORKER_ENV_FILE=/etc/workshop/worker.env WORKSHOP_ROOT=/opt/workshop \
      nohup setsid /opt/workshop/bin/vllm-serve >>"$log" 2>&1 </dev/null &
    echo $! >"$pidf"' >/dev/null 2>&1
}

# The same failure once the installer has given up: the pod is Failed, its container is gone and only a new
# pod helps. replace_failed_pod returns when this is not that failure, or when nobody agrees to replace it;
# otherwise it deletes the pod and starts a new one from this checkout (start.sh, which ends in this script).
# The installer stopped before the adapters and the results existed, so the pod holds nothing to lose. It
# offers only when this checkout is a newer commit than the pod's: the same commit would fail the same way.
replace_failed_pod() {
  local logs pod_ref here answer
  logs=$(kc logs "$POD" 2>/dev/null || true)
  grep -q 'payload: unpacked' <<<"$logs" && grep -q 'vLLM did not answer' <<<"$logs" || return 0
  pod_ref=$(kc get pod "$POD" -o jsonpath='{.spec.containers[0].env[?(@.name=="WORKSHOP_REF")].value}' 2>/dev/null || true)
  here=$(git -C "$ROOT" rev-parse HEAD 2>/dev/null || true)
  say "The pod failed: vLLM never answered after the prebuilt install, most likely because torch saw no GPU (a stale"
  say "/etc/ld.so.cache, fixed in newer commits). Its install stopped before the adapters and results, so it holds nothing to lose."
  if [ -z "$here" ] || [ "$pod_ref" = "$here" ]; then
    say "It ran this checkout's commit already, so a new pod would fail the same way. Tell an organiser."
    return 0
  fi
  if [ ! -t 0 ]; then
    say "To start a new pod from this checkout: kubectl delete pod $POD; bootstrap/hyperpod/start.sh $USERNAME"
    return 0
  fi
  read -r -p "Replace it with a new pod from this checkout (about 15 minutes)? [y/N] " answer || answer=
  case $answer in
    y | Y | yes | YES) ;;
    *) return 0 ;;
  esac
  say "    deleting the pod '$POD' and starting a new one"
  kc delete pod "$POD" --wait=true >/dev/null
  exec "$HERE/start.sh" "$USERNAME"
}

say "Step 2 of 4: the pod '$POD' (its first start takes about 12 minutes on the event GPU)"
waited=0
rescues=0
while :; do
  phase=$(kc get pod "$POD" -o jsonpath='{.status.phase}' 2>/dev/null) ||
    die "No pod '$POD' here. Start it first: bootstrap/hyperpod/start.sh $USERNAME"
  ready=$(kc get pod "$POD" -o jsonpath='{.status.conditions[?(@.type=="Ready")].status}' 2>/dev/null || true)
  [ "$ready" = True ] && break
  case $phase in
    Failed | Succeeded)
      [ "$phase" = Failed ] && replace_failed_pod
      die "The pod stopped ($phase). Read why: kubectl logs $POD. Then: kubectl delete pod $POD; bootstrap/hyperpod/start.sh $USERNAME" ;;
  esac
  [ "$waited" -lt "$WAIT_S" ] ||
    die "The pod is not ready after $WAIT_S s (phase $phase). See: kubectl describe pod $POD; kubectl logs $POD"
  if [ "$phase" = Running ] && [ "$rescues" -lt 2 ] && [ $((waited % 30)) -eq 0 ] && rescue_vllm; then
    rescues=$((rescues + 1))
    say "    vLLM had exited because torch saw no GPU (a stale /etc/ld.so.cache): rebuilt it and started vLLM again ($rescues of 2)"
  fi
  if [ $((waited % 60)) -eq 0 ]; then
    last=$(kc logs "$POD" --tail=1 2>/dev/null | cut -c1-160 || true)
    say "    waiting (${waited}s, phase $phase)${last:+: $last}"
  fi
  sleep 10
  waited=$((waited + 10))
done
say "    ready"

# ---------------------------------------------------------------- 3. the port-forward

say "Step 3 of 4: $API_URL -> the API in the pod"
mkdir -p "$STATE"
chmod 700 "$STATE"
PID_FILE=$STATE/port-forward.pid
if api_answers; then
  say "    already forwarded"
else
  if [ -f "$PID_FILE" ]; then
    old=$(cat "$PID_FILE")
    children=$(pgrep -P "$old" 2>/dev/null || true)
    # shellcheck disable=SC2086  # $children is a list of pids
    kill "$old" $children 2>/dev/null || true
    rm -f "$PID_FILE"
  fi
  # kubectl port-forward exits when its connection drops, so start it again until this loop is killed.
  nohup bash -c 'while :; do "$@"; sleep 2; done' forward \
    kubectl ${NAMESPACE:+-n "$NAMESPACE"} port-forward "pod/$POD" "$LOCAL_PORT:8090" \
    >"$STATE/port-forward.out" 2>&1 </dev/null &
  echo $! >"$PID_FILE"
  for _ in $(seq 1 20); do
    api_answers && break
    sleep 1
  done
  api_answers || die "The API does not answer at $API_URL (see $STATE/port-forward.out). Is something else using port $LOCAL_PORT?"
  say "    forwarding (pid $(cat "$PID_FILE"), output in $STATE/port-forward.out)"
fi

# ---------------------------------------------------------------- 4. the token

say "Step 4 of 4: the workshop token for $USERNAME"
admin_token=$(kc exec "$POD" -- sh -c "grep -m 1 '^ADMIN_TOKEN=' /etc/workshop/hub.env | cut -d= -f2-") ||
  die "Could not read the admin token from the pod (kubectl exec $POD)"
[ -n "$admin_token" ] || die "The pod has no ADMIN_TOKEN in /etc/workshop/hub.env (did its install finish?)"
body=$(mktemp)
trap 'rm -f "$body"' EXIT
code=$(curl -sS -o "$body" -w '%{http_code}' --max-time 20 -X POST "$API_URL/admin/users" \
  -H "Authorization: Bearer $admin_token" -H 'Content-Type: application/json' \
  -d "{\"username\": \"$USERNAME\"}") || die "The API did not answer at $API_URL/admin/users"
[ "$code" = 200 ] || die "The API refused $USERNAME (HTTP $code): $(head -c 300 "$body")"
(
  umask 077
  "$PY" -c 'import json, sys; print(json.load(open(sys.argv[1]))["token"])' "$body" >"$STATE/token"
)
WORKSHOP_API_URL=$API_URL WORKSHOP_TOKEN=$(cat "$STATE/token") \
  "$PY" -c 'import workshop as ws; me = ws.me(); print("    you are", me["user"], "at table", me["table"])' ||
  die "The token was saved to $STATE/token but the API does not accept it"

say "Done. Open $ROOT/content/notebooks/00_start_here.ipynb (File > Open File), then"
say "Select Kernel > Jupyter Kernel... > $KERNEL (.venv) (press the refresh arrow if it is not listed)"
if [ "$LOCAL_PORT" != 8090 ] || [ "$STATE" != "$HOME/.workshop" ]; then
  say "Not the defaults the notebooks look for: start them with WORKSHOP_API_URL=$API_URL and WORKSHOP_TOKEN set to the contents of $STATE/token"
else
  say "Check the GPU side: $PY -c \"import workshop as ws; print(ws.status()['workers'])\""
fi
