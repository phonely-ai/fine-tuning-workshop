#!/usr/bin/env bash
# bootstrap/single.sh: one GPU machine runs the hub (JupyterHub), the workshop API and one GPU
# worker, all talking over localhost. For pilots, dry runs and small groups. Run as root.
#
# Usage: sudo bootstrap/single.sh [--no-systemd] [--public] [--release-dir DIR]
#
#   --no-systemd   containers without systemd: processes run under nohup and every
#                  attendee shares one OS user (SPAWNER=simple). Fine for a pilot, not for strangers.
#   --public       let JupyterHub listen on every interface (plain HTTP, no TLS). Only on a network
#                  you trust. Without it, everything listens on 127.0.0.1: reach it with an SSH tunnel.
#
# Ports: JupyterHub on HUB_PORT (default 8888, because vLLM uses 8000), API on 127.0.0.1:8090,
# vLLM on 127.0.0.1:8000.
# Settings come from the environment, as for bootstrap/hub/install.sh. Claude: CLAUDE_BACKEND
# defaults to bedrock when AWS credentials work on this machine, else to mock.
set -euo pipefail

say() { printf '%s [single] %s\n' "$(date -u +%H:%M:%S)" "$*"; }
die() { say "ERROR: $*"; exit 1; }

HERE=$(cd "$(dirname "$0")" && pwd)
RELEASE_DIR=$(cd "$HERE/.." && pwd)
NO_SYSTEMD=0
PUBLIC=0
while [ $# -gt 0 ]; do
  case $1 in
    --no-systemd) NO_SYSTEMD=1 ;;
    --public) PUBLIC=1 ;;
    --release-dir) RELEASE_DIR=$(cd "${2:?--release-dir needs a path}" && pwd); shift ;;
    -h | --help) sed -n '2,17p' "$0"; exit 0 ;;
    *) die "unknown argument: $1 (see --help)" ;;
  esac
  shift
done
[ "$(id -u)" -eq 0 ] || die "run as root (sudo $0 ...)"
[ -f "$RELEASE_DIR/bootstrap/hub/install.sh" ] || die "$RELEASE_DIR/bootstrap/hub/install.sh not found"
[ -f "$RELEASE_DIR/bootstrap/worker/install.sh" ] || die "$RELEASE_DIR/bootstrap/worker/install.sh not found"
command -v nvidia-smi >/dev/null 2>&1 || say "WARNING: nvidia-smi not found; the worker needs a GPU"

flag=()
[ "$NO_SYSTEMD" = 0 ] || flag=(--no-systemd)

export HUB_PORT=${HUB_PORT:-8888}
export API_HOST=127.0.0.1
export VLLM_HOST=127.0.0.1
if [ "$PUBLIC" = 1 ]; then
  export HUB_BIND_IP=0.0.0.0
  say "--public: JupyterHub listens on every interface over plain HTTP. Use only on a trusted network."
else
  export HUB_BIND_IP=127.0.0.1
fi
export API_PORT=${API_PORT:-8090}
if [ -z "${CLAUDE_BACKEND:-}" ]; then
  if command -v aws >/dev/null 2>&1 && aws sts get-caller-identity >/dev/null 2>&1; then
    CLAUDE_BACKEND=bedrock
  else
    CLAUDE_BACKEND=mock
    say "No working AWS credentials: Claude is MOCKED (set CLAUDE_BACKEND=bedrock and AWS credentials for the real one)"
  fi
fi
export CLAUDE_BACKEND

say "Step 1 of 2: hub and API (bootstrap/hub/install.sh ${flag[*]:-})"
bash "$RELEASE_DIR/bootstrap/hub/install.sh" --release-dir "$RELEASE_DIR" ${flag[@]+"${flag[@]}"}

env_value() { grep -m 1 "^$1=" /etc/workshop/hub.env | cut -d= -f2-; }
API_URL="http://127.0.0.1:$(env_value API_PORT)"
WORKER_TOKEN=$(env_value WORKER_TOKEN)
BASE_MODEL=$(env_value BASE_MODEL)
export API_URL WORKER_TOKEN BASE_MODEL
export WORKER_ID=${WORKER_ID:-single}
# VLLM_GPU_FRACTION, CHAT_TEMPLATE_KWARGS and the rest: the base model's defaults unless exported.

say "Step 2 of 2: GPU worker (bootstrap/worker/install.sh ${flag[*]:-}), API at $API_URL"
bash "$RELEASE_DIR/bootstrap/worker/install.sh" ${flag[@]+"${flag[@]}"}

if [ "$PUBLIC" = 1 ]; then
  ip=$(hostname -I 2>/dev/null | awk '{print $1}')
  url="http://${ip:-<this machine>}:$HUB_PORT"
  say "Done. JupyterHub: $url/ (in a container, use the public port mapped to $HUB_PORT)"
else
  url="http://127.0.0.1:$HUB_PORT"
  say "Done. Everything listens on 127.0.0.1 only. From your laptop, open an SSH tunnel:"
  say "  ssh -L $HUB_PORT:127.0.0.1:$HUB_PORT <user>@<this machine>     (add -p <port> for a non-standard SSH port)"
  say "then open $url/ in your browser."
fi
say "Leaderboard: $url/services/workshop/leaderboard"
say "Admin: log in as 00-host with ADMIN_TOKEN from /etc/workshop/hub.env as the password"
say "Check it end to end: set -a; . /etc/workshop/hub.env; set +a; /opt/workshop/hub-venv/bin/python -m workshop_hub.ops smoke"
