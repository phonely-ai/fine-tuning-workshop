#!/usr/bin/env bash
# Dev mode: the workshop API (Claude mocked), a mock vLLM and one worker on this machine.
# No GPU, no AWS. Stop everything with ./dev/stop_dev.sh.
#
# Environment knobs: DEV_API_PORT (8090), DEV_LLM_PORT (8001), DEV_USER (01-dev),
# DEV_WORKER (auto|real|fake), MOCK_LLM_LATENCY_MS (20), CLAUDE_MOCK_LATENCY_S (0.2).
# PIDs, logs and data live in dev/.state/.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
STATE="$ROOT/dev/.state"
PY="${PY:-$ROOT/.venv/bin/python}"
API_PORT="${DEV_API_PORT:-8090}"
LLM_PORT="${DEV_LLM_PORT:-8001}"
DEV_USER="${DEV_USER:-01-dev}"
DEV_WORKER="${DEV_WORKER:-auto}"
BASE_MODEL="${BASE_MODEL:-Qwen/Qwen3-4B-Instruct-2507}"
API_URL="http://127.0.0.1:${API_PORT}"

mkdir -p "$STATE/logs" "$STATE/data" "$STATE/adapters" "$STATE/work"

for name in api mock_llm worker; do
  if [[ -f "$STATE/$name.pid" ]] && kill -0 "$(cat "$STATE/$name.pid")" 2>/dev/null; then
    echo "Dev mode is already running ($name, pid $(cat "$STATE/$name.pid")). Run ./dev/stop_dev.sh first." >&2
    exit 1
  fi
done

# Tokens survive restarts so open notebooks keep working.
if [[ ! -f "$STATE/secrets.env" ]]; then
  (
    umask 077
    {
      echo "WORKER_TOKEN=dev-worker-$("$PY" -c 'import secrets; print(secrets.token_urlsafe(16))')"
      echo "ADMIN_TOKEN=dev-admin-$("$PY" -c 'import secrets; print(secrets.token_urlsafe(16))')"
    } >"$STATE/secrets.env"
  )
fi
# shellcheck disable=SC1091
source "$STATE/secrets.env"
export WORKER_TOKEN ADMIN_TOKEN BASE_MODEL

start() {
  local name="$1"
  shift
  nohup "$@" >"$STATE/logs/$name.log" 2>&1 &
  echo $! >"$STATE/$name.pid"
}

start mock_llm "$PY" "$ROOT/dev/mock_llm.py" --port "$LLM_PORT" --api-key "$WORKER_TOKEN" \
  --base-model "$BASE_MODEL" --latency-ms "${MOCK_LLM_LATENCY_MS:-20}"

API_HOST=127.0.0.1 API_PORT="$API_PORT" DATA_DIR="$STATE/data" CLAUDE_BACKEND=mock \
  CLAUDE_MOCK_LATENCY_S="${CLAUDE_MOCK_LATENCY_S:-0.2}" \
  start api "$PY" -m workshop_api.main

# Wait (at most 20 s) for the API to answer.
for _ in $(seq 1 40); do
  if curl -fsS "$API_URL/healthz" >/dev/null 2>&1; then break; fi
  sleep 0.5
done
if ! curl -fsS "$API_URL/healthz" >/dev/null 2>&1; then
  echo "The API did not start; see $STATE/logs/api.log" >&2
  exit 1
fi

if [[ "$DEV_WORKER" == "auto" ]]; then
  if [[ -f "$ROOT/src/workshop_worker/agent.py" ]]; then DEV_WORKER=real; else DEV_WORKER=fake; fi
fi
if [[ "$DEV_WORKER" == "real" ]]; then
  API_URL="$API_URL" VLLM_URL="http://127.0.0.1:$LLM_PORT" VLLM_PUBLIC_URL="http://127.0.0.1:$LLM_PORT" \
    WORKER_ID=dev-worker-1 ADAPTER_DIR="$STATE/adapters" WORK_DIR="$STATE/work" TRAINER=mock \
    CLAIM_REQUIRES_VLLM=1 \
    start worker "$PY" -c 'from workshop_worker.agent import main; main()'
else
  start worker "$PY" "$ROOT/dev/fake_worker.py" --api "$API_URL" --token "$WORKER_TOKEN" \
    --vllm "http://127.0.0.1:$LLM_PORT" --id dev-worker-1 --adapter-dir "$STATE/adapters"
fi

TOKEN="$(curl -fsS -X POST "$API_URL/admin/users" \
  -H "Authorization: Bearer $ADMIN_TOKEN" -H 'Content-Type: application/json' \
  -d "{\"username\": \"$DEV_USER\"}" | "$PY" -c 'import json, sys; print(json.load(sys.stdin)["token"])')"
TABLE="$((10#${DEV_USER%%-*}))"

cat >"$STATE/env.sh" <<EOF
export WORKSHOP_API_URL=$API_URL
export WORKSHOP_TOKEN=$TOKEN
export WORKSHOP_USER=$DEV_USER
export WORKSHOP_TABLE=$TABLE
export WORKSHOP_CONTENT_DIR=$ROOT/content
EOF
chmod 600 "$STATE/env.sh"

echo "Dev mode is up ($DEV_WORKER worker)."
echo "  API          $API_URL      (leaderboard: $API_URL/leaderboard)"
echo "  admin page   $API_URL/admin   (log in with ADMIN_TOKEN from dev/.state/secrets.env)"
echo "  mock vLLM    http://127.0.0.1:$LLM_PORT"
echo "  logs         dev/.state/logs/"
echo
echo "For a JupyterLab or Python session, run:  source dev/.state/env.sh"
echo "(it sets WORKSHOP_API_URL, WORKSHOP_TOKEN and WORKSHOP_CONTENT_DIR for $DEV_USER)"
