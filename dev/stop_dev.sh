#!/usr/bin/env bash
# Stop the processes started by ./dev/run_dev.sh (only those, by their recorded PIDs).
set -euo pipefail

STATE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/.state"

for name in worker api mock_llm; do
  pidfile="$STATE/$name.pid"
  [[ -f "$pidfile" ]] || continue
  pid="$(cat "$pidfile")"
  if kill -0 "$pid" 2>/dev/null; then
    kill "$pid"
    for _ in $(seq 1 20); do
      kill -0 "$pid" 2>/dev/null || break
      sleep 0.25
    done
    if kill -0 "$pid" 2>/dev/null; then kill -9 "$pid" 2>/dev/null || true; fi
    echo "stopped $name (pid $pid)"
  fi
  rm -f "$pidfile"
done
echo "Dev mode is stopped. Data stays in dev/.state/data (delete that folder for a clean start)."
