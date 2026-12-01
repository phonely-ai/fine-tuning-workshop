#!/usr/bin/env bash
# bootstrap/hub/install.sh: set up or update the hub machine (JupyterHub + workshop API).
# Ubuntu 24.04, run as root. Safe to run again: it updates what changed and restarts services.
#
# Usage: bootstrap/hub/install.sh [--no-systemd] [--content-only] [--deps-only] [--release-dir DIR] [--version NAME]
#
#   --no-systemd     containers without systemd (single-machine mode): start the API and
#                    JupyterHub with nohup and use SPAWNER=simple (one shared OS user).
#   --content-only   only install the content of the release and switch /opt/workshop/content/current.
#   --deps-only      container image build: install system packages, Node.js, the proxy and both
#                    virtual environments, then stop before the content and the services.
#   --release-dir    the unpacked release (default: the repo this script is in).
#   --version        name of this release (default: first line of RELEASE in the release, else a timestamp).
#
# Settings come from the environment. Any setting not in the environment keeps its value from
# /etc/workshop/hub.env, or gets its default. ADMIN_TOKEN and WORKER_TOKEN are generated if unset.
#
# What it installs:
#   /opt/workshop/node            Node.js (only if the system has no Node 22+)
#   /opt/workshop/chp             configurable-http-proxy
#   /opt/workshop/hub-venv        JupyterHub, systemdspawner, the workshop API (package extras api,hub)
#   /opt/workshop/user-venv       JupyterLab and what notebooks import (SDK, bankdesk, pandas, ...)
#   /opt/workshop/content/<version>/ and the symlink /opt/workshop/content/current
#   /opt/workshop/results/        the event's results from ./workshop prepare (never replaced here)
#   /etc/workshop/hub.env         settings for both services (mode 0600)
#   systemd units workshop-api and jupyterhub (or nohup processes with --no-systemd)
set -euo pipefail

NODE_VERSION=${NODE_VERSION:-22.12.0}
CHP_VERSION=5.4.0
JUPYTERHUB_VERSION=6.2.0
SYSTEMDSPAWNER_VERSION=1.0.2
JUPYTERLAB_VERSION=4.6.6

ROOT=/opt/workshop
HUB_VENV=$ROOT/hub-venv
USER_VENV=$ROOT/user-venv
CONTENT_ROOT=$ROOT/content
RESULTS_DIR=$ROOT/results   # the event's own results (./workshop prepare); they outlive content versions
ENV_DIR=/etc/workshop
ENV_FILE=$ENV_DIR/hub.env
STATE_DIR=/var/lib/workshop
LOG_DIR=/var/log/workshop
RUN_DIR=$STATE_DIR/run

say() { printf '%s [hub-install] %s\n' "$(date -u +%H:%M:%S)" "$*"; }
die() { say "ERROR: $*"; exit 1; }

NO_SYSTEMD=0
CONTENT_ONLY=0
DEPS_ONLY=0
RELEASE_DIR=$(cd "$(dirname "$0")/../.." && pwd)
VERSION=""
while [ $# -gt 0 ]; do
  case $1 in
    --no-systemd) NO_SYSTEMD=1 ;;
    --content-only) CONTENT_ONLY=1 ;;
    --deps-only) DEPS_ONLY=1 ;;
    --release-dir) RELEASE_DIR=$(cd "${2:?--release-dir needs a path}" && pwd); shift ;;
    --version) VERSION=${2:?--version needs a name}; shift ;;
    -h | --help) sed -n '2,27p' "$0"; exit 0 ;;
    *) die "unknown argument: $1 (see --help)" ;;
  esac
  shift
done

[ "$(id -u)" -eq 0 ] || die "run as root (sudo $0 ...)"
[ -f "$RELEASE_DIR/pyproject.toml" ] || die "$RELEASE_DIR is not a release (no pyproject.toml)"
if [ -z "$VERSION" ]; then
  if [ -f "$RELEASE_DIR/RELEASE" ]; then
    VERSION=$(head -n 1 "$RELEASE_DIR/RELEASE")
  else
    VERSION=$(date -u +%Y%m%dT%H%M%SZ)
  fi
fi
[[ $VERSION =~ ^[A-Za-z0-9._-]+$ ]] || die "bad version name: $VERSION"

# ---------------------------------------------------------------- content

install_content() {
  local src=$RELEASE_DIR/content dest=$CONTENT_ROOT/$VERSION tmp held="" prev=""
  [ -d "$src" ] || die "$src not found: the release has no content"
  say "Installing content $VERSION into $dest"
  mkdir -p "$CONTENT_ROOT"
  tmp=$(mktemp -d "$CONTENT_ROOT/.incoming.XXXXXX")
  cp -a "$src/." "$tmp/"
  find "$tmp" \( -name __pycache__ -o -name .ipynb_checkpoints \) -prune -exec rm -rf {} +
  # The notebook builder is for authors, not attendees.
  rm -f "$tmp/build_notebooks.py"
  # The release ships sample results from scripted models (laptop mode and tests). Once ./workshop prepare has
  # published this event's results, every new content version carries those instead.
  if [ -f "$RESULTS_DIR/baselines.json" ]; then
    say "Keeping this event's results ($RESULTS_DIR/baselines.json) in place of the release's baselines"
    mkdir -p "$tmp/data"
    cp "$RESULTS_DIR/baselines.json" "$tmp/data/baselines.json"
  fi
  # Notebooks held back until the organiser releases them (./workshop release-notebooks) wait in
  # <version>.held, outside content/current. If the version being replaced had already released
  # them, the new version publishes them at once too.
  if [ -d "$tmp/held" ]; then
    held=$(mktemp -d "$CONTENT_ROOT/.incoming-held.XXXXXX")
    cp -a "$tmp/held/." "$held/"
    rm -rf "$tmp/held"
    if [ -e "$CONTENT_ROOT/current" ]; then prev=$(readlink -f "$CONTENT_ROOT/current" || true); fi
    if [ -n "$prev" ] && [ -f "$prev.held/.released" ]; then
      say "The previous content had released its held-back notebooks: publishing them in $VERSION too"
      cp -a "$held/." "$tmp/"
      date -u +%Y-%m-%dT%H:%M:%SZ >"$held/.released"
    fi
    chown -R root:root "$held"
    chmod -R a+rX,go-w "$held"
  fi
  chown -R root:root "$tmp"
  chmod -R a+rX,go-w "$tmp"
  rm -rf "$dest" "$dest.held"
  mv "$tmp" "$dest"
  if [ -n "$held" ]; then mv "$held" "$dest.held"; fi
  # Switch the symlink atomically: people whose server starts right now see old or new, never none.
  ln -sfn "$VERSION" "$CONTENT_ROOT/.current.new"
  mv -T "$CONTENT_ROOT/.current.new" "$CONTENT_ROOT/current"
  say "content/current -> $VERSION"
}

if [ "$CONTENT_ONLY" = 1 ]; then
  install_content
  exit 0
fi

# ---------------------------------------------------------------- system packages

APT_PACKAGES=(python3 python3-venv build-essential curl ca-certificates xz-utils sqlite3 passwd)
if command -v apt-get >/dev/null 2>&1; then
  apt_missing=0
  for p in "${APT_PACKAGES[@]}"; do
    # shellcheck disable=SC2016  # ${Status} is a dpkg-query format field, not a shell variable
    dpkg-query -W -f='${Status}' "$p" 2>/dev/null | grep -q '^install ok installed$' || apt_missing=1
  done
  if [ "$apt_missing" = 1 ]; then
    say "Installing system packages (apt)"
    export DEBIAN_FRONTEND=noninteractive
    apt_get() { apt-get -o DPkg::Lock::Timeout=600 -q "$@"; }
    apt_get update
    apt_get install -y --no-install-recommends "${APT_PACKAGES[@]}"
  else
    say "System packages already installed"
  fi
fi

python3 -c 'import sys; sys.exit(0 if sys.version_info >= (3, 12) else 1)' ||
  die "Python 3.12 or newer is needed (found $(python3 --version 2>&1)). Use Ubuntu 24.04."

# ---------------------------------------------------------------- Node.js and the proxy

node_major() { "$1" --version 2>/dev/null | sed -E 's/^v([0-9]+).*/\1/'; }
NODE_BIN=""
if command -v node >/dev/null 2>&1 && [ "$(node_major node)" -ge 22 ] 2>/dev/null; then
  NODE_BIN=$(dirname "$(command -v node)")
  say "Using the system's Node.js $(node --version)"
elif [ -x "$ROOT/node/bin/node" ] && [ "$("$ROOT/node/bin/node" --version)" = "v$NODE_VERSION" ]; then
  NODE_BIN=$ROOT/node/bin
  say "Node.js v$NODE_VERSION already in $ROOT/node"
else
  case $(uname -m) in
    x86_64) arch=x64 ;;
    aarch64 | arm64) arch=arm64 ;;
    *) die "no Node.js build for $(uname -m)" ;;
  esac
  name=node-v$NODE_VERSION-linux-$arch
  say "Downloading Node.js v$NODE_VERSION ($arch) from nodejs.org"
  tmp=$(mktemp -d)
  curl -fsSL --retry 5 -o "$tmp/$name.tar.xz" "https://nodejs.org/dist/v$NODE_VERSION/$name.tar.xz"
  curl -fsSL --retry 5 -o "$tmp/SHASUMS256.txt" "https://nodejs.org/dist/v$NODE_VERSION/SHASUMS256.txt"
  (cd "$tmp" && grep " $name.tar.xz\$" SHASUMS256.txt | sha256sum -c -) || die "Node.js checksum mismatch"
  rm -rf "$ROOT/node"
  mkdir -p "$ROOT/node"
  tar -xJf "$tmp/$name.tar.xz" -C "$ROOT/node" --strip-components 1
  rm -rf "$tmp"
  NODE_BIN=$ROOT/node/bin
fi
export PATH=$NODE_BIN:$PATH

CHP=$ROOT/chp/node_modules/.bin/configurable-http-proxy
if [ -x "$CHP" ] && [ "$("$CHP" --version 2>/dev/null)" = "$CHP_VERSION" ]; then
  say "configurable-http-proxy $CHP_VERSION already installed"
else
  say "Installing configurable-http-proxy $CHP_VERSION into $ROOT/chp"
  mkdir -p "$ROOT/chp"
  npm install --prefix "$ROOT/chp" --no-audit --no-fund --loglevel=error "configurable-http-proxy@$CHP_VERSION"
fi

# ---------------------------------------------------------------- Python environments

# find, not chmod -R: on a container image chmod -R copies every file it touches into the
# writable layer even when nothing changes.
make_readable() { find "$@" \( -type d ! -perm -a=rx -o -type f ! -perm -a=r -o -type f -perm /a=x ! -perm -a=x \) -exec chmod a+rX {} +; }
make_venv() {
  [ -x "$1/bin/python" ] || { say "Creating $1"; python3 -m venv "$1"; }
  "$1/bin/python" -m pip install -q --upgrade pip
}

export PIP_DISABLE_PIP_VERSION_CHECK=1
# The environments' dependencies change only with pyproject.toml or the pinned versions above.
DEPS_SHA=$({ cat "$RELEASE_DIR/pyproject.toml"; printf '%s\n' "$JUPYTERHUB_VERSION $SYSTEMDSPAWNER_VERSION $JUPYTERLAB_VERSION"; } | sha256sum | cut -d' ' -f1)
deps_current() { [ -x "$1/bin/python" ] && [ "$(cat "$1/.workshop-deps.sha256" 2>/dev/null)" = "$DEPS_SHA" ]; }

say "Installing the hub environment ($HUB_VENV)"
if deps_current "$HUB_VENV"; then
  say "    dependencies already installed"
else
  make_venv "$HUB_VENV"
  "$HUB_VENV/bin/pip" install -q "${RELEASE_DIR}[api,hub]" \
    "jupyterhub==$JUPYTERHUB_VERSION" "jupyterhub-systemdspawner==$SYSTEMDSPAWNER_VERSION" "hatchling>=1.27"
  printf '%s\n' "$DEPS_SHA" >"$HUB_VENV/.workshop-deps.sha256"
fi
# The package version does not change between releases, so force our code in.
"$HUB_VENV/bin/pip" install -q --no-deps --force-reinstall --no-build-isolation "$RELEASE_DIR"

say "Installing the notebook environment ($USER_VENV)"
if deps_current "$USER_VENV"; then
  say "    dependencies already installed"
else
  make_venv "$USER_VENV"
  "$USER_VENV/bin/pip" install -q "$RELEASE_DIR" "jupyterlab==$JUPYTERLAB_VERSION" \
    "jupyterhub==$JUPYTERHUB_VERSION" ipykernel ipywidgets pandas matplotlib openai "hatchling>=1.27"
  printf '%s\n' "$DEPS_SHA" >"$USER_VENV/.workshop-deps.sha256"
fi
"$USER_VENV/bin/pip" install -q --no-deps --force-reinstall --no-build-isolation "$RELEASE_DIR"
# JupyterLab defaults for everyone: no "get Jupyter news?" prompt and no update checks.
mkdir -p "$USER_VENV/share/jupyter/lab/settings"
cat >"$USER_VENV/share/jupyter/lab/settings/overrides.json" <<'JSON'
{
  "@jupyterlab/apputils-extension:notification": {"checkForUpdates": false, "fetchNews": "false"}
}
JSON
make_readable "$USER_VENV"

if [ "$DEPS_ONLY" = 1 ]; then
  say "Dependencies installed (--deps-only)"
  exit 0
fi

install_content

# ---------------------------------------------------------------- settings

mkdir -p "$ENV_DIR" "$STATE_DIR" "$LOG_DIR" "$RUN_DIR"
chmod 0700 "$STATE_DIR" "$ENV_DIR"

# resolve KEY DEFAULT: the environment wins, then the existing hub.env, then DEFAULT.
resolve() {
  local key=$1 value
  value=${!key:-}
  if [ -z "$value" ] && [ -f "$ENV_FILE" ]; then
    value=$(grep -m 1 "^$key=" "$ENV_FILE" | cut -d= -f2- || true)
  fi
  value=${value:-$2}
  [[ $value =~ ^[A-Za-z0-9._:/@,+=-]*$ ]] ||
    die "$key has characters hub.env cannot hold: use letters, digits and ._:/@,+=-"
  printf '%s' "$value"
}
new_token() { python3 -c 'import secrets; print(secrets.token_urlsafe(32))'; }

spawner=$(resolve SPAWNER systemd)
if [ "$NO_SYSTEMD" = 1 ]; then spawner=simple; fi
region=$(resolve AWS_REGION "${AWS_DEFAULT_REGION:-us-west-2}")
api_port=$(resolve API_PORT 8090)
admin_token=$(resolve ADMIN_TOKEN "")
worker_token=$(resolve WORKER_TOKEN "")
tmp_env=$(mktemp "$ENV_DIR/.hub.env.XXXXXX")
chmod 0600 "$tmp_env"
cat >"$tmp_env" <<EOF
# Written by bootstrap/hub/install.sh; read by workshop-api and jupyterhub.
# Edit, then restart both: systemctl restart workshop-api jupyterhub
API_HOST=$(resolve API_HOST 0.0.0.0)
API_PORT=$api_port
DATA_DIR=$STATE_DIR
BASE_MODEL=$(resolve BASE_MODEL Qwen/Qwen3-4B-Instruct-2507)
ADMIN_TOKEN=${admin_token:-$(new_token)}
WORKER_TOKEN=${worker_token:-$(new_token)}
BEDROCK_MODEL_ID=$(resolve BEDROCK_MODEL_ID global.anthropic.claude-haiku-5-5)
AWS_REGION=$region
AWS_DEFAULT_REGION=$region
CLAUDE_BACKEND=$(resolve CLAUDE_BACKEND bedrock)
CLAUDE_THINKING=$(resolve CLAUDE_THINKING off)
CLAUDE_MAX_CONCURRENCY=$(resolve CLAUDE_MAX_CONCURRENCY 48)
JOB_TIMEOUT_S=$(resolve JOB_TIMEOUT_S 900)
SPAWNER=$spawner
HUB_PORT=$(resolve HUB_PORT 8000)
HUB_BIND_IP=$(resolve HUB_BIND_IP 0.0.0.0)
HUB_ADMIN_USERS=$(resolve HUB_ADMIN_USERS 00-host)
MAX_USERS=$(resolve MAX_USERS 300)
EVENT_CALLS=$(resolve EVENT_CALLS 50)
HUB_ACTIVE_SERVER_LIMIT=$(resolve HUB_ACTIVE_SERVER_LIMIT 300)
PRELOAD_ADAPTERS=$(resolve PRELOAD_ADAPTERS shared/live,shared/e10-r-s2,shared/e10-rh-s2)
MALLOC_ARENA_MAX=$(resolve MALLOC_ARENA_MAX 4)
WORKSHOP_API_URL=http://127.0.0.1:$api_port
WORKSHOP_CONTENT_DIR=$CONTENT_ROOT/current
WORKSHOP_RESULTS_DIR=$RESULTS_DIR
WORKSHOP_EVENT_ID=$(resolve WORKSHOP_EVENT_ID "event-$(python3 -c 'import secrets; print(secrets.token_hex(4))')")
USER_VENV=$USER_VENV
HUB_PROXY_CMD=$CHP
WORKSHOP_RELEASE=$VERSION
EOF
mv "$tmp_env" "$ENV_FILE"
say "Settings in $ENV_FILE (mode 0600)"

env_value() { grep -m 1 "^$1=" "$ENV_FILE" | cut -d= -f2-; }
API_PORT_V=$(env_value API_PORT)
HUB_PORT_V=$(env_value HUB_PORT)
HUB_CONFIG=$("$HUB_VENV/bin/python" -c \
  'import os, workshop_hub; print(os.path.join(os.path.dirname(workshop_hub.__file__), "jupyterhub_config.py"))')
[ -f "$HUB_CONFIG" ] || die "jupyterhub_config.py not found in the hub environment"
[ -x "$HUB_VENV/bin/workshop-api" ] || die "workshop-api is not installed in $HUB_VENV (is the API package in this release?)"
SERVICE_PATH=$NODE_BIN:$HUB_VENV/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin

# ---------------------------------------------------------------- services

if [ "$NO_SYSTEMD" = 0 ]; then
  say "Writing systemd units workshop-api and jupyterhub"
  cat >/etc/systemd/system/workshop-api.service <<EOF
[Unit]
Description=Workshop API (coordinator: queue, adapters, chat routing, leaderboard)
After=network-online.target
Wants=network-online.target

[Service]
EnvironmentFile=$ENV_FILE
ExecStart=$HUB_VENV/bin/workshop-api
WorkingDirectory=$STATE_DIR
Restart=always
RestartSec=3
LimitNOFILE=65536

[Install]
WantedBy=multi-user.target
EOF
  cat >/etc/systemd/system/jupyterhub.service <<EOF
[Unit]
Description=JupyterHub for the workshop
After=network-online.target workshop-api.service
Wants=network-online.target

[Service]
EnvironmentFile=$ENV_FILE
Environment=PATH=$SERVICE_PATH
ExecStart=$HUB_VENV/bin/jupyterhub -f $HUB_CONFIG
WorkingDirectory=$STATE_DIR
Restart=always
RestartSec=3
LimitNOFILE=65536

[Install]
WantedBy=multi-user.target
EOF
  systemctl daemon-reload
  systemctl enable workshop-api jupyterhub >/dev/null 2>&1
  say "Restarting workshop-api and jupyterhub (running JupyterLabs keep running)"
  systemctl restart workshop-api
  systemctl restart jupyterhub
else
  # stop_pid NAME: stop the process recorded in $RUN_DIR/NAME.pid, if any.
  stop_pid() {
    local f=$RUN_DIR/$1.pid pid
    [ -f "$f" ] || return 0
    pid=$(cat "$f")
    if kill -0 "$pid" 2>/dev/null; then
      say "Stopping $1 (pid $pid)"
      kill "$pid" || true
      for _ in 1 2 3 4 5 6 7 8 9 10; do kill -0 "$pid" 2>/dev/null || break; sleep 1; done
      kill -9 "$pid" 2>/dev/null || true
    fi
    rm -f "$f"
  }
  # start_bg NAME COMMAND...: start COMMAND with hub.env under nohup; log to $LOG_DIR/NAME.log.
  start_bg() {
    local name=$1
    shift
    (
      set -a
      # shellcheck source=/dev/null
      . "$ENV_FILE"
      set +a
      export PATH=$SERVICE_PATH
      cd "$STATE_DIR"
      nohup "$@" >>"$LOG_DIR/$name.log" 2>&1 &
      echo $! >"$RUN_DIR/$name.pid"
    )
    say "Started $name (pid $(cat "$RUN_DIR/$name.pid"), log $LOG_DIR/$name.log)"
  }
  stop_pid jupyterhub
  stop_pid workshop-api
  start_bg workshop-api "$HUB_VENV/bin/workshop-api"
  start_bg jupyterhub "$HUB_VENV/bin/jupyterhub" -f "$HUB_CONFIG"
fi

# ---------------------------------------------------------------- wait until both answer

wait_for() {
  local name=$1 url=$2
  for _ in $(seq 1 60); do
    if curl -fsS -o /dev/null --max-time 5 "$url"; then
      say "$name answers at $url"
      return 0
    fi
    sleep 3
  done
  die "$name does not answer at $url after 3 minutes (logs: journalctl -u $name, or $LOG_DIR/$name.log)"
}
wait_for workshop-api "http://127.0.0.1:$API_PORT_V/healthz"
wait_for jupyterhub "http://127.0.0.1:$HUB_PORT_V/hub/health"
say "Hub ready: release $VERSION, JupyterHub on port $HUB_PORT_V, API on port $API_PORT_V"
