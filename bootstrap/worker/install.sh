#!/bin/bash
# install.sh: turn a machine with an NVIDIA GPU and driver into a workshop GPU worker.
#
#   sudo bash bootstrap/worker/install.sh               # systemd: enable and (re)start both services
#   sudo bash bootstrap/worker/install.sh --no-start    # systemd: install and enable only (AMI baking)
#   bash bootstrap/worker/install.sh --no-systemd       # containers without systemd: start both with nohup
#   bash bootstrap/worker/install.sh --deps-only    # container image build: uv, venv and base model only; needs no GPU
#
# Other flags: --no-wait (do not wait for vLLM to answer /health), --restart (with --no-systemd:
# stop both running copies and start them again with the current /etc/workshop/worker.env;
# systemd mode always restarts), --skip-model (do not download the base model).
# Settings passed as environment variables (API_URL, WORKER_TOKEN, BASE_MODEL, VLLM_HOST,
# CHAT_TEMPLATE_KWARGS, MAX_CONCURRENT_JOBS, MIN_FREE_GPU_GB, ...) are written into
# /etc/workshop/worker.env first, so the file is the one source the services read. Settings
# left unset there take the base model's defaults (bootstrap/worker/model-defaults), so another
# base model needs only BASE_MODEL.
#
# Works on the AWS Deep Learning Base GPU AMI (Ubuntu 24.04) and on any Ubuntu 22.04/24.04 with
# an NVIDIA driver. Run it from the repo checkout; it installs from there. Idempotent: each step
# checks whether its work is already done, so a second run takes seconds, and a run that failed
# half way can simply be run again.
#
# What it does (one line of output per step):
#   1. checks (root, x86_64, nvidia-smi), directories under $WORKSHOP_ROOT (default /opt/workshop)
#   2. /etc/workshop/worker.env from worker.env.example if missing (random WORKER_TOKEN if empty)
#   3. uv (pinned release, checksum verified)
#   4. curl/gcc via apt if missing (Triton compiles small helpers at runtime)
#   5. venv with a uv-managed CPython 3.12 + requirements.txt (about 10 GB of wheels)
#   6. this repo's package (`workshop-worker`, `python -m workshop_worker.train`), no dependencies
#   7. the base model into HF_HOME=$WORKSHOP_ROOT/hf
#   8. launchers into $WORKSHOP_ROOT/bin; then systemd units, or nohup processes with pid and log
#      files in $WORKSHOP_ROOT/run and $WORKSHOP_ROOT/logs
# Contains no secrets. Settings live in /etc/workshop/worker.env.

set -Eeuo pipefail
umask 022

export PATH=/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin
export HOME="${HOME:-/root}"
export LANG=C.UTF-8 LC_ALL=C.UTF-8
export DEBIAN_FRONTEND=noninteractive
unset VIRTUAL_ENV CONDA_PREFIX PYTHONPATH PYTHONHOME

log() { printf '[install] %s\n' "$*"; }
die() {
    printf '[install] FAILED: %s\n' "$*" >&2
    exit 1
}
trap 'rc=$?; die "command exited with status $rc at line $LINENO: $BASH_COMMAND"' ERR

# retry <attempts> <seconds between attempts> <command...>
retry() {
    local attempts=$1 delay=$2 i
    shift 2
    for ((i = 1; i <= attempts; i++)); do
        if "$@"; then
            return 0
        fi
        if ((i < attempts)); then
            log "    attempt $i/$attempts failed; retrying in ${delay}s"
            sleep "$delay"
        fi
    done
    return 1
}

# On a container image, `chmod -R` and `chown -R` copy every file they touch into the writable
# layer (a 10 GB venv, an 8 GB model) even when nothing changes. These two touch only the files
# whose mode or owner is wrong.
make_readable() { find "$@" \( -type d ! -perm -a=rx -o -type f ! -perm -a=r -o -type f -perm /a=x ! -perm -a=x \) -exec chmod a+rX {} +; }
own_tree() {
    local owner=$1
    shift
    find "$@" \( ! -user "$owner" -o ! -group "$owner" \) -exec chown -h "$owner:$owner" {} +
}

SYSTEMD=1 START=1 WAIT=1 RESTART=0 MODEL=1 DEPS_ONLY=0
for arg in "$@"; do
    case $arg in
    --no-systemd) SYSTEMD=0 ;;
    --deps-only) DEPS_ONLY=1 SYSTEMD=0 START=0 ;;
    --no-start) START=0 ;;
    --no-wait) WAIT=0 ;;
    --restart) RESTART=1 ;;
    --skip-model) MODEL=0 ;;
    -h | --help)
        sed -n '2,13p' "$0"
        exit 0
        ;;
    *) die "unknown argument '$arg' (try --help)" ;;
    esac
done

[ "$(id -u)" -eq 0 ] || die "must run as root (try: sudo bash $0)"
[ "$(uname -m)" = x86_64 ] || die "only x86_64 is supported (this machine is $(uname -m))"

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO="$(cd "$HERE/../.." && pwd)"
for f in requirements.txt vllm-serve worker-agent model-defaults worker.env.example workshop-vllm.service workshop-worker.service; do
    [ -f "$HERE/$f" ] || die "missing $HERE/$f (is the repo checkout complete?)"
done
if [ "$DEPS_ONLY" = 0 ] && { [ ! -f "$REPO/pyproject.toml" ] || [ ! -d "$REPO/src/workshop_worker" ]; }; then
    die "$REPO is not the workshop repo"
fi

ROOT=${WORKSHOP_ROOT:-/opt/workshop}
UV_VERSION=${UV_VERSION:-0.11.32}
PYTHON_VERSION=3.12
BASE_MODEL_DEFAULT=Qwen/Qwen3-4B-Instruct-2507
UV_BIN=$ROOT/uv/uv
VENV=$ROOT/venv
HF_DIR=$ROOT/hf
REQ=$HERE/requirements.txt
ENV_DIR=/etc/workshop
ENV_FILE=$ENV_DIR/worker.env
VENV_MARKER=$VENV/.workshop-requirements.sha256
MODEL_MARKER=$HF_DIR/.workshop-model-complete

export UV_CACHE_DIR=$ROOT/uv-cache
export UV_PYTHON_INSTALL_DIR=$ROOT/python
export UV_PYTHON_BIN_DIR=$ROOT/python/bin
export UV_NO_CONFIG=1 UV_NO_PROGRESS=1 UV_HTTP_TIMEOUT=300
# The venv belongs to root; compile .pyc files now so imports are fast for user `workshop`.
export UV_COMPILE_BYTECODE=1

mkdir -p "$ROOT/run"
exec 9>"$ROOT/run/install.lock"
flock -w 7200 9 || die "another install.sh has held $ROOT/run/install.lock for 2 hours"

T0=$SECONDS
MODE=$([ "$SYSTEMD" = 1 ] && echo systemd || echo nohup)
log "start: repo $REPO, root $ROOT, mode $MODE"

# ---------------------------------------------------------------------------------------
# 1. checks and directories
# ---------------------------------------------------------------------------------------
OS=$(sed -n 's/^PRETTY_NAME=//p' /etc/os-release 2>/dev/null | tr -d '"' || true)
if [ "$DEPS_ONLY" = 1 ]; then
    log "1/8 machine: $OS; GPU check skipped (--deps-only)"
else
    command -v nvidia-smi >/dev/null 2>&1 || die "nvidia-smi not found: this machine has no NVIDIA driver"
    GPU=$(nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader 2>&1 | head -n1) ||
        die "nvidia-smi failed: $GPU"
    log "1/8 machine: $OS; GPU: $GPU"
fi
if [ "$SYSTEMD" = 1 ]; then
    if ! command -v systemctl >/dev/null 2>&1 || [ ! -d /run/systemd/system ]; then
        die "systemd is not running here (a container?): use --no-systemd"
    fi
    if ! id -u workshop >/dev/null 2>&1; then
        useradd --system --create-home --home-dir /home/workshop --shell /bin/bash --user-group workshop
        log "    created user 'workshop'"
    fi
    OWNER=workshop
else
    OWNER=$(id -un)
fi
install -d -m 0755 "$ROOT" "$ROOT/bin" "$ROOT/uv" "$ROOT/logs"
if [ "$DEPS_ONLY" = 0 ]; then
    install -d -m 0755 "$ENV_DIR"
fi
install -d -m 0755 -o "$OWNER" -g "$OWNER" "$HF_DIR" "$ROOT/adapters" "$ROOT/work"

# ---------------------------------------------------------------------------------------
# 2. worker.env
# ---------------------------------------------------------------------------------------
if [ "$DEPS_ONLY" = 1 ]; then
    BASE_MODEL=${BASE_MODEL:-$BASE_MODEL_DEFAULT}
    log "2/8 config: skipped (--deps-only)"
else
    if [ ! -f "$ENV_FILE" ]; then
        install -m 0640 "$HERE/worker.env.example" "$ENV_FILE"
        log "2/8 config: created $ENV_FILE from worker.env.example (edit API_URL)"
    else
        log "2/8 config: $ENV_FILE exists"
    fi
    # Settings passed in the environment win over the file. The CloudFormation user data and
    # bootstrap/single.sh pass API_URL, WORKER_TOKEN and the rest this way.
    set_env_value() {
        local key=$1 val=$2 tmp
        tmp=$(mktemp "$ENV_DIR/.worker.env.XXXXXX")
        grep -v -E "^$key=" "$ENV_FILE" >"$tmp" || true
        printf '%s=%s\n' "$key" "$val" >>"$tmp"
        mv -f "$tmp" "$ENV_FILE"
    }
    for key in API_URL WORKER_TOKEN BASE_MODEL WORKER_ID VLLM_GPU_FRACTION VLLM_PUBLIC_URL VLLM_URL VLLM_HOST VLLM_PORT \
        TRAINER ADAPTER_DIR CHAT_TEMPLATE_KWARGS MAX_CONCURRENT_JOBS MIN_FREE_GPU_GB TRAIN_MIN_FREE_GPU_GB \
        VLLM_TOOL_CALL_PARSER VLLM_EXTRA_ARGS VLLM_MAX_MODEL_LEN; do
        val=${!key:-}
        if [ -n "$val" ]; then
            set_env_value "$key" "$val"
            log "    $key taken from the environment"
        fi
    done
    if ! grep -Eq '^WORKER_TOKEN=.+' "$ENV_FILE"; then
        token=$(head -c 32 /dev/urandom | od -An -tx1 | tr -d ' \n')
        if grep -q '^WORKER_TOKEN=' "$ENV_FILE"; then
            sed -i "s/^WORKER_TOKEN=.*/WORKER_TOKEN=$token/" "$ENV_FILE"
        else
            printf 'WORKER_TOKEN=%s\n' "$token" >>"$ENV_FILE"
        fi
        log "    WORKER_TOKEN was empty: wrote a random one (it must match the API's for a real pool)"
    fi
    chown "root:$OWNER" "$ENV_FILE"
    chmod 0640 "$ENV_FILE"
    # Read KEY=VALUE lines without executing anything.
    env_value() {
        local line
        line=$(grep -E "^$1=" "$ENV_FILE" | tail -n1 || true)
        line=${line#*=}
        line=${line%\"}
        line=${line#\"}
        printf '%s' "$line"
    }
    BASE_MODEL=$(env_value BASE_MODEL)
    BASE_MODEL=${BASE_MODEL:-$BASE_MODEL_DEFAULT}
    defaults=$("$HERE/model-defaults" "$BASE_MODEL" | tr '\n' ' ')
    log "    defaults for $BASE_MODEL: ${defaults:-none} (worker.env wins)"
    API_URL=$(env_value API_URL)
    # The example's placeholder address counts as "not configured yet".
    api_configured() { [ -n "$API_URL" ] && [ "$API_URL" != "http://10.0.0.10:8090" ]; }
fi

# ---------------------------------------------------------------------------------------
# 3. uv
# ---------------------------------------------------------------------------------------
apt_install() {
    local waited=0
    while command -v fuser >/dev/null 2>&1 &&
        fuser /var/lib/dpkg/lock-frontend /var/lib/dpkg/lock /var/lib/apt/lists/lock >/dev/null 2>&1; do
        if ((waited % 30 == 0)); then
            log "    waiting for the apt lock (unattended-upgrades?) ${waited}s"
        fi
        if ((waited >= 1200)); then
            return 1
        fi
        sleep 5
        waited=$((waited + 5))
    done
    apt-get -o DPkg::Lock::Timeout=600 -qq update || return 1
    apt-get -o DPkg::Lock::Timeout=600 -qq -y install "$@" >/dev/null
}
if ! command -v curl >/dev/null 2>&1; then
    log "    curl missing: installing with apt"
    retry 3 30 apt_install curl ca-certificates || die "apt-get could not install curl"
fi

uv_version() { { "$UV_BIN" --version 2>/dev/null || true; } | awk '{print $2}'; }
install_uv() {
    local base="https://github.com/astral-sh/uv/releases/download/${UV_VERSION}"
    local name=uv-x86_64-unknown-linux-gnu tmp want got
    tmp=$(mktemp -d "$ROOT/uv/.download.XXXXXX")
    if ! curl -fsSL --retry 5 --retry-delay 5 --connect-timeout 20 -o "$tmp/$name.tar.gz" "$base/$name.tar.gz" ||
        ! curl -fsSL --retry 5 --retry-delay 5 --connect-timeout 20 -o "$tmp/$name.sha256" "$base/$name.tar.gz.sha256"; then
        rm -rf "$tmp"
        return 1
    fi
    want=$(awk '{print $1; exit}' "$tmp/$name.sha256")
    got=$(sha256sum "$tmp/$name.tar.gz" | awk '{print $1}')
    if [ -z "$want" ] || [ "$want" != "$got" ]; then
        log "    checksum mismatch for $name.tar.gz"
        rm -rf "$tmp"
        return 1
    fi
    tar -xzf "$tmp/$name.tar.gz" -C "$tmp" && install -m 0755 "$tmp/$name/uv" "$UV_BIN"
    local rc=$?
    rm -rf "$tmp"
    return $rc
}
if [ -x "$UV_BIN" ] && [ "$(uv_version)" = "$UV_VERSION" ]; then
    log "3/8 uv: $UV_VERSION present"
else
    log "3/8 uv: installing $UV_VERSION"
    retry 3 10 install_uv || die "could not install uv $UV_VERSION from github.com"
fi

# ---------------------------------------------------------------------------------------
# 4. C compiler
# ---------------------------------------------------------------------------------------
if command -v gcc >/dev/null 2>&1; then
    log "4/8 gcc: present"
else
    log "4/8 gcc: installing with apt"
    retry 3 30 apt_install gcc libc6-dev || die "apt-get could not install gcc"
fi

# ---------------------------------------------------------------------------------------
# 5. venv
# ---------------------------------------------------------------------------------------
REQ_SHA=$(sha256sum "$REQ" | awk '{print $1}')
if [ -f "$VENV_MARKER" ] && [ "$(cat "$VENV_MARKER")" = "$REQ_SHA" ] && [ -x "$VENV/bin/vllm" ]; then
    log "5/8 venv: $VENV matches requirements.txt"
else
    log "5/8 venv: building $VENV (about 10 GB of wheels; several minutes)"
    rm -rf "$VENV"
    retry 3 20 "$UV_BIN" venv --python "$PYTHON_VERSION" --managed-python "$VENV" ||
        die "uv could not create $VENV with CPython $PYTHON_VERSION"
    retry 3 30 "$UV_BIN" pip install --python "$VENV/bin/python" -r "$REQ" || die "uv pip install -r $REQ failed"
    retry 3 30 "$UV_BIN" pip install --python "$VENV/bin/python" "hatchling>=1.27" || die "could not install hatchling into $VENV"
    make_readable "$VENV" "$UV_PYTHON_INSTALL_DIR"
    timeout 900 "$VENV/bin/python" -c 'import torch, vllm, transformers, peft, trl, datasets, httpx' ||
        die "the new venv cannot import the stack"
    printf '%s\n' "$REQ_SHA" >"$VENV_MARKER"
fi
PY_INCLUDE=$("$VENV/bin/python" -c 'import sysconfig; print(sysconfig.get_paths()["include"])')
printf '#include <Python.h>\nint main(void) { return 0; }\n' | gcc -fsyntax-only -x c -I"$PY_INCLUDE" - ||
    die "gcc cannot compile against $PY_INCLUDE/Python.h (Triton would fail)"

# ---------------------------------------------------------------------------------------
# 6. our package
# ---------------------------------------------------------------------------------------
if [ "$DEPS_ONLY" = 1 ]; then
    log "6/8 package: skipped (--deps-only)"
else
    # hatchling is the build backend; installing it lets the package build without a package index.
    "$VENV/bin/python" -c 'import hatchling' 2>/dev/null ||
        retry 3 30 "$UV_BIN" pip install --python "$VENV/bin/python" --quiet "hatchling>=1.27" ||
        die "could not install hatchling into $VENV"
    "$UV_BIN" pip install --python "$VENV/bin/python" --no-deps --reinstall --no-build-isolation --quiet "$REPO" ||
        die "could not install the workshop package from $REPO"
    make_readable "$VENV"
    [ -x "$VENV/bin/workshop-worker" ] || die "workshop-worker is missing after installing $REPO"
    "$VENV/bin/python" -c 'import workshop_worker.agent, workshop_worker.train' || die "workshop_worker does not import"
    log "6/8 package: installed $REPO into $VENV ($("$VENV/bin/python" -c 'import torch; print("torch", torch.__version__, "cuda", torch.version.cuda)'))"
fi

# ---------------------------------------------------------------------------------------
# 7. base model
# ---------------------------------------------------------------------------------------
hf_model() {
    local offline=0
    [ "$1" = verify ] && offline=1
    HF_HOME=$HF_DIR HF_HUB_OFFLINE=$offline HF_HUB_DISABLE_TELEMETRY=1 HF_HUB_DISABLE_PROGRESS_BARS=1 \
        "$VENV/bin/python" - "$1" "$BASE_MODEL" <<'PY'
import json, os, sys
from huggingface_hub import snapshot_download
mode, repo = sys.argv[1], sys.argv[2]
try:
    path = snapshot_download(repo_id=repo, local_files_only=(mode == "verify"))
    index = os.path.join(path, "model.safetensors.index.json")
    shards = sorted(set(json.load(open(index))["weight_map"].values())) if os.path.isfile(index) else ["model.safetensors"]
    for rel in ["config.json", "tokenizer.json", *shards]:
        p = os.path.join(path, rel)
        if not os.path.isfile(p) or os.path.getsize(p) == 0:
            raise RuntimeError(f"missing or empty {rel} in {path}")
    print(path)
except Exception as e:
    print(f"{type(e).__name__}: {' '.join(str(e).split())[:300]}", file=sys.stderr)
    sys.exit(1)
PY
}
if [ "$MODEL" = 0 ]; then
    log "7/8 model: skipped (--skip-model)"
elif [ -f "$MODEL_MARKER" ] && [ "$(cat "$MODEL_MARKER")" = "$BASE_MODEL" ] && where=$(hf_model verify 2>&1); then
    log "7/8 model: $BASE_MODEL at $where"
else
    log "7/8 model: downloading $BASE_MODEL to $HF_DIR (1.5 to 8 GB)"
    rm -f "$MODEL_MARKER"
    model_download() { hf_model download >/dev/null; }
    retry 4 30 model_download || die "could not download $BASE_MODEL from huggingface.co"
    where=$(hf_model verify) || die "$BASE_MODEL downloaded but offline verification failed"
    printf '%s\n' "$BASE_MODEL" >"$MODEL_MARKER"
    log "    model ready at $where"
fi
own_tree "$OWNER" "$HF_DIR" "$ROOT/adapters" "$ROOT/work"

if [ "$DEPS_ONLY" = 1 ]; then
    log "8/8 launchers and services: skipped (--deps-only)"
    log "done in $((SECONDS - T0))s"
    exit 0
fi

# ---------------------------------------------------------------------------------------
# 8. launchers and services
# ---------------------------------------------------------------------------------------
install -m 0755 "$HERE/vllm-serve" "$HERE/worker-agent" "$HERE/model-defaults" "$ROOT/bin/"
VLLM_PORT=$(env_value VLLM_PORT)
VLLM_HOST=$(env_value VLLM_HOST)
case ${VLLM_HOST:-0.0.0.0} in 0.0.0.0 | :: | "") HEALTH_HOST=127.0.0.1 ;; *) HEALTH_HOST=$VLLM_HOST ;; esac
HEALTH_URL="http://$HEALTH_HOST:${VLLM_PORT:-8000}/health"

if [ "$SYSTEMD" = 1 ]; then
    for unit in workshop-vllm.service workshop-worker.service; do
        sed "s#/opt/workshop#$ROOT#g" "$HERE/$unit" >"/etc/systemd/system/$unit"
        chmod 0644 "/etc/systemd/system/$unit"
    done
    systemctl daemon-reload
    systemctl enable workshop-vllm.service workshop-worker.service >/dev/null
    if [ "$START" = 0 ]; then
        log "8/8 services: enabled workshop-vllm and workshop-worker (not started: --no-start)"
    else
        systemctl restart workshop-vllm.service
        if api_configured; then
            systemctl restart workshop-worker.service
            log "8/8 services: (re)started workshop-vllm and workshop-worker (journalctl -u workshop-worker -f)"
        else
            systemctl stop workshop-worker.service || true
            log "8/8 services: started workshop-vllm; workshop-worker NOT started: set API_URL in $ENV_FILE, then systemctl restart workshop-worker"
        fi
    fi
else
    # running_pid <name>: the pid of a running copy, or nothing.
    running_pid() {
        local pid
        if [ -f "$ROOT/run/$1.pid" ] && pid=$(cat "$ROOT/run/$1.pid") && kill -0 "$pid" 2>/dev/null; then
            printf '%s' "$pid"
        fi
    }
    # stop_bg <name>: SIGTERM its process group, SIGKILL after 30 s.
    stop_bg() {
        local pid
        pid=$(running_pid "$1")
        [ -n "$pid" ] || return 0
        log "    stopping $1 (pid $pid)"
        kill -TERM -- "-$pid" 2>/dev/null || kill -TERM "$pid" 2>/dev/null || true
        for _ in $(seq 30); do
            kill -0 "$pid" 2>/dev/null || break
            sleep 1
        done
        kill -KILL -- "-$pid" 2>/dev/null || true
        rm -f "$ROOT/run/$1.pid"
    }
    # start_bg <name> <command...>: run under nohup in its own session, pid in run/, log in logs/.
    start_bg() {
        local name=$1 logfile=$ROOT/logs/$1.log pid
        shift
        pid=$(running_pid "$name")
        if [ -n "$pid" ]; then
            log "    $name already running (pid $pid); --restart to restart it with the current $ENV_FILE"
            return 0
        fi
        # A clean environment, so the processes take their settings from $ENV_FILE as it is now
        # (install.sh has already copied any settings passed in its own environment into it).
        # 9>&- : the children must not hold the install lock, or the next install.sh would wait.
        env -i PATH="$PATH" HOME="$HOME" LANG=C.UTF-8 WORKER_ENV_FILE="$ENV_FILE" WORKSHOP_ROOT="$ROOT" \
            ${HF_TOKEN:+HF_TOKEN="$HF_TOKEN"} nohup setsid "$@" >>"$logfile" 2>&1 </dev/null 9>&- &
        echo $! >"$ROOT/run/$name.pid"
        log "    started $name (pid $!, log $logfile)"
    }
    if [ "$START" = 0 ]; then
        log "8/8 processes: not started (--no-start)"
    else
        log "8/8 processes (nohup):"
        if [ "$RESTART" = 1 ]; then
            stop_bg worker # first, so a running training releases the GPU before vLLM restarts
            stop_bg vllm
        fi
        start_bg vllm "$ROOT/bin/vllm-serve"
        if api_configured; then
            start_bg worker "$ROOT/bin/worker-agent"
        else
            log "    worker agent NOT started: API_URL in $ENV_FILE is empty or the example value"
        fi
    fi
fi

if [ "$START" = 1 ] && [ "$WAIT" = 1 ]; then
    log "    waiting for vLLM at $HEALTH_URL (first start takes a few minutes)"
    for ((i = 0; i < 180; i++)); do
        if curl -fsS -m 3 "$HEALTH_URL" >/dev/null 2>&1; then
            log "    vLLM is up after $((i * 5))s"
            break
        fi
        sleep 5
    done
    curl -fsS -m 3 "$HEALTH_URL" >/dev/null 2>&1 ||
        die "vLLM did not answer $HEALTH_URL within 15 minutes (see $([ "$SYSTEMD" = 1 ] && echo 'journalctl -u workshop-vllm' || echo "$ROOT/logs/vllm.log"))"
fi
log "done in $((SECONDS - T0))s"
