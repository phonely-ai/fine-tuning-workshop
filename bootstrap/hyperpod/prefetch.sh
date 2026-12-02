#!/usr/bin/env bash
# bootstrap/hyperpod/prefetch.sh: what bootstrap/hyperpod/pod.sh runs first. It puts the already-installed
# packages and the base model from our public S3 bucket onto the pod, so the installers that follow
# (bootstrap/single.sh) find their work done and skip it. No AWS credentials, no aws CLI.
#
#   payload  bootstrap/image/payload.lock pins a prebuilt install in the bucket: payload/<tag>/manifest.txt and the
#            gzip tar parts it lists (the image's layers above the base image). The parts are downloaded (s5cmd, or
#            curl without it), checked, unpacked over / in manifest order (tar -xzf <part> -C / --numeric-owner)
#            and deleted. Nothing is unpacked before manifest.txt has hashed to PAYLOAD_MANIFEST_SHA256 and every
#            part to its line in manifest.txt.
#   model    the base model from the bucket's hf/ prefix into /opt/workshop/hf, with the snapshot links rebuilt
#            (fast-pull.sh does that). It is built beside the final place and moved in when complete, so the installer
#            never sees half a model; it does not need the payload (it needs s5cmd).
#   Both transfers run at the same time. The log gets one line each: "payload: downloaded in N s", "payload:
#   verified in N s", "payload: unpacked in N s", "model: N GB in N s".
#
# Skipped (nothing downloaded) when the installers' own "already installed" conditions hold: the worker environment
# (bootstrap/worker/install.sh: its requirements marker and vllm) and both hub environments (bootstrap/hub/install.sh:
# their dependency markers) for the payload; the model's marker and files for the model. A pod started from
# WORKSHOP_IMAGE skips both.
#
# Never worse than the standard install. When the payload cannot be used, one line says why and that the standard
# install follows; nothing is unpacked and the exit status is 0: bucket answers 403 or 404 (public access is
# switched off), bucket unreachable (checked in at most 10 s), a download fails, a hash does not match, too little
# free disk (compressed + unpacked size of the payload, plus the model), payload.lock stale or unfilled. A model
# that cannot be fetched is left to the installer (Hugging Face). A tar failure after the hashes matched is the
# one error: the pod stops (exit 1) rather than install on a half-unpacked tree.
#
# Settings: PAYLOAD_PREFETCH=off turns this whole step off (default on; set it in workshop-pod.yaml).
# For tests: PAYLOAD_ROOT (unpack root, default /), PREFETCH_PROBE_S (the 10 s above), PREFETCH_MAX_S (1200: longest
# a transfer may take before the standard install takes over).
set -euo pipefail

HERE=$(cd "$(dirname "$0")" && pwd)
REPO=$(cd "$HERE/../.." && pwd)
LOCK=$REPO/bootstrap/image/payload.lock

# fast-pull.sh holds the one copy of the s5cmd install (pinned, sha256-checked) and of the model copy with its
# snapshot links; sourcing it defines its functions and runs nothing.
# shellcheck source=/dev/null
. "$REPO/bootstrap/image/fast-pull.sh"

say() { printf '%s [prefetch] %s\n' "$(date -u +%H:%M:%S)" "$*"; }
die() { say "ERROR: $*" >&2; exit 1; }

PAYLOAD_PREFETCH=${PAYLOAD_PREFETCH:-on}
PAYLOAD_ROOT=${PAYLOAD_ROOT:-/}
PROBE_S=${PREFETCH_PROBE_S:-10}
MAX_S=${PREFETCH_MAX_S:-1200}
R=${PAYLOAD_ROOT%/}
WORKSHOP=$R/opt/workshop
HF=$WORKSHOP/hf
BASE_MODEL=${BASE_MODEL:-Qwen/Qwen3-4B-Instruct-2507}
MODEL_NAME=models--${BASE_MODEL//\//--}
PREFETCH_DIR=$WORKSHOP/.prefetch
PAYLOAD_BUCKET="" PAYLOAD_REGION="" PAYLOAD_TAG="" PAYLOAD_MANIFEST_SHA256=""
PAYLOAD_COMPRESSED_BYTES="" PAYLOAD_EXTRACTED_BYTES="" PAYLOAD_INPUTS_SHA256=""
PART_NAMES=() PART_SUMS=() MANIFEST_PROBLEM=""
said_fallback=0
need_payload=1
need_model=1

hash_stdin() {
  if command -v sha256sum >/dev/null 2>&1; then sha256sum | cut -d' ' -f1; else shasum -a 256 | cut -d' ' -f1; fi
}

# fallback <cause>: the one line for "the payload cannot be used" (at most once per run).
fallback() {
  [ "$said_fallback" = 0 ] || return 0
  said_fallback=1
  say "prefetch: $1; nothing unpacked, the standard install follows (slower, not an error)"
}

cleanup() {
  rm -rf "${tmp:-}" "$PREFETCH_DIR" "$HF/.prefetch"
}

# payload_installed: the installers' own "already installed" conditions for the worker environment
# (bootstrap/worker/install.sh VENV_MARKER and vllm) and for both hub environments (bootstrap/hub/install.sh deps_current).
payload_installed() {
  local want deps v
  [ -x "$WORKSHOP/venv/bin/vllm" ] || return 1
  want=$(hash_stdin <"$REPO/bootstrap/worker/requirements.txt")
  [ "$(cat "$WORKSHOP/venv/.workshop-requirements.sha256" 2>/dev/null)" = "$want" ] || return 1
  hub_version() { sed -n "s/^$1=//p" "$REPO/bootstrap/hub/install.sh" | head -n 1; }
  deps=$({ cat "$REPO/pyproject.toml"; printf '%s\n' "$(hub_version JUPYTERHUB_VERSION) $(hub_version SYSTEMDSPAWNER_VERSION) $(hub_version JUPYTERLAB_VERSION)"; } | hash_stdin)
  for v in hub-venv user-venv; do
    [ -x "$WORKSHOP/$v/bin/python" ] || return 1
    [ "$(cat "$WORKSHOP/$v/.workshop-deps.sha256" 2>/dev/null)" = "$deps" ] || return 1
  done
}

# model_accepted: the installer's check for a finished model (bootstrap/worker/install.sh: MODEL_MARKER equals BASE_MODEL
# and hf_model verify: refs/main, config.json, tokenizer.json and every shard present and not empty).
model_accepted() {
  [ "$(cat "$HF/.workshop-model-complete" 2>/dev/null)" = "$BASE_MODEL" ] || return 1
  python3 - "$HF/hub/$MODEL_NAME" 2>/dev/null <<'PY'
import json, os, sys
d = sys.argv[1]
snap = os.path.join(d, "snapshots", open(os.path.join(d, "refs", "main")).read().strip())
index = os.path.join(snap, "model.safetensors.index.json")
shards = sorted(set(json.load(open(index))["weight_map"].values())) if os.path.isfile(index) else ["model.safetensors"]
for rel in ["config.json", "tokenizer.json", *shards]:
    p = os.path.join(snap, rel)
    if not os.path.isfile(p) or os.path.getsize(p) == 0:
        sys.exit(1)
PY
}

# read_lock: the keys of payload.lock into the PAYLOAD_* variables (no sourcing: only the known keys, as text).
read_lock() {
  local k v
  while IFS='=' read -r k v || [ -n "$k" ]; do
    case $k in
      PAYLOAD_BUCKET | PAYLOAD_REGION | PAYLOAD_TAG | PAYLOAD_MANIFEST_SHA256 | PAYLOAD_COMPRESSED_BYTES | PAYLOAD_EXTRACTED_BYTES | PAYLOAD_INPUTS_SHA256)
        printf -v "$k" '%s' "$v"
        ;;
    esac
  done <"$LOCK"
}

# lock_problem: print what is wrong with the lock's values, nothing when they are usable.
lock_problem() {
  [[ $PAYLOAD_BUCKET =~ ^[a-z0-9][a-z0-9.-]{1,61}[a-z0-9]$ ]] || { echo "payload.lock has no usable PAYLOAD_BUCKET"; return; }
  [[ $PAYLOAD_REGION =~ ^[a-z0-9-]+$ ]] || { echo "payload.lock has no usable PAYLOAD_REGION"; return; }
  [[ $PAYLOAD_TAG =~ ^[A-Za-z0-9._-]+$ ]] || { echo "payload.lock has no usable PAYLOAD_TAG"; return; }
  [[ $PAYLOAD_MANIFEST_SHA256 =~ ^[0-9a-f]{64}$ ]] ||
    { echo "payload.lock pins no published payload yet (PAYLOAD_MANIFEST_SHA256 is '$PAYLOAD_MANIFEST_SHA256')"; return; }
  [[ $PAYLOAD_COMPRESSED_BYTES =~ ^[0-9]+$ && $PAYLOAD_EXTRACTED_BYTES =~ ^[0-9]+$ ]] ||
    { echo "payload.lock has no payload sizes"; return; }
  [[ $PAYLOAD_INPUTS_SHA256 =~ ^[0-9a-f]{64}$ ]] || { echo "payload.lock has no usable PAYLOAD_INPUTS_SHA256"; return; }
}

# probe <url> <body file> <result file>: one request with the short limit; the result file gets "<curl exit> <http code>".
probe() {
  local rc=0 code
  code=$(curl -sS -o "$2" -w '%{http_code}' --connect-timeout "$PROBE_S" --max-time "$PROBE_S" "$1" 2>/dev/null) || rc=$?
  printf '%s %s\n' "$rc" "$code" >"$3"
}

# probe_cause <result file> <what>: print why the probe failed, nothing when the object answered 200.
probe_cause() {
  local rc code
  read -r rc code <"$1" || { rc=1; code=000; }
  case $rc in
    0)
      case $code in
        200) return 0 ;;
        403 | 404) echo "the bucket answered HTTP $code for $2 (public access is switched off, or the payload is not published)" ;;
        *) echo "the bucket answered HTTP $code for $2" ;;
      esac
      ;;
    6) echo "DNS lookup of the bucket failed" ;;
    7) echo "cannot connect to the bucket" ;;
    28) echo "the bucket did not answer within $PROBE_S s" ;;
    *) echo "cannot reach the bucket (curl exit $rc)" ;;
  esac
}

# parse_manifest <file>: PART_NAMES and PART_SUMS from manifest.txt. Anything but "<64 hex><two spaces><NN-name>.tar.gz"
# lines fails, with the problem in MANIFEST_PROBLEM (not printed: this must run in the shell that keeps the arrays).
parse_manifest() {
  local line n=0 re='^([0-9a-f]{64})  ([0-9]{2}-[a-z0-9][a-z0-9._-]*\.tar\.gz)$'
  PART_NAMES=() PART_SUMS=()
  while IFS= read -r line || [ -n "$line" ]; do
    n=$((n + 1))
    if [[ $line =~ $re ]]; then
      case " ${PART_NAMES[*]:-} " in
        *" ${BASH_REMATCH[2]} "*) MANIFEST_PROBLEM="manifest.txt lists ${BASH_REMATCH[2]} twice"; return 1 ;;
      esac
      PART_SUMS+=("${BASH_REMATCH[1]}")
      PART_NAMES+=("${BASH_REMATCH[2]}")
    else
      MANIFEST_PROBLEM="manifest.txt line $n is not '<sha256>  <part name>'"
      return 1
    fi
  done <"$1"
  [ "${#PART_NAMES[@]}" -gt 0 ] || { MANIFEST_PROBLEM="manifest.txt lists no parts"; return 1; }
}

# payload_chain: download, verify and unpack the parts (the manifest has been checked already). Exit 0 done; 10 the
# payload cannot be used (the line is printed, nothing unpacked); 20 tar failed (the pod must stop).
payload_chain() {
  local dl=$PREFETCH_DIR/payload base i n t0 pid rc bad=""
  local -a pids=() ldargs=()
  mkdir -p "$dl"
  base=s3://$PAYLOAD_BUCKET/payload/$PAYLOAD_TAG
  t0=$SECONDS
  for n in "${PART_NAMES[@]}"; do
    if [ -n "$S5CMD" ]; then
      AWS_REGION=$PAYLOAD_REGION AWS_DEFAULT_REGION=$PAYLOAD_REGION "$S5CMD" --no-sign-request --numworkers 256 cp --concurrency 32 --part-size 64 \
        "$base/$n" "$dl/" >"$dl/$n.log" 2>&1 &
    else
      curl -fsS --retry 3 --retry-delay 2 --connect-timeout 10 --max-time "$MAX_S" -o "$dl/$n" \
        "https://$PAYLOAD_BUCKET.s3.$PAYLOAD_REGION.amazonaws.com/payload/$PAYLOAD_TAG/$n" >"$dl/$n.log" 2>&1 &
    fi
    pids+=($!)
  done
  i=0
  for pid in "${pids[@]}"; do
    rc=0
    wait "$pid" || rc=$?
    n=${PART_NAMES[$i]}
    if [ "$rc" != 0 ] || [ ! -s "$dl/$n" ]; then
      bad="downloading $n failed (exit $rc: $(tail -n 1 "$dl/$n.log" 2>/dev/null | cut -c1-160))"
      [ -n "$S5CMD" ] || bad="$bad; s5cmd is not available either"
    fi
    i=$((i + 1))
  done
  if [ -n "$bad" ]; then fallback "$bad"; return 10; fi
  say "payload: downloaded in $((SECONDS - t0)) s"

  # Every part against manifest.txt (itself checked against the lock), before anything is unpacked.
  t0=$SECONDS
  pids=()
  for i in "${!PART_NAMES[@]}"; do
    (
      got=$(sha256_of "$dl/${PART_NAMES[$i]}")
      [ "$got" = "${PART_SUMS[$i]}" ]
    ) &
    pids+=($!)
  done
  i=0
  for pid in "${pids[@]}"; do
    wait "$pid" || bad="part ${PART_NAMES[$i]} does not match its sha256 in manifest.txt"
    i=$((i + 1))
  done
  if [ -n "$bad" ]; then fallback "$bad"; return 10; fi
  say "payload: verified in $((SECONDS - t0)) s"

  t0=$SECONDS
  : >"$tmp/unpack.started"
  for n in "${PART_NAMES[@]}"; do
    rc=0
    # The pod's linker cache stays the pod's own: it finds the GPU driver libraries the container runtime injected, and
    # the image's copy (built without them) would hide them. Members are written without a leading ./ ; the other
    # spellings are excluded too.
    tar -xzf "$dl/$n" -C "${PAYLOAD_ROOT:-/}" --numeric-owner \
      --exclude=etc/ld.so.cache --exclude=./etc/ld.so.cache --exclude=/etc/ld.so.cache 2>"$dl/tar.log" || rc=$?
    if [ "$rc" != 0 ]; then
      say "ERROR: tar failed on $n (exit $rc: $(tail -n 1 "$dl/tar.log" | cut -c1-160)); stopping here: the tree is half unpacked and the installers must not run on it"
      return 20
    fi
    rm -f "$dl/$n"
  done
  # Refresh the pod's linker cache for the libraries the payload added (in the unpack root, so a test root leaves the host alone).
  if command -v ldconfig >/dev/null 2>&1; then
    [ -z "$R" ] || ldargs=(-r "$R")
    ldconfig "${ldargs[@]}" || say "payload: WARNING: ldconfig failed; continuing without refreshing the linker cache"
  fi
  say "payload: unpacked in $((SECONDS - t0)) s"
}

# model_chain: the model into a staging directory in HF_HOME, moved into place only when complete. A failure removes the
# staging directory and leaves the installer to download from Hugging Face.
model_chain() {
  local t0=$SECONDS stage=$HF/.prefetch final=$HF/hub/$MODEL_NAME kb
  rm -rf "$stage"
  mkdir -p "$stage/hub"
  # fast-pull.sh's model_part reads these (its own settings, here the bucket of payload.lock, anonymous, into the stage).
  # shellcheck disable=SC2034
  BUCKET=$PAYLOAD_BUCKET REGION=$PAYLOAD_REGION PUBLIC=1 MODEL_DIR=$stage/hub/$MODEL_NAME
  if ! (model_part) >"$tmp/model.out" 2>&1; then
    say "model: could not fetch it ($(tail -n 1 "$tmp/model.out" | cut -c1-160)); the installer downloads it from Hugging Face"
    rm -rf "$stage"
    return 0
  fi
  if ! { mkdir -p "$HF/hub" && rm -rf "$final" && mv "$stage/hub/$MODEL_NAME" "$final" &&
    printf '%s\n' "$BASE_MODEL" >"$HF/.workshop-model-complete"; }; then
    say "model: could not move it into place; the installer downloads it from Hugging Face"
    rm -rf "$final" "$stage" "$HF/.workshop-model-complete"
    return 0
  fi
  rm -rf "$stage"
  kb=$(du -sk "$final/blobs" | cut -f1)
  say "model: $(awk -v kb="$kb" 'BEGIN { printf "%.1f", kb * 1024 / 1e9 }') GB in $((SECONDS - t0)) s"
}

main() {
  local lock_bad ours need rc prc=0 ppid mpid payload_bad model_bad inputs avail

  case $PAYLOAD_PREFETCH in
    off | OFF | 0 | no | false)
      say "prefetch: switched off (PAYLOAD_PREFETCH=$PAYLOAD_PREFETCH); nothing is downloaded and the standard install follows"
      return 0
      ;;
    on | ON | 1 | yes | true) ;;
    *) say "prefetch: PAYLOAD_PREFETCH=$PAYLOAD_PREFETCH is not on or off; using on" ;;
  esac

  if payload_installed; then
    need_payload=0
    say "payload: the packages are installed already; nothing to download"
  fi
  if [ "$BASE_MODEL" != Qwen/Qwen3-4B-Instruct-2507 ]; then
    need_model=0
    say "model: BASE_MODEL=$BASE_MODEL is not the one in the bucket; the installer downloads it"
  elif model_accepted; then
    need_model=0
    say "model: $BASE_MODEL is here already; nothing to download"
  fi
  [ "$need_payload" = 1 ] || [ "$need_model" = 1 ] || return 0

  [ -f "$LOCK" ] || { fallback "bootstrap/image/payload.lock not found"; return 0; }
  read_lock
  lock_bad=$(lock_problem)
  if [ -n "$lock_bad" ]; then fallback "$lock_bad"; return 0; fi

  tmp=$(mktemp -d)
  trap cleanup EXIT
  trap 'exit 143' TERM INT
  mkdir -p "$PREFETCH_DIR" "$HF"

  if [ "$need_payload" = 1 ]; then
    inputs=$(bash "$REPO/bootstrap/image/payload-inputs.sh" 2>/dev/null || true)
    if [ "$inputs" != "$PAYLOAD_INPUTS_SHA256" ]; then
      fallback "payload.lock is stale for this checkout (the installers or requirements changed since the payload was published)"
      need_payload=0
    fi
  fi
  if [ "$need_payload" = 1 ]; then
    need=$((PAYLOAD_COMPRESSED_BYTES + PAYLOAD_EXTRACTED_BYTES))
    [ "$need_model" = 0 ] || need=$((need + MODEL_BYTES))
    avail=$(free_bytes "$PREFETCH_DIR")
    if [ "$avail" -lt "$need" ]; then
      fallback "not enough free disk: the payload and the model need about $((need / 1000000000)) GB, $((avail / 1000000000)) GB are free"
      need_payload=0
      need_model=0
    fi
  fi
  [ "$need_payload" = 1 ] || [ "$need_model" = 1 ] || return 0

  # Reachability first, both objects at once, each in at most PROBE_S seconds.
  ours=https://$PAYLOAD_BUCKET.s3.$PAYLOAD_REGION.amazonaws.com
  [ "$need_payload" = 0 ] || probe "$ours/payload/$PAYLOAD_TAG/manifest.txt" "$tmp/manifest.txt" "$tmp/payload.probe" &
  [ "$need_model" = 0 ] || probe "$ours/hf/hub/$MODEL_NAME/refs/main" "$tmp/refs-main" "$tmp/model.probe" &
  wait
  if [ "$need_payload" = 1 ]; then
    payload_bad=$(probe_cause "$tmp/payload.probe" "payload/$PAYLOAD_TAG/manifest.txt")
    if [ -n "$payload_bad" ]; then
      fallback "$payload_bad"
      need_payload=0
    fi
  fi
  if [ "$need_model" = 1 ]; then
    model_bad=$(probe_cause "$tmp/model.probe" "the model")
    if [ -n "$model_bad" ]; then
      # The same outage as the payload's: that line says it already.
      [ "$said_fallback" = 1 ] || say "model: $model_bad; the installer downloads it from Hugging Face"
      need_model=0
    fi
  fi
  if [ "$need_payload" = 1 ]; then
    if [ "$(sha256_of "$tmp/manifest.txt")" != "$PAYLOAD_MANIFEST_SHA256" ]; then
      fallback "manifest.txt does not match PAYLOAD_MANIFEST_SHA256 in payload.lock"
      need_payload=0
    elif ! parse_manifest "$tmp/manifest.txt"; then
      fallback "$MANIFEST_PROBLEM"
      need_payload=0
    fi
  fi
  [ "$need_payload" = 1 ] || [ "$need_model" = 1 ] || return 0

  # s5cmd: one copy, fetched and sha256-pinned by fast-pull.sh. Every transfer is bounded by MAX_S through a wrapper.
  rc=0
  ensure_s5cmd >"$tmp/s5cmd.log" 2>&1 || rc=$?
  cat "$tmp/s5cmd.log"
  if [ "$rc" != 0 ]; then
    S5CMD=""
    if [ "$need_model" = 1 ]; then
      need_model=0
      say "model: s5cmd is not available ($(tail -n 1 "$tmp/s5cmd.log" | cut -c1-120)); the installer downloads it from Hugging Face"
    fi
  else
    {
      echo '#!/bin/sh'
      if command -v timeout >/dev/null 2>&1; then echo "exec timeout $MAX_S '$S5CMD' \"\$@\""; else echo "exec '$S5CMD' \"\$@\""; fi
    } >"$tmp/s5cmd"
    chmod +x "$tmp/s5cmd"
    S5CMD=$tmp/s5cmd
  fi

  if [ "$need_payload" = 1 ]; then payload_chain & ppid=$!; fi
  if [ "$need_model" = 1 ]; then model_chain & mpid=$!; fi
  [ "$need_payload" = 0 ] || wait "$ppid" || prc=$?
  [ "$need_model" = 0 ] || wait "$mpid" || true # model_chain leaves a failure to the installer and returns 0
  case $prc in
    0 | 10) ;;
    20) exit 1 ;; # tar failed: payload_chain said why
    *)
      # Killed or aborted: unpacking may have begun, and then the tree must not be used.
      [ ! -e "$tmp/unpack.started" ] || die "the payload transfer stopped unexpectedly (exit $prc) while unpacking; stopping before the installers run on a half-unpacked tree"
      fallback "the payload transfer stopped unexpectedly (exit $prc)"
      ;;
  esac
  return 0
}

main
