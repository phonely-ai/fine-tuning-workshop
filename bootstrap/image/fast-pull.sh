#!/usr/bin/env bash
# bootstrap/image/fast-pull.sh: put the workshop image and its base model on a fresh EC2 instance as fast as
# possible. It runs two things at the same time and waits for both:
#   image  ECR login and pull of the model-free image (bootstrap/image/build.sh with BAKE_MODEL=0, about 5.4 GB)
#   model  copy of the base model from a private S3 bucket in the same Region into the Hugging Face cache
#          layout under /opt/workshop/hf (HF_HOME of bootstrap/worker/install.sh), with s5cmd at high
#          concurrency; then the snapshots/<revision>/<path> symlinks are rebuilt from snapshot-links.tsv
#          (S3 keeps no symlinks)
# Doing both in parallel replaces the single 8 GB layer stream of the full 13.4 GB image.
#
# Usage: bootstrap/image/fast-pull.sh [--dry-run] [--public] [--runtime docker|containerd] [--model-dir DIR]
#                                     [--bucket NAME] [--region REGION] [--tar-dir DIR]
#   --dry-run          print the commands and make no network or AWS call
#   --runtime          docker (default: docker pull) or containerd (ctr -n k8s.io images pull)
#   --model-dir        the model's cache directory (default /opt/workshop/hf/hub/models--Qwen--Qwen3-4B-Instruct-2507);
#                      its name picks the S3 prefix hf/hub/<name>/ in the bucket
#   --bucket           S3 bucket (default fine-tuning-workshop-921432330840-usw2)
#   --region           AWS Region of the bucket and the repository (default us-west-2)
#   --public           anonymous mode (see below): image from the S3 bucket as a tar, no AWS credentials, no ECR
#   --tar-dir          where --public puts the tar (default <model-dir>/../../.image-download)
# Settings, from the environment:
#   WORKSHOP_IMAGE     image to pull (default 921432330840.dkr.ecr.us-west-2.amazonaws.com/fine-tuning-workshop:84630b031450-nomodel)
# Prints per-part and total wall time. Exits 1 if either part failed. Run again with everything present and it
# does nothing and exits 0 (the model is marked done by <model-dir>/.fast-pull-complete).
# bootstrap/hyperpod/prefetch.sh sources this file (main runs only when it is executed) and reuses ensure_s5cmd,
# model_part and relink_snapshots, so the s5cmd install and the snapshot links exist once.
#
# The model's S3 layout: <prefix>blobs/<name>, <prefix>refs/*, and <prefix>snapshot-links.tsv with tab-separated
# lines "<revision>\t<path relative to snapshots/<revision>/>\t<blob name>", one per snapshot symlink.
#
# Instance settings that make it fast (run from anywhere on the instance, as root):
#   Account and Region  the instance must be in AWS account 921432330840 and us-west-2; the ECR repository and
#                       the bucket are private and nothing is public.
#   Root volume         gp3, throughput 1000 MB/s, 16000 IOPS, 100 GB or more. The default gp3 125 MB/s makes
#                       unpacking the 21 GB image take about 3 minutes.
#                         --block-device-mappings 'DeviceName=/dev/sda1,Ebs={VolumeSize=100,VolumeType=gp3,Iops=16000,Throughput=1000,DeleteOnTermination=true}'
#   S3 gateway endpoint on the VPC's route table, so image layers (ECR keeps them in S3) and the model bypass
#                       the NAT gateway:
#                         aws ec2 create-vpc-endpoint --vpc-endpoint-type Gateway --service-name com.amazonaws.us-west-2.s3 \
#                           --vpc-id <vpc-id> --route-table-ids <route-table-id> --region us-west-2
#   Instance role       managed policy AmazonEC2ContainerRegistryReadOnly, plus s3:GetObject and s3:ListBucket on
#                       arn:aws:s3:::fine-tuning-workshop-921432330840-usw2 and arn:aws:s3:::fine-tuning-workshop-921432330840-usw2/*
#   Container           mount the model directory: -v /opt/workshop/hf:/opt/workshop/hf
#                         docker run ... -v /opt/workshop/hf:/opt/workshop/hf 921432330840.dkr.ecr.us-west-2.amazonaws.com/fine-tuning-workshop:84630b031450-nomodel
#   Docker (optional)   "max-concurrent-downloads": 10 in /etc/docker/daemon.json (default 3), then restart docker
#
# --public (no AWS account, credentials or ECR): while the bucket is anonymously readable, the image comes from
# s3://<bucket>/image/fine-tuning-workshop-<tag>.tar (a file "docker load" takes) and the model from the same
# bucket, all with s5cmd --no-sign-request (fallback: aws s3 ... --no-sign-request). The tar is downloaded to
# <model-dir>/../../.image-download (--tar-dir) in 64 MiB parts, 32 at a time, checked against <tar>.sha256, loaded
# (docker load, or ctr -n k8s.io images import), checked for the image reference and linux/amd64, and deleted.
# It is not streamed ("s5cmd cat | docker load"): that would not give a verified parallel read.
# Free disk needed: about 27 GB = the tar (5.4 GB, deleted after the load) + the loaded image (about 13.3 GB) + the
# model (8.1 GB). The script checks the tar's disk first and stops with a message if the tar, 1 GiB spare, and the
# image and model sharing that disk do not fit.
# Needs the aws CLI, docker or ctr, and (for the model) curl or s5cmd; without s5cmd and a working install it
# falls back to "aws s3 sync". With --public the aws CLI is only that fallback and no credentials are needed.
set -euo pipefail

say() { printf '%s [fast-pull] %s\n' "$(date -u +%H:%M:%S)" "$*"; }
die() { say "ERROR: $*" >&2; exit 1; }

S5CMD_VERSION=2.3.0
S5CMD_SHA256_64BIT=de0fdbfa3aceae55e069ba81a0fc17b2026567637603734a387b2fca06c299b4
S5CMD_SHA256_ARM64=1439f0d00ecedcd2a2f1f2c6749bbb0152b2257bf5086f29646ec8ae38798e24
DONE_MARKER=.fast-pull-complete

DRY_RUN=0
RUNTIME=docker
MODEL_DIR=/opt/workshop/hf/hub/models--Qwen--Qwen3-4B-Instruct-2507
BUCKET=fine-tuning-workshop-921432330840-usw2
REGION=us-west-2
WORKSHOP_IMAGE=${WORKSHOP_IMAGE:-921432330840.dkr.ecr.us-west-2.amazonaws.com/fine-tuning-workshop:84630b031450-nomodel}
PUBLIC=0
TAR_DIR=""
S5CMD=""
IMAGE_UNPACKED_BYTES=14000000000 # the loaded slim image (linux/amd64): about 13.3 GB
MODEL_BYTES=8100000000           # the model prefix: 8,060,919,025 bytes
tmp=""

# relink_snapshots <model dir>: rebuild <model dir>/snapshots/<revision>/<path> -> relative link to
# <model dir>/blobs/<blob> from <model dir>/snapshot-links.tsv, as in a Hugging Face cache.
relink_snapshots() {
  local dir=$1 tsv=$1/snapshot-links.tsv rev rel blob sub up n count=0
  [ -f "$tsv" ] || die "$tsv is missing"
  while IFS=$'\t' read -r rev rel blob || [ -n "$rev" ]; do
    [ -n "$rev" ] || continue
    [ -n "$rel" ] && [ -n "$blob" ] || die "bad line in $tsv: $rev"
    case "/$rev/$rel/$blob/" in */../* | *//*) die "unsafe path in $tsv: $rev $rel $blob" ;; esac
    [ -f "$dir/blobs/$blob" ] || die "blob $blob (for $rel) is missing in $dir/blobs"
    sub=$(dirname "$rel")
    up=../..
    if [ "$sub" != . ]; then
      n=$(printf '%s' "$sub" | awk -F/ '{print NF}')
      while [ "$n" -gt 0 ]; do up=$up/..; n=$((n - 1)); done
      mkdir -p "$dir/snapshots/$rev/$sub"
    else
      mkdir -p "$dir/snapshots/$rev"
    fi
    ln -sfn "$up/blobs/$blob" "$dir/snapshots/$rev/$rel"
    count=$((count + 1))
  done <"$tsv"
  say "model: rebuilt $count snapshot links"
}

# sha256_of <file>: hex sha256 (sha256sum on Linux, shasum on macOS).
sha256_of() {
  if command -v sha256sum >/dev/null 2>&1; then sha256sum "$1" | cut -d' ' -f1; else shasum -a 256 "$1" | cut -d' ' -f1; fi
}

# fs_of <dir> / free_bytes <dir>: the filesystem a directory is on, and its free bytes.
fs_of() { df -Pk "$1" | awk 'NR==2{print $1}'; }
free_bytes() { df -Pk "$1" | awk 'NR==2{print $4 * 1024}'; }

# object_size <s3 url> and read_object <s3 url>: anonymous size in bytes and contents of one object, with s5cmd
# when ensure_s5cmd found it, else with the aws CLI.
object_size() {
  if [ -n "$S5CMD" ]; then
    AWS_REGION=$REGION AWS_DEFAULT_REGION=$REGION "$S5CMD" --no-sign-request ls "$1" | awk 'NR==1{print $3}'
  else
    aws s3 ls "$1" --region "$REGION" --no-sign-request | awk 'NR==1{print $3}'
  fi
}
read_object() {
  if [ -n "$S5CMD" ]; then
    AWS_REGION=$REGION AWS_DEFAULT_REGION=$REGION "$S5CMD" --no-sign-request cat "$1"
  else
    aws s3 cp "$1" - --region "$REGION" --no-sign-request --only-show-errors
  fi
}

# ensure_s5cmd: set S5CMD to a usable s5cmd, installing the pinned release if absent. Fails if it cannot.
# Does nothing when S5CMD is set already (bootstrap/hyperpod/prefetch.sh sources this file and sets it).
ensure_s5cmd() {
  [ -z "$S5CMD" ] || return 0
  if command -v s5cmd >/dev/null 2>&1; then
    S5CMD=s5cmd
    return 0
  fi
  local arch want url dest w
  [ "$(uname -s)" = Linux ] || { say "s5cmd: no release for $(uname -s)"; return 1; }
  case $(uname -m) in
    x86_64) arch=64bit want=$S5CMD_SHA256_64BIT ;;
    aarch64 | arm64) arch=arm64 want=$S5CMD_SHA256_ARM64 ;;
    *) say "s5cmd: no release for $(uname -m)"; return 1 ;;
  esac
  url=https://github.com/peak/s5cmd/releases/download/v$S5CMD_VERSION/s5cmd_${S5CMD_VERSION}_Linux-$arch.tar.gz
  say "s5cmd: installing $S5CMD_VERSION ($arch)"
  w=$(mktemp -d "$tmp/s5cmd.XXXXXX")
  curl -fsSL --retry 3 --connect-timeout 10 --max-time 300 "$url" -o "$w/s5cmd.tar.gz" || { say "s5cmd: could not download $url"; return 1; }
  if [ "$(sha256sum "$w/s5cmd.tar.gz" | cut -d' ' -f1)" != "$want" ]; then
    say "s5cmd: archive failed its sha256 check"
    return 1
  fi
  tar -xzf "$w/s5cmd.tar.gz" -C "$w" s5cmd || return 1
  dest=/usr/local/bin
  if [ -w "$dest" ]; then
    install -m 0755 "$w/s5cmd" "$dest/s5cmd"
  elif sudo -n true 2>/dev/null; then
    sudo -n install -m 0755 "$w/s5cmd" "$dest/s5cmd"
  else
    dest=$w
  fi
  S5CMD=$dest/s5cmd
}

# image_present: 0 when WORKSHOP_IMAGE is already in the runtime's store.
image_present() {
  if [ "$RUNTIME" = docker ]; then
    docker image inspect "$WORKSHOP_IMAGE" >/dev/null 2>&1
  else
    [ -n "$(ctr -n k8s.io images ls -q "name==$WORKSHOP_IMAGE" 2>/dev/null)" ]
  fi
}

# image_part_public: image from the public bucket: download <bucket>/image/<name>.tar in parallel parts, check it
# against <name>.tar.sha256, load it into the runtime, check the reference exists, delete the tar.
image_part_public() {
  local name key url tar size need avail root want got t0=$SECONDS t1 nosign=--no-sign-request
  name=${WORKSHOP_IMAGE##*/}
  name=${name/:/-}
  key=image/$name.tar
  url=s3://$BUCKET/$key
  tar=$TAR_DIR/$name.tar
  if [ "$DRY_RUN" = 1 ]; then
    say "image: would run:"
    echo "  s5cmd $nosign --numworkers 256 cp --concurrency 32 --part-size 64 '$url' '$TAR_DIR/'   (without s5cmd: aws s3 cp '$url' '$tar' --region $REGION $nosign)"
    echo "  s5cmd $nosign cat '$url.sha256'   (the first field must equal the sha256 of '$tar')"
    if [ "$RUNTIME" = docker ]; then
      echo "  docker load -i '$tar'"
    else
      echo "  ctr -n k8s.io images import '$tar'"
    fi
    echo "  check that $WORKSHOP_IMAGE exists (docker: linux/amd64), then rm '$tar'"
    return 0
  fi
  if image_present; then
    say "image: $WORKSHOP_IMAGE already present"
    return 0
  fi
  ensure_s5cmd || say "image: no s5cmd, using the aws CLI"
  size=$(object_size "$url" 2>"$tmp/image.log" || true)
  case $size in '' | *[!0-9]*) say "image: cannot read $url (is the bucket public yet?)"; tail -n 5 "$tmp/image.log" >&2; return 1 ;; esac
  mkdir -p "$TAR_DIR" "$MODEL_DIR" || return 1
  # Space: the tar, 1 GiB spare, plus the loaded image when the runtime's store shares the disk, plus the model
  # when it shares the disk and is not done yet.
  need=$((size + 1073741824))
  if [ "$RUNTIME" = docker ]; then root=$(docker info --format '{{.DockerRootDir}}' 2>/dev/null || true); else root=/var/lib/containerd; fi
  if [ -d "$root" ] && [ "$(fs_of "$root")" = "$(fs_of "$TAR_DIR")" ]; then need=$((need + IMAGE_UNPACKED_BYTES)); fi
  if [ ! -f "$MODEL_DIR/$DONE_MARKER" ] && [ "$(fs_of "$MODEL_DIR")" = "$(fs_of "$TAR_DIR")" ]; then need=$((need + MODEL_BYTES)); fi
  avail=$(free_bytes "$TAR_DIR")
  if [ "$avail" -lt "$need" ]; then
    say "image: not enough free space in $TAR_DIR: need about $((need / 1000000000)) GB, have $((avail / 1000000000)) GB. Free space or use --tar-dir on a bigger disk."
    return 1
  fi
  say "image: downloading $url ($((size / 1000000)) MB) to $TAR_DIR"
  if [ -n "$S5CMD" ]; then
    AWS_REGION=$REGION AWS_DEFAULT_REGION=$REGION "$S5CMD" "$nosign" cp --concurrency 32 --part-size 64 "$url" "$TAR_DIR/" >"$tmp/image.log" 2>&1 ||
      { tail -n 20 "$tmp/image.log" >&2; return 1; }
  else
    aws s3 cp "$url" "$tar" --region "$REGION" --only-show-errors "$nosign" >"$tmp/image.log" 2>&1 ||
      { tail -n 20 "$tmp/image.log" >&2; return 1; }
  fi
  t1=$SECONDS
  say "image: downloaded in $((t1 - t0))s; checking sha256"
  want=$(read_object "$url.sha256" | awk 'NR==1{print tolower($1)}')
  case $want in *[!0-9a-f]* | '') say "image: no usable $url.sha256"; return 1 ;; esac
  got=$(sha256_of "$tar")
  if [ "$got" != "$want" ]; then
    rm -f "$tar"
    say "image: sha256 mismatch (wanted $want, got $got); tar deleted"
    return 1
  fi
  say "image: sha256 ok in $((SECONDS - t1))s; loading"
  t1=$SECONDS
  if [ "$RUNTIME" = docker ]; then
    docker load -i "$tar" >"$tmp/image.log" 2>&1 || { tail -n 20 "$tmp/image.log" >&2; return 1; }
  else
    ctr -n k8s.io images import "$tar" >"$tmp/image.log" 2>&1 || { tail -n 20 "$tmp/image.log" >&2; return 1; }
  fi
  image_present || { say "image: $WORKSHOP_IMAGE not found after loading $tar"; tail -n 5 "$tmp/image.log" >&2; return 1; }
  if [ "$RUNTIME" = docker ]; then
    got=$(docker image inspect --format '{{.Os}}/{{.Architecture}}' "$WORKSHOP_IMAGE")
    [ "$got" = linux/amd64 ] || { say "image: $WORKSHOP_IMAGE is $got, not linux/amd64"; return 1; }
  fi
  rm -f "$tar"
  rmdir "$TAR_DIR" 2>/dev/null || true
  say "image: loaded in $((SECONDS - t1))s; $WORKSHOP_IMAGE present"
}

image_part() {
  local registry=${WORKSHOP_IMAGE%%/*} password
  if [ "$PUBLIC" = 1 ]; then
    image_part_public
    return
  fi
  if [ "$DRY_RUN" = 1 ]; then
    say "image: would run:"
    if [ "$RUNTIME" = docker ]; then
      echo "  aws ecr get-login-password --region $REGION | docker login --username AWS --password-stdin $registry"
      echo "  docker pull $WORKSHOP_IMAGE"
    else
      echo "  ctr -n k8s.io images pull --max-concurrent-downloads 10 --user \"AWS:\$(aws ecr get-login-password --region $REGION)\" $WORKSHOP_IMAGE"
    fi
    return 0
  fi
  if image_present; then
    say "image: $WORKSHOP_IMAGE already present"
    return 0
  fi
  say "image: pulling $WORKSHOP_IMAGE"
  if [ "$RUNTIME" = docker ]; then
    aws ecr get-login-password --region "$REGION" | docker login --username AWS --password-stdin "$registry" >"$tmp/image.log" 2>&1 ||
      { tail -n 20 "$tmp/image.log" >&2; return 1; }
    docker pull "$WORKSHOP_IMAGE" >>"$tmp/image.log" 2>&1 || { tail -n 20 "$tmp/image.log" >&2; return 1; }
  else
    password=$(aws ecr get-login-password --region "$REGION") || return 1
    ctr -n k8s.io images pull --max-concurrent-downloads 10 --user "AWS:$password" "$WORKSHOP_IMAGE" >"$tmp/image.log" 2>&1 ||
      { tail -n 20 "$tmp/image.log" >&2; return 1; }
  fi
  say "image: pulled"
}

model_part() {
  local prefix src hf_home repo nosign=""
  [ "$PUBLIC" = 1 ] && nosign=--no-sign-request
  prefix=hf/hub/$(basename "$MODEL_DIR")
  src=s3://$BUCKET/$prefix/
  if [ "$DRY_RUN" = 1 ]; then
    say "model: would run:"
    echo "  mkdir -p '$MODEL_DIR'"
    echo "  s5cmd ${nosign:+$nosign }--numworkers 256 cp --concurrency 32 --part-size 64 '$src*' '$MODEL_DIR/'"
    echo "  (if s5cmd is absent: install s5cmd $S5CMD_VERSION, sha256-checked; if that fails: aws s3 sync '$src' '$MODEL_DIR/' --region $REGION${nosign:+ $nosign})"
    echo "  rebuild '$MODEL_DIR/snapshots/<revision>/<path>' symlinks from '$MODEL_DIR/snapshot-links.tsv'"
    return 0
  fi
  if [ "$(cat "$MODEL_DIR/$DONE_MARKER" 2>/dev/null)" = "$src" ]; then
    say "model: $MODEL_DIR already present"
    return 0
  fi
  mkdir -p "$MODEL_DIR"
  say "model: copying $src to $MODEL_DIR"
  if ensure_s5cmd; then
    AWS_REGION=$REGION AWS_DEFAULT_REGION=$REGION "$S5CMD" ${nosign:+"$nosign"} --numworkers 256 cp --concurrency 32 --part-size 64 "$src*" "$MODEL_DIR/" \
      >"$tmp/model.log" 2>&1 || { tail -n 20 "$tmp/model.log" >&2; return 1; }
  else
    say "model: falling back to aws s3 sync"
    aws s3 sync "$src" "$MODEL_DIR/" --region "$REGION" --only-show-errors ${nosign:+"$nosign"} >"$tmp/model.log" 2>&1 ||
      { tail -n 20 "$tmp/model.log" >&2; return 1; }
  fi
  relink_snapshots "$MODEL_DIR"
  chmod -R a+rX "$MODEL_DIR"
  # install.sh trusts a finished model through this marker after an offline check; it holds the repo id.
  hf_home=$(dirname "$(dirname "$MODEL_DIR")")
  repo=$(basename "$MODEL_DIR")
  repo=${repo#models--}
  repo=${repo/--//}
  [ -e "$hf_home/.workshop-model-complete" ] || printf '%s\n' "$repo" >"$hf_home/.workshop-model-complete"
  printf '%s\n' "$src" >"$MODEL_DIR/$DONE_MARKER"
  say "model: ready at $MODEL_DIR"
}

main() {
  while [ $# -gt 0 ]; do
    case $1 in
      --dry-run) DRY_RUN=1 ;;
      --runtime) RUNTIME=${2:?--runtime needs a value}; shift ;;
      --model-dir) MODEL_DIR=${2:?--model-dir needs a value}; shift ;;
      --bucket) BUCKET=${2:?--bucket needs a value}; shift ;;
      --region) REGION=${2:?--region needs a value}; shift ;;
      --public) PUBLIC=1 ;;
      --tar-dir) TAR_DIR=${2:?--tar-dir needs a value}; shift ;;
      -h | --help) sed -n '2,/^set -/p' "${BASH_SOURCE[0]}" | sed '$d'; exit 0 ;;
      *) die "unknown argument: $1 (see --help)" ;;
    esac
    shift
  done
  case $RUNTIME in docker | containerd) ;; *) die "--runtime must be docker or containerd" ;; esac
  MODEL_DIR=${MODEL_DIR%/}
  TAR_DIR=${TAR_DIR:-$(dirname "$(dirname "$MODEL_DIR")")/.image-download}

  if [ "$DRY_RUN" = 1 ]; then
    local mode=""
    [ "$PUBLIC" = 1 ] && mode=" (public: anonymous S3, no ECR)"
    say "dry run: runtime $RUNTIME, image $WORKSHOP_IMAGE, model s3://$BUCKET/hf/hub/$(basename "$MODEL_DIR")/ -> $MODEL_DIR$mode"
    image_part
    model_part
    say "dry run: nothing was executed"
    return 0
  fi

  [ "$PUBLIC" = 1 ] || command -v aws >/dev/null 2>&1 || die "aws CLI not found"
  if [ "$RUNTIME" = docker ]; then
    command -v docker >/dev/null 2>&1 || die "docker not found"
  else
    command -v ctr >/dev/null 2>&1 || die "ctr not found"
  fi
  tmp=$(mktemp -d)
  trap 'rm -rf "$tmp"' EXIT

  local start=$SECONDS name pid rc secs failed=0
  local -a names=(image model) pids=()
  for name in "${names[@]}"; do
    (
      t0=$SECONDS
      rc=0
      "${name}_part" || rc=$?
      printf '%s %s\n' "$rc" "$((SECONDS - t0))" >"$tmp/$name.result"
      exit "$rc"
    ) &
    pids+=($!)
  done
  for pid in "${pids[@]}"; do
    wait "$pid" || failed=1
  done
  for name in "${names[@]}"; do
    read -r rc secs <"$tmp/$name.result" || { rc=1; secs='?'; }
    if [ "$rc" = 0 ]; then
      say "$name: ok in ${secs}s"
    else
      say "$name: FAILED after ${secs}s"
    fi
  done
  say "total: $((SECONDS - start))s"
  [ "$failed" = 0 ] || die "image or model failed"
}

if [ "${BASH_SOURCE[0]}" = "$0" ]; then
  main "$@"
fi
