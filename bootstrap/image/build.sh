#!/usr/bin/env bash
# bootstrap/image/build.sh: build the workshop image (bootstrap/image/Dockerfile) and push it to a private
# ECR repository, which it creates if missing. Run it from anywhere; it builds from the repo root.
#
# Usage: bootstrap/image/build.sh
#
# Prints, as its last line, WORKSHOP_IMAGE=<registry>/<repo>@<digest>. Give that line's value to
# bootstrap/hyperpod/start.sh as WORKSHOP_IMAGE.
#
# Settings, all from the environment:
#   IMAGE_REGION       AWS Region of the ECR repository (default us-west-2)
#   IMAGE_REPO         repository name (default fine-tuning-workshop)
#   IMAGE_TAG          tag (default: the first 12 characters of HEAD)
#   IMAGE_COMPRESSION  layer compression (default zstd; the image is about 20 GB)
#   PUSH               1 (default) pushes to ECR; 0 builds a local image IMAGE_REPO:IMAGE_TAG and calls
#                      no AWS API (the last line is then WORKSHOP_IMAGE=IMAGE_REPO:IMAGE_TAG)
#   BAKE_WORKER, BAKE_MODEL, BAKE_ADAPTERS, BAKE_HUB   1 or 0: which parts the image holds (Dockerfile)
#   BASE_MODEL, ADAPTERS_URL                           passed to the Dockerfile when set
# Needs docker with buildx and, for PUSH=1, the aws CLI with credentials for the repository's account.
set -euo pipefail

say() { printf '%s [image] %s\n' "$(date -u +%H:%M:%S)" "$*"; }
die() { say "ERROR: $*" >&2; exit 1; }

ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
IMAGE_REGION=${IMAGE_REGION:-us-west-2}
IMAGE_REPO=${IMAGE_REPO:-fine-tuning-workshop}
IMAGE_TAG=${IMAGE_TAG:-$(git -C "$ROOT" rev-parse --short=12 HEAD)}
IMAGE_COMPRESSION=${IMAGE_COMPRESSION:-zstd}
PUSH=${PUSH:-1}
case $PUSH in 0 | 1) ;; *) die "PUSH must be 0 or 1" ;; esac
command -v docker >/dev/null 2>&1 || die "docker not found"

build_args=()
for name in BAKE_WORKER BAKE_MODEL BAKE_ADAPTERS BAKE_HUB BASE_MODEL ADAPTERS_URL; do
  if [ -n "${!name:-}" ]; then
    build_args+=(--build-arg "$name=${!name}")
  fi
done

tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT

if [ "$PUSH" = 1 ]; then
  command -v aws >/dev/null 2>&1 || die "aws CLI not found"
  account=$(aws sts get-caller-identity --query Account --output text)
  registry=$account.dkr.ecr.$IMAGE_REGION.amazonaws.com
  aws ecr describe-repositories --repository-names "$IMAGE_REPO" --region "$IMAGE_REGION" >/dev/null 2>&1 ||
    aws ecr create-repository --repository-name "$IMAGE_REPO" --region "$IMAGE_REGION" >/dev/null
  aws ecr get-login-password --region "$IMAGE_REGION" | docker login --username AWS --password-stdin "$registry"
  output=(--output "type=image,name=$registry/$IMAGE_REPO:$IMAGE_TAG,push=true,compression=$IMAGE_COMPRESSION,force-compression=true,oci-mediatypes=true")
else
  output=(--load -t "$IMAGE_REPO:$IMAGE_TAG")
fi

docker buildx inspect workshop-builder >/dev/null 2>&1 ||
  docker buildx create --name workshop-builder --driver docker-container >/dev/null

if [ "$(uname -m)" != x86_64 ]; then
  say "WARNING: this host is $(uname -m); the linux/amd64 build runs under emulation and is slow"
fi

say "Building $IMAGE_REPO:$IMAGE_TAG"
docker buildx build --builder workshop-builder --platform linux/amd64 -f "$ROOT/bootstrap/image/Dockerfile" \
  ${build_args[@]+"${build_args[@]}"} "${output[@]}" --metadata-file "$tmp/meta.json" "$ROOT"

if [ "$PUSH" = 1 ]; then
  digest=$(sed -n 's/.*"containerimage.digest": *"\([^"]*\)".*/\1/p' "$tmp/meta.json" | head -n1)
  [ -n "$digest" ] || die "no containerimage.digest in the build metadata"
  echo "WORKSHOP_IMAGE=$registry/$IMAGE_REPO@$digest"
else
  echo "WORKSHOP_IMAGE=$IMAGE_REPO:$IMAGE_TAG"
fi
