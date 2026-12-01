#!/usr/bin/env bash
# bootstrap/image/bake-ami.sh: build a GPU-worker AMI for pool mode. It starts one GPU instance from the
# AWS Deep Learning Base AMI, runs bootstrap/worker/install.sh --no-start on it (uv, the Python
# environment and the base model, about 10 to 20 minutes), stops it, images it and terminates it.
# Workers started from the AMI find that work done and only start the services.
#
# Usage: AWS_REGION=us-west-2 SUBNET_ID=subnet-... bootstrap/image/bake-ami.sh
#
# Prints, as its last lines, WORKER_AMI_ID=<ami>. Put it into workshop.env; a running stack needs
# ./workshop scale 0, then ./workshop scale N, to start workers from it.
#
# Settings, all from the environment:
#   AWS_REGION         required
#   SUBNET_ID          required: a subnet with outbound internet
#   SECURITY_GROUP_ID  optional (default: the VPC's default group)
#   INSTANCE_TYPE      default g7.4xlarge
#   VOLUME_GB          root volume size, default 200 (the template's WorkerVolumeGb)
#   BASE_AMI_ID        default: the SSM parameter of the Deep Learning Base OSS Nvidia Driver GPU AMI
#                      (Ubuntu 24.04)
#   WORKSHOP_REF       branch, tag or commit of this repo to install (default: HEAD; it must be on GitHub)
#   BASE_MODEL         the model to bake (default: the worker's default)
#   SKIP_MODEL         1 leaves the base model out
#   DRY_RUN            1 prints the user data and the run-instances command and calls nothing
# Needs the aws CLI with EC2 and SSM permissions, and curl.
set -euo pipefail

say() { printf '%s [ami] %s\n' "$(date -u +%H:%M:%S)" "$*"; }
die() { say "ERROR: $*" >&2; exit 1; }

REPO_URL=https://github.com/phonely-ai/fine-tuning-workshop
AWS_REGION=${AWS_REGION:?AWS_REGION is required}
SUBNET_ID=${SUBNET_ID:?SUBNET_ID is required (a subnet with outbound internet)}
SECURITY_GROUP_ID=${SECURITY_GROUP_ID:-}
INSTANCE_TYPE=${INSTANCE_TYPE:-g7.4xlarge}
VOLUME_GB=${VOLUME_GB:-200}
BASE_AMI_ID=${BASE_AMI_ID:-}
WORKSHOP_REF=${WORKSHOP_REF:-$(git rev-parse HEAD)}
BASE_MODEL=${BASE_MODEL:-}
SKIP_MODEL=${SKIP_MODEL:-0}
DRY_RUN=${DRY_RUN:-0}
SSM_BASE_AMI=/aws/service/deeplearning/ami/x86_64/base-oss-nvidia-driver-gpu-ubuntu-24.04/latest/ami-id

tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT

# The script the instance runs as root at first boot.
user_data() {
  echo '#!/bin/bash'
  printf 'WORKSHOP_REF=%q\n' "$WORKSHOP_REF"
  printf 'BASE_MODEL=%q\n' "$BASE_MODEL"
  printf 'SKIP_MODEL=%q\n' "$SKIP_MODEL"
  cat <<'SCRIPT'
set -Eeuo pipefail
trap 'echo WORKSHOP_BAKE_RESULT=failed >/dev/console; shutdown -h now' ERR
mkdir -p /opt/workshop/releases/bake
curl -fsSL --retry 5 "https://github.com/phonely-ai/fine-tuning-workshop/archive/$WORKSHOP_REF.tar.gz" |
  tar -xz --strip-components=1 -C /opt/workshop/releases/bake
if [ -n "$BASE_MODEL" ]; then
  export BASE_MODEL
fi
if [ "$SKIP_MODEL" = 1 ]; then
  bash /opt/workshop/releases/bake/bootstrap/worker/install.sh --no-start --skip-model
else
  bash /opt/workshop/releases/bake/bootstrap/worker/install.sh --no-start
fi
# Otherwise vLLM starts at boot with a stale token and is restarted by the stack's user data.
systemctl disable workshop-vllm.service workshop-worker.service
rm -f /etc/workshop/worker.env # holds a random token
echo WORKSHOP_BAKE_RESULT=ok >/dev/console
shutdown -h now
SCRIPT
}

user_data >"$tmp/user-data.sh"

if [ "$DRY_RUN" = 1 ]; then
  ami=${BASE_AMI_ID:-"<resolved at run time>"}
else
  command -v aws >/dev/null 2>&1 || die "aws CLI not found"
  curl -fsIL -o /dev/null --max-time 30 "$REPO_URL/archive/$WORKSHOP_REF.tar.gz" ||
    die "GitHub does not have commit $WORKSHOP_REF. Push it (or set WORKSHOP_REF), then this again."
  ami=${BASE_AMI_ID:-$(aws ssm get-parameter --region "$AWS_REGION" --name "$SSM_BASE_AMI" --query Parameter.Value --output text)}
fi

run=(aws ec2 run-instances --region "$AWS_REGION" --image-id "$ami" --instance-type "$INSTANCE_TYPE"
  --subnet-id "$SUBNET_ID")
if [ -n "$SECURITY_GROUP_ID" ]; then
  run+=(--security-group-ids "$SECURITY_GROUP_ID")
fi
run+=(--block-device-mappings "DeviceName=/dev/sda1,Ebs={VolumeSize=$VOLUME_GB,VolumeType=gp3,DeleteOnTermination=true}"
  --instance-initiated-shutdown-behavior stop --metadata-options HttpTokens=required
  --tag-specifications "ResourceType=instance,Tags=[{Key=Name,Value=workshop-ami-bake},{Key=workshop-role,Value=ami-bake}]"
  --user-data "file://$tmp/user-data.sh" --query 'Instances[0].InstanceId' --output text)

if [ "$DRY_RUN" = 1 ]; then
  say "DRY_RUN: nothing is called. User data:"
  cat "$tmp/user-data.sh"
  say "The command:"
  printf '%q ' "${run[@]}"
  printf '\n'
  exit 0
fi

# wait_state <what> <attempts> <command printing the state> <wanted state>: poll every 30 s.
wait_state() {
  local what=$1 attempts=$2 cmd=$3 want=$4 i state=""
  for ((i = 0; i < attempts; i++)); do
    state=$($cmd 2>/dev/null || true)
    [ "$state" = "$want" ] && return 0
    case $state in terminated | shutting-down | failed) die "$what is $state" ;; esac
    sleep 30
  done
  die "$what did not become $want in $((attempts / 2)) minutes (last state: ${state:-unknown})"
}

say "Starting $INSTANCE_TYPE from $ami with commit ${WORKSHOP_REF:0:12}"
instance=$("${run[@]}")
say "Instance $instance is baking; it stops itself when done (10 to 20 minutes)"
instance_state() { aws ec2 describe-instances --region "$AWS_REGION" --instance-ids "$instance" --query 'Reservations[0].Instances[0].State.Name' --output text; }
wait_state "instance $instance" 120 instance_state stopped

console=""
for i in 1 2 3 4 5; do
  console=$(aws ec2 get-console-output --region "$AWS_REGION" --instance-id "$instance" --latest --output text 2>/dev/null || true)
  if printf '%s\n' "$console" | grep -q 'WORKSHOP_BAKE_RESULT=ok'; then
    break
  fi
  [ "$i" = 5 ] || sleep 30
done
if ! printf '%s\n' "$console" | grep -q 'WORKSHOP_BAKE_RESULT=ok'; then
  printf '%s\n' "$console" | tail -n 60
  say "The bake did not report WORKSHOP_BAKE_RESULT=ok. The instance $instance is left stopped; remove it with:"
  echo "aws ec2 terminate-instances --region $AWS_REGION --instance-ids $instance"
  exit 1
fi

name=workshop-worker-${WORKSHOP_REF:0:12}-$(date -u +%Y%m%dT%H%M%SZ)
say "Creating the image $name"
image=$(aws ec2 create-image --region "$AWS_REGION" --instance-id "$instance" --name "$name" --query ImageId --output text)
image_state() { aws ec2 describe-images --region "$AWS_REGION" --image-ids "$image" --query 'Images[0].State' --output text; }
wait_state "image $image" 90 image_state available
aws ec2 terminate-instances --region "$AWS_REGION" --instance-ids "$instance" >/dev/null
say "Instance $instance terminated"
say "Put the AMI into workshop.env. A running stack needs ./workshop scale 0, then ./workshop scale N, to use it."
echo "WORKER_AMI_ID=$image"
