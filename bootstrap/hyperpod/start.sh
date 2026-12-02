#!/usr/bin/env bash
# bootstrap/hyperpod/start.sh: start the workshop pod on your cluster's GPU node with the code of this
# checkout, then connect the notebooks to it (connect.sh). Run it first thing, in Code Editor's terminal.
#
# Usage: bootstrap/hyperpod/start.sh NN-name
#
#   NN-name   your workshop username: table number and first name, for example 07-maria
#
# The pod installs this checkout's commit from GitHub, so both sides run the same code (git pull first:
# the commit must be on GitHub). It first downloads the already-installed packages and the base model from our
# public S3 bucket (no credentials needed), then installs what is missing; when the bucket cannot be used the
# pod log says "the standard install follows" and everything is installed as before. Without the prebuilt
# install the first start takes about 12 minutes on the event GPU; the pod log prints the seconds the download,
# the checks and the unpacking took. This script waits for the pod and prints progress. If the pod exists
# already, it is left alone (never replaced) and only connect.sh runs. If kubectl
# does not reach the cluster yet, or no node shows its GPU, it first does what AWS's "Verify Cluster
# Connection" page does (EKS access entry, kubeconfig, the G7 device plugin patch).
#
# Settings: NAMESPACE (kubectl's current one), and connect.sh's (LOCAL_PORT, WAIT_S,
# WORKSHOP_STATE_DIR). PAYLOAD_PREFETCH=off (in the env of workshop-pod.yaml) turns the download of the
# prebuilt install off. WORKSHOP_IMAGE: an image that already holds the packages and the base model
# (bootstrap/image/build.sh prints it as WORKSHOP_IMAGE=...); empty keeps the manifest's image. A
# cluster that cannot pull it starts the pod from the manifest's image instead. The pod is always named workshop.
set -euo pipefail

say() { printf '%s [hyperpod] %s\n' "$(date -u +%H:%M:%S)" "$*"; }
die() { say "ERROR: $*" >&2; exit 1; }

HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
ROOT=$(cd "$HERE/../.." && pwd)
POD=${POD:-workshop}
REPO_URL=${REPO_URL:-https://github.com/phonely-ai/fine-tuning-workshop}

case ${1:-} in
  -h | --help) sed -n '2,23p' "$0"; exit 0 ;;
esac
[ $# -eq 1 ] || die "Usage: bootstrap/hyperpod/start.sh NN-name (your table number and first name, for example 07-maria)"
[[ $1 =~ ^[0-9]{2}-[a-z][a-z0-9]{1,15}$ ]] ||
  die "'$1' is not a workshop username. Use your table number, a dash and your first name in lowercase, for example 07-maria."
command -v kubectl >/dev/null 2>&1 || die "kubectl not found"
command -v git >/dev/null 2>&1 || die "git not found"

kc() { kubectl ${NAMESPACE:+-n "$NAMESPACE"} "$@"; }

# The pod manifest with this checkout's commit as WORKSHOP_REF; $1, when not empty, replaces its image.
manifest() {
  awk -v ref="$ref" '/name: WORKSHOP_REF/ { print; getline; sub(/value: .*/, "value: \"" ref "\"") } { print }' \
    "$HERE/workshop-pod.yaml" |
    if [ -n "$1" ]; then sed -E "s|^( *image: ).*|\\1$1|"; else cat; fi
}

# AWS's "Verify Cluster Connection" steps, done here when kubectl does not reach the cluster yet (each is safe to repeat).
if ! kc get nodes >/dev/null 2>&1; then
  say "kubectl does not reach the cluster yet: connecting it (AWS's 'Verify Cluster Connection' steps)"
  command -v aws >/dev/null 2>&1 || die "aws CLI not found"
  region=${AWS_REGION:-${AWS_DEFAULT_REGION:-us-west-2}}
  cluster=${EKS_CLUSTER_NAME:-$(aws eks list-clusters --region "$region" --query 'clusters[0]' --output text)}
  [ -n "$cluster" ] && [ "$cluster" != None ] || die "No EKS cluster in $region. Is this the event's account?"
  role=$(aws sts get-caller-identity --query Arn --output text |
    sed -e 's/:sts:/:iam:/' -e 's/:assumed-role\//:role\//' | cut -d/ -f1-2)
  aws eks create-access-entry --region "$region" --cluster-name "$cluster" --principal-arn "$role" \
    --type STANDARD >/dev/null 2>&1 || true # it exists already
  aws eks associate-access-policy --region "$region" --cluster-name "$cluster" --principal-arn "$role" \
    --policy-arn arn:aws:eks::aws:cluster-access-policy/AmazonEKSClusterAdminPolicy \
    --access-scope type=cluster >/dev/null 2>&1 || true
  aws eks update-kubeconfig --region "$region" --name "$cluster" >/dev/null
  for _ in $(seq 1 24); do
    kc get nodes >/dev/null 2>&1 && break
    sleep 5
  done
  kc get nodes >/dev/null 2>&1 || die "kubectl still does not reach $cluster. Do AWS's 'Verify Cluster Connection' page, then this again."
fi
gpus() { kubectl get nodes -o jsonpath='{range .items[*]}{.status.allocatable.nvidia\.com/gpu}{"\n"}{end}' | grep -c '^[1-9]' || true; }
if [ "$(gpus)" = 0 ]; then
  # The device plugin of the HyperPod Helm chart leaves out G7 nodes (AWS's page has the same patch).
  say "No node shows its GPU to Kubernetes: adding the G7 types to the NVIDIA device plugin"
  command -v jq >/dev/null 2>&1 || die "jq not found"
  kubectl -n kube-system get ds dependencies-nvidia-device-plugin -o json |
    jq '(.spec.template.spec.affinity.nodeAffinity.requiredDuringSchedulingIgnoredDuringExecution.nodeSelectorTerms[].matchExpressions[] | select(.key=="node.kubernetes.io/instance-type" and .operator=="In") | .values) |= (. + (["ml.g7.2xlarge","ml.g7.8xlarge","ml.g7.12xlarge"] - .))' |
    kubectl replace -f - >/dev/null
  for _ in $(seq 1 36); do
    [ "$(gpus)" = 0 ] || break
    sleep 5
  done
  [ "$(gpus)" != 0 ] || die "Still no GPU after 3 minutes: kubectl -n kube-system get pods | grep nvidia"
  say "    the GPU is visible"
fi

if kc get pod "$POD" >/dev/null 2>&1; then
  say "The pod '$POD' exists already: not starting another (to start over: kubectl delete pod $POD)"
else
  ref=$(git -C "$ROOT" rev-parse HEAD)
  curl -fsIL -o /dev/null --max-time 30 "$REPO_URL/archive/$ref.tar.gz" ||
    die "GitHub does not have this checkout's commit $ref. Run git pull (and drop local commits), then this again."
  say "Starting the pod '$POD' with commit ${ref:0:12} on the GPU node"
  # The manifest's WORKSHOP_REF (main) becomes this commit.
  manifest "${WORKSHOP_IMAGE:-}" | kc apply -f -
  if [ -n "${WORKSHOP_IMAGE:-}" ]; then
    # A slow healthy pull shows ContainerCreating and is left alone; a registry that refuses us does not recover.
    for _ in $(seq 1 12); do
      [ -z "$(kc get pod "$POD" -o jsonpath='{.status.containerStatuses[0].state.running.startedAt}' 2>/dev/null)" ] || break
      reason=$(kc get pod "$POD" -o jsonpath='{.status.containerStatuses[0].state.waiting.reason}' 2>/dev/null || true)
      case $reason in
        ErrImagePull | ImagePullBackOff | InvalidImageName)
          say "This cluster cannot pull $WORKSHOP_IMAGE ($reason): starting from the standard image instead (the full install, about 12 minutes)"
          kc delete pod "$POD" --wait=true >/dev/null
          manifest "" | kc apply -f -
          break
          ;;
      esac
      sleep 5
    done
  fi
fi

exec "$HERE/connect.sh" "$1"
