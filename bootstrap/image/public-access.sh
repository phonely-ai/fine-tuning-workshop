#!/usr/bin/env bash
# bootstrap/image/public-access.sh: switch anonymous read access to the workshop bucket on or off. The bucket
# holds the model-free image (image/fine-tuning-workshop-<tag>.tar) and the base model (hf/hub/...), so that
# people without an AWS account can fetch them over plain HTTPS.
#
# Usage: bootstrap/image/public-access.sh on|off|status
#   on      lets bucket-level Block Public Access allow policies (BlockPublicPolicy and RestrictPublicBuckets
#           false; BlockPublicAcls and IgnorePublicAcls stay true) and applies a bucket policy that gives
#           everyone s3:GetObject on every object and s3:ListBucket on the bucket
#   off     deletes the bucket policy and sets all four Block Public Access flags to true
#   status  prints "public" or "private" (S3's own verdict on the bucket policy)
# Nothing uses ACLs. Turn it off as soon as everyone has fetched what they need.
#
# Settings, from the environment:
#   BUCKET      default fine-tuning-workshop-921432330840-usw2
#   AWS_REGION  default us-west-2
#   AWS_PROFILE the aws CLI profile, as for build.sh (it must be in the bucket's account)
# Needs the aws CLI with s3:PutBucketPublicAccessBlock, s3:PutBucketPolicy and s3:DeleteBucketPolicy. If the
# account's own Block Public Access blocks public policies, "on" fails and the account setting is not changed.
set -euo pipefail

say() { printf '%s [public] %s\n' "$(date -u +%H:%M:%S)" "$*"; }
die() { say "ERROR: $*" >&2; exit 1; }

BUCKET=${BUCKET:-fine-tuning-workshop-921432330840-usw2}
AWS_REGION=${AWS_REGION:-us-west-2}
command -v aws >/dev/null 2>&1 || die "aws CLI not found"

s3api() { aws s3api --region "$AWS_REGION" "$@"; }

policy() {
  cat <<EOF
{
  "Version": "2012-10-17",
  "Statement": [
    {
      "Sid": "PublicReadObjects",
      "Effect": "Allow",
      "Principal": "*",
      "Action": "s3:GetObject",
      "Resource": "arn:aws:s3:::$BUCKET/*"
    },
    {
      "Sid": "PublicListBucket",
      "Effect": "Allow",
      "Principal": "*",
      "Action": "s3:ListBucket",
      "Resource": "arn:aws:s3:::$BUCKET"
    }
  ]
}
EOF
}

status() {
  local out
  if out=$(s3api get-bucket-policy-status --bucket "$BUCKET" --query PolicyStatus.IsPublic --output text 2>&1); then
    case $out in True) echo public ;; *) echo private ;; esac
  elif [[ $out == *NoSuchBucketPolicy* ]]; then
    echo private
  else
    die "get-bucket-policy-status failed: $out"
  fi
}

case ${1:-} in
  on)
    s3api put-public-access-block --bucket "$BUCKET" --public-access-block-configuration \
      BlockPublicAcls=true,IgnorePublicAcls=true,BlockPublicPolicy=false,RestrictPublicBuckets=false
    s3api put-bucket-policy --bucket "$BUCKET" --policy "$(policy)"
    say "$BUCKET is $(status)"
    ;;
  off)
    s3api delete-bucket-policy --bucket "$BUCKET"
    s3api put-public-access-block --bucket "$BUCKET" --public-access-block-configuration \
      BlockPublicAcls=true,IgnorePublicAcls=true,BlockPublicPolicy=true,RestrictPublicBuckets=true
    say "$BUCKET is $(status)"
    ;;
  status) status ;;
  *) die "usage: $0 on|off|status" ;;
esac
