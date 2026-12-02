# bootstrap/image/Dockerfile: the workshop pod's image with the install already done, so the pod's
# start-up scripts find their work finished and skip it. Build context: the repo root; linux/amd64 only.
#
#   bootstrap/image/build.sh        # builds this and pushes it to ECR; prints WORKSHOP_IMAGE=...
#
# Each part can be left out with --build-arg BAKE_<PART>=0 (WORKER, MODEL, ADAPTERS, HUB); what is left
# out is installed at pod start-up as before. The base model needs the worker environment (BAKE_MODEL=1
# with BAKE_WORKER=0 fails). Parts run from the largest and most stable to the smallest, so a change to
# one rebuilds only the layers after it. Nothing under /etc/workshop or /var/lib/workshop is created:
# the tokens are made when the pod starts. There is no CMD; the pod manifest supplies the command.
#
# The base is the image bootstrap/hyperpod/workshop-pod.yaml runs, at the same digest, so pods with
# and without the baked parts start from the same system.
FROM public.ecr.aws/docker/library/buildpack-deps:noble@sha256:a4263e5271f82031e7f6697f9ffa0321e70686399465539defaf8b4a3bb3cbb0

ARG BAKE_WORKER=1
ARG BAKE_MODEL=1
ARG BAKE_ADAPTERS=1
ARG BAKE_HUB=1
ARG BASE_MODEL=Qwen/Qwen3-4B-Instruct-2507
ARG ADAPTERS_URL=https://github.com/phonely-ai/fine-tuning-workshop/releases/download/event-adapters-v1

ENV DEBIAN_FRONTEND=noninteractive PIP_NO_CACHE_DIR=1
SHELL ["/bin/bash", "-euo", "pipefail", "-c"]

# 1. The worker environment: uv, CPython 3.12 and about 10 GB of wheels.
COPY bootstrap/worker /bake/bootstrap/worker
RUN if [ "$BAKE_WORKER" = 1 ]; then \
      bash /bake/bootstrap/worker/install.sh --deps-only --skip-model && rm -rf /opt/workshop/uv-cache; \
    fi

# 2. The base model, into HF_HOME=/opt/workshop/hf.
RUN if [ "$BAKE_MODEL" = 1 ]; then \
      if [ "$BAKE_WORKER" != 1 ]; then echo "BAKE_MODEL=1 needs BAKE_WORKER=1" >&2; exit 1; fi; \
      BASE_MODEL="$BASE_MODEL" bash /bake/bootstrap/worker/install.sh --deps-only && rm -rf /opt/workshop/uv-cache; \
    fi

# 3. The organisers' adapter archives; a checksum mismatch fails the build.
COPY src/workshop_hub/event_adapters.sha256 /bake/
RUN if [ "$BAKE_ADAPTERS" = 1 ]; then \
      mkdir -p /opt/workshop/adapters && cd /opt/workshop/adapters; \
      while read -r _ file; do \
        file=${file#\*}; \
        [ -n "$file" ] || continue; \
        curl -fsSL --retry 5 -o "$file" "$ADAPTERS_URL/$file"; \
      done </bake/event_adapters.sha256; \
      sha256sum -c /bake/event_adapters.sha256; \
    fi

# 4. The hub: system packages, Node.js, the proxy and both virtual environments (not the content).
COPY pyproject.toml README.md /bake/
COPY src /bake/src
COPY bootstrap/hub /bake/bootstrap/hub
RUN if [ "$BAKE_HUB" = 1 ]; then \
      bash /bake/bootstrap/hub/install.sh --deps-only --release-dir /bake \
      && rm -rf /var/lib/apt/lists/* /root/.npm /root/.cache; \
    fi

RUN rm -rf /bake
