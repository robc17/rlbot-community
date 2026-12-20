# rlbot-worker-cpu: the CPU-only worker. (The GPU one is Dockerfile.gpu.)
# Build from ~/rlbot-training as context: docker build -f distributed/Dockerfile -t rlbot-worker-cpu .
#
# Deliberately does NOT install rlgym-learn/rlgym-learn-algos -- that
# package pulls in a compiled Rust IPC backend the worker never uses.
# Multi-stage so build tooling (needed only if any dependency lacks a
# prebuilt wheel) never ends up in the final image.

FROM python:3.12-slim AS builder

RUN apt-get update && apt-get install -y --no-install-recommends build-essential \
    && rm -rf /var/lib/apt/lists/*

RUN pip install --no-cache-dir --no-compile --target=/deps \
      torch==2.15.0 --index-url https://download.pytorch.org/whl/cpu \
    && pip install --no-cache-dir --no-compile --target=/deps \
      numpy==1.26.4 \
      rlgym==2.0.1 \
      rlgym-rocket-league==2.0.1 \
      rocketsim==2.2.1 \
      rlgym_tools==2.6.5 \
      requests


FROM python:3.12-slim

RUN useradd -m worker
COPY --from=builder /deps /usr/local/lib/python3.12/site-packages

COPY rlbot_training/__init__.py rlbot_training/env_config.py rlbot_training/rewards.py \
     rlbot_training/state_setters.py /app/rlbot_training/
COPY distributed/worker.py distributed/learning.py distributed/wire.py distributed/settings.py \
     distributed/points.py distributed/worker_version.py distributed/updater.py distributed/launcher.py \
     distributed/logo /app/distributed/

# Settings (username) live here; `-v csbot:/data` keeps them between runs.
RUN mkdir /data && chown worker /data
ENV CSBOT_HOME=/data
ENV PYTHONUNBUFFERED=1
USER worker

ENTRYPOINT ["python3", "/app/distributed/launcher.py"]
