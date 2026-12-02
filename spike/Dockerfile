# syntax=docker/dockerfile:1.7
# Spike (Run:ai, B200) image for the 67-country CROWD jaywalking run; built like walking-yt's Dockerfile.spike1.
# config and secret come in as build secrets and are never part of the build context. Build from the repo root:
#   docker buildx build --platform linux/amd64 -f spike/Dockerfile \
#     --secret id=crowd_config,src=<spike config> --secret id=crowd_secret,src=secret \
#     -t harbor.spike.tue.nl/globalwalk/crowd-jaywalking:spike-v1 --push .
FROM nvidia/cuda:12.8.1-cudnn-runtime-ubuntu24.04

ARG APP_UID=20234844
ARG APP_GID=20234844
ARG PYTHON_VERSION=3.11

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_PROJECT_ENVIRONMENT=/opt/venv \
    UV_PYTHON_INSTALL_DIR=/opt/uv-python \
    PATH=/opt/venv/bin:/usr/local/bin:${PATH}

RUN apt-get update \
    && apt-get install --yes --no-install-recommends \
        build-essential ca-certificates curl ffmpeg git libglib2.0-0 libgl1 tini \
    && rm -rf /var/lib/apt/lists/*

RUN curl -LsSf https://astral.sh/uv/install.sh | sh \
    && install -m 0755 /root/.local/bin/uv /usr/local/bin/uv \
    && rm -rf /root/.local

RUN groupadd --gid "${APP_GID}" crowd \
    && useradd --uid "${APP_UID}" --gid "${APP_GID}" --create-home --shell /bin/bash crowd

WORKDIR /app

COPY pyproject.toml uv.lock README.md ./
RUN uv python install "${PYTHON_VERSION}" \
    && uv sync --frozen --no-dev --no-install-project

COPY . /app
RUN uv sync --frozen --no-dev \
    && /opt/venv/bin/python -c "import torch, cv2; print(torch.__version__, torch.version.cuda)" \
    && mkdir -p /mnt/crowd-jaywalking /run/config/crowd-jaywalking /run/secrets/crowd-jaywalking \
    && ln -s /run/config/crowd-jaywalking/config /app/config \
    && ln -s /run/secrets/crowd-jaywalking/secret /app/secret \
    && chown -R "${APP_UID}:${APP_GID}" /app /mnt/crowd-jaywalking /opt/venv /opt/uv-python /run/config/crowd-jaywalking

RUN --mount=type=secret,id=crowd_config,target=/tmp/crowd_config,required=true \
    --mount=type=secret,id=crowd_secret,target=/tmp/crowd_secret,required=true \
    install -m 0600 -o "${APP_UID}" -g "${APP_GID}" /tmp/crowd_config /run/config/crowd-jaywalking/config \
    && install -m 0600 -o "${APP_UID}" -g "${APP_GID}" /tmp/crowd_secret /run/secrets/crowd-jaywalking/secret \
    && test -s /run/config/crowd-jaywalking/config && test -s /run/secrets/crowd-jaywalking/secret

USER 20234844:20234844
ENTRYPOINT ["/usr/bin/tini", "--"]
CMD ["/app/spike/run_queue.sh"]
