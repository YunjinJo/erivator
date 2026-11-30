# syntax=docker/dockerfile:1
# Build from the repository root:  docker build -f deploy/Dockerfile -t erivator .

ARG PYTHON_IMAGE=python:3.12-slim

# 1) Convert the models once, on the build machine's own architecture. ONNX files are the
#    same on every platform, so the arm64 image reuses them instead of running PyTorch
#    under emulation. PyTorch never reaches the final image.
FROM --platform=$BUILDPLATFORM ${PYTHON_IMAGE} AS models
COPY --from=ghcr.io/astral-sh/uv:0.13 /uv /bin/uv
ENV UV_LINK_MODE=copy UV_PYTHON_DOWNLOADS=never
WORKDIR /src
COPY pyproject.toml uv.lock ./
COPY core/pyproject.toml core/
COPY server/pyproject.toml server/
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --locked --no-dev --no-install-workspace --package erivator-core --extra convert
COPY core core
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --locked --no-dev --package erivator-core --extra convert
ARG MODELS="general-x4 anime-x4 photo-x4 photo-x2"
RUN .venv/bin/erivator --models-dir /models models fetch ${MODELS} \
    && rm -rf /models/sources

# 2) Install the server and its runtime dependencies for the target platform.
FROM ${PYTHON_IMAGE} AS build
COPY --from=ghcr.io/astral-sh/uv:0.13 /uv /bin/uv
ENV UV_LINK_MODE=copy UV_COMPILE_BYTECODE=1 UV_PYTHON_DOWNLOADS=never \
    UV_PROJECT_ENVIRONMENT=/app/.venv
WORKDIR /src
COPY pyproject.toml uv.lock ./
COPY core/pyproject.toml core/
COPY server/pyproject.toml server/
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --locked --no-dev --no-install-workspace --package erivator-server
COPY core core
COPY server server
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --locked --no-dev --no-editable --package erivator-server

# 3) The runtime image: Python, the installed packages, and the ONNX models.
FROM ${PYTHON_IMAGE}
LABEL org.opencontainers.image.source="https://github.com/YunjinJo/erivator" \
      org.opencontainers.image.description="erivator: AI image upscaling server" \
      org.opencontainers.image.licenses="MIT"
RUN useradd --uid 1000 --user-group --no-create-home --shell /usr/sbin/nologin erivator \
    && mkdir -p /data \
    && chown erivator:erivator /data
COPY --from=build /app/.venv /app/.venv
COPY --from=models /models /opt/erivator/models
ENV PATH=/app/.venv/bin:$PATH \
    PYTHONUNBUFFERED=1 \
    ERIVATOR_DATA_DIR=/data \
    ERIVATOR_MODELS_DIR=/opt/erivator/models \
    ERIVATOR_PORT=8080
USER erivator
VOLUME /data
EXPOSE 8080
HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
    CMD python -c "import os, urllib.request; urllib.request.urlopen('http://127.0.0.1:%s/api/health' % os.environ.get('ERIVATOR_PORT', '8080'), timeout=4)" || exit 1
CMD ["erivator-server"]
