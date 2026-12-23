# syntax=docker/dockerfile:1
# Build context = repository root:  docker build -f backend/Dockerfile .

# ---------- build: deps, stats DB, embedding model ----------
FROM python:3.12-slim AS builder
COPY --from=ghcr.io/astral-sh/uv:0.11.17 /uv /bin/uv
ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_PYTHON_DOWNLOADS=0 \
    DATA_DIR=/app/data \
    EMBEDDING_CACHE_DIR=/app/models
WORKDIR /app

# deps first (cached until pyproject/uv.lock change)
COPY backend/pyproject.toml backend/uv.lock ./
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --locked --no-dev --no-install-project

COPY backend/app ./app
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --locked --no-dev --no-editable

# Bake the embedding model in, so the API never downloads at runtime (cold starts, offline).
RUN .venv/bin/python -m app.ingest download-model

# Build the stats DB from the raw CSVs (offline, deterministic: same files -> same version).
COPY data/raw ./data/raw
RUN .venv/bin/python -m app.ingest build-db

# ---------- runtime: slim, non-root ----------
FROM python:3.12-slim AS runtime
RUN useradd --create-home --uid 10001 appuser
WORKDIR /app

# AWS Lambda Web Adapter: a Lambda extension that turns Lambda invocations into plain HTTP
# calls to uvicorn (incl. response streaming for SSE). Lambda starts it from /opt/extensions;
# everywhere else (Docker, Render) it is an unused file. Configured by AWS_LWA_* env vars.
COPY --from=public.ecr.aws/awsguru/aws-lambda-adapter:1.1.0 /lambda-adapter /opt/extensions/lambda-adapter
COPY --from=builder --chown=appuser:appuser /app/.venv /app/.venv
COPY --from=builder --chown=appuser:appuser /app/models /app/models
COPY --from=builder --chown=appuser:appuser /app/data/processed /app/data/processed

ENV PATH="/app/.venv/bin:$PATH" \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    ENVIRONMENT=production \
    DATA_DIR=/app/data \
    EMBEDDING_CACHE_DIR=/app/models \
    HF_HUB_OFFLINE=1 \
    PORT=8000

USER appuser
EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=3s --start-period=20s --retries=3 \
    CMD python -c "import os,urllib.request; urllib.request.urlopen(f'http://127.0.0.1:{os.environ[\"PORT\"]}/health', timeout=2)"

# PORT is set by Render / Lambda Web Adapter. Client IPs behind a proxy come from
# X-Forwarded-For via TRUSTED_PROXY_HOPS (set it to 1 there), not from uvicorn.
CMD ["sh", "-c", "exec uvicorn app.main:app --host 0.0.0.0 --port ${PORT} --no-server-header --timeout-graceful-shutdown 20"]
