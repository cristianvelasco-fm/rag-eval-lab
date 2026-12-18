# syntax=docker/dockerfile:1

FROM python:3.15-slim AS builder
COPY --from=ghcr.io/astral-sh/uv:0.14.0 /uv /usr/local/bin/uv
ENV UV_COMPILE_BYTECODE=1 UV_LINK_MODE=copy UV_PYTHON_DOWNLOADS=0
WORKDIR /app

# Dependencies first: this layer is rebuilt only when pyproject.toml or uv.lock change.
COPY pyproject.toml uv.lock ./
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --frozen --no-dev --no-editable --no-install-project

# Then the project itself, installed (not editable) into the same environment.
COPY README.md LICENSE ./
COPY src ./src
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --frozen --no-dev --no-editable

FROM python:3.15-slim AS runtime
LABEL org.opencontainers.image.source="https://github.com/cristianvelasco-fm/rag-eval-lab" \
      org.opencontainers.image.licenses="MIT"

# Fixed UID so that named volumes keep a stable owner across rebuilds. The home directory
# must exist: the model downloader writes its own bookkeeping files there.
RUN useradd --system --uid 10001 --create-home --shell /usr/sbin/nologin app \
    && mkdir -p /data /cache/fastembed \
    && chown -R app:app /data /cache

ENV PATH=/app/.venv/bin:$PATH \
    PYTHONUNBUFFERED=1 \
    RAG_DATA_DIR=/data \
    FASTEMBED_CACHE_PATH=/cache/fastembed

WORKDIR /app
COPY --from=builder /app/.venv ./.venv
COPY alembic.ini ./
COPY migrations ./migrations

USER app
EXPOSE 8000
CMD ["python", "-m", "rag_eval_lab.api"]
