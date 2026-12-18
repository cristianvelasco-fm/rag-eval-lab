FROM ghcr.io/charmbracelet/vhs:v0.10.0

RUN apt-get update --allow-releaseinfo-change \
    && apt-get install -y --no-install-recommends python3 python3-venv make curl jq ca-certificates \
    && rm -rf /var/lib/apt/lists/*

COPY --from=ghcr.io/astral-sh/uv:0.14.0 /uv /usr/local/bin/uv

# Locked runtime dependencies only; the project itself is used from a copy of the
# checkout through PYTHONPATH (see demo.tape).
COPY pyproject.toml uv.lock /build/
RUN cd /build \
    && UV_PROJECT_ENVIRONMENT=/opt/venv UV_PYTHON_DOWNLOADS=0 \
       uv sync --frozen --no-dev --no-install-project

WORKDIR /repo
# Regenerate with: see demo/README.md
