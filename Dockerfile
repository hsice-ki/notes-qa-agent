# Python 3.11 slim base, pinned to a patch tag.
FROM python:3.11.14-slim-bookworm

# uv pinned to the same version CI uses.
COPY --from=ghcr.io/astral-sh/uv:0.13.6 /uv /uvx /bin/

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_COMPILE_BYTECODE=1

WORKDIR /app

# Dependencies first, so code edits do not reinstall them.
COPY pyproject.toml uv.lock ./
RUN uv sync --frozen --no-dev

COPY agent/ ./agent/
COPY fixtures/ ./fixtures/

# Non-root user. Only /app/data is writable by it.
RUN useradd --create-home --uid 1000 agent \
    && mkdir -p /app/data \
    && chown agent:agent /app/data
USER agent

ENV DATA_DIR=/app/data \
    FIXTURES_PATH=/app/fixtures/notes.json

# Arguments after the image name go to the CLI: ask "...", resume <thread_id>, web, --help.
# Web UI port (docker compose up web). Published to loopback only by docker-compose.yml.
EXPOSE 8000

ENTRYPOINT ["/app/.venv/bin/python", "-m", "agent"]
