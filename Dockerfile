# syntax=docker/dockerfile:1.10

# ==============================================================================
# Base Python 3.15 image with uv
# ==============================================================================
FROM python:3.15-slim AS base

COPY --from=ghcr.io/astral-sh/uv:latest /uv /uvx /usr/local/bin/

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_PYTHON_DOWNLOADS=never \
    PATH="/app/.venv/bin:$PATH"

WORKDIR /app

# Create unprivileged application user
RUN groupadd --gid 10001 appgroup \
    && useradd --uid 10001 --gid appgroup --shell /usr/sbin/nologin --create-home appuser

# ==============================================================================
# Service-specific dependency builders (strict dependency isolation)
# ==============================================================================
FROM base AS builder-syncer
COPY pyproject.toml uv.lock README.md LICENSE ./
COPY src/shared ./src/shared
COPY src/syncer ./src/syncer
RUN mkdir -p src/indexer src/tg_bot \
    && touch src/indexer/__init__.py src/tg_bot/__init__.py \
    && uv sync --locked --no-dev --no-editable --extra syncer

FROM base AS builder-indexer
COPY pyproject.toml uv.lock README.md LICENSE ./
COPY src/shared ./src/shared
COPY src/indexer ./src/indexer
RUN mkdir -p src/syncer src/tg_bot \
    && touch src/syncer/__init__.py src/tg_bot/__init__.py \
    && uv sync --locked --no-dev --no-editable --extra indexer

FROM base AS builder-bot
COPY pyproject.toml uv.lock README.md LICENSE ./
COPY src/shared ./src/shared
COPY src/tg_bot ./src/tg_bot
RUN mkdir -p src/syncer src/indexer \
    && touch src/syncer/__init__.py src/indexer/__init__.py \
    && uv sync --locked --no-dev --no-editable --extra bot

# ==============================================================================
# Runtime Targets
# ==============================================================================
FROM base AS syncer
COPY --from=builder-syncer --chown=appuser:appgroup /app/.venv /app/.venv
USER appuser
ENTRYPOINT ["python", "-m", "syncer"]

FROM base AS indexer
COPY --from=builder-indexer --chown=appuser:appgroup /app/.venv /app/.venv
USER appuser
ENTRYPOINT ["python", "-m", "indexer"]

FROM base AS tg-bot
COPY --from=builder-bot --chown=appuser:appgroup /app/.venv /app/.venv
USER appuser
ENTRYPOINT ["python", "-m", "tg_bot"]

# Isolated test runner; never mounts the real config, secrets or corpus.
FROM base AS tests
COPY pyproject.toml uv.lock README.md LICENSE ./
COPY src ./src
COPY tests ./tests
COPY migrations ./migrations
COPY scripts/install.py ./scripts/install.py
RUN uv sync --locked --all-extras
USER appuser
ENTRYPOINT ["python", "-m", "pytest"]
