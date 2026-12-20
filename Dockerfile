# syntax=docker/dockerfile:1

FROM python:3.12-slim AS builder

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /build

RUN python -m venv /opt/venv
ENV PATH="/opt/venv/bin:$PATH"

COPY pyproject.toml README.md ./
COPY evalforge ./evalforge

RUN pip install --upgrade pip && pip install .


FROM python:3.12-slim AS runtime

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PATH="/opt/venv/bin:$PATH" \
    PORT=8000 \
    RUN_MIGRATIONS=true

WORKDIR /app

COPY --from=builder /opt/venv /opt/venv
COPY evalforge ./evalforge
COPY alembic.ini ./
COPY alembic ./alembic
COPY prompts ./prompts

RUN addgroup --system evalforge \
    && adduser --system --ingroup evalforge evalforge \
    && chown -R evalforge:evalforge /app

USER evalforge

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=15s --retries=3 \
    CMD python -c "import os, urllib.request; urllib.request.urlopen('http://127.0.0.1:' + os.environ.get('PORT', '8000') + '/health', timeout=3)"

CMD ["sh", "-c", "if [ \"$RUN_MIGRATIONS\" = \"true\" ]; then alembic upgrade head; fi && uvicorn evalforge.main:app --host 0.0.0.0 --port ${PORT:-8000}"]
