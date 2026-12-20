FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /app

COPY pyproject.toml ./
COPY evalforge ./evalforge
COPY alembic.ini ./
COPY alembic ./alembic

RUN pip install --upgrade pip && pip install . \
    && addgroup --system evalforge \
    && adduser --system --ingroup evalforge evalforge \
    && chown -R evalforge:evalforge /app

USER evalforge

EXPOSE 8000

CMD ["sh", "-c", "alembic upgrade head && uvicorn evalforge.main:app --host 0.0.0.0 --port 8000"]
