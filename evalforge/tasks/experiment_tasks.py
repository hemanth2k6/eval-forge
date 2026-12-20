"""Celery task executing a single dataset item against the LLM Gateway."""

import uuid
from functools import lru_cache

from celery import Task
from redis import Redis

from evalforge.celery_app import celery_app
from evalforge.config import get_settings
from evalforge.db.session import get_session_factory
from evalforge.services.concurrency import (
    ConcurrencyLimiter,
    LocalConcurrencyLimiter,
    RedisConcurrencyLimiter,
)
from evalforge.services.experiment_runner import compute_backoff_seconds, process_run_result
from evalforge.services.llm_client import get_llm_client


@lru_cache
def get_concurrency_limiter() -> ConcurrencyLimiter:
    """Return a Redis-backed limiter (or in-process fallback when running eagerly)."""
    settings = get_settings()
    if settings.celery_task_always_eager:
        return LocalConcurrencyLimiter()
    redis_client = Redis.from_url(settings.celery_broker_url, decode_responses=False)
    lease_seconds = max(60.0, settings.llm_gateway_timeout_seconds * 2.0)
    return RedisConcurrencyLimiter(redis_client, lease_seconds=lease_seconds)


@celery_app.task(
    bind=True,
    name="evalforge.tasks.execute_run_item",
)
def execute_run_item_task(self: Task, run_result_id: str) -> str:
    """Execute one `RunResult` with bounded concurrency, retries, and backoff."""
    settings = get_settings()
    session = get_session_factory()()
    try:
        outcome = process_run_result(
            session,
            uuid.UUID(run_result_id),
            llm_client=get_llm_client(),
            limiter=get_concurrency_limiter(),
            retries_used=int(self.request.retries or 0),
            max_retries=settings.llm_gateway_max_task_retries,
            settings=settings,
        )
    finally:
        session.close()

    if outcome.status == "retry":
        countdown = compute_backoff_seconds(
            int(self.request.retries or 0),
            base_seconds=settings.llm_gateway_retry_backoff_seconds,
            max_seconds=settings.llm_gateway_retry_max_backoff_seconds,
        )
        raise self.retry(
            exc=RuntimeError(outcome.error or "Retryable gateway failure"),
            countdown=countdown,
            max_retries=settings.llm_gateway_max_task_retries,
        )

    return outcome.status
