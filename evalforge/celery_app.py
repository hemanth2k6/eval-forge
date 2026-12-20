"""Celery application configured with Redis broker and crash-safe task settings."""

from celery import Celery

from evalforge.config import get_settings


def create_celery_app() -> Celery:
    """Build and configure the Celery instance from application settings."""
    settings = get_settings()
    app = Celery(
        "evalforge",
        broker=settings.celery_broker_url,
        backend=settings.celery_result_backend,
        include=["evalforge.tasks.experiment_tasks"],
    )
    app.conf.update(
        task_serializer="json",
        result_serializer="json",
        accept_content=["json"],
        timezone="UTC",
        enable_utc=True,
        task_acks_late=True,
        task_reject_on_worker_lost=True,
        worker_prefetch_multiplier=1,
        broker_connection_retry_on_startup=True,
        task_always_eager=settings.celery_task_always_eager,
        task_eager_propagates=False,
    )
    return app


celery_app = create_celery_app()
