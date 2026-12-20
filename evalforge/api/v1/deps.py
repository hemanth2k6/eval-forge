"""Shared FastAPI route dependencies and helpers."""

from collections.abc import Callable
from typing import Annotated

from fastapi import Depends, HTTPException
from sqlalchemy.orm import Session

from evalforge.config import Settings, get_settings
from evalforge.db.session import get_db
from evalforge.services.experiment_runner import TaskDispatcher
from evalforge.services.llm_client import LLMGatewayClient, get_llm_client
from evalforge.tasks.experiment_tasks import execute_run_item_task

DbSession = Annotated[Session, Depends(get_db)]
AppSettings = Annotated[Settings, Depends(get_settings)]
LLMClientFactory = Callable[[], LLMGatewayClient]


def get_task_dispatcher() -> TaskDispatcher:
    """Return the default Celery task dispatcher for experiment items."""
    return lambda run_result_id: execute_run_item_task.delay(run_result_id)


def get_llm_client_factory() -> LLMClientFactory:
    """Return a lazy factory so deterministic-only endpoints do not require gateway config."""
    return get_llm_client


DispatcherDep = Annotated[TaskDispatcher, Depends(get_task_dispatcher)]
LLMClientFactoryDep = Annotated[LLMClientFactory, Depends(get_llm_client_factory)]


def resolve_page_limit(limit: int | None, settings: Settings) -> int:
    """Resolve optional pagination limit and enforce the configured ceiling."""
    resolved = settings.default_page_limit if limit is None else limit
    if resolved > settings.max_page_limit:
        raise HTTPException(
            status_code=422,
            detail=f"limit must be <= {settings.max_page_limit}.",
        )
    return resolved
