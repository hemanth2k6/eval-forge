"""Experiment run creation, execution, idempotency, progress, and crash recovery."""

import logging
import random
import uuid
from collections.abc import Callable
from contextlib import nullcontext
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from typing import Any

import httpx
from openai import (
    APIConnectionError,
    APIStatusError,
    APITimeoutError,
    RateLimitError,
)
from openai.types.chat import ChatCompletionMessageParam
from sqlalchemy import case, func, or_, select, update
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from evalforge.config import Settings, get_settings
from evalforge.models.dataset import DatasetItem
from evalforge.models.experiment import Experiment
from evalforge.models.run import Run, RunResult, RunResultStatus, RunStatus
from evalforge.observability import metrics_registry
from evalforge.services.concurrency import ConcurrencyLimiter, GatewayConcurrencyLimitError
from evalforge.services.llm_client import LLMGatewayClient, LLMGatewayConfigError
from evalforge.services.prompt_template import PromptTemplateError, render_prompt

logger = logging.getLogger("evalforge.runner")

_RETRYABLE_STATUS_CODES = {408, 409, 429}

TaskDispatcher = Callable[[str], Any]


class RunNotFoundError(LookupError):
    """Raised when a requested Run does not exist."""


class ExperimentNotFoundError(LookupError):
    """Raised when a requested Experiment does not exist."""


class RunStateError(ValueError):
    """Raised when an operation is invalid for the run's current state."""


class RunDispatchError(RuntimeError):
    """Raised when enqueueing Celery tasks fails after persisting the run."""

    def __init__(self, message: str, *, run_id: uuid.UUID) -> None:
        super().__init__(message)
        self.run_id = run_id


@dataclass(frozen=True, slots=True)
class RunProgress:
    """Live aggregate progress and telemetry computed from `run_results`."""

    run_id: uuid.UUID
    status: RunStatus
    total_items: int
    pending_items: int
    running_items: int
    completed_items: int
    failed_items: int
    progress_pct: float
    cache_hits: int
    cache_hit_rate: float
    avg_latency_ms: float | None
    total_cost: Decimal
    prompt_tokens: int
    completion_tokens: int
    total_tokens: int
    started_at: datetime | None
    completed_at: datetime | None
    error_message: str | None


@dataclass(frozen=True, slots=True)
class ItemExecutionOutcome:
    """Result of processing a single `RunResult` item."""

    status: str  # "completed" | "skipped" | "retry" | "failed"
    error: str | None = None
    retryable: bool = False


@dataclass(frozen=True, slots=True)
class ResumeResult:
    """Summary of resuming a run."""

    run: Run
    requeued_count: int
    stale_recovered_count: int
    skipped_completed_count: int


def _utcnow() -> datetime:
    return datetime.now(UTC)


def compute_backoff_seconds(
    retry_index: int,
    *,
    base_seconds: float,
    max_seconds: float,
    jitter: bool = True,
) -> float:
    """Compute exponential backoff delay (seconds) for the given 0-based retry index."""
    delay = min(base_seconds * (2**retry_index), max_seconds)
    if jitter:
        delay += random.uniform(0.0, delay * 0.25)
    return delay


def is_retryable_error(exc: BaseException) -> bool:
    """Return True if an exception should be retried with backoff."""
    if isinstance(exc, (PromptTemplateError, LLMGatewayConfigError)):
        return False
    if isinstance(
        exc,
        (
            GatewayConcurrencyLimitError,
            APIConnectionError,
            APITimeoutError,
            RateLimitError,
            httpx.TimeoutException,
            httpx.TransportError,
        ),
    ):
        return True
    if isinstance(exc, APIStatusError):
        return exc.status_code in _RETRYABLE_STATUS_CODES or exc.status_code >= 500
    return False


def _to_decimal_cost(raw_value: Any) -> Decimal:
    if raw_value is None:
        return Decimal("0")
    return Decimal(str(raw_value)).quantize(Decimal("0.000001"))


def compute_run_progress(db: Session, run: Run) -> RunProgress:
    """Compute exact live run progress and metrics directly from `run_results`."""
    row = db.execute(
        select(
            func.count(RunResult.id),
            func.coalesce(
                func.sum(case((RunResult.status == RunResultStatus.PENDING, 1), else_=0)),
                0,
            ),
            func.coalesce(
                func.sum(case((RunResult.status == RunResultStatus.RUNNING, 1), else_=0)),
                0,
            ),
            func.coalesce(
                func.sum(case((RunResult.status == RunResultStatus.COMPLETED, 1), else_=0)),
                0,
            ),
            func.coalesce(
                func.sum(case((RunResult.status == RunResultStatus.FAILED, 1), else_=0)),
                0,
            ),
            func.coalesce(
                func.sum(
                    case(
                        (
                            (RunResult.status == RunResultStatus.COMPLETED)
                            & (RunResult.cache_hit.is_(True)),
                            1,
                        ),
                        else_=0,
                    )
                ),
                0,
            ),
            func.avg(
                case(
                    (RunResult.status == RunResultStatus.COMPLETED, RunResult.latency_ms),
                    else_=None,
                )
            ),
            func.coalesce(func.sum(RunResult.cost), 0),
            func.coalesce(func.sum(RunResult.prompt_tokens), 0),
            func.coalesce(func.sum(RunResult.completion_tokens), 0),
            func.coalesce(func.sum(RunResult.total_tokens), 0),
        ).where(RunResult.run_id == run.id)
    ).one()

    total_rows = int(row[0])
    total_items = run.total_items if run.total_items > 0 else total_rows
    pending_items = int(row[1])
    running_items = int(row[2])
    completed_items = int(row[3])
    failed_items = int(row[4])
    cache_hits = int(row[5])
    avg_latency_ms = float(row[6]) if row[6] is not None else None
    total_cost = _to_decimal_cost(row[7])
    prompt_tokens = int(row[8])
    completion_tokens = int(row[9])
    total_tokens = int(row[10])

    finished = completed_items + failed_items
    progress_pct = 100.0 if total_items == 0 else round((finished / total_items) * 100.0, 2)
    cache_hit_rate = (
        0.0 if completed_items == 0 else round(cache_hits / completed_items, 4)
    )

    return RunProgress(
        run_id=run.id,
        status=run.status,
        total_items=total_items,
        pending_items=pending_items,
        running_items=running_items,
        completed_items=completed_items,
        failed_items=failed_items,
        progress_pct=progress_pct,
        cache_hits=cache_hits,
        cache_hit_rate=cache_hit_rate,
        avg_latency_ms=round(avg_latency_ms, 3) if avg_latency_ms is not None else None,
        total_cost=total_cost,
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
        total_tokens=total_tokens,
        started_at=run.started_at,
        completed_at=run.completed_at,
        error_message=run.error_message,
    )


def build_summary_dict(progress: RunProgress) -> dict[str, Any]:
    """Serialize RunProgress metrics into the JSON `runs.summary` snapshot."""
    return {
        "total_items": progress.total_items,
        "completed_items": progress.completed_items,
        "failed_items": progress.failed_items,
        "cache_hits": progress.cache_hits,
        "cache_hit_rate": progress.cache_hit_rate,
        "avg_latency_ms": progress.avg_latency_ms,
        "total_cost": str(progress.total_cost),
        "prompt_tokens": progress.prompt_tokens,
        "completion_tokens": progress.completion_tokens,
        "total_tokens": progress.total_tokens,
    }


def finalize_run_if_complete(db: Session, run_id: uuid.UUID) -> Run | None:
    """Transition a run to COMPLETED/FAILED when no pending or running items remain."""
    run = db.get(Run, run_id)
    if run is None or run.status in (RunStatus.CANCELLED,):
        return run

    progress = compute_run_progress(db, run)
    if progress.pending_items > 0 or progress.running_items > 0:
        return run

    if progress.total_items > 0 and progress.completed_items == 0 and progress.failed_items > 0:
        final_status = RunStatus.FAILED
        error_message = f"All {progress.failed_items} dataset item(s) failed."
    else:
        final_status = RunStatus.COMPLETED
        error_message = (
            f"{progress.failed_items} of {progress.total_items} item(s) failed."
            if progress.failed_items > 0
            else None
        )

    now = _utcnow()
    summary = build_summary_dict(progress)
    db.execute(
        update(Run)
        .where(
            Run.id == run_id,
            Run.status.in_([RunStatus.PENDING, RunStatus.RUNNING]),
        )
        .values(
            status=final_status,
            summary=summary,
            error_message=error_message,
            started_at=run.started_at or now,
            completed_at=now,
        )
    )
    db.commit()
    db.refresh(run)
    return run


def start_experiment_run(
    db: Session,
    experiment_id: uuid.UUID,
    *,
    dispatcher: TaskDispatcher,
    model_override: str | None = None,
    prompt_template_override: str | None = None,
    params_override: dict[str, Any] | None = None,
    concurrency_override: int | None = None,
    idempotency_key: str | None = None,
    settings: Settings | None = None,
) -> tuple[Run, bool]:
    """Create a snapshot Run + RunResult rows and fan out one Celery task per item.

    Returns `(run, created)`. Replaying with an existing `(experiment_id, idempotency_key)`
    returns the existing run without dispatching duplicate tasks.
    """
    resolved_settings = settings or get_settings()
    experiment = db.get(Experiment, experiment_id)
    if experiment is None:
        raise ExperimentNotFoundError("Experiment not found.")

    normalized_key = idempotency_key.strip() if idempotency_key else None
    if normalized_key == "":
        normalized_key = None

    if normalized_key is not None:
        existing = db.scalar(
            select(Run).where(
                Run.experiment_id == experiment_id,
                Run.idempotency_key == normalized_key,
            )
        )
        if existing is not None:
            return existing, False

    resolved_model = (
        (model_override if model_override is not None else experiment.model)
        or resolved_settings.llm_gateway_default_model
    ).strip()
    if not resolved_model:
        raise RunStateError(
            "A model name must be set on the experiment, request, or LLM_GATEWAY_DEFAULT_MODEL."
        )

    merged_params = {**(experiment.params or {}), **(params_override or {})}
    resolved_concurrency = (
        concurrency_override
        if concurrency_override is not None
        else resolved_settings.llm_gateway_max_concurrency
    )

    item_ids = list(
        db.scalars(
            select(DatasetItem.id)
            .where(DatasetItem.dataset_id == experiment.dataset_id)
            .order_by(DatasetItem.created_at.asc(), DatasetItem.id.asc())
        ).all()
    )

    resolved_prompt_template = (
        prompt_template_override
        if prompt_template_override is not None
        else experiment.prompt_template
    )

    now = _utcnow()
    is_empty = len(item_ids) == 0
    run = Run(
        experiment_id=experiment.id,
        idempotency_key=normalized_key,
        status=RunStatus.COMPLETED if is_empty else RunStatus.PENDING,
        model=resolved_model,
        prompt_template=resolved_prompt_template,
        params=merged_params,
        concurrency=resolved_concurrency,
        total_items=len(item_ids),
        config={
            "dataset_id": str(experiment.dataset_id),
            "model": resolved_model,
            "params": merged_params,
            "concurrency": resolved_concurrency,
        },
        summary={},
        started_at=now if is_empty else None,
        completed_at=now if is_empty else None,
    )
    db.add(run)
    try:
        db.flush()
    except IntegrityError:
        db.rollback()
        if normalized_key is not None:
            existing = db.scalar(
                select(Run).where(
                    Run.experiment_id == experiment_id,
                    Run.idempotency_key == normalized_key,
                )
            )
            if existing is not None:
                return existing, False
        raise

    if is_empty:
        progress = compute_run_progress(db, run)
        run.summary = build_summary_dict(progress)
        db.commit()
        db.refresh(run)
        return run, True

    result_rows = [
        RunResult(
            run_id=run.id,
            dataset_item_id=item_id,
            status=RunResultStatus.PENDING,
        )
        for item_id in item_ids
    ]
    db.add_all(result_rows)
    db.commit()
    result_ids = [str(row.id) for row in result_rows]

    # Mark RUNNING before enqueueing so synchronous eager execution cannot be overwritten.
    db.execute(
        update(Run)
        .where(Run.id == run.id, Run.status == RunStatus.PENDING)
        .values(status=RunStatus.RUNNING, started_at=now, error_message=None)
    )
    db.commit()

    try:
        for result_id in result_ids:
            dispatcher(result_id)
    except Exception as exc:
        db.execute(
            update(Run)
            .where(Run.id == run.id, Run.status == RunStatus.RUNNING)
            .values(
                status=RunStatus.PENDING,
                error_message=f"Task dispatch interrupted: {exc}",
            )
        )
        db.commit()
        raise RunDispatchError(
            f"Run {run.id} persisted, but task dispatch failed: {exc}",
            run_id=run.id,
        ) from exc

    db.refresh(run)
    metrics_registry.inc_run_started()
    logger.info(
        "run.started",
        extra={
            "run_id": str(run.id),
            "experiment_id": str(experiment.id),
            "total_items": len(item_ids),
            "model": resolved_model,
        },
    )
    return run, True


def resume_run(
    db: Session,
    run_id: uuid.UUID,
    *,
    dispatcher: TaskDispatcher,
    retry_failed: bool = True,
    stale_after_seconds: int | None = None,
    settings: Settings | None = None,
) -> ResumeResult:
    """Recover stale/un-dispatched/failed items and enqueue only unfinished rows."""
    resolved_settings = settings or get_settings()
    run = db.get(Run, run_id)
    if run is None:
        raise RunNotFoundError("Run not found.")
    if run.status == RunStatus.CANCELLED:
        raise RunStateError("Cancelled runs cannot be resumed.")

    stale_seconds = (
        resolved_settings.run_stale_seconds if stale_after_seconds is None else stale_after_seconds
    )
    stale_cutoff = _utcnow() - timedelta(seconds=stale_seconds)

    completed_count = int(
        db.scalar(
            select(func.count(RunResult.id)).where(
                RunResult.run_id == run_id,
                RunResult.status == RunResultStatus.COMPLETED,
            )
        )
        or 0
    )

    stale_res = db.execute(
        update(RunResult)
        .where(
            RunResult.run_id == run_id,
            RunResult.status == RunResultStatus.RUNNING,
            or_(RunResult.locked_at.is_(None), RunResult.locked_at <= stale_cutoff),
        )
        .values(status=RunResultStatus.PENDING, locked_at=None)
    )
    stale_recovered = int(stale_res.rowcount or 0)

    if retry_failed:
        db.execute(
            update(RunResult)
            .where(
                RunResult.run_id == run_id,
                RunResult.status == RunResultStatus.FAILED,
            )
            .values(status=RunResultStatus.PENDING, locked_at=None)
        )

    pending_ids = [
        str(result_id)
        for result_id in db.scalars(
            select(RunResult.id)
            .where(
                RunResult.run_id == run_id,
                RunResult.status == RunResultStatus.PENDING,
            )
            .order_by(RunResult.created_at.asc(), RunResult.id.asc())
        ).all()
    ]
    db.commit()

    if not pending_ids:
        finalized = finalize_run_if_complete(db, run_id)
        assert finalized is not None
        return ResumeResult(
            run=finalized,
            requeued_count=0,
            stale_recovered_count=stale_recovered,
            skipped_completed_count=completed_count,
        )

    now = _utcnow()
    db.execute(
        update(Run)
        .where(Run.id == run_id)
        .values(
            status=RunStatus.RUNNING,
            started_at=run.started_at or now,
            completed_at=None,
            error_message=None,
        )
    )
    db.commit()

    try:
        for result_id in pending_ids:
            dispatcher(result_id)
    except Exception as exc:
        db.execute(
            update(Run)
            .where(Run.id == run_id, Run.status == RunStatus.RUNNING)
            .values(
                status=RunStatus.PENDING,
                error_message=f"Task resume dispatch interrupted: {exc}",
            )
        )
        db.commit()
        raise RunDispatchError(
            f"Run {run_id} resume dispatch failed: {exc}",
            run_id=run_id,
        ) from exc

    db.refresh(run)
    return ResumeResult(
        run=run,
        requeued_count=len(pending_ids),
        stale_recovered_count=stale_recovered,
        skipped_completed_count=completed_count,
    )


def _build_messages(
    rendered_prompt: str,
    params: dict[str, Any],
) -> list[ChatCompletionMessageParam]:
    messages: list[ChatCompletionMessageParam] = []
    system_prompt = params.get("system_prompt")
    if isinstance(system_prompt, str) and system_prompt.strip():
        messages.append({"role": "system", "content": system_prompt})
    messages.append({"role": "user", "content": rendered_prompt})
    return messages


def process_run_result(
    db: Session,
    run_result_id: uuid.UUID,
    *,
    llm_client: LLMGatewayClient,
    limiter: ConcurrencyLimiter | None = None,
    retries_used: int = 0,
    max_retries: int | None = None,
    settings: Settings | None = None,
) -> ItemExecutionOutcome:
    """Execute one dataset item idempotently with bounded concurrency and retry classification."""
    resolved_settings = settings or get_settings()
    resolved_max_retries = (
        resolved_settings.llm_gateway_max_task_retries if max_retries is None else max_retries
    )
    now = _utcnow()
    stale_cutoff = now - timedelta(seconds=resolved_settings.run_stale_seconds)

    claim = db.execute(
        update(RunResult)
        .where(
            RunResult.id == run_result_id,
            or_(
                RunResult.status.in_([RunResultStatus.PENDING, RunResultStatus.FAILED]),
                (
                    (RunResult.status == RunResultStatus.RUNNING)
                    & or_(RunResult.locked_at.is_(None), RunResult.locked_at <= stale_cutoff)
                ),
            ),
        )
        .values(
            status=RunResultStatus.RUNNING,
            attempts=RunResult.attempts + 1,
            locked_at=now,
            error=None,
        )
    )
    db.commit()
    if (claim.rowcount or 0) == 0:
        metrics_registry.record_run_item(status="skipped")
        return ItemExecutionOutcome(status="skipped")

    result = db.get(RunResult, run_result_id)
    if result is None:
        return ItemExecutionOutcome(status="skipped")

    run = db.get(Run, result.run_id)
    if run is None or run.status == RunStatus.CANCELLED:
        return ItemExecutionOutcome(status="skipped")

    if run.status == RunStatus.PENDING:
        db.execute(
            update(Run)
            .where(Run.id == run.id, Run.status == RunStatus.PENDING)
            .values(status=RunStatus.RUNNING, started_at=run.started_at or now)
        )
        db.commit()

    if result.dataset_item_id is None:
        err = "Dataset item was deleted before execution."
        result.status = RunResultStatus.FAILED
        result.locked_at = None
        result.error = err
        db.commit()
        finalize_run_if_complete(db, run.id)
        return ItemExecutionOutcome(status="failed", error=err, retryable=False)

    item = db.get(DatasetItem, result.dataset_item_id)
    if item is None:
        err = "Dataset item not found."
        result.status = RunResultStatus.FAILED
        result.locked_at = None
        result.error = err
        db.commit()
        finalize_run_if_complete(db, run.id)
        return ItemExecutionOutcome(status="failed", error=err, retryable=False)

    concurrency_limit = run.concurrency or resolved_settings.llm_gateway_max_concurrency
    context_mgr = (
        limiter.acquire(
            f"run:{run.id}",
            concurrency_limit,
            wait_seconds=resolved_settings.llm_gateway_concurrency_wait_seconds,
        )
        if limiter is not None
        else nullcontext()
    )

    try:
        rendered = render_prompt(
            run.prompt_template,
            item.input,
            expected_output=item.expected_output,
            metadata=item.metadata_,
        )
        messages = _build_messages(rendered, run.params or {})
        with context_mgr:
            response = llm_client.chat_completion(
                messages,
                model=run.model,
                params=run.params or {},
                max_retries=0,
            )
    except Exception as exc:
        retryable = is_retryable_error(exc)
        error_text = str(exc)
        if retryable and retries_used < resolved_max_retries:
            result.status = RunResultStatus.PENDING
            result.locked_at = None
            result.error = error_text
            db.commit()
            metrics_registry.record_run_item(status="retry")
            logger.warning(
                "run.item_retry",
                extra={"run_id": str(run.id), "run_result_id": str(result.id), "error": error_text},
            )
            return ItemExecutionOutcome(status="retry", error=error_text, retryable=True)

        result.status = RunResultStatus.FAILED
        result.locked_at = None
        result.error = error_text
        db.commit()
        metrics_registry.record_run_item(status="failed")
        logger.error(
            "run.item_failed",
            extra={
                "run_id": str(run.id),
                "run_result_id": str(result.id),
                "retryable": retryable,
                "error": error_text,
            },
        )
        finalize_run_if_complete(db, run.id)
        return ItemExecutionOutcome(status="failed", error=error_text, retryable=retryable)

    result.status = RunResultStatus.COMPLETED
    result.locked_at = None
    result.output = response.content
    result.latency_ms = response.latency_ms
    result.prompt_tokens = response.prompt_tokens
    result.completion_tokens = response.completion_tokens
    result.total_tokens = response.total_tokens
    result.cost = (
        response.cost.quantize(Decimal("0.000001")) if response.cost is not None else None
    )
    result.cache_hit = response.cache_hit
    result.error = None
    db.commit()
    metrics_registry.record_run_item(
        status="completed",
        cache_hit=response.cache_hit,
        cost=result.cost,
    )
    logger.info(
        "run.item_completed",
        extra={
            "run_id": str(run.id),
            "run_result_id": str(result.id),
            "latency_ms": round(response.latency_ms, 2),
            "cache_hit": response.cache_hit,
            "cost": str(result.cost) if result.cost is not None else None,
        },
    )

    finalize_run_if_complete(db, run.id)
    return ItemExecutionOutcome(status="completed")
