"""Run status, progress, result listing, and resume endpoints."""

import uuid
from typing import Annotated

from fastapi import APIRouter, HTTPException, Query, status
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from evalforge.api.v1.deps import (
    AppSettings,
    DbSession,
    DispatcherDep,
    LLMClientFactoryDep,
    resolve_page_limit,
)
from evalforge.metrics import (
    MetricConfigError,
    MetricKind,
    MetricNotFoundError,
    MetricSpec,
    compare_runs,
    default_registry,
    evaluate_run,
)
from evalforge.models.run import Run, RunResult, RunResultStatus, RunStatus
from evalforge.schemas.common import PaginatedResponse
from evalforge.schemas.metric import (
    MetricAggregateRead,
    RunCompareRequest,
    RunComparisonResponse,
    RunEvaluateRequest,
    RunEvaluationResponse,
)
from evalforge.schemas.run import (
    RunProgressRead,
    RunRead,
    RunResultRead,
    RunResumeRequest,
    RunResumeResponse,
)
from evalforge.services.experiment_runner import (
    RunDispatchError,
    RunNotFoundError,
    RunStateError,
    compute_run_progress,
    resume_run,
)
from evalforge.services.llm_client import LLMGatewayConfigError

router = APIRouter(prefix="/runs", tags=["runs"])


def _get_run_or_404(db: Session, run_id: uuid.UUID) -> Run:
    run = db.get(Run, run_id)
    if run is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Run not found.",
        )
    return run


@router.get("", response_model=PaginatedResponse[RunRead])
def list_runs(
    db: DbSession,
    settings: AppSettings,
    experiment_id: Annotated[uuid.UUID | None, Query()] = None,
    run_status: Annotated[RunStatus | None, Query(alias="status")] = None,
    limit: Annotated[int | None, Query(ge=1)] = None,
    offset: Annotated[int, Query(ge=0)] = 0,
) -> PaginatedResponse[RunRead]:
    """List experiment runs, optionally filtered by experiment_id or status."""
    page_limit = resolve_page_limit(limit, settings)

    count_stmt = select(func.count()).select_from(Run)
    list_stmt = select(Run)
    if experiment_id is not None:
        count_stmt = count_stmt.where(Run.experiment_id == experiment_id)
        list_stmt = list_stmt.where(Run.experiment_id == experiment_id)
    if run_status is not None:
        count_stmt = count_stmt.where(Run.status == run_status)
        list_stmt = list_stmt.where(Run.status == run_status)

    total = db.scalar(count_stmt) or 0
    rows = db.scalars(
        list_stmt.order_by(Run.created_at.desc(), Run.id.asc())
        .limit(page_limit)
        .offset(offset)
    ).all()
    return PaginatedResponse(
        items=[RunRead.model_validate(row) for row in rows],
        total=total,
        limit=page_limit,
        offset=offset,
    )


@router.post("/compare", response_model=RunComparisonResponse)
def compare_experiment_runs(
    payload: RunCompareRequest,
    db: DbSession,
    llm_client_factory: LLMClientFactoryDep,
) -> RunComparisonResponse:
    """Pairwise-compare two runs using position-swap LLM judging."""
    try:
        llm_client = llm_client_factory()
        report = compare_runs(
            db,
            payload.run_a_id,
            payload.run_b_id,
            llm_client=llm_client,
            metric_name=payload.metric_name,
            alias=payload.alias,
            config=payload.config,
        )
    except (RunNotFoundError, MetricNotFoundError) as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc
    except (MetricConfigError, LLMGatewayConfigError) as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc

    return RunComparisonResponse.model_validate(report)


@router.get("/{run_id}", response_model=RunRead)
def get_run(run_id: uuid.UUID, db: DbSession) -> Run:
    """Fetch a single run by ID."""
    return _get_run_or_404(db, run_id)


@router.get("/{run_id}/progress", response_model=RunProgressRead)
def get_run_progress(run_id: uuid.UUID, db: DbSession) -> RunProgressRead:
    """Return live progress counts and aggregate latency/cost/cache telemetry."""
    run = _get_run_or_404(db, run_id)
    progress = compute_run_progress(db, run)
    return RunProgressRead.model_validate(progress)


@router.get("/{run_id}/results", response_model=PaginatedResponse[RunResultRead])
def list_run_results(
    run_id: uuid.UUID,
    db: DbSession,
    settings: AppSettings,
    result_status: Annotated[RunResultStatus | None, Query(alias="status")] = None,
    limit: Annotated[int | None, Query(ge=1)] = None,
    offset: Annotated[int, Query(ge=0)] = 0,
) -> PaginatedResponse[RunResultRead]:
    """List per-item results for a run."""
    _get_run_or_404(db, run_id)
    page_limit = resolve_page_limit(limit, settings)

    count_stmt = select(func.count()).select_from(RunResult).where(RunResult.run_id == run_id)
    list_stmt = select(RunResult).where(RunResult.run_id == run_id)
    if result_status is not None:
        count_stmt = count_stmt.where(RunResult.status == result_status)
        list_stmt = list_stmt.where(RunResult.status == result_status)

    total = db.scalar(count_stmt) or 0
    rows = db.scalars(
        list_stmt.order_by(RunResult.created_at.asc(), RunResult.id.asc())
        .limit(page_limit)
        .offset(offset)
    ).all()
    return PaginatedResponse(
        items=[RunResultRead.model_validate(row) for row in rows],
        total=total,
        limit=page_limit,
        offset=offset,
    )


@router.post("/{run_id}/resume", response_model=RunResumeResponse)
def resume_experiment_run(
    run_id: uuid.UUID,
    db: DbSession,
    settings: AppSettings,
    dispatcher: DispatcherDep,
    payload: RunResumeRequest | None = None,
) -> RunResumeResponse:
    """Resume a crashed, stalled, or partially failed run without re-running completed items."""
    body = payload or RunResumeRequest()
    try:
        outcome = resume_run(
            db,
            run_id,
            dispatcher=dispatcher,
            retry_failed=body.retry_failed,
            stale_after_seconds=body.stale_after_seconds,
            settings=settings,
        )
    except RunNotFoundError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc
    except RunStateError as exc:
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail=str(exc)) from exc
    except RunDispatchError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail={"message": str(exc), "run_id": str(exc.run_id)},
        ) from exc

    return RunResumeResponse(
        run_id=outcome.run.id,
        status=outcome.run.status,
        requeued_count=outcome.requeued_count,
        stale_recovered_count=outcome.stale_recovered_count,
        skipped_completed_count=outcome.skipped_completed_count,
    )


def _needs_llm_gateway(specs: list[MetricSpec]) -> bool:
    for spec in specs:
        metric = default_registry.get(spec.name)
        if metric.kind != MetricKind.DETERMINISTIC or metric.name == "embedding_similarity":
            return True
    return False


@router.post("/{run_id}/evaluate", response_model=RunEvaluationResponse)
def evaluate_experiment_run(
    run_id: uuid.UUID,
    payload: RunEvaluateRequest,
    db: DbSession,
    llm_client_factory: LLMClientFactoryDep,
) -> RunEvaluationResponse:
    """Score completed items of a run with deterministic and/or LLM judge metrics."""
    specs = [
        MetricSpec(name=item.name, alias=item.alias, config=item.config)
        for item in payload.metrics
    ]
    try:
        llm_client = llm_client_factory() if _needs_llm_gateway(specs) else None
        report = evaluate_run(db, run_id, specs, llm_client=llm_client)
    except (RunNotFoundError, MetricNotFoundError) as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc
    except (MetricConfigError, LLMGatewayConfigError) as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc

    return RunEvaluationResponse(
        run_id=report.run_id,
        metrics={
            key: MetricAggregateRead.model_validate(agg)
            for key, agg in report.metrics.items()
        },
    )
