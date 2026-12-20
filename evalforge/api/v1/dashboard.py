"""Dashboard read APIs for experiments overview, trends, and run drill-down."""

import statistics
import uuid
from datetime import datetime
from decimal import Decimal
from typing import Annotated, Any

from fastapi import APIRouter, HTTPException, Query, status
from pydantic import BaseModel
from sqlalchemy import select
from sqlalchemy.orm import Session

from evalforge.api.v1.deps import DbSession
from evalforge.models.dataset import Dataset
from evalforge.models.experiment import Experiment
from evalforge.models.project import Project
from evalforge.models.run import Run, RunResult, RunResultStatus, RunStatus
from evalforge.services.experiment_runner import compute_run_progress
from evalforge.services.stats import percentile

router = APIRouter(prefix="/dashboard", tags=["dashboard"])


class DashboardExperimentSummary(BaseModel):
    id: uuid.UUID
    project_id: uuid.UUID
    project_name: str
    dataset_id: uuid.UUID
    dataset_name: str
    name: str
    model: str
    run_count: int
    latest_run_id: uuid.UUID | None
    latest_run_status: RunStatus | None
    latest_run_at: datetime | None
    latest_total_cost: Decimal | None
    latest_p50_latency_ms: float | None
    latest_p95_latency_ms: float | None
    latest_cache_hit_rate: float | None
    latest_metrics: dict[str, float]


class TrendPoint(BaseModel):
    run_id: uuid.UUID
    label: str
    created_at: datetime
    status: RunStatus
    model: str | None
    completed_items: int
    failed_items: int
    total_items: int
    total_cost: Decimal
    avg_latency_ms: float | None
    p50_latency_ms: float | None
    p95_latency_ms: float | None
    cache_hit_rate: float
    metrics: dict[str, float]


class ExperimentTrendsResponse(BaseModel):
    experiment_id: uuid.UUID
    experiment_name: str
    project_id: uuid.UUID
    project_name: str
    dataset_name: str
    model: str
    prompt_template: str
    metric_names: list[str]
    points: list[TrendPoint]


class DrilldownItem(BaseModel):
    result_id: uuid.UUID
    dataset_item_id: uuid.UUID | None
    status: RunResultStatus
    attempts: int
    input: Any
    expected_output: Any | None
    metadata: dict[str, Any]
    output: Any | None
    scores: dict[str, Any]
    latency_ms: float | None
    cost: Decimal | None
    cache_hit: bool
    prompt_tokens: int | None
    completion_tokens: int | None
    total_tokens: int | None
    error: str | None


class RunDrilldownResponse(BaseModel):
    run_id: uuid.UUID
    experiment_id: uuid.UUID
    experiment_name: str
    project_name: str
    status: RunStatus
    model: str | None
    prompt_template: str
    params: dict[str, Any]
    created_at: datetime
    started_at: datetime | None
    completed_at: datetime | None
    error_message: str | None
    total_items: int
    completed_items: int
    failed_items: int
    pending_items: int
    running_items: int
    progress_pct: float
    cache_hits: int
    cache_hit_rate: float
    avg_latency_ms: float | None
    p50_latency_ms: float | None
    p95_latency_ms: float | None
    total_cost: Decimal
    prompt_tokens: int
    completion_tokens: int
    total_tokens: int
    metrics: dict[str, float]
    items: list[DrilldownItem]


def _extract_numeric_score(entry: Any) -> float | None:
    if isinstance(entry, dict):
        raw = entry.get("score")
        if isinstance(raw, bool) or not isinstance(raw, (int, float)):
            return None
        return float(raw)
    if not isinstance(entry, bool) and isinstance(entry, (int, float)):
        return float(entry)
    return None


def _summarize_run_rows(rows: list[RunResult]) -> tuple[
    float | None,
    float | None,
    float | None,
    Decimal,
    float,
    dict[str, float],
]:
    completed = [row for row in rows if row.status == RunResultStatus.COMPLETED]
    latencies = [float(row.latency_ms) for row in completed if row.latency_ms is not None]
    avg_lat = round(statistics.fmean(latencies), 2) if latencies else None
    p50_lat = round(percentile(latencies, 50.0), 2) if latencies else None
    p95_lat = round(percentile(latencies, 95.0), 2) if latencies else None

    total_cost = sum(
        (Decimal(str(row.cost)) for row in rows if row.cost is not None),
        Decimal("0"),
    ).quantize(Decimal("0.000001"))
    cache_rate = (
        round(sum(1 for row in completed if row.cache_hit) / len(completed), 4)
        if completed
        else 0.0
    )

    by_metric: dict[str, list[float]] = {}
    for row in completed:
        if not isinstance(row.scores, dict):
            continue
        for key, entry in row.scores.items():
            val = _extract_numeric_score(entry)
            if val is not None:
                by_metric.setdefault(key, []).append(val)

    metric_means = {
        key: round(statistics.fmean(vals), 4)
        for key, vals in sorted(by_metric.items())
        if vals
    }
    return avg_lat, p50_lat, p95_lat, total_cost, cache_rate, metric_means


def _load_run_results_map(
    db: Session,
    run_ids: list[uuid.UUID],
) -> dict[uuid.UUID, list[RunResult]]:
    if not run_ids:
        return {}
    rows = db.scalars(
        select(RunResult)
        .where(RunResult.run_id.in_(run_ids))
        .order_by(RunResult.created_at.asc(), RunResult.id.asc())
    ).all()
    grouped: dict[uuid.UUID, list[RunResult]] = {}
    for row in rows:
        grouped.setdefault(row.run_id, []).append(row)
    return grouped


@router.get("/experiments", response_model=list[DashboardExperimentSummary])
def list_dashboard_experiments(
    db: DbSession,
    project_id: Annotated[uuid.UUID | None, Query()] = None,
) -> list[DashboardExperimentSummary]:
    """Return experiments with latest run health, latency, cost, and metric means."""
    stmt = (
        select(Experiment, Project.name, Dataset.name)
        .join(Project, Project.id == Experiment.project_id)
        .join(Dataset, Dataset.id == Experiment.dataset_id)
        .order_by(Experiment.created_at.desc(), Experiment.id.asc())
    )
    if project_id is not None:
        stmt = stmt.where(Experiment.project_id == project_id)

    rows = db.execute(stmt).all()
    exp_ids = [exp.id for exp, _, _ in rows]
    runs_by_exp: dict[uuid.UUID, list[Run]] = {}
    latest_run_ids: list[uuid.UUID] = []
    if exp_ids:
        all_runs = db.scalars(
            select(Run)
            .where(Run.experiment_id.in_(exp_ids))
            .order_by(Run.created_at.desc(), Run.id.desc())
        ).all()
        for run in all_runs:
            runs_by_exp.setdefault(run.experiment_id, []).append(run)
        latest_run_ids = [runs[0].id for runs in runs_by_exp.values() if runs]

    results_by_run = _load_run_results_map(db, latest_run_ids)

    summaries: list[DashboardExperimentSummary] = []
    for exp, project_name, dataset_name in rows:
        exp_runs = runs_by_exp.get(exp.id, [])
        latest = exp_runs[0] if exp_runs else None
        if latest is not None:
            _avg, p50, p95, cost, cache_rate, metric_means = _summarize_run_rows(
                results_by_run.get(latest.id, [])
            )
            summaries.append(
                DashboardExperimentSummary(
                    id=exp.id,
                    project_id=exp.project_id,
                    project_name=project_name,
                    dataset_id=exp.dataset_id,
                    dataset_name=dataset_name,
                    name=exp.name,
                    model=exp.model,
                    run_count=len(exp_runs),
                    latest_run_id=latest.id,
                    latest_run_status=latest.status,
                    latest_run_at=latest.created_at,
                    latest_total_cost=cost,
                    latest_p50_latency_ms=p50,
                    latest_p95_latency_ms=p95,
                    latest_cache_hit_rate=cache_rate,
                    latest_metrics=metric_means,
                )
            )
        else:
            summaries.append(
                DashboardExperimentSummary(
                    id=exp.id,
                    project_id=exp.project_id,
                    project_name=project_name,
                    dataset_id=exp.dataset_id,
                    dataset_name=dataset_name,
                    name=exp.name,
                    model=exp.model,
                    run_count=0,
                    latest_run_id=None,
                    latest_run_status=None,
                    latest_run_at=None,
                    latest_total_cost=None,
                    latest_p50_latency_ms=None,
                    latest_p95_latency_ms=None,
                    latest_cache_hit_rate=None,
                    latest_metrics={},
                )
            )
    return summaries


@router.get("/experiments/{experiment_id}/trends", response_model=ExperimentTrendsResponse)
def get_experiment_trends(
    experiment_id: uuid.UUID,
    db: DbSession,
) -> ExperimentTrendsResponse:
    """Return chronological run metrics, cost, and latency series for dashboard charts."""
    row = db.execute(
        select(Experiment, Project.name, Dataset.name)
        .join(Project, Project.id == Experiment.project_id)
        .join(Dataset, Dataset.id == Experiment.dataset_id)
        .where(Experiment.id == experiment_id)
    ).one_or_none()
    if row is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Experiment not found.",
        )
    experiment, project_name, dataset_name = row

    runs = list(
        db.scalars(
            select(Run)
            .where(Run.experiment_id == experiment_id)
            .order_by(Run.created_at.asc(), Run.id.asc())
        ).all()
    )
    results_by_run = _load_run_results_map(db, [run.id for run in runs])

    points: list[TrendPoint] = []
    all_metric_names: set[str] = set()
    for run in runs:
        run_rows = results_by_run.get(run.id, [])
        avg_lat, p50_lat, p95_lat, total_cost, cache_rate, metric_means = _summarize_run_rows(
            run_rows
        )
        all_metric_names.update(metric_means.keys())
        completed_count = sum(1 for r in run_rows if r.status == RunResultStatus.COMPLETED)
        failed_count = sum(1 for r in run_rows if r.status == RunResultStatus.FAILED)
        label = str((run.config or {}).get("label") or run.id.hex[:8])
        points.append(
            TrendPoint(
                run_id=run.id,
                label=label,
                created_at=run.created_at,
                status=run.status,
                model=run.model,
                completed_items=completed_count,
                failed_items=failed_count,
                total_items=run.total_items or len(run_rows),
                total_cost=total_cost,
                avg_latency_ms=avg_lat,
                p50_latency_ms=p50_lat,
                p95_latency_ms=p95_lat,
                cache_hit_rate=cache_rate,
                metrics=metric_means,
            )
        )

    return ExperimentTrendsResponse(
        experiment_id=experiment.id,
        experiment_name=experiment.name,
        project_id=experiment.project_id,
        project_name=project_name,
        dataset_name=dataset_name,
        model=experiment.model,
        prompt_template=experiment.prompt_template,
        metric_names=sorted(all_metric_names),
        points=points,
    )


@router.get("/runs/{run_id}", response_model=RunDrilldownResponse)
def get_run_drilldown(
    run_id: uuid.UUID,
    db: DbSession,
    result_status: Annotated[RunResultStatus | None, Query(alias="status")] = None,
) -> RunDrilldownResponse:
    """Return run summary metrics plus per-item inputs, outputs, scores, and reasons."""
    run = db.get(Run, run_id)
    if run is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Run not found.",
        )

    experiment = db.get(Experiment, run.experiment_id)
    project = db.get(Project, experiment.project_id) if experiment is not None else None
    progress = compute_run_progress(db, run)

    all_rows = list(
        db.scalars(
            select(RunResult)
            .where(RunResult.run_id == run_id)
            .order_by(RunResult.created_at.asc(), RunResult.id.asc())
        ).all()
    )
    _avg_lat, p50_lat, p95_lat, _total_cost, _cache_rate, metric_means = _summarize_run_rows(
        all_rows
    )

    visible_rows = (
        [r for r in all_rows if r.status == result_status]
        if result_status is not None
        else all_rows
    )
    items = [
        DrilldownItem(
            result_id=row.id,
            dataset_item_id=row.dataset_item_id,
            status=row.status,
            attempts=row.attempts,
            input=row.dataset_item.input if row.dataset_item is not None else None,
            expected_output=(
                row.dataset_item.expected_output if row.dataset_item is not None else None
            ),
            metadata=dict(row.dataset_item.metadata_) if row.dataset_item is not None else {},
            output=row.output,
            scores=dict(row.scores or {}),
            latency_ms=row.latency_ms,
            cost=row.cost,
            cache_hit=row.cache_hit,
            prompt_tokens=row.prompt_tokens,
            completion_tokens=row.completion_tokens,
            total_tokens=row.total_tokens,
            error=row.error,
        )
        for row in visible_rows
    ]

    return RunDrilldownResponse(
        run_id=run.id,
        experiment_id=run.experiment_id,
        experiment_name=experiment.name if experiment is not None else "",
        project_name=project.name if project is not None else "",
        status=run.status,
        model=run.model,
        prompt_template=run.prompt_template,
        params=dict(run.params or {}),
        created_at=run.created_at,
        started_at=run.started_at,
        completed_at=run.completed_at,
        error_message=run.error_message,
        total_items=progress.total_items,
        completed_items=progress.completed_items,
        failed_items=progress.failed_items,
        pending_items=progress.pending_items,
        running_items=progress.running_items,
        progress_pct=progress.progress_pct,
        cache_hits=progress.cache_hits,
        cache_hit_rate=progress.cache_hit_rate,
        avg_latency_ms=progress.avg_latency_ms,
        p50_latency_ms=p50_lat,
        p95_latency_ms=p95_lat,
        total_cost=progress.total_cost,
        prompt_tokens=progress.prompt_tokens,
        completion_tokens=progress.completion_tokens,
        total_tokens=progress.total_tokens,
        metrics=metric_means,
        items=items,
    )
