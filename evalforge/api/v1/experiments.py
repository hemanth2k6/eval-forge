"""CRUD and execution trigger endpoints for experiments."""

import uuid
from typing import Annotated

from fastapi import APIRouter, Header, HTTPException, Query, Response, status
from sqlalchemy import func, select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from evalforge.api.v1.deps import AppSettings, DbSession, DispatcherDep, resolve_page_limit
from evalforge.models.dataset import Dataset
from evalforge.models.experiment import Experiment
from evalforge.models.project import Project
from evalforge.schemas.common import PaginatedResponse
from evalforge.schemas.experiment import ExperimentCreate, ExperimentRead, ExperimentUpdate
from evalforge.schemas.run import RunCreate, RunRead
from evalforge.services.experiment_runner import (
    ExperimentNotFoundError,
    RunDispatchError,
    RunStateError,
    start_experiment_run,
)

router = APIRouter(prefix="/experiments", tags=["experiments"])


def _get_experiment_or_404(db: Session, experiment_id: uuid.UUID) -> Experiment:
    experiment = db.get(Experiment, experiment_id)
    if experiment is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Experiment not found.",
        )
    return experiment


@router.post("", response_model=ExperimentRead, status_code=status.HTTP_201_CREATED)
def create_experiment(payload: ExperimentCreate, db: DbSession) -> Experiment:
    """Create a new experiment bound to a project and dataset."""
    if db.get(Project, payload.project_id) is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Project not found.",
        )
    dataset = db.get(Dataset, payload.dataset_id)
    if dataset is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Dataset not found.",
        )
    if dataset.project_id != payload.project_id:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Dataset does not belong to the specified project.",
        )

    experiment = Experiment(
        project_id=payload.project_id,
        dataset_id=payload.dataset_id,
        name=payload.name,
        description=payload.description,
        prompt_template=payload.prompt_template,
        model=payload.model,
        params=payload.params,
        config=payload.config,
    )
    db.add(experiment)
    try:
        db.commit()
    except IntegrityError as exc:
        db.rollback()
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=f"Experiment '{payload.name}' already exists in this project.",
        ) from exc
    db.refresh(experiment)
    return experiment


@router.get("", response_model=PaginatedResponse[ExperimentRead])
def list_experiments(
    db: DbSession,
    settings: AppSettings,
    project_id: Annotated[uuid.UUID | None, Query()] = None,
    dataset_id: Annotated[uuid.UUID | None, Query()] = None,
    limit: Annotated[int | None, Query(ge=1)] = None,
    offset: Annotated[int, Query(ge=0)] = 0,
) -> PaginatedResponse[ExperimentRead]:
    """List experiments, optionally filtered by project or dataset."""
    page_limit = resolve_page_limit(limit, settings)

    count_stmt = select(func.count()).select_from(Experiment)
    list_stmt = select(Experiment)
    if project_id is not None:
        count_stmt = count_stmt.where(Experiment.project_id == project_id)
        list_stmt = list_stmt.where(Experiment.project_id == project_id)
    if dataset_id is not None:
        count_stmt = count_stmt.where(Experiment.dataset_id == dataset_id)
        list_stmt = list_stmt.where(Experiment.dataset_id == dataset_id)

    total = db.scalar(count_stmt) or 0
    rows = db.scalars(
        list_stmt.order_by(Experiment.created_at.desc(), Experiment.id.asc())
        .limit(page_limit)
        .offset(offset)
    ).all()
    return PaginatedResponse(
        items=[ExperimentRead.model_validate(row) for row in rows],
        total=total,
        limit=page_limit,
        offset=offset,
    )


@router.get("/{experiment_id}", response_model=ExperimentRead)
def get_experiment(experiment_id: uuid.UUID, db: DbSession) -> Experiment:
    """Fetch a single experiment by ID."""
    return _get_experiment_or_404(db, experiment_id)


@router.patch("/{experiment_id}", response_model=ExperimentRead)
def update_experiment(
    experiment_id: uuid.UUID,
    payload: ExperimentUpdate,
    db: DbSession,
) -> Experiment:
    """Partially update an experiment."""
    experiment = _get_experiment_or_404(db, experiment_id)
    updates = payload.model_dump(exclude_unset=True)
    for field, value in updates.items():
        setattr(experiment, field, value)

    try:
        db.commit()
    except IntegrityError as exc:
        db.rollback()
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=f"Experiment '{experiment.name}' already exists in this project.",
        ) from exc
    db.refresh(experiment)
    return experiment


@router.delete("/{experiment_id}", status_code=status.HTTP_204_NO_CONTENT)
def delete_experiment(experiment_id: uuid.UUID, db: DbSession) -> Response:
    """Delete an experiment and its runs."""
    experiment = _get_experiment_or_404(db, experiment_id)
    db.delete(experiment)
    db.commit()
    return Response(status_code=status.HTTP_204_NO_CONTENT)


@router.post("/{experiment_id}/runs", response_model=RunRead, status_code=status.HTTP_201_CREATED)
def trigger_experiment_run(
    experiment_id: uuid.UUID,
    response: Response,
    db: DbSession,
    settings: AppSettings,
    dispatcher: DispatcherDep,
    payload: RunCreate | None = None,
    idempotency_key_header: Annotated[str | None, Header(alias="Idempotency-Key")] = None,
) -> RunRead:
    """Create a run snapshot and fan out one Celery task per dataset item.

    Returns HTTP 201 for a new run, or HTTP 200 when replaying an existing
    `idempotency_key` (body field or `Idempotency-Key` header).
    """
    body = payload or RunCreate()
    effective_key = body.idempotency_key or idempotency_key_header
    try:
        run, created = start_experiment_run(
            db,
            experiment_id,
            dispatcher=dispatcher,
            model_override=body.model,
            prompt_template_override=body.prompt_template,
            params_override=body.params,
            concurrency_override=body.concurrency,
            idempotency_key=effective_key,
            settings=settings,
        )
    except ExperimentNotFoundError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc
    except RunStateError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except RunDispatchError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail={"message": str(exc), "run_id": str(exc.run_id)},
        ) from exc

    if not created:
        response.status_code = status.HTTP_200_OK
    return RunRead.model_validate(run)
