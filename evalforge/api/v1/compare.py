"""Baseline-vs-candidate run comparison endpoints."""

import uuid
from typing import Annotated

from fastapi import APIRouter, HTTPException, Query, status

from evalforge.api.v1.deps import DbSession
from evalforge.schemas.comparison import CompareRequest, CompareResponse
from evalforge.services.experiment_runner import RunNotFoundError
from evalforge.services.run_comparison import compare_run_metrics
from evalforge.services.stats import SignificanceMethod

router = APIRouter(prefix="/compare", tags=["compare"])


@router.get("", response_model=CompareResponse)
def compare_runs_get(
    db: DbSession,
    baseline_run_id: Annotated[uuid.UUID, Query()],
    candidate_run_id: Annotated[uuid.UUID, Query()],
    method: Annotated[SignificanceMethod, Query()] = "bootstrap",
    alpha: Annotated[float, Query(gt=0.0, lt=1.0)] = 0.05,
    bootstrap_samples: Annotated[int, Query(ge=100, le=50000)] = 2000,
    seed: Annotated[int, Query()] = 42,
    min_item_drop: Annotated[float, Query(ge=0.0)] = 0.0,
) -> CompareResponse:
    """Compare a baseline run against a candidate run using project thresholds."""
    try:
        report = compare_run_metrics(
            db,
            baseline_run_id,
            candidate_run_id,
            method=method,
            alpha=alpha,
            bootstrap_samples=bootstrap_samples,
            seed=seed,
            min_item_drop=min_item_drop,
        )
    except RunNotFoundError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc

    return CompareResponse.model_validate(report)


@router.post("", response_model=CompareResponse)
def compare_runs_post(
    payload: CompareRequest,
    db: DbSession,
) -> CompareResponse:
    """Compare baseline vs candidate runs with optional threshold overrides."""
    try:
        report = compare_run_metrics(
            db,
            payload.baseline_run_id,
            payload.candidate_run_id,
            method=payload.method,
            alpha=payload.alpha,
            bootstrap_samples=payload.bootstrap_samples,
            seed=payload.seed,
            min_item_drop=payload.min_item_drop,
            thresholds=payload.thresholds,
        )
    except RunNotFoundError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc

    return CompareResponse.model_validate(report)
