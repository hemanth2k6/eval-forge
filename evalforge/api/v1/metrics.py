"""Metric registry listing and judge reliability endpoints."""

from typing import Annotated

from fastapi import APIRouter, HTTPException, Query

from evalforge.api.v1.deps import LLMClientFactoryDep
from evalforge.metrics import (
    MetricConfigError,
    MetricContext,
    MetricKind,
    MetricNotFoundError,
    check_judge_reliability,
    default_registry,
)
from evalforge.schemas.metric import (
    JudgeReliabilityRequest,
    JudgeReliabilityResponse,
    MetricInfoRead,
)
from evalforge.services.llm_client import LLMGatewayConfigError

router = APIRouter(prefix="/metrics", tags=["metrics"])


@router.get("", response_model=list[MetricInfoRead])
def list_metrics(
    kind: Annotated[MetricKind | None, Query()] = None,
) -> list[MetricInfoRead]:
    """List all registered evaluation metrics."""
    return [
        MetricInfoRead(name=metric.name, kind=metric.kind, description=metric.description)
        for metric in default_registry.list_metrics(kind=kind)
    ]


@router.post("/reliability", response_model=JudgeReliabilityResponse)
def run_judge_reliability_check(
    payload: JudgeReliabilityRequest,
    llm_client_factory: LLMClientFactoryDep,
) -> JudgeReliabilityResponse:
    """Run a judge metric repeatedly on sample items and report agreement metrics."""
    try:
        llm_client = llm_client_factory()
        contexts = [
            MetricContext(
                output=item.output,
                expected_output=item.expected_output,
                input=item.input,
                metadata=item.metadata,
                tested_model=item.tested_model,
                candidate_b_output=item.candidate_b_output,
                candidate_b_model=item.candidate_b_model,
                llm_client=llm_client,
            )
            for item in payload.items
        ]
        report = check_judge_reliability(
            contexts,
            metric_name=payload.metric_name,
            config=payload.config,
            repeats=payload.repeats,
            tolerance=payload.tolerance,
        )
    except MetricNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except (MetricConfigError, LLMGatewayConfigError) as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc

    return JudgeReliabilityResponse.model_validate(report)
