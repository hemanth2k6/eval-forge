"""Pydantic schemas for metric registry, run evaluation, comparison, and judge reliability."""

import uuid
from decimal import Decimal
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from evalforge.metrics.base import MetricKind


class MetricInfoRead(BaseModel):
    """Registered metric metadata."""

    name: str
    kind: MetricKind
    description: str


class MetricSpecInput(BaseModel):
    """Single metric request entry for evaluating a run."""

    name: str = Field(..., min_length=1, max_length=128)
    alias: str | None = Field(default=None, min_length=1, max_length=128)
    config: dict[str, Any] = Field(default_factory=dict)


class RunEvaluateRequest(BaseModel):
    """Request payload to score a run with registered metrics."""

    metrics: list[MetricSpecInput] = Field(..., min_length=1)


class MetricAggregateRead(BaseModel):
    """Aggregate stats for one metric across a run."""

    model_config = ConfigDict(from_attributes=True)

    key: str
    metric_name: str
    evaluated_count: int
    error_count: int
    mean_score: float | None
    pass_rate: float | None
    total_cost: Decimal
    avg_latency_ms: float | None


class RunEvaluationResponse(BaseModel):
    """Response payload summarizing a run evaluation pass."""

    run_id: uuid.UUID
    metrics: dict[str, MetricAggregateRead]


class RunCompareRequest(BaseModel):
    """Request payload to pairwise-compare two runs with position-swap."""

    run_a_id: uuid.UUID
    run_b_id: uuid.UUID
    metric_name: str = "llm_pairwise_judge"
    alias: str | None = Field(default=None, min_length=1, max_length=128)
    config: dict[str, Any] = Field(default_factory=dict)


class PairwiseItemComparisonRead(BaseModel):
    """Per-item pairwise comparison verdict."""

    model_config = ConfigDict(from_attributes=True)

    dataset_item_id: uuid.UUID
    run_a_result_id: uuid.UUID
    run_b_result_id: uuid.UUID
    winner: str
    score_for_a: float
    consistent: bool
    reason: str
    metadata: dict[str, Any]


class RunComparisonResponse(BaseModel):
    """Aggregate comparison result between two runs."""

    model_config = ConfigDict(from_attributes=True)

    run_a_id: uuid.UUID
    run_b_id: uuid.UUID
    metric_key: str
    total_compared: int
    run_a_wins: int
    run_b_wins: int
    ties: int
    inconsistent_count: int
    total_cost: Decimal
    items: list[PairwiseItemComparisonRead]


class ReliabilityItemInput(BaseModel):
    """Single item supplied to the judge reliability check endpoint."""

    output: Any
    expected_output: Any | None = None
    input: Any = None
    metadata: dict[str, Any] = Field(default_factory=dict)
    tested_model: str | None = None
    candidate_b_output: Any | None = None
    candidate_b_model: str | None = None


class JudgeReliabilityRequest(BaseModel):
    """Request payload for repeating a judge metric to measure agreement."""

    metric_name: str = "llm_rubric_judge"
    repeats: int = Field(default=3, ge=2, le=10)
    tolerance: float = Field(default=0.25, ge=0.0, le=1.0)
    config: dict[str, Any] = Field(default_factory=dict)
    items: list[ReliabilityItemInput] = Field(..., min_length=1)


class TrialVerdictRead(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    trial: int
    score: float
    reason: str
    passed: bool | None
    winner: str | None
    consistent: bool | None
    cost: Decimal | None
    latency_ms: float


class ItemReliabilityRead(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    item_index: int
    trials: list[TrialVerdictRead]
    exact_agreement_rate: float
    within_tolerance_rate: float
    mean_score: float
    std_dev: float
    min_score: float
    max_score: float
    mean_abs_diff: float
    majority_winner: str | None
    majority_agreement_rate: float | None
    position_consistent_rate: float | None


class JudgeReliabilityResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    metric_name: str
    repeats: int
    item_count: int
    tolerance: float
    exact_agreement_rate: float
    within_tolerance_rate: float
    mean_score: float
    mean_std_dev: float
    mean_abs_diff: float
    position_consistent_rate: float | None
    total_cost: Decimal
    total_latency_ms: float
    items: list[ItemReliabilityRead]
