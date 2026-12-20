"""Pydantic schemas for project thresholds and baseline-vs-candidate run comparisons."""

import uuid
from decimal import Decimal
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from evalforge.services.stats import SignificanceMethod


class MetricThreshold(BaseModel):
    """Pass/fail regression threshold for a single metric."""

    max_drop: float | None = Field(default=None, ge=0.0)
    max_drop_pct: float | None = Field(default=None, ge=0.0, le=100.0)
    min_score: float | None = Field(default=None)
    require_significant: bool = True
    alpha: float | None = Field(default=None, gt=0.0, lt=1.0)


class ProjectThresholds(BaseModel):
    """Project-level pass/fail regression policy."""

    metrics: dict[str, MetricThreshold] = Field(default_factory=dict)
    max_latency_p95_regression_pct: float | None = Field(default=None, ge=0.0)
    max_cost_increase_pct: float | None = Field(default=None, ge=0.0)


class LatencyComparisonRead(BaseModel):
    """Latency summary comparing baseline and candidate runs."""

    model_config = ConfigDict(from_attributes=True)

    baseline_mean_ms: float | None
    baseline_p50_ms: float | None
    baseline_p95_ms: float | None
    candidate_mean_ms: float | None
    candidate_p50_ms: float | None
    candidate_p95_ms: float | None
    p50_delta_ms: float | None
    p95_delta_ms: float | None
    p95_delta_pct: float | None
    passed: bool
    failure_reason: str | None


class CostComparisonRead(BaseModel):
    """Total cost and cache-hit summary comparing baseline and candidate runs."""

    model_config = ConfigDict(from_attributes=True)

    baseline_total_cost: Decimal
    candidate_total_cost: Decimal
    delta_cost: Decimal
    delta_cost_pct: float | None
    baseline_cache_hit_rate: float
    candidate_cache_hit_rate: float
    passed: bool
    failure_reason: str | None


class MetricComparisonRead(BaseModel):
    """Per-metric mean delta, significance test result, and threshold verdict."""

    model_config = ConfigDict(from_attributes=True)

    metric: str
    paired_count: int
    baseline_count: int
    candidate_count: int
    baseline_mean: float | None
    candidate_mean: float | None
    delta: float | None
    delta_pct: float | None
    method: SignificanceMethod
    p_value: float
    alpha: float
    significant: bool
    ci_low: float | None
    ci_high: float | None
    statistic: float | None
    threshold_applied: bool
    status: str
    passed: bool
    failure_reason: str | None


class RegressedItemRead(BaseModel):
    """Single dataset item whose score dropped from baseline to candidate."""

    model_config = ConfigDict(from_attributes=True)

    dataset_item_id: uuid.UUID
    metric: str
    baseline_score: float
    candidate_score: float
    delta: float
    input: Any
    expected_output: Any | None
    baseline_output: Any | None
    candidate_output: Any | None
    baseline_reason: str | None
    candidate_reason: str | None


class CompareRequest(BaseModel):
    """Request payload for POST /api/v1/compare."""

    baseline_run_id: uuid.UUID
    candidate_run_id: uuid.UUID
    method: SignificanceMethod = "bootstrap"
    alpha: float = Field(default=0.05, gt=0.0, lt=1.0)
    bootstrap_samples: int = Field(default=2000, ge=100, le=50000)
    seed: int = 42
    min_item_drop: float = Field(default=0.0, ge=0.0)
    thresholds: ProjectThresholds | None = None


class CompareResponse(BaseModel):
    """Full baseline-vs-candidate comparison report."""

    model_config = ConfigDict(from_attributes=True)

    baseline_run_id: uuid.UUID
    candidate_run_id: uuid.UUID
    baseline_model: str | None
    candidate_model: str | None
    shared_item_count: int
    baseline_only_items: int
    candidate_only_items: int
    method: SignificanceMethod
    alpha: float
    passed: bool
    failures: list[str]
    latency: LatencyComparisonRead
    cost: CostComparisonRead
    metrics: list[MetricComparisonRead]
    regressed_items: list[RegressedItemRead]
