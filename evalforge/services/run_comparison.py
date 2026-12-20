"""Baseline-vs-candidate run comparison, significance testing, and regression gating."""

import statistics
import uuid
from dataclasses import dataclass
from decimal import Decimal
from typing import Any

from sqlalchemy import select
from sqlalchemy.orm import Session

from evalforge.models.experiment import Experiment
from evalforge.models.project import Project
from evalforge.models.run import Run, RunResult, RunResultStatus
from evalforge.schemas.comparison import MetricThreshold, ProjectThresholds
from evalforge.services.experiment_runner import RunNotFoundError
from evalforge.services.stats import SignificanceMethod, percentile, run_significance_test


@dataclass(frozen=True, slots=True)
class LatencyComparison:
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


@dataclass(frozen=True, slots=True)
class CostComparison:
    baseline_total_cost: Decimal
    candidate_total_cost: Decimal
    delta_cost: Decimal
    delta_cost_pct: float | None
    baseline_cache_hit_rate: float
    candidate_cache_hit_rate: float
    passed: bool
    failure_reason: str | None


@dataclass(frozen=True, slots=True)
class MetricComparison:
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


@dataclass(frozen=True, slots=True)
class RegressedItem:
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


@dataclass(frozen=True, slots=True)
class ComparisonReport:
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
    latency: LatencyComparison
    cost: CostComparison
    metrics: list[MetricComparison]
    regressed_items: list[RegressedItem]


def _extract_score_and_reason(entry: Any) -> tuple[float | None, str | None]:
    if isinstance(entry, dict):
        raw_score = entry.get("score")
        reason = entry.get("reason")
        reason_str = str(reason) if reason is not None else None
        if isinstance(raw_score, bool) or not isinstance(raw_score, (int, float)):
            return None, reason_str
        return float(raw_score), reason_str
    if not isinstance(entry, bool) and isinstance(entry, (int, float)):
        return float(entry), None
    return None, None


def _round_opt(value: float | None, digits: int = 4) -> float | None:
    return round(value, digits) if value is not None else None


def _to_cost(value: Decimal | float | None) -> Decimal:
    if value is None:
        return Decimal("0.000000")
    return Decimal(str(value)).quantize(Decimal("0.000001"))


def _compute_latency(
    baseline_rows: list[RunResult],
    candidate_rows: list[RunResult],
    *,
    max_p95_regression_pct: float | None,
) -> LatencyComparison:
    base_lat = [float(r.latency_ms) for r in baseline_rows if r.latency_ms is not None]
    cand_lat = [float(r.latency_ms) for r in candidate_rows if r.latency_ms is not None]

    base_mean = statistics.fmean(base_lat) if base_lat else None
    base_p50 = percentile(base_lat, 50.0)
    base_p95 = percentile(base_lat, 95.0)
    cand_mean = statistics.fmean(cand_lat) if cand_lat else None
    cand_p50 = percentile(cand_lat, 50.0)
    cand_p95 = percentile(cand_lat, 95.0)

    p50_delta = (cand_p50 - base_p50) if (base_p50 is not None and cand_p50 is not None) else None
    p95_delta = (cand_p95 - base_p95) if (base_p95 is not None and cand_p95 is not None) else None
    p95_delta_pct = (
        ((cand_p95 - base_p95) / base_p95) * 100.0
        if (base_p95 is not None and cand_p95 is not None and base_p95 > 0.0)
        else None
    )

    passed = True
    failure_reason: str | None = None
    if (
        max_p95_regression_pct is not None
        and p95_delta_pct is not None
        and p95_delta_pct > max_p95_regression_pct
    ):
        passed = False
        failure_reason = (
            f"p95 latency regressed by {p95_delta_pct:.2f}% "
            f"(limit {max_p95_regression_pct:.2f}%)."
        )

    return LatencyComparison(
        baseline_mean_ms=_round_opt(base_mean, 3),
        baseline_p50_ms=_round_opt(base_p50, 3),
        baseline_p95_ms=_round_opt(base_p95, 3),
        candidate_mean_ms=_round_opt(cand_mean, 3),
        candidate_p50_ms=_round_opt(cand_p50, 3),
        candidate_p95_ms=_round_opt(cand_p95, 3),
        p50_delta_ms=_round_opt(p50_delta, 3),
        p95_delta_ms=_round_opt(p95_delta, 3),
        p95_delta_pct=_round_opt(p95_delta_pct, 2),
        passed=passed,
        failure_reason=failure_reason,
    )


def _compute_cost(
    baseline_rows: list[RunResult],
    candidate_rows: list[RunResult],
    *,
    max_cost_increase_pct: float | None,
) -> CostComparison:
    base_cost = sum((_to_cost(r.cost) for r in baseline_rows), Decimal("0")).quantize(
        Decimal("0.000001")
    )
    cand_cost = sum((_to_cost(r.cost) for r in candidate_rows), Decimal("0")).quantize(
        Decimal("0.000001")
    )
    delta_cost = (cand_cost - base_cost).quantize(Decimal("0.000001"))
    delta_pct = (
        round(float((cand_cost - base_cost) / base_cost) * 100.0, 2)
        if base_cost > Decimal("0")
        else None
    )

    base_cache_rate = (
        round(sum(1 for r in baseline_rows if r.cache_hit) / len(baseline_rows), 4)
        if baseline_rows
        else 0.0
    )
    cand_cache_rate = (
        round(sum(1 for r in candidate_rows if r.cache_hit) / len(candidate_rows), 4)
        if candidate_rows
        else 0.0
    )

    passed = True
    failure_reason: str | None = None
    if (
        max_cost_increase_pct is not None
        and delta_pct is not None
        and delta_pct > max_cost_increase_pct
    ):
        passed = False
        failure_reason = (
            f"total cost increased by {delta_pct:.2f}% (limit {max_cost_increase_pct:.2f}%)."
        )

    return CostComparison(
        baseline_total_cost=base_cost,
        candidate_total_cost=cand_cost,
        delta_cost=delta_cost,
        delta_cost_pct=delta_pct,
        baseline_cache_hit_rate=base_cache_rate,
        candidate_cache_hit_rate=cand_cache_rate,
        passed=passed,
        failure_reason=failure_reason,
    )


def _evaluate_metric_policy(
    metric_name: str,
    *,
    baseline_mean: float | None,
    candidate_mean: float | None,
    delta: float | None,
    delta_pct: float | None,
    significant: bool,
    threshold: MetricThreshold | None,
) -> tuple[bool, str, str | None]:
    if threshold is not None:
        reasons: list[str] = []
        if (
            threshold.min_score is not None
            and candidate_mean is not None
            and candidate_mean < threshold.min_score - 1e-12
        ):
            reasons.append(
                f"{metric_name} mean {candidate_mean:.4f} below minimum "
                f"{threshold.min_score:.4f}"
            )

        if delta is not None and delta < -1e-12:
            drop = -delta
            drop_pct = -delta_pct if delta_pct is not None else None
            breached_abs = (
                threshold.max_drop is not None and drop > threshold.max_drop + 1e-12
            )
            breached_pct = (
                threshold.max_drop_pct is not None
                and drop_pct is not None
                and drop_pct > threshold.max_drop_pct + 1e-9
            )
            if (breached_abs or breached_pct) and (
                not threshold.require_significant or significant
            ):
                if breached_abs and threshold.max_drop is not None:
                    reasons.append(
                        f"{metric_name} dropped by {drop:.4f} (max_drop={threshold.max_drop:.4f})"
                    )
                if breached_pct and threshold.max_drop_pct is not None and drop_pct is not None:
                    reasons.append(
                        f"{metric_name} dropped by {drop_pct:.2f}% "
                        f"(max_drop_pct={threshold.max_drop_pct:.2f}%)"
                    )

        if reasons:
            return False, "failed", "; ".join(reasons)
        if delta is not None and delta > 1e-12 and significant:
            return True, "improved", None
        return True, "passed", None

    # Default policy when no project threshold exists for a metric:
    # only flag statistically significant regressions so noisy diffs stay quiet.
    if delta is not None and delta < -1e-12 and significant:
        return (
            False,
            "failed",
            f"{metric_name} regressed significantly by {-delta:.4f}",
        )
    if delta is not None and delta > 1e-12 and significant:
        return True, "improved", None
    return True, "unchanged", None


def _load_project_thresholds(db: Session, run: Run) -> ProjectThresholds:
    experiment = db.get(Experiment, run.experiment_id)
    if experiment is None:
        return ProjectThresholds()
    project = db.get(Project, experiment.project_id)
    if project is None or not project.thresholds:
        return ProjectThresholds()
    return ProjectThresholds.model_validate(project.thresholds)


def compare_run_metrics(
    db: Session,
    baseline_run_id: uuid.UUID,
    candidate_run_id: uuid.UUID,
    *,
    method: SignificanceMethod = "bootstrap",
    alpha: float = 0.05,
    bootstrap_samples: int = 2000,
    seed: int = 42,
    min_item_drop: float = 0.0,
    thresholds: ProjectThresholds | None = None,
) -> ComparisonReport:
    """Compare baseline vs candidate runs with significance testing and threshold gating."""
    if baseline_run_id == candidate_run_id:
        raise ValueError("baseline_run_id and candidate_run_id must be different.")

    baseline_run = db.get(Run, baseline_run_id)
    if baseline_run is None:
        raise RunNotFoundError(f"Baseline run ({baseline_run_id}) not found.")
    candidate_run = db.get(Run, candidate_run_id)
    if candidate_run is None:
        raise RunNotFoundError(f"Candidate run ({candidate_run_id}) not found.")

    policy = thresholds if thresholds is not None else _load_project_thresholds(db, baseline_run)

    baseline_rows = list(
        db.scalars(
            select(RunResult).where(
                RunResult.run_id == baseline_run_id,
                RunResult.status == RunResultStatus.COMPLETED,
            )
        ).all()
    )
    candidate_rows = list(
        db.scalars(
            select(RunResult).where(
                RunResult.run_id == candidate_run_id,
                RunResult.status == RunResultStatus.COMPLETED,
            )
        ).all()
    )

    base_by_item = {r.dataset_item_id: r for r in baseline_rows if r.dataset_item_id is not None}
    cand_by_item = {r.dataset_item_id: r for r in candidate_rows if r.dataset_item_id is not None}
    shared_ids = sorted(set(base_by_item) & set(cand_by_item))
    baseline_only = len(set(base_by_item) - set(cand_by_item))
    candidate_only = len(set(cand_by_item) - set(base_by_item))

    latency = _compute_latency(
        baseline_rows,
        candidate_rows,
        max_p95_regression_pct=policy.max_latency_p95_regression_pct,
    )
    cost = _compute_cost(
        baseline_rows,
        candidate_rows,
        max_cost_increase_pct=policy.max_cost_increase_pct,
    )

    metric_names: set[str] = set()
    for row in (*baseline_rows, *candidate_rows):
        if isinstance(row.scores, dict):
            metric_names.update(row.scores.keys())

    metric_comparisons: list[MetricComparison] = []
    regressed_items: list[RegressedItem] = []
    failures: list[str] = []

    if not latency.passed and latency.failure_reason:
        failures.append(latency.failure_reason)
    if not cost.passed and cost.failure_reason:
        failures.append(cost.failure_reason)

    for metric_name in sorted(metric_names):
        base_all: list[float] = []
        cand_all: list[float] = []
        for row in baseline_rows:
            score, _ = _extract_score_and_reason((row.scores or {}).get(metric_name))
            if score is not None:
                base_all.append(score)
        for row in candidate_rows:
            score, _ = _extract_score_and_reason((row.scores or {}).get(metric_name))
            if score is not None:
                cand_all.append(score)

        paired_base: list[float] = []
        paired_cand: list[float] = []
        for item_id in shared_ids:
            b_row = base_by_item[item_id]
            c_row = cand_by_item[item_id]
            b_score, b_reason = _extract_score_and_reason((b_row.scores or {}).get(metric_name))
            c_score, c_reason = _extract_score_and_reason((c_row.scores or {}).get(metric_name))
            if b_score is None or c_score is None:
                continue
            paired_base.append(b_score)
            paired_cand.append(c_score)
            diff = c_score - b_score
            if diff < -min_item_drop - 1e-12:
                ds_item = b_row.dataset_item or c_row.dataset_item
                regressed_items.append(
                    RegressedItem(
                        dataset_item_id=item_id,
                        metric=metric_name,
                        baseline_score=round(b_score, 6),
                        candidate_score=round(c_score, 6),
                        delta=round(diff, 6),
                        input=ds_item.input if ds_item is not None else None,
                        expected_output=ds_item.expected_output if ds_item is not None else None,
                        baseline_output=b_row.output,
                        candidate_output=c_row.output,
                        baseline_reason=b_reason,
                        candidate_reason=c_reason,
                    )
                )

        if not base_all and not cand_all:
            continue

        threshold = policy.metrics.get(metric_name)
        metric_alpha = threshold.alpha if (threshold and threshold.alpha is not None) else alpha
        if paired_base:
            baseline_mean: float | None = statistics.fmean(paired_base)
            candidate_mean: float | None = statistics.fmean(paired_cand)
            delta: float | None = candidate_mean - baseline_mean
        else:
            baseline_mean = statistics.fmean(base_all) if base_all else None
            candidate_mean = statistics.fmean(cand_all) if cand_all else None
            delta = (
                candidate_mean - baseline_mean
                if (baseline_mean is not None and candidate_mean is not None)
                else None
            )

        delta_pct = (
            (delta / baseline_mean) * 100.0
            if (delta is not None and baseline_mean is not None and baseline_mean != 0.0)
            else None
        )

        sig = run_significance_test(
            paired_base,
            paired_cand,
            method=method,
            alpha=metric_alpha,
            n_resamples=bootstrap_samples,
            seed=seed,
        )

        passed, status, failure_reason = _evaluate_metric_policy(
            metric_name,
            baseline_mean=baseline_mean,
            candidate_mean=candidate_mean,
            delta=delta,
            delta_pct=delta_pct,
            significant=sig.significant,
            threshold=threshold,
        )
        if not passed and failure_reason:
            failures.append(failure_reason)

        metric_comparisons.append(
            MetricComparison(
                metric=metric_name,
                paired_count=len(paired_base),
                baseline_count=len(base_all),
                candidate_count=len(cand_all),
                baseline_mean=_round_opt(baseline_mean, 6),
                candidate_mean=_round_opt(candidate_mean, 6),
                delta=_round_opt(delta, 6),
                delta_pct=_round_opt(delta_pct, 2),
                method=sig.method,
                p_value=sig.p_value,
                alpha=sig.alpha,
                significant=sig.significant,
                ci_low=sig.ci_low,
                ci_high=sig.ci_high,
                statistic=sig.statistic,
                threshold_applied=threshold is not None,
                status=status,
                passed=passed,
                failure_reason=failure_reason,
            )
        )

    regressed_items.sort(key=lambda item: (item.delta, item.metric, str(item.dataset_item_id)))

    return ComparisonReport(
        baseline_run_id=baseline_run_id,
        candidate_run_id=candidate_run_id,
        baseline_model=baseline_run.model,
        candidate_model=candidate_run.model,
        shared_item_count=len(shared_ids),
        baseline_only_items=baseline_only,
        candidate_only_items=candidate_only,
        method=method,
        alpha=alpha,
        passed=len(failures) == 0,
        failures=failures,
        latency=latency,
        cost=cost,
        metrics=metric_comparisons,
        regressed_items=regressed_items,
    )
