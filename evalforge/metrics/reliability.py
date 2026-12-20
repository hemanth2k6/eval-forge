"""Judge reliability check measuring agreement across repeated judge evaluations."""

import math
import statistics
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from decimal import Decimal
from itertools import combinations
from typing import Any

from evalforge.metrics.base import MetricConfigError, MetricContext, MetricKind
from evalforge.metrics.registry import MetricRegistry, default_registry


@dataclass(frozen=True, slots=True)
class TrialVerdict:
    """Single repeated judge verdict recorded for reliability analysis."""

    trial: int
    score: float
    reason: str
    passed: bool | None
    winner: str | None
    consistent: bool | None
    cost: Decimal | None
    latency_ms: float


@dataclass(frozen=True, slots=True)
class ItemReliabilityReport:
    """Agreement statistics for a single item across repeated judge calls."""

    item_index: int
    trials: list[TrialVerdict]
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


@dataclass(frozen=True, slots=True)
class JudgeReliabilityReport:
    """Aggregate reliability report across one or more items."""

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
    items: list[ItemReliabilityReport]


def _pair_agreement_rates(
    values: Sequence[float],
    *,
    tolerance: float,
) -> tuple[float, float, float]:
    pairs = list(combinations(values, 2))
    if not pairs:
        return 1.0, 1.0, 0.0
    exact_matches = sum(1 for a, b in pairs if round(a, 4) == round(b, 4))
    within_tol = sum(1 for a, b in pairs if abs(a - b) <= tolerance + 1e-9)
    mean_abs_diff = sum(abs(a - b) for a, b in pairs) / len(pairs)
    return (
        round(exact_matches / len(pairs), 4),
        round(within_tol / len(pairs), 4),
        round(mean_abs_diff, 4),
    )


def _label_pair_agreement(labels: Sequence[str]) -> float:
    pairs = list(combinations(labels, 2))
    if not pairs:
        return 1.0
    matches = sum(1 for a, b in pairs if a == b)
    return round(matches / len(pairs), 4)


def check_judge_reliability(
    items: Sequence[MetricContext],
    *,
    metric_name: str = "llm_rubric_judge",
    config: Mapping[str, Any] | None = None,
    repeats: int = 3,
    tolerance: float = 0.25,
    registry: MetricRegistry = default_registry,
) -> JudgeReliabilityReport:
    """Evaluate a judge metric repeatedly on the same items and measure agreement."""
    if repeats < 2:
        raise MetricConfigError("Judge reliability check requires repeats >= 2.")
    if tolerance < 0.0:
        raise MetricConfigError("tolerance must be >= 0.")
    if not items:
        raise MetricConfigError("At least one item is required for judge reliability check.")

    metric = registry.get(metric_name)
    if metric.kind not in (MetricKind.LLM_JUDGE, MetricKind.PAIRWISE_JUDGE):
        raise MetricConfigError(
            f"Metric '{metric_name}' is not an LLM judge metric (kind={metric.kind})."
        )

    item_reports: list[ItemReliabilityReport] = []
    total_cost = Decimal("0")
    total_latency_ms = 0.0
    all_consistency_flags: list[bool] = []

    for idx, context in enumerate(items):
        trials: list[TrialVerdict] = []
        for trial_num in range(1, repeats + 1):
            verdict = metric.evaluate(context, config)
            raw_cost = verdict.metadata.get("cost")
            cost_val = Decimal(str(raw_cost)) if raw_cost is not None else None
            latency_ms = float(verdict.metadata.get("latency_ms", 0.0))
            winner = verdict.metadata.get("winner")
            consistent = verdict.metadata.get("consistent")

            if cost_val is not None:
                total_cost += cost_val
            total_latency_ms += latency_ms
            if isinstance(consistent, bool):
                all_consistency_flags.append(consistent)

            trials.append(
                TrialVerdict(
                    trial=trial_num,
                    score=verdict.score,
                    reason=verdict.reason,
                    passed=verdict.passed,
                    winner=str(winner) if winner is not None else None,
                    consistent=bool(consistent) if isinstance(consistent, bool) else None,
                    cost=cost_val,
                    latency_ms=latency_ms,
                )
            )

        scores = [trial.score for trial in trials]
        mean_score = statistics.fmean(scores)
        std_dev = statistics.pstdev(scores)
        if metric.kind == MetricKind.PAIRWISE_JUDGE:
            winners = [trial.winner or "tie" for trial in trials]
            exact_agree = _label_pair_agreement(winners)
            within_tol = exact_agree
            _, _, mean_abs_diff = _pair_agreement_rates(scores, tolerance=tolerance)
            top_winner, top_count = Counter(winners).most_common(1)[0]
            majority_winner: str | None = top_winner
            majority_rate: float | None = round(top_count / len(winners), 4)
            consistency_vals = [t.consistent for t in trials if t.consistent is not None]
            pos_consistent_rate = (
                round(sum(1 for c in consistency_vals if c) / len(consistency_vals), 4)
                if consistency_vals
                else None
            )
        else:
            exact_agree, within_tol, mean_abs_diff = _pair_agreement_rates(
                scores,
                tolerance=tolerance,
            )
            majority_winner = None
            majority_rate = None
            pos_consistent_rate = None

        item_reports.append(
            ItemReliabilityReport(
                item_index=idx,
                trials=trials,
                exact_agreement_rate=exact_agree,
                within_tolerance_rate=within_tol,
                mean_score=round(mean_score, 4),
                std_dev=round(std_dev, 4),
                min_score=round(min(scores), 4),
                max_score=round(max(scores), 4),
                mean_abs_diff=mean_abs_diff,
                majority_winner=majority_winner,
                majority_agreement_rate=majority_rate,
                position_consistent_rate=pos_consistent_rate,
            )
        )

    overall_exact = round(statistics.fmean(r.exact_agreement_rate for r in item_reports), 4)
    overall_within = round(statistics.fmean(r.within_tolerance_rate for r in item_reports), 4)
    overall_mean = round(statistics.fmean(r.mean_score for r in item_reports), 4)
    overall_std = round(statistics.fmean(r.std_dev for r in item_reports), 4)
    overall_mad = round(statistics.fmean(r.mean_abs_diff for r in item_reports), 4)
    overall_pos_consistent = (
        round(sum(1 for flag in all_consistency_flags if flag) / len(all_consistency_flags), 4)
        if all_consistency_flags
        else None
    )

    if math.isnan(overall_mean):
        overall_mean = 0.0

    return JudgeReliabilityReport(
        metric_name=metric_name,
        repeats=repeats,
        item_count=len(item_reports),
        tolerance=tolerance,
        exact_agreement_rate=overall_exact,
        within_tolerance_rate=overall_within,
        mean_score=overall_mean,
        mean_std_dev=overall_std,
        mean_abs_diff=overall_mad,
        position_consistent_rate=overall_pos_consistent,
        total_cost=total_cost.quantize(Decimal("0.000001")),
        total_latency_ms=round(total_latency_ms, 3),
        items=item_reports,
    )
