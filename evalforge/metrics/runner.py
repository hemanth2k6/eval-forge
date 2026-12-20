"""Scoring orchestration persisting per-item scores, reasons, and run summaries."""

import statistics
import uuid
from collections.abc import Sequence
from dataclasses import dataclass, field
from decimal import Decimal
from typing import Any

from sqlalchemy import select
from sqlalchemy.orm import Session

from evalforge.metrics.base import MetricConfigError, MetricContext, MetricKind
from evalforge.metrics.registry import MetricRegistry, default_registry
from evalforge.models.run import Run, RunResult, RunResultStatus
from evalforge.services.experiment_runner import RunNotFoundError
from evalforge.services.llm_client import LLMGatewayClient


@dataclass(frozen=True, slots=True)
class MetricSpec:
    """Metric invocation specification."""

    name: str
    alias: str | None = None
    config: dict[str, Any] = field(default_factory=dict)

    @property
    def storage_key(self) -> str:
        return (self.alias or self.name).strip()


@dataclass(frozen=True, slots=True)
class MetricAggregate:
    """Aggregate statistics for a single metric across a run."""

    key: str
    metric_name: str
    evaluated_count: int
    error_count: int
    mean_score: float | None
    pass_rate: float | None
    total_cost: Decimal
    avg_latency_ms: float | None


@dataclass(frozen=True, slots=True)
class RunEvaluationReport:
    """Summary returned after evaluating a run with one or more metrics."""

    run_id: uuid.UUID
    metrics: dict[str, MetricAggregate]


@dataclass(frozen=True, slots=True)
class PairwiseItemComparison:
    """Stored verdict for a single dataset item compared between two runs."""

    dataset_item_id: uuid.UUID
    run_a_result_id: uuid.UUID
    run_b_result_id: uuid.UUID
    winner: str
    score_for_a: float
    consistent: bool
    reason: str
    metadata: dict[str, Any]


@dataclass(frozen=True, slots=True)
class RunComparisonReport:
    """Aggregate A-vs-B comparison report between two runs."""

    run_a_id: uuid.UUID
    run_b_id: uuid.UUID
    metric_key: str
    total_compared: int
    run_a_wins: int
    run_b_wins: int
    ties: int
    inconsistent_count: int
    total_cost: Decimal
    items: list[PairwiseItemComparison]


def _resolve_metric_key(spec: MetricSpec) -> str:
    key = spec.storage_key
    if not key:
        raise MetricConfigError("Metric name/alias must not be blank.")
    return key


def evaluate_run(
    db: Session,
    run_id: uuid.UUID,
    specs: Sequence[MetricSpec],
    *,
    llm_client: LLMGatewayClient | None = None,
    registry: MetricRegistry = default_registry,
) -> RunEvaluationReport:
    """Evaluate completed items of a run with registered metrics and store scores+reasons."""
    run = db.get(Run, run_id)
    if run is None:
        raise RunNotFoundError("Run not found.")
    if not specs:
        raise MetricConfigError("At least one metric specification is required.")

    resolved_specs: list[tuple[str, Any, dict[str, Any]]] = []
    seen_keys: set[str] = set()
    for spec in specs:
        key = _resolve_metric_key(spec)
        if key in seen_keys:
            raise MetricConfigError(f"Duplicate metric key '{key}' in evaluation request.")
        seen_keys.add(key)
        metric = registry.get(spec.name)
        if metric.kind == MetricKind.PAIRWISE_JUDGE:
            raise MetricConfigError(
                "Pairwise judge metrics require two runs; use run comparison endpoint."
            )
        resolved_specs.append((key, metric, dict(spec.config)))

    results = db.scalars(
        select(RunResult)
        .where(
            RunResult.run_id == run_id,
            RunResult.status == RunResultStatus.COMPLETED,
        )
        .order_by(RunResult.created_at.asc(), RunResult.id.asc())
    ).all()

    accumulators: dict[str, dict[str, Any]] = {
        key: {
            "metric_name": metric.name,
            "scores": [],
            "passed": [],
            "errors": 0,
            "total_cost": Decimal("0"),
            "latencies": [],
        }
        for key, metric, _cfg in resolved_specs
    }

    for result in results:
        dataset_item = result.dataset_item
        context = MetricContext(
            output=result.output,
            expected_output=dataset_item.expected_output if dataset_item is not None else None,
            input=dataset_item.input if dataset_item is not None else None,
            metadata=dict(dataset_item.metadata_) if dataset_item is not None else {},
            tested_model=run.model,
            llm_client=llm_client,
        )
        updated_scores = dict(result.scores or {})

        for key, metric, cfg in resolved_specs:
            acc = accumulators[key]
            try:
                verdict = metric.evaluate(context, cfg)
            except MetricConfigError:
                raise
            except Exception as exc:
                acc["errors"] += 1
                updated_scores[key] = {
                    "score": None,
                    "passed": False,
                    "reason": f"Evaluation error: {exc}",
                    "metadata": {"metric": metric.name, "error": True},
                }
                continue

            updated_scores[key] = verdict.to_dict()
            acc["scores"].append(verdict.score)
            if verdict.passed is not None:
                acc["passed"].append(verdict.passed)
            raw_cost = verdict.metadata.get("cost")
            if raw_cost is not None:
                acc["total_cost"] += Decimal(str(raw_cost))
            raw_latency = verdict.metadata.get("latency_ms")
            if raw_latency is not None:
                acc["latencies"].append(float(raw_latency))

        result.scores = updated_scores

    aggregates: dict[str, MetricAggregate] = {}
    summary_metrics: dict[str, Any] = dict((run.summary or {}).get("metrics") or {})
    for key, acc in accumulators.items():
        scores_list = acc["scores"]
        passed_list = acc["passed"]
        latencies = acc["latencies"]
        total_cost = acc["total_cost"].quantize(Decimal("0.000001"))
        mean_score = round(statistics.fmean(scores_list), 6) if scores_list else None
        pass_rate = (
            round(sum(1 for flag in passed_list if flag) / len(passed_list), 4)
            if passed_list
            else None
        )
        avg_latency = round(statistics.fmean(latencies), 3) if latencies else None

        aggregate = MetricAggregate(
            key=key,
            metric_name=acc["metric_name"],
            evaluated_count=len(scores_list),
            error_count=acc["errors"],
            mean_score=mean_score,
            pass_rate=pass_rate,
            total_cost=total_cost,
            avg_latency_ms=avg_latency,
        )
        aggregates[key] = aggregate
        summary_metrics[key] = {
            "metric_name": aggregate.metric_name,
            "evaluated_count": aggregate.evaluated_count,
            "error_count": aggregate.error_count,
            "mean_score": aggregate.mean_score,
            "pass_rate": aggregate.pass_rate,
            "total_cost": str(aggregate.total_cost),
            "avg_latency_ms": aggregate.avg_latency_ms,
        }

    new_summary = dict(run.summary or {})
    new_summary["metrics"] = summary_metrics
    run.summary = new_summary
    db.commit()

    return RunEvaluationReport(run_id=run_id, metrics=aggregates)


def compare_runs(
    db: Session,
    run_a_id: uuid.UUID,
    run_b_id: uuid.UUID,
    *,
    llm_client: LLMGatewayClient,
    metric_name: str = "llm_pairwise_judge",
    alias: str | None = None,
    config: dict[str, Any] | None = None,
    registry: MetricRegistry = default_registry,
) -> RunComparisonReport:
    """Pairwise-compare two runs with position-swap and persist verdicts on both runs."""
    run_a = db.get(Run, run_a_id)
    if run_a is None:
        raise RunNotFoundError(f"Run A ({run_a_id}) not found.")
    run_b = db.get(Run, run_b_id)
    if run_b is None:
        raise RunNotFoundError(f"Run B ({run_b_id}) not found.")
    if run_a_id == run_b_id:
        raise MetricConfigError("Cannot compare a run against itself.")

    metric = registry.get(metric_name)
    if metric.kind != MetricKind.PAIRWISE_JUDGE:
        raise MetricConfigError(
            f"Metric '{metric_name}' is not a pairwise judge metric (kind={metric.kind})."
        )

    metric_key = (alias or f"pairwise_{run_b_id.hex[:8]}").strip()
    metric_key_b = (alias or f"pairwise_{run_a_id.hex[:8]}").strip()

    results_a = {
        row.dataset_item_id: row
        for row in db.scalars(
            select(RunResult).where(
                RunResult.run_id == run_a_id,
                RunResult.status == RunResultStatus.COMPLETED,
                RunResult.dataset_item_id.is_not(None),
            )
        ).all()
        if row.dataset_item_id is not None
    }
    results_b = {
        row.dataset_item_id: row
        for row in db.scalars(
            select(RunResult).where(
                RunResult.run_id == run_b_id,
                RunResult.status == RunResultStatus.COMPLETED,
                RunResult.dataset_item_id.is_not(None),
            )
        ).all()
        if row.dataset_item_id is not None
    }

    shared_item_ids = sorted(set(results_a) & set(results_b))
    items_report: list[PairwiseItemComparison] = []
    run_a_wins = 0
    run_b_wins = 0
    ties = 0
    inconsistent_count = 0
    total_cost = Decimal("0")

    for item_id in shared_item_ids:
        res_a = results_a[item_id]
        res_b = results_b[item_id]
        dataset_item = res_a.dataset_item
        context = MetricContext(
            output=res_a.output,
            candidate_b_output=res_b.output,
            expected_output=dataset_item.expected_output if dataset_item is not None else None,
            input=dataset_item.input if dataset_item is not None else None,
            metadata=dict(dataset_item.metadata_) if dataset_item is not None else {},
            tested_model=run_a.model,
            candidate_b_model=run_b.model,
            llm_client=llm_client,
        )
        verdict = metric.evaluate(context, config or {})
        winner = str(verdict.metadata.get("winner", "tie"))
        consistent = bool(verdict.metadata.get("consistent", True))
        raw_cost = verdict.metadata.get("cost")
        if raw_cost is not None:
            total_cost += Decimal(str(raw_cost))

        if winner == "A":
            run_a_wins += 1
        elif winner == "B":
            run_b_wins += 1
        else:
            ties += 1
        if not consistent:
            inconsistent_count += 1

        meta_a = dict(verdict.metadata)
        meta_a.update({"role": "A", "opponent_run_id": str(run_b_id)})
        scores_a = dict(res_a.scores or {})
        scores_a[metric_key] = {
            "score": verdict.score,
            "passed": None,
            "reason": verdict.reason,
            "metadata": meta_a,
        }
        res_a.scores = scores_a

        meta_b = dict(verdict.metadata)
        meta_b.update({"role": "B", "opponent_run_id": str(run_a_id)})
        scores_b = dict(res_b.scores or {})
        scores_b[metric_key_b] = {
            "score": round(1.0 - verdict.score, 6),
            "passed": None,
            "reason": verdict.reason,
            "metadata": meta_b,
        }
        res_b.scores = scores_b

        items_report.append(
            PairwiseItemComparison(
                dataset_item_id=item_id,
                run_a_result_id=res_a.id,
                run_b_result_id=res_b.id,
                winner=winner,
                score_for_a=verdict.score,
                consistent=consistent,
                reason=verdict.reason,
                metadata=dict(verdict.metadata),
            )
        )

    db.commit()

    return RunComparisonReport(
        run_a_id=run_a_id,
        run_b_id=run_b_id,
        metric_key=metric_key,
        total_compared=len(items_report),
        run_a_wins=run_a_wins,
        run_b_wins=run_b_wins,
        ties=ties,
        inconsistent_count=inconsistent_count,
        total_cost=total_cost.quantize(Decimal("0.000001")),
        items=items_report,
    )
