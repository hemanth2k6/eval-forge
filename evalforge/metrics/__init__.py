"""Pluggable evaluation metrics, registry, LLM judges, and reliability checks."""

from evalforge.metrics.base import (
    Metric,
    MetricConfigError,
    MetricContext,
    MetricKind,
    MetricResult,
)
from evalforge.metrics.deterministic import DETERMINISTIC_METRICS
from evalforge.metrics.judges import JUDGE_METRICS, JudgeConfigError, JudgeParseError
from evalforge.metrics.registry import (
    MetricNotFoundError,
    MetricRegistrationError,
    MetricRegistry,
    default_registry,
)
from evalforge.metrics.reliability import (
    ItemReliabilityReport,
    JudgeReliabilityReport,
    TrialVerdict,
    check_judge_reliability,
)
from evalforge.metrics.runner import (
    MetricSpec,
    RunComparisonReport,
    RunEvaluationReport,
    compare_runs,
    evaluate_run,
)

for _metric in (*DETERMINISTIC_METRICS, *JUDGE_METRICS):
    if _metric.name not in default_registry.names():
        default_registry.register(_metric)

__all__ = [
    "ItemReliabilityReport",
    "JudgeConfigError",
    "JudgeParseError",
    "JudgeReliabilityReport",
    "Metric",
    "MetricConfigError",
    "MetricContext",
    "MetricKind",
    "MetricNotFoundError",
    "MetricRegistrationError",
    "MetricRegistry",
    "MetricResult",
    "MetricSpec",
    "RunComparisonReport",
    "RunEvaluationReport",
    "TrialVerdict",
    "check_judge_reliability",
    "compare_runs",
    "default_registry",
    "evaluate_run",
]
