"""Base abstractions for EvalForge metrics."""

import enum
import json
from abc import ABC, abstractmethod
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

from evalforge.services.llm_client import LLMGatewayClient


class MetricKind(enum.StrEnum):
    """Category of evaluation metric."""

    DETERMINISTIC = "deterministic"
    LLM_JUDGE = "llm_judge"
    PAIRWISE_JUDGE = "pairwise_judge"


class MetricConfigError(ValueError):
    """Raised when a metric receives missing or invalid configuration."""


@dataclass(frozen=True, slots=True)
class MetricContext:
    """Inputs supplied to a metric evaluation call."""

    output: Any
    expected_output: Any | None = None
    input: Any = None
    metadata: dict[str, Any] = field(default_factory=dict)
    tested_model: str | None = None
    candidate_b_output: Any | None = None
    candidate_b_model: str | None = None
    llm_client: LLMGatewayClient | None = None


@dataclass(frozen=True, slots=True)
class MetricResult:
    """Normalized per-item metric verdict persisted in `run_results.scores`."""

    score: float
    reason: str
    passed: bool | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "score": self.score,
            "reason": self.reason,
            "passed": self.passed,
        }
        if self.metadata:
            payload["metadata"] = dict(self.metadata)
        return payload


class Metric(ABC):
    """Pluggable evaluation metric interface."""

    name: str
    kind: MetricKind
    description: str = ""

    @abstractmethod
    def evaluate(
        self,
        context: MetricContext,
        config: Mapping[str, Any] | None = None,
    ) -> MetricResult:
        """Score a single evaluation context and return a structured result."""


def stringify_value(value: Any) -> str:
    """Convert a scalar, dict, list, or None into a stable string representation."""
    if value is None:
        return ""
    if isinstance(value, str):
        return value
    if isinstance(value, (dict, list)):
        return json.dumps(value, ensure_ascii=False, sort_keys=True)
    return str(value)
