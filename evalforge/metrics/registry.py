"""Pluggable metric registry."""

from evalforge.metrics.base import Metric, MetricKind


class MetricNotFoundError(LookupError):
    """Raised when requesting an unregistered metric name."""


class MetricRegistrationError(ValueError):
    """Raised when registering an invalid or duplicate metric."""


class MetricRegistry:
    """Stores and resolves evaluation metrics by name."""

    def __init__(self) -> None:
        self._metrics: dict[str, Metric] = {}

    def register(self, metric: Metric, *, replace: bool = False) -> Metric:
        """Register a metric instance under `metric.name`."""
        name = (getattr(metric, "name", "") or "").strip()
        if not name:
            raise MetricRegistrationError("Metric must define a non-empty 'name'.")
        if name in self._metrics and not replace:
            raise MetricRegistrationError(f"Metric '{name}' is already registered.")
        self._metrics[name] = metric
        return metric

    def get(self, name: str) -> Metric:
        """Resolve a registered metric by name."""
        metric = self._metrics.get(name)
        if metric is None:
            available = ", ".join(sorted(self._metrics)) or "none"
            raise MetricNotFoundError(
                f"Metric '{name}' is not registered. Available metrics: {available}."
            )
        return metric

    def list_metrics(self, *, kind: MetricKind | None = None) -> list[Metric]:
        """List registered metrics ordered by name, optionally filtered by kind."""
        items = sorted(self._metrics.values(), key=lambda m: m.name)
        if kind is None:
            return items
        return [metric for metric in items if metric.kind == kind]

    def names(self) -> list[str]:
        """Return sorted metric names."""
        return sorted(self._metrics)


default_registry = MetricRegistry()
