"""Thread-safe Prometheus text-format metrics collector (zero external dependencies)."""

import threading
from collections import defaultdict
from collections.abc import Mapping
from decimal import Decimal

from sqlalchemy import func, select
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session

from evalforge.models.dataset import Dataset, DatasetItem
from evalforge.models.experiment import Experiment
from evalforge.models.project import Project
from evalforge.models.run import Run

DURATION_BUCKETS: tuple[float, ...] = (
    0.005,
    0.01,
    0.025,
    0.05,
    0.1,
    0.25,
    0.5,
    1.0,
    2.5,
    5.0,
    10.0,
)


def _escape_label(value: str) -> str:
    return value.replace("\\", "\\\\").replace("\n", "\\n").replace('"', '\\"')


def _format_labels(labels: Mapping[str, str]) -> str:
    if not labels:
        return ""
    pairs = [f'{k}="{_escape_label(v)}"' for k, v in sorted(labels.items())]
    return "{" + ",".join(pairs) + "}"


class MetricsRegistry:
    """In-process Prometheus metrics store for HTTP and experiment-runner telemetry."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.reset()

    def reset(self) -> None:
        with self._lock:
            self._http_requests: dict[tuple[str, str, str], int] = defaultdict(int)
            self._http_in_flight = 0
            self._http_duration_sum: dict[tuple[str, str], float] = defaultdict(float)
            self._http_duration_count: dict[tuple[str, str], int] = defaultdict(int)
            self._http_duration_buckets: dict[tuple[str, str, float], int] = defaultdict(int)
            self._runs_started = 0
            self._run_items: dict[str, int] = defaultdict(int)
            self._gateway_cache_hits = 0
            self._gateway_cost_usd = 0.0

    def inc_in_flight(self) -> None:
        with self._lock:
            self._http_in_flight += 1

    def dec_in_flight(self) -> None:
        with self._lock:
            self._http_in_flight = max(0, self._http_in_flight - 1)

    def observe_http_request(
        self,
        *,
        method: str,
        path: str,
        status_code: int,
        duration_seconds: float,
    ) -> None:
        with self._lock:
            self._http_requests[(method, path, str(status_code))] += 1
            self._http_duration_sum[(method, path)] += duration_seconds
            self._http_duration_count[(method, path)] += 1
            for bound in DURATION_BUCKETS:
                if duration_seconds <= bound:
                    self._http_duration_buckets[(method, path, bound)] += 1

    def inc_run_started(self) -> None:
        with self._lock:
            self._runs_started += 1

    def record_run_item(
        self,
        *,
        status: str,
        cache_hit: bool = False,
        cost: Decimal | None = None,
    ) -> None:
        with self._lock:
            self._run_items[status] += 1
            if cache_hit:
                self._gateway_cache_hits += 1
            if cost is not None:
                self._gateway_cost_usd += float(cost)

    def render_prometheus(self, db: Session | None = None) -> str:
        """Render all counters, histograms, and live DB gauges in Prometheus 0.0.4 format."""
        lines: list[str] = []

        with self._lock:
            http_reqs = dict(self._http_requests)
            in_flight = self._http_in_flight
            dur_sum = dict(self._http_duration_sum)
            dur_count = dict(self._http_duration_count)
            dur_buckets = dict(self._http_duration_buckets)
            runs_started = self._runs_started
            run_items = dict(self._run_items)
            cache_hits = self._gateway_cache_hits
            cost_usd = self._gateway_cost_usd

        lines.extend(
            [
                "# HELP evalforge_http_requests_total Total HTTP requests handled.",
                "# TYPE evalforge_http_requests_total counter",
            ]
        )
        for (method, path, status), count in sorted(http_reqs.items()):
            lbl = _format_labels({"method": method, "path": path, "status": status})
            lines.append(f"evalforge_http_requests_total{lbl} {count}")

        lines.extend(
            [
                "# HELP evalforge_http_requests_in_flight Active HTTP requests.",
                "# TYPE evalforge_http_requests_in_flight gauge",
                f"evalforge_http_requests_in_flight {in_flight}",
                "# HELP evalforge_http_request_duration_seconds HTTP request latency seconds.",
                "# TYPE evalforge_http_request_duration_seconds histogram",
            ]
        )
        for (method, path), total_count in sorted(dur_count.items()):
            for bound in DURATION_BUCKETS:
                bucket_lbl = _format_labels(
                    {"method": method, "path": path, "le": str(bound)}
                )
                lines.append(
                    "evalforge_http_request_duration_seconds_bucket"
                    f"{bucket_lbl} {dur_buckets.get((method, path, bound), 0)}"
                )
            inf_lbl = _format_labels({"method": method, "path": path, "le": "+Inf"})
            base_lbl = _format_labels({"method": method, "path": path})
            lines.append(
                f"evalforge_http_request_duration_seconds_bucket{inf_lbl} {total_count}"
            )
            lines.append(
                "evalforge_http_request_duration_seconds_sum"
                f"{base_lbl} {dur_sum.get((method, path), 0.0):.6f}"
            )
            lines.append(
                f"evalforge_http_request_duration_seconds_count{base_lbl} {total_count}"
            )

        lines.extend(
            [
                "# HELP evalforge_runs_started_total Total experiment runs started.",
                "# TYPE evalforge_runs_started_total counter",
                f"evalforge_runs_started_total {runs_started}",
                "# HELP evalforge_run_items_total Total dataset item execution outcomes.",
                "# TYPE evalforge_run_items_total counter",
            ]
        )
        for status, count in sorted(run_items.items()):
            lines.append(
                f'evalforge_run_items_total{{status="{_escape_label(status)}"}} {count}'
            )

        lines.extend(
            [
                "# HELP evalforge_gateway_cache_hits_total Gateway cache hits observed.",
                "# TYPE evalforge_gateway_cache_hits_total counter",
                f"evalforge_gateway_cache_hits_total {cache_hits}",
                "# HELP evalforge_gateway_cost_usd_total Cumulative gateway cost in USD.",
                "# TYPE evalforge_gateway_cost_usd_total counter",
                f"evalforge_gateway_cost_usd_total {cost_usd:.6f}",
            ]
        )

        if db is not None:
            try:
                projects_n = int(db.scalar(select(func.count()).select_from(Project)) or 0)
                datasets_n = int(db.scalar(select(func.count()).select_from(Dataset)) or 0)
                items_n = int(db.scalar(select(func.count()).select_from(DatasetItem)) or 0)
                exps_n = int(db.scalar(select(func.count()).select_from(Experiment)) or 0)
                run_status_rows = db.execute(
                    select(Run.status, func.count(Run.id)).group_by(Run.status)
                ).all()

                lines.extend(
                    [
                        "# HELP evalforge_db_projects_total Total projects in database.",
                        "# TYPE evalforge_db_projects_total gauge",
                        f"evalforge_db_projects_total {projects_n}",
                        "# HELP evalforge_db_datasets_total Total datasets in database.",
                        "# TYPE evalforge_db_datasets_total gauge",
                        f"evalforge_db_datasets_total {datasets_n}",
                        "# HELP evalforge_db_dataset_items_total Total dataset items in database.",
                        "# TYPE evalforge_db_dataset_items_total gauge",
                        f"evalforge_db_dataset_items_total {items_n}",
                        "# HELP evalforge_db_experiments_total Total experiments in database.",
                        "# TYPE evalforge_db_experiments_total gauge",
                        f"evalforge_db_experiments_total {exps_n}",
                        "# HELP evalforge_db_runs_by_status Number of runs grouped by status.",
                        "# TYPE evalforge_db_runs_by_status gauge",
                    ]
                )
                for run_status, count in sorted(
                    ((str(s), int(c)) for s, c in run_status_rows),
                    key=lambda pair: pair[0],
                ):
                    lines.append(
                        f'evalforge_db_runs_by_status{{status="{_escape_label(run_status)}"}} '
                        f"{count}"
                    )
            except SQLAlchemyError:
                lines.extend(
                    [
                        "# HELP evalforge_db_scrape_ok 1 if database gauge scrape succeeded.",
                        "# TYPE evalforge_db_scrape_ok gauge",
                        "evalforge_db_scrape_ok 0",
                    ]
                )
            else:
                lines.extend(
                    [
                        "# HELP evalforge_db_scrape_ok 1 if database gauge scrape succeeded.",
                        "# TYPE evalforge_db_scrape_ok gauge",
                        "evalforge_db_scrape_ok 1",
                    ]
                )

        return "\n".join(lines) + "\n"


PROMETHEUS_CONTENT_TYPE = "text/plain; version=0.0.4; charset=utf-8"

metrics_registry = MetricsRegistry()
