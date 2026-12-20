"""Tests for structured JSON logging, Prometheus /metrics endpoint, and Dockerfile."""

import json
import logging
from decimal import Decimal
from pathlib import Path

from fastapi.testclient import TestClient
from sqlalchemy.exc import OperationalError

from evalforge.db.session import get_db
from evalforge.logging_config import JsonLogFormatter, request_id_var
from evalforge.observability import metrics_registry

REPO_ROOT = Path(__file__).resolve().parent.parent


def test_json_log_formatter_includes_request_id_and_extras() -> None:
    formatter = JsonLogFormatter(service="evalforge", env="test")
    record = logging.LogRecord(
        name="evalforge.test",
        level=logging.INFO,
        pathname=__file__,
        lineno=10,
        msg="run.item_completed",
        args=(),
        exc_info=None,
    )
    record.run_id = "abc-123"
    record.cache_hit = True

    token = request_id_var.set("req-42")
    try:
        rendered = formatter.format(record)
    finally:
        request_id_var.reset(token)

    parsed = json.loads(rendered)
    assert parsed["service"] == "evalforge"
    assert parsed["env"] == "test"
    assert parsed["message"] == "run.item_completed"
    assert parsed["request_id"] == "req-42"
    assert parsed["run_id"] == "abc-123"
    assert parsed["cache_hit"] is True


def test_request_id_propagation_and_prometheus_metrics(client: TestClient) -> None:
    metrics_registry.reset()
    metrics_registry.inc_run_started()
    metrics_registry.record_run_item(
        status="completed",
        cache_hit=True,
        cost=Decimal("0.000420"),
    )

    resp = client.get("/health", headers={"X-Request-ID": "trace-xyz"})
    assert resp.status_code == 200
    assert resp.headers["X-Request-ID"] == "trace-xyz"

    auto_resp = client.get("/api/v1/projects")
    assert auto_resp.status_code == 200
    assert auto_resp.headers["X-Request-ID"]

    metrics_resp = client.get("/metrics")
    assert metrics_resp.status_code == 200
    assert metrics_resp.headers["content-type"].startswith("text/plain; version=0.0.4")
    body = metrics_resp.text
    assert 'evalforge_http_requests_total{method="GET",path="/health",status="200"} 1' in body
    assert 'evalforge_http_requests_total{method="GET",path="/api/v1/projects",status="200"} 1' in (
        body
    )
    assert "evalforge_http_request_duration_seconds_bucket" in body
    assert "evalforge_runs_started_total 1" in body
    assert 'evalforge_run_items_total{status="completed"} 1' in body
    assert "evalforge_gateway_cache_hits_total 1" in body
    assert "evalforge_gateway_cost_usd_total 0.000420" in body
    assert "evalforge_db_projects_total 0" in body
    assert "evalforge_db_scrape_ok 1" in body


def test_prometheus_metrics_handles_db_error(client: TestClient) -> None:
    class BrokenSession:
        def scalar(self, *_args: object, **_kwargs: object) -> None:
            raise OperationalError("SELECT count", {}, Exception("db down"))

    orig = client.app.dependency_overrides[get_db]
    client.app.dependency_overrides[get_db] = lambda: BrokenSession()
    try:
        resp = client.get("/metrics")
    finally:
        client.app.dependency_overrides[get_db] = orig

    assert resp.status_code == 200
    assert "evalforge_db_scrape_ok 0" in resp.text


def test_dockerfile_and_docs_present() -> None:
    dockerfile = (REPO_ROOT / "Dockerfile").read_text(encoding="utf-8")
    assert "AS builder" in dockerfile
    assert "AS runtime" in dockerfile
    assert "USER evalforge" in dockerfile
    assert "HEALTHCHECK" in dockerfile
    assert "RUN_MIGRATIONS" in dockerfile
    assert (REPO_ROOT / "docs" / "deploy-azure.md").is_file()
    demo_gif = REPO_ROOT / "docs" / "demo.gif"
    assert demo_gif.is_file()
    assert demo_gif.read_bytes()[:6] in (b"GIF87a", b"GIF89a")
