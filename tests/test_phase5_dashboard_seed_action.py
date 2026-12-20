"""Tests for demo seeding, dashboard APIs/UI, prompt override, and the PR GitHub Action."""

import importlib.util
import json
import sys
import uuid
from pathlib import Path
from typing import Any

import pytest
import yaml
from fastapi.testclient import TestClient
from sqlalchemy.orm import Session

from evalforge import cli
from evalforge.api.v1.deps import get_task_dispatcher
from evalforge.config import get_settings
from evalforge.db.session import reset_db_state
from evalforge.models import DatasetItem, Experiment, Run, RunResult
from evalforge.seed import DEMO_ITEMS, seed_demo_data

REPO_ROOT = Path(__file__).resolve().parent.parent


def _load_action_module():
    script_path = REPO_ROOT / ".github" / "actions" / "evalforge-pr-eval" / "run_eval.py"
    spec = importlib.util.spec_from_file_location("evalforge_pr_action", script_path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def test_seed_is_idempotent_and_powers_dashboard_and_compare(
    client: TestClient,
    db_session: Session,
) -> None:
    first = seed_demo_data(db_session)
    assert first.created_items == len(DEMO_ITEMS)
    assert first.created_runs == 4

    # Running seed a second time creates nothing new.
    second = seed_demo_data(db_session)
    assert second.project_id == first.project_id
    assert second.dataset_id == first.dataset_id
    assert second.experiment_id == first.experiment_id
    assert second.run_ids == first.run_ids
    assert second.created_items == 0
    assert second.created_runs == 0

    assert db_session.query(DatasetItem).count() == len(DEMO_ITEMS)
    assert db_session.query(Experiment).count() == 1
    assert db_session.query(Run).count() == 4
    assert db_session.query(RunResult).count() == len(DEMO_ITEMS) * 4

    # Dashboard HTML & static assets served cleanly.
    root_resp = client.get("/", follow_redirects=False)
    assert root_resp.status_code == 307
    assert root_resp.headers["location"] == "/dashboard"

    html_resp = client.get("/dashboard")
    assert html_resp.status_code == 200
    assert "EvalForge Dashboard" in html_resp.text
    assert client.get("/dashboard/static/styles.css").status_code == 200
    assert client.get("/dashboard/static/app.js").status_code == 200

    # Dashboard experiments overview
    exps = client.get("/api/v1/dashboard/experiments").json()
    assert len(exps) == 1
    assert exps[0]["run_count"] == 4
    assert exps[0]["latest_run_status"] == "completed"
    assert "faithfulness" in exps[0]["latest_metrics"]

    # Dashboard trends (4 chronological runs with improving scores & lower cost/latency)
    trends = client.get(f"/api/v1/dashboard/experiments/{first.experiment_id}/trends").json()
    assert trends["metric_names"] == ["exact_match", "faithfulness", "rouge_l"]
    assert [p["label"] for p in trends["points"]] == [
        "v1-baseline",
        "v2-grounded",
        "v3-cached",
        "v4-tuned",
    ]
    assert (
        trends["points"][-1]["metrics"]["faithfulness"]
        > trends["points"][0]["metrics"]["faithfulness"]
    )
    assert float(trends["points"][-1]["total_cost"]) < float(trends["points"][0]["total_cost"])
    assert trends["points"][-1]["p95_latency_ms"] < trends["points"][0]["p95_latency_ms"]

    # Missing experiment -> 404
    assert client.get(f"/api/v1/dashboard/experiments/{uuid.uuid4()}/trends").status_code == 404

    # Dashboard run drill-down includes inputs, outputs, scores, and reasons.
    latest_run_id = trends["points"][-1]["run_id"]
    drill = client.get(f"/api/v1/dashboard/runs/{latest_run_id}").json()
    assert drill["total_items"] == len(DEMO_ITEMS)
    assert len(drill["items"]) == len(DEMO_ITEMS)
    first_item = drill["items"][0]
    assert "question" in first_item["input"]
    assert first_item["scores"]["faithfulness"]["reason"]
    assert drill["p50_latency_ms"] is not None
    assert drill["p95_latency_ms"] is not None

    # Compare v4-tuned (baseline) vs v1-baseline (candidate) -> regression detected.
    cmp_resp = client.get(
        f"/api/v1/compare?baseline_run_id={first.run_ids[-1]}"
        f"&candidate_run_id={first.run_ids[0]}&method=wilcoxon"
    )
    assert cmp_resp.status_code == 200
    assert cmp_resp.json()["passed"] is False


def test_cli_seed_command(
    test_db_url: str,
    migrated_engine: Any,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setenv("DATABASE_URL", test_db_url)
    get_settings.cache_clear()
    reset_db_state()
    try:
        assert cli.main(["seed"]) == 0
        out = capsys.readouterr().out
        assert "created_items=12" in out
        assert "created_runs=4" in out
    finally:
        reset_db_state()
        get_settings.cache_clear()


def test_run_prompt_template_override(client: TestClient) -> None:
    proj = client.post("/api/v1/projects", json={"name": "prompt-override-proj"}).json()
    ds = client.post(
        "/api/v1/datasets",
        json={"project_id": proj["id"], "name": "ds"},
    ).json()
    client.post(f"/api/v1/datasets/{ds['id']}/items", json={"input": {"q": "hi"}})
    exp = client.post(
        "/api/v1/experiments",
        json={
            "project_id": proj["id"],
            "dataset_id": ds["id"],
            "name": "exp",
            "prompt_template": "Original: {{q}}",
            "model": "gateway/test",
        },
    ).json()

    client.app.dependency_overrides[get_task_dispatcher] = lambda: (lambda _rid: None)
    try:
        run_resp = client.post(
            f"/api/v1/experiments/{exp['id']}/runs",
            json={"prompt_template": "PR Override: {{q}}"},
        )
    finally:
        client.app.dependency_overrides.pop(get_task_dispatcher, None)

    assert run_resp.status_code == 201
    assert run_resp.json()["prompt_template"] == "PR Override: {{q}}"
    # Original experiment template remains untouched.
    assert client.get(f"/api/v1/experiments/{exp['id']}").json()["prompt_template"] == (
        "Original: {{q}}"
    )


def test_github_action_yaml_and_runner_flow(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    action_yml = yaml.safe_load(
        (REPO_ROOT / ".github" / "actions" / "evalforge-pr-eval" / "action.yml").read_text(
            encoding="utf-8"
        )
    )
    assert action_yml["runs"]["using"] == "composite"
    assert {"api_url", "experiment_id", "baseline_run_id"}.issubset(action_yml["inputs"].keys())

    workflow_yml = yaml.safe_load(
        (REPO_ROOT / ".github" / "workflows" / "eval-on-pr.yml").read_text(encoding="utf-8")
    )
    # PyYAML parses `on:` key as True in YAML 1.1.
    on_block = workflow_yml.get("on") or workflow_yml.get(True)
    assert "prompts/**" in on_block["pull_request"]["paths"]

    action_mod = _load_action_module()

    prompt_file = tmp_path / "support.txt"
    prompt_file.write_text("Updated prompt: {{question}}", encoding="utf-8")
    event_file = tmp_path / "event.json"
    event_file.write_text(json.dumps({"pull_request": {"number": 42}}), encoding="utf-8")
    output_file = tmp_path / "gh_output.txt"
    summary_file = tmp_path / "gh_summary.md"

    calls: list[tuple[str, str, dict[str, Any] | None]] = []
    comment_updates: list[dict[str, Any]] = []

    comparison_body = {
        "baseline_run_id": "base-1",
        "candidate_run_id": "cand-1",
        "baseline_model": "gateway/v1",
        "candidate_model": "gateway/v2",
        "shared_item_count": 12,
        "method": "bootstrap",
        "alpha": 0.05,
        "passed": False,
        "failures": ["faithfulness dropped by 0.0800 (max_drop=0.0200)"],
        "metrics": [
            {
                "metric": "faithfulness",
                "baseline_mean": 0.94,
                "candidate_mean": 0.86,
                "delta": -0.08,
                "p_value": 0.002,
                "significant": True,
                "status": "failed",
            }
        ],
        "latency": {
            "baseline_p50_ms": 180.0,
            "candidate_p50_ms": 200.0,
            "p50_delta_ms": 20.0,
            "baseline_p95_ms": 320.0,
            "candidate_p95_ms": 360.0,
            "p95_delta_ms": 40.0,
        },
        "cost": {
            "baseline_total_cost": "0.002000",
            "candidate_total_cost": "0.002500",
            "delta_cost": "0.000500",
            "baseline_cache_hit_rate": 0.5,
            "candidate_cache_hit_rate": 0.25,
        },
        "regressed_items": [
            {
                "dataset_item_id": "item-1",
                "metric": "faithfulness",
                "baseline_score": 0.95,
                "candidate_score": 0.70,
                "delta": -0.25,
            }
        ],
    }

    def fake_http_json(
        method: str,
        url: str,
        *,
        payload: dict[str, Any] | None = None,
        headers: dict[str, str] | None = None,
        timeout: float = 30.0,
    ):
        calls.append((method, url, payload))
        if url.endswith("/runs"):
            assert payload == {"prompt_template": "Updated prompt: {{question}}"}
            return {"id": "cand-1"}
        if url.endswith("/progress"):
            return {"status": "completed"}
        if url.endswith("/evaluate"):
            return {"run_id": "cand-1"}
        if url.endswith("/compare"):
            return comparison_body
        if method == "GET" and "/issues/42/comments" in url:
            return [{"id": 999, "body": "<!-- evalforge-pr-eval -->\nOld report"}]
        if method == "PATCH" and url.endswith("/issues/comments/999"):
            comment_updates.append(payload or {})
            return {"id": 999}
        raise AssertionError(f"Unexpected HTTP call: {method} {url}")

    monkeypatch.setattr(action_mod, "_http_json", fake_http_json)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("EVALFORGE_API_URL", "http://evalforge.local")
    monkeypatch.setenv("EVALFORGE_EXPERIMENT_ID", "exp-1")
    monkeypatch.setenv("EVALFORGE_BASELINE_RUN_ID", "base-1")
    monkeypatch.setenv("EVALFORGE_PROMPT_FILE", str(prompt_file))
    monkeypatch.setenv("EVALFORGE_METRICS_JSON", '[{"name":"exact_match"}]')
    monkeypatch.setenv("EVALFORGE_POST_COMMENT", "true")
    monkeypatch.setenv("GITHUB_TOKEN", "ghs_test")
    monkeypatch.setenv("GITHUB_REPOSITORY", "org/repo")
    monkeypatch.setenv("GITHUB_EVENT_PATH", str(event_file))
    monkeypatch.setenv("GITHUB_OUTPUT", str(output_file))
    monkeypatch.setenv("GITHUB_STEP_SUMMARY", str(summary_file))

    exit_code = action_mod.main()
    assert exit_code == 1
    assert len(comment_updates) == 1
    assert "FAIL (Regression detected)" in comment_updates[0]["body"]
    assert "| `faithfulness` |" in comment_updates[0]["body"]
    assert "passed=false" in output_file.read_text(encoding="utf-8")
    assert "<!-- evalforge-pr-eval -->" in summary_file.read_text(encoding="utf-8")
