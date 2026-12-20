"""Tests for statistical significance, run comparison API, thresholds, and CLI."""

import json
import subprocess
import sys
import uuid
from decimal import Decimal
from pathlib import Path
from typing import Any

import httpx
import pytest
from fastapi.testclient import TestClient
from sqlalchemy import Engine
from sqlalchemy.orm import Session, sessionmaker

from evalforge import cli
from evalforge.api.v1.deps import get_task_dispatcher
from evalforge.config import get_settings
from evalforge.db.session import reset_db_state
from evalforge.models.run import RunResult, RunResultStatus, RunStatus
from evalforge.services.stats import (
    paired_bootstrap_test,
    percentile,
    wilcoxon_signed_rank_test,
)


def test_percentile_interpolation() -> None:
    assert percentile([], 50) is None
    assert percentile([42.0], 95) == 42.0
    values = [10.0, 20.0, 30.0, 40.0, 50.0]
    assert percentile(values, 50) == pytest.approx(30.0)
    assert percentile(values, 95) == pytest.approx(48.0)


def test_paired_bootstrap_and_wilcoxon_significance() -> None:
    base = [0.9] * 20
    # Identical -> p=1, not significant
    same = paired_bootstrap_test(base, base, n_resamples=500, seed=1)
    assert same.p_value == 1.0
    assert same.significant is False

    # Small symmetric noise around 0 -> not significant
    noisy_cand = [0.9 + (0.04 if i % 2 == 0 else -0.045) for i in range(20)]
    noisy_boot = paired_bootstrap_test(base, noisy_cand, n_resamples=1000, seed=42)
    noisy_wilc = wilcoxon_signed_rank_test(base, noisy_cand, alpha=0.05)
    assert noisy_boot.significant is False
    assert noisy_wilc.significant is False

    # Strong consistent regression -> significant in both tests
    worse_cand = [0.65 if i % 3 != 0 else 0.75 for i in range(20)]
    sig_boot = paired_bootstrap_test(base, worse_cand, n_resamples=1000, seed=42)
    sig_wilc = wilcoxon_signed_rank_test(base, worse_cand, alpha=0.05)
    assert sig_boot.significant is True
    assert sig_boot.p_value < 0.05
    assert sig_boot.ci_high is not None and sig_boot.ci_high < 0.0
    assert sig_wilc.significant is True
    assert sig_wilc.p_value < 0.05

    # Small sample exact Wilcoxon path (n <= 12) with ties
    small_base = [1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0]
    small_cand = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
    small_wilc = wilcoxon_signed_rank_test(small_base, small_cand, alpha=0.05)
    assert small_wilc.significant is True
    assert small_wilc.statistic == 0.0


def _seed_scored_runs(
    client: TestClient,
    db_session: Session,
    *,
    base_scores: list[dict[str, Any]],
    cand_scores: list[dict[str, Any]],
    base_latencies: list[float],
    cand_latencies: list[float],
    base_costs: list[str],
    cand_costs: list[str],
    thresholds: dict[str, Any] | None = None,
) -> tuple[str, str, str]:
    proj_payload: dict[str, Any] = {"name": f"cmp-proj-{uuid.uuid4()}"}
    if thresholds is not None:
        proj_payload["thresholds"] = thresholds
    proj_id = client.post("/api/v1/projects", json=proj_payload).json()["id"]
    ds_id = client.post(
        "/api/v1/datasets",
        json={"project_id": proj_id, "name": "eval-ds"},
    ).json()["id"]

    item_ids: list[str] = []
    for i in range(len(base_scores)):
        item_id = client.post(
            f"/api/v1/datasets/{ds_id}/items",
            json={"input": {"q": f"Q{i}"}, "expected_output": f"A{i}"},
        ).json()["id"]
        item_ids.append(item_id)

    exp_base = client.post(
        "/api/v1/experiments",
        json={
            "project_id": proj_id,
            "dataset_id": ds_id,
            "name": "baseline",
            "prompt_template": "{{q}}",
            "model": "gateway/v1",
        },
    ).json()["id"]
    exp_cand = client.post(
        "/api/v1/experiments",
        json={
            "project_id": proj_id,
            "dataset_id": ds_id,
            "name": "candidate",
            "prompt_template": "{{q}}",
            "model": "gateway/v2",
        },
    ).json()["id"]

    client.app.dependency_overrides[get_task_dispatcher] = lambda: (lambda _rid: None)
    try:
        base_run_id = client.post(f"/api/v1/experiments/{exp_base}/runs").json()["id"]
        cand_run_id = client.post(f"/api/v1/experiments/{exp_cand}/runs").json()["id"]
    finally:
        client.app.dependency_overrides.pop(get_task_dispatcher, None)

    item_id_order = [uuid.UUID(iid) for iid in item_ids]
    base_rows = {
        r.dataset_item_id: r
        for r in db_session.query(RunResult).filter_by(run_id=uuid.UUID(base_run_id)).all()
    }
    cand_rows = {
        r.dataset_item_id: r
        for r in db_session.query(RunResult).filter_by(run_id=uuid.UUID(cand_run_id)).all()
    }
    for idx, iid in enumerate(item_id_order):
        b = base_rows[iid]
        b.status = RunResultStatus.COMPLETED
        b.output = f"base-{idx}"
        b.scores = base_scores[idx]
        b.latency_ms = base_latencies[idx]
        b.cost = Decimal(base_costs[idx])
        b.cache_hit = idx % 2 == 0
        b.run.status = RunStatus.COMPLETED

        c = cand_rows[iid]
        c.status = RunResultStatus.COMPLETED
        c.output = f"cand-{idx}"
        c.scores = cand_scores[idx]
        c.latency_ms = cand_latencies[idx]
        c.cost = Decimal(cand_costs[idx])
        c.cache_hit = False
        c.run.status = RunStatus.COMPLETED

    db_session.commit()
    return proj_id, base_run_id, cand_run_id


def test_compare_api_thresholds_and_regressed_items(
    client: TestClient,
    db_session: Session,
) -> None:
    n = 16
    base_scores = [
        {"faithfulness": {"score": 0.90, "reason": "solid"}} for _ in range(n)
    ]
    # Small 1% drop -> allowed when max_drop=0.02 ("must not drop more than 2%").
    small_drop_scores = [
        {"faithfulness": {"score": 0.89, "reason": "slightly shorter"}} for _ in range(n)
    ]
    proj_id, base_id, cand_id = _seed_scored_runs(
        client,
        db_session,
        base_scores=base_scores,
        cand_scores=small_drop_scores,
        base_latencies=[100.0 + i * 10 for i in range(n)],
        cand_latencies=[110.0 + i * 10 for i in range(n)],
        base_costs=["0.001000"] * n,
        cand_costs=["0.001100"] * n,
        thresholds={
            "metrics": {"faithfulness": {"max_drop": 0.02, "require_significant": True}},
            "max_latency_p95_regression_pct": 25.0,
            "max_cost_increase_pct": 20.0,
        },
    )

    # Project thresholds CRUD endpoint round-trip.
    get_th = client.get(f"/api/v1/projects/{proj_id}/thresholds")
    assert get_th.status_code == 200
    assert get_th.json()["metrics"]["faithfulness"]["max_drop"] == 0.02

    ok_resp = client.get(
        f"/api/v1/compare?baseline_run_id={base_id}&candidate_run_id={cand_id}"
        "&method=wilcoxon&bootstrap_samples=500"
    )
    assert ok_resp.status_code == 200
    ok_data = ok_resp.json()
    assert ok_data["passed"] is True
    assert ok_data["shared_item_count"] == n
    assert ok_data["metrics"][0]["metric"] == "faithfulness"
    assert ok_data["metrics"][0]["delta"] == pytest.approx(-0.01, abs=1e-5)
    assert ok_data["latency"]["baseline_p50_ms"] is not None
    assert ok_data["latency"]["candidate_p95_ms"] > ok_data["latency"]["baseline_p95_ms"]
    assert Decimal(ok_data["cost"]["baseline_total_cost"]) == Decimal("0.016000")
    assert Decimal(ok_data["cost"]["candidate_total_cost"]) == Decimal("0.017600")
    assert len(ok_data["regressed_items"]) == n

    # Tighten threshold and add latency/cost caps via POST /api/v1/compare override -> FAIL.
    fail_resp = client.post(
        "/api/v1/compare",
        json={
            "baseline_run_id": base_id,
            "candidate_run_id": cand_id,
            "method": "bootstrap",
            "bootstrap_samples": 500,
            "thresholds": {
                "metrics": {"faithfulness": {"max_drop": 0.005, "require_significant": True}},
                "max_latency_p95_regression_pct": 1.0,
                "max_cost_increase_pct": 5.0,
            },
        },
    )
    assert fail_resp.status_code == 200
    fail_data = fail_resp.json()
    assert fail_data["passed"] is False
    assert len(fail_data["failures"]) == 3

    # Update project thresholds via PUT and confirm GET /compare now fails.
    put_th = client.put(
        f"/api/v1/projects/{proj_id}/thresholds",
        json={"metrics": {"faithfulness": {"min_score": 0.95}}},
    )
    assert put_th.status_code == 200
    min_fail = client.get(
        f"/api/v1/compare?baseline_run_id={base_id}&candidate_run_id={cand_id}"
    ).json()
    assert min_fail["passed"] is False
    assert "below minimum" in min_fail["failures"][0]

    # Validation & missing run checks
    assert (
        client.get(
            f"/api/v1/compare?baseline_run_id={base_id}&candidate_run_id={base_id}"
        ).status_code
        == 422
    )
    assert (
        client.get(
            f"/api/v1/compare?baseline_run_id={uuid.uuid4()}&candidate_run_id={cand_id}"
        ).status_code
        == 404
    )


def test_cli_compare_exit_codes_and_output(
    client: TestClient,
    db_session: Session,
    test_db_url: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    n = 12
    _, base_id, cand_id = _seed_scored_runs(
        client,
        db_session,
        base_scores=[{"faithfulness": {"score": 1.0, "reason": "ok"}} for _ in range(n)],
        cand_scores=[{"faithfulness": {"score": 0.5, "reason": "hallucinated"}} for _ in range(n)],
        base_latencies=[100.0] * n,
        cand_latencies=[120.0] * n,
        base_costs=["0.001000"] * n,
        cand_costs=["0.002000"] * n,
    )

    monkeypatch.setenv("DATABASE_URL", test_db_url)
    get_settings.cache_clear()
    reset_db_state()

    try:
        # Regression -> non-zero exit code (1) and JSON output works.
        exit_fail = cli.main(["compare", base_id, cand_id, "--method", "wilcoxon", "--json"])
        assert exit_fail == 1
        parsed = json.loads(capsys.readouterr().out)
        assert parsed["passed"] is False
        assert len(parsed["regressed_items"]) == n

        # Relaxed thresholds file -> exit code 0 (PASS).
        th_file = tmp_path / "thresholds.json"
        th_file.write_text(
            json.dumps({"metrics": {"faithfulness": {"max_drop": 0.6}}}),
            encoding="utf-8",
        )
        exit_pass = cli.main(
            ["compare", base_id, cand_id, "--thresholds-file", str(th_file)]
        )
        assert exit_pass == 0
        out_text = capsys.readouterr().out
        assert "Result: PASS" in out_text

        # Invalid UUID -> exit code 2.
        assert cli.main(["compare", "not-a-uuid", cand_id]) == 2
        capsys.readouterr()

        # Verify installed console script `evalforge` executes cleanly.
        exe_path = Path(sys.executable).parent / "evalforge"
        env_override = {"DATABASE_URL": test_db_url}
        proc = subprocess.run(
            [str(exe_path), "compare", base_id, cand_id, "--method", "wilcoxon"],
            env=env_override,
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 1
        assert "Result: FAIL" in proc.stdout

        # Verify --api-url mode uses POST /api/v1/compare.
        def fake_post(url: str, json: dict[str, Any], timeout: float) -> httpx.Response:
            assert url == "http://evalforge.local/api/v1/compare"
            return httpx.Response(200, json={**parsed, "passed": True, "failures": []})

        monkeypatch.setattr(httpx, "post", fake_post)
        exit_api = cli.main(
            ["compare", base_id, cand_id, "--api-url", "http://evalforge.local"]
        )
        assert exit_api == 0
        capsys.readouterr()
    finally:
        reset_db_state()
        get_settings.cache_clear()


def test_compare_noisy_diff_not_flagged_by_default(
    client: TestClient,
    migrated_engine: Engine,
) -> None:
    factory = sessionmaker(bind=migrated_engine, autoflush=False, expire_on_commit=False)
    session = factory()
    try:
        n = 20
        base_scores = [{"quality": {"score": 0.80}} for _ in range(n)]
        # Half up +0.05, half down -0.055 -> tiny mean drop (-0.0025), pure noise.
        cand_scores = [
            {"quality": {"score": 0.85 if i % 2 == 0 else 0.745}} for i in range(n)
        ]
        _, base_id, cand_id = _seed_scored_runs(
            client,
            session,
            base_scores=base_scores,
            cand_scores=cand_scores,
            base_latencies=[50.0] * n,
            cand_latencies=[50.0] * n,
            base_costs=["0.000500"] * n,
            cand_costs=["0.000500"] * n,
        )
    finally:
        session.close()

    resp = client.get(
        f"/api/v1/compare?baseline_run_id={base_id}&candidate_run_id={cand_id}&method=bootstrap"
    )
    assert resp.status_code == 200
    data = resp.json()
    assert data["metrics"][0]["significant"] is False
    assert data["passed"] is True
