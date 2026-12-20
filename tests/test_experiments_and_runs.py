"""End-to-end tests for experiments, Celery fan-out runner, retries, idempotency, and resume."""

import json
import threading
import time
import uuid
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from typing import Any

import httpx
import pytest
from fastapi.testclient import TestClient
from openai import OpenAI
from sqlalchemy import Engine, select
from sqlalchemy.orm import Session, sessionmaker

from evalforge.api.v1.deps import get_task_dispatcher
from evalforge.celery_app import celery_app
from evalforge.config import Settings
from evalforge.models.run import Run, RunResult, RunResultStatus, RunStatus
from evalforge.services.concurrency import LocalConcurrencyLimiter
from evalforge.services.experiment_runner import (
    compute_backoff_seconds,
    process_run_result,
)
from evalforge.services.llm_client import LLMGatewayClient
from evalforge.tasks import experiment_tasks


def _make_gateway_client(handler) -> tuple[LLMGatewayClient, httpx.Client]:
    http_client = httpx.Client(transport=httpx.MockTransport(handler))
    sdk_client = OpenAI(
        base_url="http://gateway.local/v1",
        api_key="gw-test-key",
        http_client=http_client,
        max_retries=0,
    )
    return LLMGatewayClient(client=sdk_client, default_model="gateway/default"), http_client


def _seed_project_dataset_experiment(
    client: TestClient,
    *,
    items: list[dict[str, Any]],
    prompt_template: str = "Answer concisely: {{question}}",
    model: str = "gateway/gpt-4o-mini",
    params: dict[str, Any] | None = None,
) -> tuple[str, str, str]:
    proj = client.post("/api/v1/projects", json={"name": f"p-{uuid.uuid4()}"}).json()
    ds = client.post(
        "/api/v1/datasets",
        json={"project_id": proj["id"], "name": "ds"},
    ).json()
    for item in items:
        r = client.post(f"/api/v1/datasets/{ds['id']}/items", json=item)
        assert r.status_code == 201
    exp = client.post(
        "/api/v1/experiments",
        json={
            "project_id": proj["id"],
            "dataset_id": ds["id"],
            "name": "exp-1",
            "prompt_template": prompt_template,
            "model": model,
            "params": params or {"temperature": 0.0, "max_tokens": 64},
        },
    )
    assert exp.status_code == 201
    return proj["id"], ds["id"], exp.json()["id"]


def test_experiment_crud_and_validation(client: TestClient) -> None:
    proj_id = client.post("/api/v1/projects", json={"name": "exp-proj"}).json()["id"]
    other_proj_id = client.post("/api/v1/projects", json={"name": "other-proj"}).json()["id"]
    ds_id = client.post(
        "/api/v1/datasets",
        json={"project_id": proj_id, "name": "evals"},
    ).json()["id"]

    # Cross-project dataset rejected
    bad_proj = client.post(
        "/api/v1/experiments",
        json={
            "project_id": other_proj_id,
            "dataset_id": ds_id,
            "name": "mismatch",
            "prompt_template": "Hi {{input}}",
            "model": "m1",
        },
    )
    assert bad_proj.status_code == 400

    # Malformed template rejected
    bad_tpl = client.post(
        "/api/v1/experiments",
        json={
            "project_id": proj_id,
            "dataset_id": ds_id,
            "name": "bad-tpl",
            "prompt_template": "Broken {{unclosed",
            "model": "m1",
        },
    )
    assert bad_tpl.status_code == 422

    # Create valid experiment
    created_resp = client.post(
        "/api/v1/experiments",
        json={
            "project_id": proj_id,
            "dataset_id": ds_id,
            "name": "qa-v1",
            "prompt_template": "Context: {{context}}\nQ: {{question}}",
            "model": "gateway/llama-3",
            "params": {"temperature": 0.2, "system_prompt": "Be concise."},
        },
    )
    assert created_resp.status_code == 201
    exp = created_resp.json()
    assert exp["variables"] == ["context", "question"]
    exp_id = exp["id"]

    # Duplicate name in same project -> 409
    dup = client.post(
        "/api/v1/experiments",
        json={
            "project_id": proj_id,
            "dataset_id": ds_id,
            "name": "qa-v1",
            "prompt_template": "Q: {{question}}",
            "model": "gateway/llama-3",
        },
    )
    assert dup.status_code == 409

    # List filtered by project & dataset
    listed = client.get(f"/api/v1/experiments?project_id={proj_id}&dataset_id={ds_id}")
    assert listed.status_code == 200
    assert listed.json()["total"] == 1

    # Patch prompt template updates variables
    patched = client.patch(
        f"/api/v1/experiments/{exp_id}",
        json={"prompt_template": "Only {{question}}", "model": "gateway/llama-3.1"},
    )
    assert patched.status_code == 200
    assert patched.json()["variables"] == ["question"]
    assert patched.json()["model"] == "gateway/llama-3.1"

    # Delete
    assert client.delete(f"/api/v1/experiments/{exp_id}").status_code == 204
    assert client.get(f"/api/v1/experiments/{exp_id}").status_code == 404


def test_run_fanout_mocked_gateway_progress_and_idempotency(
    client: TestClient,
    db_session: Session,
) -> None:
    _, _, exp_id = _seed_project_dataset_experiment(
        client,
        items=[
            {"input": {"question": "2+2?"}, "expected_output": "4"},
            {"input": {"question": "Capital of France?"}, "expected_output": "Paris"},
        ],
        prompt_template="Q: {{question}}",
        model="gateway/test-model",
        params={"temperature": 0.0, "max_tokens": 32, "system_prompt": "Short answers."},
    )

    enqueued: list[str] = []
    client.app.dependency_overrides[get_task_dispatcher] = lambda: enqueued.append
    try:
        r1 = client.post(
            f"/api/v1/experiments/{exp_id}/runs",
            json={"idempotency_key": "run-key-1", "concurrency": 2},
        )
        # Replaying with same idempotency_key returns 200 and enqueues nothing extra.
        r2 = client.post(
            f"/api/v1/experiments/{exp_id}/runs",
            headers={"Idempotency-Key": "run-key-1"},
        )
    finally:
        client.app.dependency_overrides.pop(get_task_dispatcher, None)

    assert r1.status_code == 201
    assert r2.status_code == 200
    assert r1.json()["id"] == r2.json()["id"]
    run_id = r1.json()["id"]
    assert len(enqueued) == 2

    # Progress while still pending/running
    prog_before = client.get(f"/api/v1/runs/{run_id}/progress").json()
    assert prog_before["total_items"] == 2
    assert prog_before["pending_items"] == 2
    assert prog_before["progress_pct"] == 0.0

    # Execute tasks against mocked LLM Gateway returning cache-hit & token-cost headers.
    sent_payloads: list[dict[str, Any]] = []
    answer_by_prompt = {
        "Q: 2+2?": ("4", {"x-cache-hit": "true", "x-token-cost": "0.000150"}),
        "Q: Capital of France?": ("Paris", {"x-cache-hit": "false", "x-cost": "0.000250"}),
    }

    def handler(request: httpx.Request) -> httpx.Response:
        assert str(request.url) == "http://gateway.local/v1/chat/completions"
        payload = json.loads(request.content)
        sent_payloads.append(payload)
        user_content = payload["messages"][-1]["content"]
        answer, hdrs = answer_by_prompt[user_content]
        return httpx.Response(
            200,
            json={
                "id": f"cmpl-{len(sent_payloads) - 1}",
                "object": "chat.completion",
                "created": 1700000000,
                "model": payload["model"],
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": answer},
                        "finish_reason": "stop",
                    }
                ],
                "usage": {"prompt_tokens": 10, "completion_tokens": 2, "total_tokens": 12},
            },
            headers=hdrs,
        )

    gw_client, http_client = _make_gateway_client(handler)
    try:
        for result_id in enqueued:
            outcome = process_run_result(db_session, uuid.UUID(result_id), llm_client=gw_client)
            assert outcome.status == "completed"

        # Redelivering an already-completed item is a no-op (does not call gateway).
        dup_outcome = process_run_result(
            db_session,
            uuid.UUID(enqueued[0]),
            llm_client=gw_client,
        )
        assert dup_outcome.status == "skipped"
    finally:
        http_client.close()

    assert len(sent_payloads) == 2
    assert {p["messages"][-1]["content"] for p in sent_payloads} == {
        "Q: 2+2?",
        "Q: Capital of France?",
    }
    assert all(
        p["messages"][0] == {"role": "system", "content": "Short answers."} for p in sent_payloads
    )
    assert sent_payloads[0]["temperature"] == 0.0
    assert sent_payloads[0]["max_tokens"] == 32

    prog_after = client.get(f"/api/v1/runs/{run_id}/progress").json()
    assert prog_after["status"] == "completed"
    assert prog_after["completed_items"] == 2
    assert prog_after["failed_items"] == 0
    assert prog_after["progress_pct"] == 100.0
    assert prog_after["cache_hits"] == 1
    assert prog_after["cache_hit_rate"] == pytest.approx(0.5)
    assert Decimal(prog_after["total_cost"]) == Decimal("0.000400")
    assert prog_after["prompt_tokens"] == 20
    assert prog_after["completion_tokens"] == 4
    assert prog_after["total_tokens"] == 24
    assert prog_after["avg_latency_ms"] is not None

    results = client.get(f"/api/v1/runs/{run_id}/results").json()
    assert results["total"] == 2
    assert {r["output"] for r in results["items"]} == {"4", "Paris"}
    assert {r["cache_hit"] for r in results["items"]} == {True, False}

    listed_runs = client.get(f"/api/v1/runs?experiment_id={exp_id}&status=completed").json()
    assert listed_runs["total"] == 1
    assert listed_runs["items"][0]["id"] == run_id


def test_empty_dataset_run_completes_immediately(client: TestClient) -> None:
    _, _, exp_id = _seed_project_dataset_experiment(client, items=[])
    enqueued: list[str] = []
    client.app.dependency_overrides[get_task_dispatcher] = lambda: enqueued.append
    try:
        resp = client.post(f"/api/v1/experiments/{exp_id}/runs")
    finally:
        client.app.dependency_overrides.pop(get_task_dispatcher, None)

    assert resp.status_code == 201
    assert resp.json()["status"] == "completed"
    assert resp.json()["total_items"] == 0
    assert enqueued == []


def test_retry_backoff_exhaustion_and_non_retryable_errors(
    client: TestClient,
    db_session: Session,
) -> None:
    assert compute_backoff_seconds(0, base_seconds=1.0, max_seconds=10.0, jitter=False) == 1.0
    assert compute_backoff_seconds(2, base_seconds=1.0, max_seconds=10.0, jitter=False) == 4.0
    assert compute_backoff_seconds(5, base_seconds=1.0, max_seconds=10.0, jitter=False) == 10.0

    _, _, exp_id = _seed_project_dataset_experiment(
        client,
        items=[
            {"input": {"question": "flaky"}},
            {"input": {"question": "missing-var-case"}},
            {"input": {"question": "bad-request"}},
        ],
        prompt_template="Q: {{question}}",
    )
    enqueued: list[str] = []
    client.app.dependency_overrides[get_task_dispatcher] = lambda: enqueued.append
    try:
        run_resp = client.post(f"/api/v1/experiments/{exp_id}/runs")
    finally:
        client.app.dependency_overrides.pop(get_task_dispatcher, None)
    run_id = run_resp.json()["id"]

    # Map result IDs by question text.
    result_by_q: dict[str, uuid.UUID] = {}
    for rid in enqueued:
        row = db_session.get(RunResult, uuid.UUID(rid))
        assert row is not None
        assert row.dataset_item is not None
        result_by_q[row.dataset_item.input["question"]] = row.id

    call_counts = {"flaky": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        content = json.loads(request.content)["messages"][-1]["content"]
        if "flaky" in content:
            call_counts["flaky"] += 1
            if call_counts["flaky"] < 2:
                return httpx.Response(503, json={"error": {"message": "temporary outage"}})
            return httpx.Response(
                200,
                json={
                    "id": "ok",
                    "object": "chat.completion",
                    "created": 1700000000,
                    "model": "gateway/gpt-4o-mini",
                    "choices": [
                        {
                            "index": 0,
                            "message": {"role": "assistant", "content": "recovered"},
                            "finish_reason": "stop",
                        }
                    ],
                },
            )
        if "bad-request" in content:
            return httpx.Response(400, json={"error": {"message": "invalid params"}})
        raise AssertionError(f"Unexpected prompt: {content}")

    gw_client, http_client = _make_gateway_client(handler)
    try:
        # Attempt 1 on flaky -> retryable, returns to pending.
        o1 = process_run_result(
            db_session,
            result_by_q["flaky"],
            llm_client=gw_client,
            retries_used=0,
            max_retries=2,
        )
        assert o1.status == "retry"
        assert o1.retryable is True

        # Attempt 2 on flaky -> succeeds.
        o2 = process_run_result(
            db_session,
            result_by_q["flaky"],
            llm_client=gw_client,
            retries_used=1,
            max_retries=2,
        )
        assert o2.status == "completed"
        flaky_row = db_session.get(RunResult, result_by_q["flaky"])
        assert flaky_row is not None
        assert flaky_row.attempts == 2
        assert flaky_row.output == "recovered"

        # 400 Bad Request is non-retryable -> fails immediately.
        o_bad = process_run_result(
            db_session,
            result_by_q["bad-request"],
            llm_client=gw_client,
            retries_used=0,
            max_retries=3,
        )
        assert o_bad.status == "failed"
        assert o_bad.retryable is False

        # Exhaust retries on missing template variable (also non-retryable).
        run = db_session.get(Run, uuid.UUID(run_id))
        assert run is not None
        run.prompt_template = "Need {{nonexistent}}"
        db_session.commit()
        o_tpl = process_run_result(
            db_session,
            result_by_q["missing-var-case"],
            llm_client=gw_client,
            retries_used=0,
            max_retries=3,
        )
        assert o_tpl.status == "failed"
        assert o_tpl.retryable is False
    finally:
        http_client.close()

    prog = client.get(f"/api/v1/runs/{run_id}/progress").json()
    assert prog["status"] == "completed"
    assert prog["completed_items"] == 1
    assert prog["failed_items"] == 2
    assert "2 of 3" in prog["error_message"]


def test_crash_recovery_and_resume_only_requeues_unfinished(
    client: TestClient,
    db_session: Session,
) -> None:
    _, _, exp_id = _seed_project_dataset_experiment(
        client,
        items=[
            {"input": {"question": "done"}},
            {"input": {"question": "stale"}},
            {"input": {"question": "failed"}},
            {"input": {"question": "pending"}},
        ],
        prompt_template="Q: {{question}}",
    )

    enqueued: list[str] = []
    client.app.dependency_overrides[get_task_dispatcher] = lambda: enqueued.append
    try:
        run_id = client.post(f"/api/v1/experiments/{exp_id}/runs").json()["id"]
    finally:
        client.app.dependency_overrides.pop(get_task_dispatcher, None)

    rows = db_session.scalars(
        select(RunResult).where(RunResult.run_id == uuid.UUID(run_id))
    ).all()
    by_q = {r.dataset_item.input["question"]: r for r in rows if r.dataset_item is not None}

    by_q["done"].status = RunResultStatus.COMPLETED
    by_q["done"].output = "already-done"
    by_q["stale"].status = RunResultStatus.RUNNING
    by_q["stale"].locked_at = datetime.now(UTC) - timedelta(minutes=10)
    by_q["failed"].status = RunResultStatus.FAILED
    by_q["failed"].error = "gateway timeout"
    by_q["pending"].status = RunResultStatus.PENDING
    db_session.commit()

    # Resume with retry_failed=False skips both completed and failed.
    requeued_skip_fail: list[str] = []
    client.app.dependency_overrides[get_task_dispatcher] = lambda: requeued_skip_fail.append
    try:
        res_skip = client.post(
            f"/api/v1/runs/{run_id}/resume",
            json={"retry_failed": False, "stale_after_seconds": 60},
        )
    finally:
        client.app.dependency_overrides.pop(get_task_dispatcher, None)
    assert res_skip.status_code == 200
    assert res_skip.json()["stale_recovered_count"] == 1
    assert res_skip.json()["skipped_completed_count"] == 1
    assert set(requeued_skip_fail) == {str(by_q["stale"].id), str(by_q["pending"].id)}

    # Resume with default retry_failed=True picks up failed as well (still skips completed).
    requeued_all: list[str] = []
    client.app.dependency_overrides[get_task_dispatcher] = lambda: requeued_all.append
    try:
        res_all = client.post(f"/api/v1/runs/{run_id}/resume")
    finally:
        client.app.dependency_overrides.pop(get_task_dispatcher, None)
    assert res_all.status_code == 200
    assert res_all.json()["requeued_count"] == 3
    assert str(by_q["done"].id) not in requeued_all

    # Complete remaining items and confirm 'done' was never re-called.
    called_prompts: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        prompt = json.loads(request.content)["messages"][-1]["content"]
        called_prompts.append(prompt)
        return httpx.Response(
            200,
            json={
                "id": "r",
                "object": "chat.completion",
                "created": 1700000000,
                "model": "gateway/gpt-4o-mini",
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": f"ans:{prompt}"},
                        "finish_reason": "stop",
                    }
                ],
            },
        )

    gw_client, http_client = _make_gateway_client(handler)
    try:
        for rid in requeued_all:
            assert process_run_result(db_session, uuid.UUID(rid), llm_client=gw_client).status == (
                "completed"
            )
    finally:
        http_client.close()

    assert len(called_prompts) == 3
    assert all("done" not in p for p in called_prompts)
    assert client.get(f"/api/v1/runs/{run_id}/progress").json()["status"] == "completed"


def test_dispatch_failure_persists_pending_run_for_resume(client: TestClient) -> None:
    _, _, exp_id = _seed_project_dataset_experiment(
        client,
        items=[{"input": {"question": "one"}}],
    )

    def broken_dispatcher(_result_id: str) -> None:
        raise ConnectionError("redis down")

    client.app.dependency_overrides[get_task_dispatcher] = lambda: broken_dispatcher
    try:
        resp = client.post(f"/api/v1/experiments/{exp_id}/runs")
    finally:
        client.app.dependency_overrides.pop(get_task_dispatcher, None)

    assert resp.status_code == 503
    run_id = resp.json()["detail"]["run_id"]
    run_data = client.get(f"/api/v1/runs/{run_id}").json()
    assert run_data["status"] == "pending"
    assert run_data["total_items"] == 1

    requeued: list[str] = []
    client.app.dependency_overrides[get_task_dispatcher] = lambda: requeued.append
    try:
        resumed = client.post(f"/api/v1/runs/{run_id}/resume")
    finally:
        client.app.dependency_overrides.pop(get_task_dispatcher, None)
    assert resumed.status_code == 200
    assert resumed.json()["requeued_count"] == 1
    assert len(requeued) == 1


def test_runner_enforces_bounded_concurrency(
    client: TestClient,
    migrated_engine: Engine,
) -> None:
    _, _, exp_id = _seed_project_dataset_experiment(
        client,
        items=[{"input": {"question": f"q-{i}"}} for i in range(6)],
    )
    enqueued: list[str] = []
    client.app.dependency_overrides[get_task_dispatcher] = lambda: enqueued.append
    try:
        client.post(f"/api/v1/experiments/{exp_id}/runs", json={"concurrency": 2})
    finally:
        client.app.dependency_overrides.pop(get_task_dispatcher, None)

    limiter = LocalConcurrencyLimiter()
    factory = sessionmaker(bind=migrated_engine, autoflush=False, expire_on_commit=False)
    lock = threading.Lock()
    active = 0
    peak = 0

    def handler(_request: httpx.Request) -> httpx.Response:
        nonlocal active, peak
        with lock:
            active += 1
            peak = max(peak, active)
        time.sleep(0.05)
        with lock:
            active -= 1
        return httpx.Response(
            200,
            json={
                "id": "c",
                "object": "chat.completion",
                "created": 1700000000,
                "model": "gateway/gpt-4o-mini",
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": "ok"},
                        "finish_reason": "stop",
                    }
                ],
            },
        )

    gw_client, http_client = _make_gateway_client(handler)
    outcomes: list[str] = []

    def run_one(result_id: str) -> None:
        session = factory()
        try:
            outcome = process_run_result(
                session,
                uuid.UUID(result_id),
                llm_client=gw_client,
                limiter=limiter,
            )
            with lock:
                outcomes.append(outcome.status)
        finally:
            session.close()

    threads = [threading.Thread(target=run_one, args=(rid,)) for rid in enqueued]
    try:
        for t in threads:
            t.start()
        for t in threads:
            t.join()
    finally:
        http_client.close()

    assert outcomes == ["completed"] * 6
    assert peak == 2


def test_celery_task_config_and_execution(
    client: TestClient,
    migrated_engine: Engine,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    assert celery_app.conf.task_acks_late is True
    assert celery_app.conf.task_reject_on_worker_lost is True
    assert celery_app.conf.worker_prefetch_multiplier == 1

    _, _, exp_id = _seed_project_dataset_experiment(
        client,
        items=[{"input": {"question": "celery?"}}],
    )
    enqueued: list[str] = []
    client.app.dependency_overrides[get_task_dispatcher] = lambda: enqueued.append
    try:
        run_id = client.post(f"/api/v1/experiments/{exp_id}/runs").json()["id"]
    finally:
        client.app.dependency_overrides.pop(get_task_dispatcher, None)

    factory = sessionmaker(bind=migrated_engine, autoflush=False, expire_on_commit=False)

    def handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "id": "ct",
                "object": "chat.completion",
                "created": 1700000000,
                "model": "gateway/gpt-4o-mini",
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": "yes"},
                        "finish_reason": "stop",
                    }
                ],
            },
            headers={"x-cache-hit": "1", "x-cost": "0.00005"},
        )

    gw_client, http_client = _make_gateway_client(handler)
    monkeypatch.setattr(experiment_tasks, "get_session_factory", lambda: factory)
    monkeypatch.setattr(experiment_tasks, "get_llm_client", lambda: gw_client)
    monkeypatch.setattr(
        experiment_tasks,
        "get_concurrency_limiter",
        lambda: LocalConcurrencyLimiter(),
    )
    monkeypatch.setattr(
        experiment_tasks,
        "get_settings",
        lambda: Settings(celery_task_always_eager=True, llm_gateway_max_task_retries=2),
    )

    try:
        async_result = experiment_tasks.execute_run_item_task.apply(args=[enqueued[0]])
    finally:
        http_client.close()

    assert async_result.get() == "completed"
    prog = client.get(f"/api/v1/runs/{run_id}/progress").json()
    assert prog["status"] == "completed"
    assert prog["cache_hits"] == 1
    assert Decimal(prog["total_cost"]) == Decimal("0.000050")
    assert client.get(f"/api/v1/runs/{run_id}").json()["status"] == RunStatus.COMPLETED.value
