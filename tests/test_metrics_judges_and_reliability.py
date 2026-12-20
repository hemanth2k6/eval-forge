"""Tests for rubric/pairwise LLM judges, reliability checks, and evaluation APIs."""

import json
import uuid
from decimal import Decimal
from typing import Any

import httpx
import pytest
from fastapi.testclient import TestClient
from openai import OpenAI
from sqlalchemy.orm import Session

from evalforge.api.v1.deps import get_llm_client_factory, get_task_dispatcher
from evalforge.metrics import (
    JudgeConfigError,
    JudgeParseError,
    MetricContext,
    check_judge_reliability,
    default_registry,
)
from evalforge.models.run import RunResult, RunResultStatus, RunStatus
from evalforge.services.llm_client import LLMGatewayClient


def _make_gw(handler) -> tuple[LLMGatewayClient, httpx.Client]:
    http_client = httpx.Client(transport=httpx.MockTransport(handler))
    sdk_client = OpenAI(
        base_url="http://gateway.local/v1",
        api_key="gw-key",
        http_client=http_client,
        max_retries=0,
    )
    return LLMGatewayClient(client=sdk_client, default_model="gateway/tested"), http_client


def _chat_response(model: str, content: str, *, cost: str = "0.000100", cache_hit: str = "false"):
    return httpx.Response(
        200,
        json={
            "id": f"cmpl-{uuid.uuid4().hex[:8]}",
            "object": "chat.completion",
            "created": 1700000000,
            "model": model,
            "choices": [
                {
                    "index": 0,
                    "message": {"role": "assistant", "content": content},
                    "finish_reason": "stop",
                }
            ],
            "usage": {"prompt_tokens": 20, "completion_tokens": 10, "total_tokens": 30},
        },
        headers={"x-cost": cost, "x-cache-hit": cache_hit},
    )


def test_rubric_judge_parses_structured_verdict_and_enforces_different_model() -> None:
    seen_payloads: list[dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        seen_payloads.append(body)
        verdict = json.dumps(
            {
                "score": 4,
                "reason": "Accurate answer with minor omission.",
                "criteria": {"accuracy": 4, "completeness": 3},
            }
        )
        return _chat_response(body["model"], f"```json\n{verdict}\n```", cost="0.000250")

    gw_client, http_client = _make_gw(handler)
    judge = default_registry.get("llm_rubric_judge")
    try:
        res = judge.evaluate(
            MetricContext(
                input="What is the capital of France?",
                output="Paris",
                expected_output="Paris, France",
                tested_model="gateway/tested",
                llm_client=gw_client,
            ),
            {
                "rubric": "Score factual accuracy from 1 to 5.",
                "judge_model": "gateway/judge-v1",
                "min_score": 1,
                "max_score": 5,
                "pass_threshold": 0.75,
            },
        )

        # Judge model matching tested model must be rejected.
        with pytest.raises(JudgeConfigError, match="different"):
            judge.evaluate(
                MetricContext(
                    output="Paris",
                    tested_model="Gateway/Tested",
                    llm_client=gw_client,
                ),
                {"rubric": "Accuracy", "judge_model": "gateway/tested"},
            )
    finally:
        http_client.close()

    assert seen_payloads[0]["model"] == "gateway/judge-v1"
    assert seen_payloads[0]["response_format"] == {"type": "json_object"}
    assert res.score == pytest.approx(0.75)
    assert res.passed is True
    assert res.reason == "Accurate answer with minor omission."
    assert res.metadata["raw_score"] == 4.0
    assert res.metadata["cost"] == "0.000250"
    assert res.metadata["criteria"] == {"accuracy": 4, "completeness": 3}


@pytest.mark.parametrize(
    "bad_content",
    [
        "not json",
        '{"score": 9, "reason": "out of range"}',
        '{"score": 4, "reason": ""}',
        '{"score": true, "reason": "bool not allowed"}',
    ],
)
def test_rubric_judge_rejects_malformed_verdicts(bad_content: str) -> None:
    gw_client, http_client = _make_gw(lambda req: _chat_response("gateway/judge", bad_content))
    judge = default_registry.get("llm_rubric_judge")
    try:
        with pytest.raises(JudgeParseError):
            judge.evaluate(
                MetricContext(
                    output="x",
                    tested_model="gateway/tested",
                    llm_client=gw_client,
                ),
                {"rubric": "Score 1-5", "judge_model": "gateway/judge"},
            )
    finally:
        http_client.close()


def test_pairwise_judge_position_swap_consistent_and_bias_detection() -> None:
    # Case 1: Consistent winner A (slot 1 in AB, slot 2 in BA).
    calls_consistent = 0

    def handler_consistent(request: httpx.Request) -> httpx.Response:
        nonlocal calls_consistent
        calls_consistent += 1
        winner = "1" if calls_consistent == 1 else "2"
        return _chat_response(
            "gateway/judge",
            json.dumps({"winner": winner, "reason": "More accurate.", "confidence": 0.9}),
            cost="0.000100",
        )

    gw1, http1 = _make_gw(handler_consistent)
    pairwise = default_registry.get("llm_pairwise_judge")
    try:
        res_a = pairwise.evaluate(
            MetricContext(
                input="2+2?",
                output="4",
                candidate_b_output="5",
                tested_model="gateway/model-a",
                candidate_b_model="gateway/model-b",
                llm_client=gw1,
            ),
            {"judge_model": "gateway/judge"},
        )
        # Must differ from candidate B model as well.
        with pytest.raises(JudgeConfigError, match="different"):
            pairwise.evaluate(
                MetricContext(
                    output="4",
                    candidate_b_output="5",
                    tested_model="gateway/model-a",
                    candidate_b_model="gateway/judge",
                    llm_client=gw1,
                ),
                {"judge_model": "gateway/judge"},
            )
    finally:
        http1.close()

    assert res_a.score == 1.0
    assert res_a.metadata["winner"] == "A"
    assert res_a.metadata["consistent"] is True
    assert res_a.metadata["position_bias_detected"] is False
    assert res_a.metadata["cost"] == "0.000200"

    # Case 2: Position bias — judge always picks slot "1" in both orders -> resolved as tie.
    gw2, http2 = _make_gw(
        lambda _req: _chat_response(
            "gateway/judge",
            json.dumps({"winner": "1", "reason": "Looks better first."}),
        )
    )
    try:
        res_bias = pairwise.evaluate(
            MetricContext(
                input="2+2?",
                output="A",
                candidate_b_output="B",
                tested_model="gateway/model-a",
                candidate_b_model="gateway/model-b",
                llm_client=gw2,
            ),
            {"judge_model": "gateway/judge"},
        )
    finally:
        http2.close()

    assert res_bias.score == 0.5
    assert res_bias.metadata["winner"] == "tie"
    assert res_bias.metadata["consistent"] is False
    assert res_bias.metadata["position_bias_detected"] is True


def test_judge_reliability_rubric_and_pairwise() -> None:
    rubric_scores = iter([5, 4, 5])

    def rubric_handler(_req: httpx.Request) -> httpx.Response:
        s = next(rubric_scores)
        return _chat_response(
            "gateway/judge",
            json.dumps({"score": s, "reason": f"score={s}"}),
            cost="0.000100",
        )

    gw_r, http_r = _make_gw(rubric_handler)
    try:
        report = check_judge_reliability(
            [
                MetricContext(
                    input="Explain gravity",
                    output="Gravity attracts mass.",
                    tested_model="gateway/tested",
                    llm_client=gw_r,
                )
            ],
            metric_name="llm_rubric_judge",
            config={"rubric": "Clarity 1-5", "judge_model": "gateway/judge", "temperature": 0.5},
            repeats=3,
            tolerance=0.25,
        )
    finally:
        http_r.close()

    # Normalized scores are [1.0, 0.75, 1.0]: 1 of 3 pairs match exactly, all within 0.25.
    assert report.repeats == 3
    assert report.exact_agreement_rate == pytest.approx(0.3333, abs=0.001)
    assert report.within_tolerance_rate == 1.0
    assert report.mean_std_dev > 0.0
    assert report.total_cost == Decimal("0.000300")

    # Pairwise reliability: trial 1 consistent A, trial 2 biased tie, trial 3 consistent A.
    slot_seq = iter(["1", "2", "1", "1", "1", "2"])
    gw_p, http_p = _make_gw(
        lambda _req: _chat_response(
            "gateway/judge",
            json.dumps({"winner": next(slot_seq), "reason": "ok"}),
        )
    )
    try:
        p_report = check_judge_reliability(
            [
                MetricContext(
                    input="Q",
                    output="A",
                    candidate_b_output="B",
                    tested_model="gateway/a",
                    candidate_b_model="gateway/b",
                    llm_client=gw_p,
                )
            ],
            metric_name="llm_pairwise_judge",
            config={"judge_model": "gateway/judge"},
            repeats=3,
        )
    finally:
        http_p.close()

    assert p_report.items[0].majority_winner == "A"
    assert p_report.items[0].majority_agreement_rate == pytest.approx(0.6667, abs=0.001)
    assert p_report.position_consistent_rate == pytest.approx(0.6667, abs=0.001)


def test_metrics_evaluate_compare_and_reliability_apis(
    client: TestClient,
    db_session: Session,
) -> None:
    # Registry listing endpoint
    listed = client.get("/api/v1/metrics")
    assert listed.status_code == 200
    assert any(m["name"] == "exact_match" for m in listed.json())
    assert all(
        m["kind"] == "deterministic"
        for m in client.get("/api/v1/metrics?kind=deterministic").json()
    )

    # Seed project, dataset, items, two experiments, and two completed runs.
    proj_id = client.post("/api/v1/projects", json={"name": "eval-phase3"}).json()["id"]
    ds_id = client.post(
        "/api/v1/datasets",
        json={"project_id": proj_id, "name": "qa"},
    ).json()["id"]
    item_id = client.post(
        f"/api/v1/datasets/{ds_id}/items",
        json={"input": {"q": "2+2?"}, "expected_output": "4"},
    ).json()["id"]

    exp_a = client.post(
        "/api/v1/experiments",
        json={
            "project_id": proj_id,
            "dataset_id": ds_id,
            "name": "exp-a",
            "prompt_template": "{{q}}",
            "model": "gateway/model-a",
        },
    ).json()["id"]
    exp_b = client.post(
        "/api/v1/experiments",
        json={
            "project_id": proj_id,
            "dataset_id": ds_id,
            "name": "exp-b",
            "prompt_template": "{{q}}",
            "model": "gateway/model-b",
        },
    ).json()["id"]

    client.app.dependency_overrides[get_task_dispatcher] = lambda: (lambda _rid: None)
    try:
        run_a_id = client.post(f"/api/v1/experiments/{exp_a}/runs").json()["id"]
        run_b_id = client.post(f"/api/v1/experiments/{exp_b}/runs").json()["id"]
    finally:
        client.app.dependency_overrides.pop(get_task_dispatcher, None)

    res_a = db_session.query(RunResult).filter_by(run_id=uuid.UUID(run_a_id)).one()
    res_b = db_session.query(RunResult).filter_by(run_id=uuid.UUID(run_b_id)).one()
    res_a.status = RunResultStatus.COMPLETED
    res_a.output = "4"
    res_b.status = RunResultStatus.COMPLETED
    res_b.output = "four"
    res_a.run.status = RunStatus.COMPLETED
    res_b.run.status = RunStatus.COMPLETED
    db_session.commit()

    # Deterministic evaluation works without gateway configuration.
    det_resp = client.post(
        f"/api/v1/runs/{run_a_id}/evaluate",
        json={
            "metrics": [
                {"name": "exact_match"},
                {"name": "contains"},
                {"name": "rouge_l"},
            ]
        },
    )
    assert det_resp.status_code == 200
    assert det_resp.json()["metrics"]["exact_match"]["mean_score"] == 1.0

    # Pairwise metric rejected on single-run /evaluate.
    bad_pw = client.post(
        f"/api/v1/runs/{run_a_id}/evaluate",
        json={"metrics": [{"name": "llm_pairwise_judge"}]},
    )
    assert bad_pw.status_code == 422

    # Mocked gateway for rubric judge, embedding similarity, compare, and reliability.
    def handler(request: httpx.Request) -> httpx.Response:
        if str(request.url).endswith("/embeddings"):
            return httpx.Response(
                200,
                json={
                    "object": "list",
                    "model": "gateway/embed",
                    "data": [
                        {"object": "embedding", "index": 0, "embedding": [1.0, 0.0]},
                        {"object": "embedding", "index": 1, "embedding": [1.0, 0.0]},
                    ],
                },
                headers={"x-cost": "0.000010"},
            )
        body = json.loads(request.content)
        sys_msg = body["messages"][0]["content"]
        if "pairwise" in sys_msg:
            # Always prefer "4" (slot 1 in AB, slot 2 in BA).
            user_msg = body["messages"][1]["content"]
            resp1_is_a = "Response 1:\n4" in user_msg
            winner = "1" if resp1_is_a else "2"
            return _chat_response(
                body["model"],
                json.dumps({"winner": winner, "reason": "Numeric exactness."}),
                cost="0.000100",
            )
        return _chat_response(
            body["model"],
            json.dumps({"score": 5, "reason": "Exact and clear."}),
            cost="0.000200",
        )

    gw_client, http_client = _make_gw(handler)
    client.app.dependency_overrides[get_llm_client_factory] = lambda: (lambda: gw_client)
    try:
        # Same judge model as tested model rejected with 422.
        same_model = client.post(
            f"/api/v1/runs/{run_a_id}/evaluate",
            json={
                "metrics": [
                    {
                        "name": "llm_rubric_judge",
                        "config": {"rubric": "Accuracy", "judge_model": "gateway/model-a"},
                    }
                ]
            },
        )
        assert same_model.status_code == 422

        # Rubric judge + embedding similarity stored with reasons.
        eval_resp = client.post(
            f"/api/v1/runs/{run_a_id}/evaluate",
            json={
                "metrics": [
                    {
                        "name": "llm_rubric_judge",
                        "alias": "correctness",
                        "config": {"rubric": "Accuracy", "judge_model": "gateway/judge"},
                    },
                    {
                        "name": "embedding_similarity",
                        "config": {"model": "gateway/embed"},
                    },
                ]
            },
        )
        assert eval_resp.status_code == 200
        assert eval_resp.json()["metrics"]["correctness"]["mean_score"] == 1.0
        assert eval_resp.json()["metrics"]["embedding_similarity"]["mean_score"] == 1.0

        # Compare Run A vs Run B with position swap.
        cmp_resp = client.post(
            "/api/v1/runs/compare",
            json={
                "run_a_id": run_a_id,
                "run_b_id": run_b_id,
                "alias": "ab_eval",
                "config": {"judge_model": "gateway/judge"},
            },
        )
        assert cmp_resp.status_code == 200
        cmp_data = cmp_resp.json()
        assert cmp_data["run_a_wins"] == 1
        assert cmp_data["run_b_wins"] == 0
        assert cmp_data["inconsistent_count"] == 0
        assert cmp_data["items"][0]["dataset_item_id"] == item_id

        # Verify mirrored scores & reasons persisted on both runs.
        res_a_data = client.get(f"/api/v1/runs/{run_a_id}/results").json()["items"][0]
        res_b_data = client.get(f"/api/v1/runs/{run_b_id}/results").json()["items"][0]
        assert res_a_data["scores"]["correctness"]["reason"] == "Exact and clear."
        assert res_a_data["scores"]["ab_eval"]["score"] == 1.0
        assert res_b_data["scores"]["ab_eval"]["score"] == 0.0

        # Self-compare rejected.
        assert (
            client.post(
                "/api/v1/runs/compare",
                json={"run_a_id": run_a_id, "run_b_id": run_a_id},
            ).status_code
            == 422
        )

        # Judge reliability API endpoint.
        rel_resp = client.post(
            "/api/v1/metrics/reliability",
            json={
                "metric_name": "llm_rubric_judge",
                "repeats": 3,
                "config": {"rubric": "Accuracy", "judge_model": "gateway/judge"},
                "items": [
                    {
                        "input": "2+2?",
                        "output": "4",
                        "expected_output": "4",
                        "tested_model": "gateway/model-a",
                    }
                ],
            },
        )
        assert rel_resp.status_code == 200
        assert rel_resp.json()["exact_agreement_rate"] == 1.0
    finally:
        client.app.dependency_overrides.pop(get_llm_client_factory, None)
        http_client.close()
