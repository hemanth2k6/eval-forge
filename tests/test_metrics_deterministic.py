"""Tests for metric registry and deterministic evaluation metrics."""

import json
from collections.abc import Mapping
from typing import Any

import httpx
import pytest
from openai import OpenAI

from evalforge.metrics import (
    Metric,
    MetricConfigError,
    MetricContext,
    MetricKind,
    MetricNotFoundError,
    MetricRegistrationError,
    MetricRegistry,
    MetricResult,
    default_registry,
)
from evalforge.services.llm_client import LLMGatewayClient


class _DummyMetric(Metric):
    name = "dummy_custom"
    kind = MetricKind.DETERMINISTIC
    description = "Custom plugin metric for testing."

    def evaluate(
        self,
        context: MetricContext,
        config: Mapping[str, Any] | None = None,
    ) -> MetricResult:
        return MetricResult(score=0.42, passed=True, reason="custom plugin ran")


def test_registry_builtins_and_custom_plugin() -> None:
    expected = {
        "exact_match",
        "regex",
        "json_schema",
        "contains",
        "not_contains",
        "rouge_l",
        "bleu_lite",
        "embedding_similarity",
        "llm_rubric_judge",
        "llm_pairwise_judge",
    }
    assert expected.issubset(set(default_registry.names()))
    assert all(
        m.kind == MetricKind.DETERMINISTIC
        for m in default_registry.list_metrics(kind=MetricKind.DETERMINISTIC)
    )

    registry = MetricRegistry()
    plugin = _DummyMetric()
    registry.register(plugin)
    assert registry.get("dummy_custom").evaluate(MetricContext(output="x")).score == 0.42

    with pytest.raises(MetricRegistrationError):
        registry.register(plugin)

    registry.register(plugin, replace=True)
    with pytest.raises(MetricNotFoundError):
        registry.get("nonexistent")


def test_exact_match_metric() -> None:
    metric = default_registry.get("exact_match")
    assert metric.evaluate(MetricContext(output="  Paris ", expected_output="Paris")).score == 1.0
    assert (
        metric.evaluate(
            MetricContext(output="paris", expected_output="Paris"),
            {"case_sensitive": True},
        ).score
        == 0.0
    )
    assert (
        metric.evaluate(
            MetricContext(output="Hello   world", expected_output="hello world"),
            {"case_sensitive": False, "normalize_whitespace": True},
        ).passed
        is True
    )
    missing = metric.evaluate(MetricContext(output="Paris", expected_output=None))
    assert missing.score == 0.0
    assert "missing" in missing.reason


def test_regex_metric() -> None:
    metric = default_registry.get("regex")
    ok = metric.evaluate(
        MetricContext(output="Ticket ID: abc-123"),
        {"pattern": r"abc-\d+", "flags": ["IGNORECASE"]},
    )
    assert ok.passed is True
    assert ok.score == 1.0

    inv = metric.evaluate(
        MetricContext(output="No secrets here"),
        {"pattern": r"sk-[a-z0-9]+", "invert": True},
    )
    assert inv.passed is True

    with pytest.raises(MetricConfigError):
        metric.evaluate(MetricContext(output="hi"), {"pattern": "[invalid"})
    with pytest.raises(MetricConfigError):
        metric.evaluate(MetricContext(output="hi"), {})


def test_json_schema_metric() -> None:
    metric = default_registry.get("json_schema")
    schema = {
        "type": "object",
        "properties": {"answer": {"type": "string"}, "confidence": {"type": "number"}},
        "required": ["answer"],
    }
    valid = metric.evaluate(
        MetricContext(output='{"answer": "Paris", "confidence": 0.9}'),
        {"schema": schema},
    )
    assert valid.passed is True

    fenced = metric.evaluate(
        MetricContext(output='```json\n{"answer": "Paris"}\n```'),
        {"schema": schema, "strip_code_fences": True},
    )
    assert fenced.passed is True

    invalid_json = metric.evaluate(MetricContext(output="not json"), {"schema": schema})
    assert invalid_json.passed is False
    assert "valid JSON" in invalid_json.reason

    invalid_schema = metric.evaluate(
        MetricContext(output='{"confidence": 0.5}'),
        {"schema": schema},
    )
    assert invalid_schema.passed is False
    assert "answer" in invalid_schema.reason


def test_contains_and_not_contains_metrics() -> None:
    contains = default_registry.get("contains")
    not_contains = default_registry.get("not_contains")

    assert (
        contains.evaluate(
            MetricContext(output="Paris is the capital of France"),
            {"substrings": ["paris", "france"], "match_all": True},
        ).passed
        is True
    )
    assert (
        contains.evaluate(
            MetricContext(output="Paris is lovely"),
            {"substrings": ["paris", "london"], "match_all": True},
        ).passed
        is False
    )
    assert (
        contains.evaluate(
            MetricContext(output="Paris is lovely"),
            {"substrings": ["paris", "london"], "match_all": False},
        ).passed
        is True
    )
    # Fallback to expected_output
    assert (
        contains.evaluate(MetricContext(output="The answer is 42.", expected_output="42")).passed
        is True
    )

    assert (
        not_contains.evaluate(
            MetricContext(output="Safe answer"),
            {"substrings": ["password", "secret"]},
        ).passed
        is True
    )
    bad = not_contains.evaluate(
        MetricContext(output="Here is the SECRET key"),
        {"substrings": ["password", "secret"]},
    )
    assert bad.passed is False
    assert bad.metadata["forbidden_found"] == ["secret"]


def test_rouge_l_and_bleu_lite_metrics() -> None:
    rouge = default_registry.get("rouge_l")
    bleu = default_registry.get("bleu_lite")

    r_exact = rouge.evaluate(
        MetricContext(output="the cat sat on the mat", expected_output="the cat sat on the mat")
    )
    assert r_exact.score == pytest.approx(1.0)

    r_partial = rouge.evaluate(
        MetricContext(output="the cat sat", expected_output="the cat sat on the mat")
    )
    assert 0.5 < r_partial.score < 1.0

    r_disjoint = rouge.evaluate(
        MetricContext(output="alpha beta gamma", expected_output="one two three")
    )
    assert r_disjoint.score == 0.0

    b_exact = bleu.evaluate(
        MetricContext(output="the cat sat on the mat", expected_output="the cat sat on the mat")
    )
    assert b_exact.score == pytest.approx(1.0)

    b_partial = bleu.evaluate(
        MetricContext(output="the cat sat", expected_output="the cat sat on the mat"),
        {"pass_threshold": 0.4},
    )
    assert 0.0 < b_partial.score < 1.0
    assert b_partial.metadata["brevity_penalty"] < 1.0

    b_disjoint = bleu.evaluate(
        MetricContext(output="the cat sat", expected_output="a dog ran")
    )
    assert b_disjoint.score == 0.0

    with pytest.raises(MetricConfigError):
        bleu.evaluate(MetricContext(output="a", expected_output="a"), {"max_n": 9})


def test_embedding_similarity_metric_via_gateway() -> None:
    captured_urls: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        captured_urls.append(str(request.url))
        body = json.loads(request.content)
        assert body["model"] == "gateway/embed-v1"
        assert body["input"] == ["hello world", "hi world"]
        return httpx.Response(
            200,
            json={
                "object": "list",
                "model": "gateway/embed-v1",
                "data": [
                    {"object": "embedding", "index": 1, "embedding": [0.8, 0.6]},
                    {"object": "embedding", "index": 0, "embedding": [1.0, 0.0]},
                ],
                "usage": {"prompt_tokens": 6, "total_tokens": 6},
            },
            headers={"x-cost": "0.000012", "x-cache-hit": "true"},
        )

    http_client = httpx.Client(transport=httpx.MockTransport(handler))
    sdk_client = OpenAI(
        base_url="http://gateway.local/v1",
        api_key="gw-key",
        http_client=http_client,
    )
    gw_client = LLMGatewayClient(client=sdk_client, default_model="gateway/chat")
    metric = default_registry.get("embedding_similarity")

    try:
        result = metric.evaluate(
            MetricContext(
                output="hello world",
                expected_output="hi world",
                llm_client=gw_client,
            ),
            {"model": "gateway/embed-v1", "pass_threshold": 0.75},
        )
    finally:
        http_client.close()

    assert captured_urls == ["http://gateway.local/v1/embeddings"]
    assert result.score == pytest.approx(0.8)
    assert result.passed is True
    assert result.metadata["cost"] == "0.000012"
    assert result.metadata["cache_hit"] is True

    with pytest.raises(MetricConfigError):
        metric.evaluate(MetricContext(output="a", expected_output="b", llm_client=None))
