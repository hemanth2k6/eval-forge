"""Tests for the OpenAI-compatible LLM Gateway client wrapper."""

import json
from decimal import Decimal

import httpx
import pytest
from openai import OpenAI

from evalforge.services.llm_client import LLMGatewayClient, LLMGatewayConfigError


def test_missing_base_url_raises() -> None:
    with pytest.raises(LLMGatewayConfigError, match="LLM_GATEWAY_BASE_URL"):
        LLMGatewayClient(base_url="", api_key="test", default_model="gateway-model")


def test_missing_model_raises() -> None:
    sdk_client = OpenAI(base_url="http://gateway.local/v1", api_key="test")
    wrapper = LLMGatewayClient(client=sdk_client, default_model="")
    with pytest.raises(LLMGatewayConfigError, match="model"):
        wrapper.chat_completion([{"role": "user", "content": "hi"}])


def test_chat_completion_routes_through_gateway_and_parses_headers() -> None:
    captured: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        captured.append(request)
        body = {
            "id": "chatcmpl-123",
            "object": "chat.completion",
            "created": 1700000000,
            "model": "gateway/llama-3",
            "choices": [
                {
                    "index": 0,
                    "message": {"role": "assistant", "content": "Paris"},
                    "finish_reason": "stop",
                }
            ],
            "usage": {"prompt_tokens": 10, "completion_tokens": 2, "total_tokens": 12},
        }
        return httpx.Response(
            200,
            json=body,
            headers={"x-cache-hit": "true", "x-cost": "0.00042"},
        )

    http_client = httpx.Client(transport=httpx.MockTransport(handler))
    sdk_client = OpenAI(
        base_url="http://gateway.local/v1",
        api_key="gw-secret",
        http_client=http_client,
    )
    wrapper = LLMGatewayClient(client=sdk_client, default_model="gateway/llama-3")

    try:
        response = wrapper.chat_completion(
            [{"role": "user", "content": "Capital of France?"}],
            temperature=0.0,
        )
    finally:
        http_client.close()

    assert len(captured) == 1
    req = captured[0]
    assert str(req.url) == "http://gateway.local/v1/chat/completions"
    assert req.headers["authorization"] == "Bearer gw-secret"
    sent_payload = json.loads(req.content)
    assert sent_payload["model"] == "gateway/llama-3"
    assert sent_payload["temperature"] == 0.0

    assert response.content == "Paris"
    assert response.model == "gateway/llama-3"
    assert response.prompt_tokens == 10
    assert response.completion_tokens == 2
    assert response.total_tokens == 12
    assert response.cost == Decimal("0.00042")
    assert response.cache_hit is True
    assert response.latency_ms >= 0.0
    assert response.raw_metadata == {"response_id": "chatcmpl-123"}


def test_chat_completion_parses_body_extras_and_defaults() -> None:
    def handler(_request: httpx.Request) -> httpx.Response:
        body = {
            "id": "chatcmpl-456",
            "object": "chat.completion",
            "created": 1700000001,
            "model": "gateway/model-b",
            "cache_hit": True,
            "choices": [
                {
                    "index": 0,
                    "message": {"role": "assistant", "content": "42"},
                    "finish_reason": "stop",
                }
            ],
            "usage": {
                "prompt_tokens": 5,
                "completion_tokens": 1,
                "total_tokens": 6,
                "cost": "0.0001",
            },
        }
        return httpx.Response(200, json=body)

    http_client = httpx.Client(transport=httpx.MockTransport(handler))
    sdk_client = OpenAI(
        base_url="http://gateway.local/v1",
        api_key="gw-secret",
        http_client=http_client,
    )
    wrapper = LLMGatewayClient(client=sdk_client, default_model="gateway/model-b")

    try:
        response = wrapper.chat_completion([{"role": "user", "content": "Meaning?"}])
    finally:
        http_client.close()

    assert response.content == "42"
    assert response.cache_hit is True
    assert response.cost == Decimal("0.0001")
