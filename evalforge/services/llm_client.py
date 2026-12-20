"""Single OpenAI-compatible client wrapper targeting the external LLM Gateway.

No model-provider SDKs or provider-specific logic live in this repository;
all LLM requests flow through `LLM_GATEWAY_BASE_URL`.
"""

import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from decimal import Decimal, InvalidOperation
from typing import Any

from openai import OpenAI
from openai.types.chat import ChatCompletionMessageParam

from evalforge.config import Settings, get_settings

_CACHE_HIT_HEADERS = ("x-cache-hit", "x-llm-cache-hit", "x-llm-cache", "x-cache")
_COST_HEADERS = ("x-cost", "x-token-cost", "x-usage-cost", "x-llm-cost", "x-openai-cost")
_TRUTHY_CACHE_VALUES = {"1", "true", "yes", "hit"}
_FORWARDED_PARAMS = (
    "temperature",
    "max_tokens",
    "top_p",
    "presence_penalty",
    "frequency_penalty",
    "seed",
    "stop",
    "response_format",
)


class LLMGatewayConfigError(ValueError):
    """Raised when LLM Gateway configuration is missing or invalid."""


@dataclass(frozen=True, slots=True)
class LLMResponse:
    """Normalized response returned from the LLM Gateway."""

    content: str | None
    model: str
    latency_ms: float
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    total_tokens: int | None = None
    cost: Decimal | None = None
    cache_hit: bool = False
    raw_metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class EmbeddingResponse:
    """Normalized embeddings response returned from the LLM Gateway."""

    embeddings: list[list[float]]
    model: str
    latency_ms: float
    prompt_tokens: int | None = None
    total_tokens: int | None = None
    cost: Decimal | None = None
    cache_hit: bool = False


def _parse_cache_hit(headers: Mapping[str, str], completion: Any) -> bool:
    lower_headers = {k.lower(): v.strip().lower() for k, v in headers.items()}
    for name in _CACHE_HIT_HEADERS:
        value = lower_headers.get(name)
        if value is not None:
            return value in _TRUTHY_CACHE_VALUES

    extra = getattr(completion, "model_extra", None) or {}
    if isinstance(extra, Mapping) and "cache_hit" in extra:
        raw_flag = extra["cache_hit"]
        if isinstance(raw_flag, bool):
            return raw_flag
        return str(raw_flag).strip().lower() in _TRUTHY_CACHE_VALUES

    return False


def _parse_decimal(raw_value: Any) -> Decimal | None:
    if raw_value is None or raw_value == "":
        return None
    try:
        parsed = Decimal(str(raw_value))
    except (InvalidOperation, ValueError):
        return None
    if parsed < 0 or not parsed.is_finite():
        return None
    return parsed


def _parse_cost(headers: Mapping[str, str], completion: Any) -> Decimal | None:
    lower_headers = {k.lower(): v.strip() for k, v in headers.items()}
    for name in _COST_HEADERS:
        if name in lower_headers:
            parsed = _parse_decimal(lower_headers[name])
            if parsed is not None:
                return parsed

    usage = getattr(completion, "usage", None)
    usage_extra = getattr(usage, "model_extra", None) or {}
    if isinstance(usage_extra, Mapping) and "cost" in usage_extra:
        parsed = _parse_decimal(usage_extra["cost"])
        if parsed is not None:
            return parsed

    extra = getattr(completion, "model_extra", None) or {}
    if isinstance(extra, Mapping) and "cost" in extra:
        return _parse_decimal(extra["cost"])

    return None


class LLMGatewayClient:
    """Thin wrapper around the OpenAI SDK pointed exclusively at the LLM Gateway."""

    def __init__(
        self,
        *,
        base_url: str | None = None,
        api_key: str | None = None,
        default_model: str | None = None,
        timeout_seconds: float | None = None,
        max_retries: int | None = None,
        client: OpenAI | None = None,
    ) -> None:
        settings: Settings = get_settings()
        resolved_base_url = (
            settings.llm_gateway_base_url if base_url is None else base_url
        ).strip()
        if client is None and not resolved_base_url:
            raise LLMGatewayConfigError(
                "LLM_GATEWAY_BASE_URL must be configured to call the LLM Gateway."
            )

        self.base_url = resolved_base_url
        self.default_model = (
            settings.llm_gateway_default_model if default_model is None else default_model
        ).strip()
        self.default_embedding_model = settings.llm_gateway_embedding_model.strip()
        resolved_api_key = settings.llm_gateway_api_key if api_key is None else api_key
        resolved_timeout = (
            settings.llm_gateway_timeout_seconds if timeout_seconds is None else timeout_seconds
        )
        resolved_max_retries = (
            settings.llm_gateway_max_retries if max_retries is None else max_retries
        )

        self._client = client or OpenAI(
            base_url=resolved_base_url,
            api_key=resolved_api_key or "gateway-managed",
            timeout=resolved_timeout,
            max_retries=resolved_max_retries,
        )

    def chat_completion(
        self,
        messages: Sequence[ChatCompletionMessageParam],
        *,
        model: str | None = None,
        temperature: float | None = None,
        max_tokens: int | None = None,
        params: Mapping[str, Any] | None = None,
        max_retries: int | None = None,
        extra_headers: Mapping[str, str] | None = None,
        extra_body: Mapping[str, Any] | None = None,
    ) -> LLMResponse:
        """Execute a chat completion request through the configured LLM Gateway."""
        resolved_model = (model or self.default_model).strip()
        if not resolved_model:
            raise LLMGatewayConfigError(
                "A model name must be provided or configured via LLM_GATEWAY_DEFAULT_MODEL."
            )

        request_kwargs: dict[str, Any] = {
            "model": resolved_model,
            "messages": list(messages),
        }
        if params:
            for key in _FORWARDED_PARAMS:
                if key in params and params[key] is not None:
                    request_kwargs[key] = params[key]
        if temperature is not None:
            request_kwargs["temperature"] = temperature
        if max_tokens is not None:
            request_kwargs["max_tokens"] = max_tokens
        if extra_headers is not None:
            request_kwargs["extra_headers"] = dict(extra_headers)
        if extra_body is not None:
            request_kwargs["extra_body"] = dict(extra_body)

        client = (
            self._client.with_options(max_retries=max_retries)
            if max_retries is not None
            else self._client
        )

        start = time.perf_counter()
        raw_response = client.chat.completions.with_raw_response.create(**request_kwargs)
        latency_ms = (time.perf_counter() - start) * 1000.0

        completion = raw_response.parse()
        headers = raw_response.headers

        content: str | None = None
        if completion.choices:
            content = completion.choices[0].message.content

        usage = completion.usage
        return LLMResponse(
            content=content,
            model=completion.model or resolved_model,
            latency_ms=latency_ms,
            prompt_tokens=usage.prompt_tokens if usage is not None else None,
            completion_tokens=usage.completion_tokens if usage is not None else None,
            total_tokens=usage.total_tokens if usage is not None else None,
            cost=_parse_cost(headers, completion),
            cache_hit=_parse_cache_hit(headers, completion),
            raw_metadata={"response_id": getattr(completion, "id", None)},
        )

    def create_embedding(
        self,
        inputs: Sequence[str],
        *,
        model: str | None = None,
        max_retries: int | None = None,
    ) -> EmbeddingResponse:
        """Compute text embeddings through the configured LLM Gateway."""
        resolved_model = (model or self.default_embedding_model).strip()
        if not resolved_model:
            raise LLMGatewayConfigError(
                "An embedding model must be provided or configured via LLM_GATEWAY_EMBEDDING_MODEL."
            )

        client = (
            self._client.with_options(max_retries=max_retries)
            if max_retries is not None
            else self._client
        )

        start = time.perf_counter()
        raw_response = client.embeddings.with_raw_response.create(
            model=resolved_model,
            input=list(inputs),
        )
        latency_ms = (time.perf_counter() - start) * 1000.0

        parsed = raw_response.parse()
        headers = raw_response.headers
        ordered = sorted(parsed.data, key=lambda item: item.index)
        usage = parsed.usage
        return EmbeddingResponse(
            embeddings=[list(item.embedding) for item in ordered],
            model=parsed.model or resolved_model,
            latency_ms=latency_ms,
            prompt_tokens=usage.prompt_tokens if usage is not None else None,
            total_tokens=usage.total_tokens if usage is not None else None,
            cost=_parse_cost(headers, parsed),
            cache_hit=_parse_cache_hit(headers, parsed),
        )


def get_llm_client() -> LLMGatewayClient:
    """Factory helper for dependency injection."""
    return LLMGatewayClient()
