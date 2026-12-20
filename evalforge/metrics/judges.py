"""LLM-as-judge metrics routed through the external LLM Gateway."""

import json
import re
from collections.abc import Mapping
from decimal import Decimal
from typing import Any

from evalforge.config import get_settings
from evalforge.metrics.base import (
    Metric,
    MetricConfigError,
    MetricContext,
    MetricKind,
    MetricResult,
    stringify_value,
)
from evalforge.services.llm_client import LLMGatewayClient, LLMResponse

_CODE_FENCE_RE = re.compile(r"^```(?:json)?\s*(.*?)\s*```$", re.DOTALL | re.IGNORECASE)


class JudgeConfigError(MetricConfigError):
    """Raised when judge configuration violates requirements."""


class JudgeParseError(ValueError):
    """Raised when a judge model returns malformed or invalid JSON verdict."""


def _resolve_judge_model(
    cfg: Mapping[str, Any],
    *,
    tested_models: list[str | None],
) -> str:
    settings = get_settings()
    raw_model = cfg.get("judge_model") or cfg.get("model") or settings.llm_gateway_judge_model
    judge_model = str(raw_model or "").strip()
    if not judge_model:
        raise JudgeConfigError(
            "A judge model must be provided via 'judge_model' or LLM_GATEWAY_JUDGE_MODEL."
        )

    lowered_judge = judge_model.casefold()
    for tested in tested_models:
        if tested and tested.strip().casefold() == lowered_judge:
            raise JudgeConfigError(
                f"Judge model '{judge_model}' must be different from the tested model '{tested}'."
            )
    return judge_model


def _parse_json_object(raw_content: str | None) -> dict[str, Any]:
    if not raw_content or not raw_content.strip():
        raise JudgeParseError("Judge returned an empty response.")

    text = raw_content.strip()
    fence_match = _CODE_FENCE_RE.match(text)
    if fence_match:
        text = fence_match.group(1).strip()

    try:
        parsed = json.loads(text)
    except json.JSONDecodeError as exc:
        raise JudgeParseError(f"Judge response is not valid JSON: {exc.msg}.") from exc

    if not isinstance(parsed, dict):
        raise JudgeParseError("Judge JSON verdict must be an object.")
    return parsed


def _call_judge(
    llm_client: LLMGatewayClient,
    *,
    judge_model: str,
    system_prompt: str,
    user_prompt: str,
    temperature: float,
    use_response_format: bool,
) -> LLMResponse:
    params: dict[str, Any] = {"temperature": temperature}
    if use_response_format:
        params["response_format"] = {"type": "json_object"}
    return llm_client.chat_completion(
        [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        model=judge_model,
        params=params,
        max_retries=0,
    )


def _sum_costs(*costs: Decimal | None) -> Decimal | None:
    present = [cost for cost in costs if cost is not None]
    if not present:
        return None
    return sum(present, Decimal("0")).quantize(Decimal("0.000001"))


class LLMRubricJudgeMetric(Metric):
    name = "llm_rubric_judge"
    kind = MetricKind.LLM_JUDGE
    description = "Rubric-based LLM judge returning a structured JSON score and reason."

    def evaluate(
        self,
        context: MetricContext,
        config: Mapping[str, Any] | None = None,
    ) -> MetricResult:
        cfg = config or {}
        if context.llm_client is None:
            raise JudgeConfigError(
                "Metric 'llm_rubric_judge' requires an LLMGatewayClient in context."
            )

        rubric = str(cfg.get("rubric") or "").strip()
        if not rubric:
            raise JudgeConfigError("Metric 'llm_rubric_judge' requires a non-empty 'rubric'.")

        judge_model = _resolve_judge_model(cfg, tested_models=[context.tested_model])

        min_score = float(cfg.get("min_score", 1.0))
        max_score = float(cfg.get("max_score", 5.0))
        if max_score <= min_score:
            raise JudgeConfigError("'max_score' must be greater than 'min_score'.")

        temperature = float(cfg.get("temperature", 0.0))
        use_response_format = bool(cfg.get("use_response_format", True))
        include_expected = bool(cfg.get("include_expected_output", True))

        system_prompt = (
            "You are a strict evaluation judge. Score the model output against the rubric. "
            "Respond ONLY with a valid JSON object matching:\n"
            f'{{"score": <number between {min_score} and {max_score}>, '
            '"reason": "<concise justification>", '
            '"criteria": {<optional per-criterion scores>}}'
        )
        parts = [f"Rubric:\n{rubric}"]
        if context.input is not None:
            parts.append(f"Input:\n{stringify_value(context.input)}")
        if include_expected and context.expected_output is not None:
            parts.append(f"Expected Output:\n{stringify_value(context.expected_output)}")
        parts.append(f"Model Output:\n{stringify_value(context.output)}")
        user_prompt = "\n\n".join(parts)

        response = _call_judge(
            context.llm_client,
            judge_model=judge_model,
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            temperature=temperature,
            use_response_format=use_response_format,
        )
        verdict = _parse_json_object(response.content)

        raw_score_val = verdict.get("score")
        if isinstance(raw_score_val, bool) or not isinstance(raw_score_val, (int, float)):
            raise JudgeParseError("Judge verdict 'score' must be a numeric value.")
        raw_score = float(raw_score_val)
        if raw_score < min_score or raw_score > max_score:
            raise JudgeParseError(
                f"Judge verdict score {raw_score} is outside [{min_score}, {max_score}]."
            )

        reason = str(verdict.get("reason") or "").strip()
        if not reason:
            raise JudgeParseError("Judge verdict must include a non-empty 'reason'.")

        normalized_score = (raw_score - min_score) / (max_score - min_score)
        threshold = cfg.get("pass_threshold")
        passed = normalized_score >= float(threshold) if threshold is not None else None

        metadata: dict[str, Any] = {
            "metric": self.name,
            "judge_model": response.model or judge_model,
            "raw_score": raw_score,
            "scale": [min_score, max_score],
            "latency_ms": round(response.latency_ms, 3),
            "cache_hit": response.cache_hit,
        }
        if response.cost is not None:
            metadata["cost"] = str(response.cost.quantize(Decimal("0.000001")))
        if response.prompt_tokens is not None:
            metadata["prompt_tokens"] = response.prompt_tokens
        if response.completion_tokens is not None:
            metadata["completion_tokens"] = response.completion_tokens
        if response.total_tokens is not None:
            metadata["total_tokens"] = response.total_tokens
        if isinstance(verdict.get("criteria"), dict):
            metadata["criteria"] = verdict["criteria"]

        return MetricResult(
            score=round(normalized_score, 6),
            passed=passed,
            reason=reason,
            metadata=metadata,
        )


def _parse_pairwise_verdict(raw_content: str | None) -> tuple[str, str, float | None]:
    verdict = _parse_json_object(raw_content)
    raw_winner = str(verdict.get("winner") or "").strip().lower()
    if raw_winner in ("1", "response_1", "candidate_1", "first"):
        slot = "1"
    elif raw_winner in ("2", "response_2", "candidate_2", "second"):
        slot = "2"
    elif raw_winner == "tie":
        slot = "tie"
    else:
        raise JudgeParseError(
            f"Pairwise judge verdict 'winner' must be '1', '2', or 'tie' (got {raw_winner!r})."
        )

    reason = str(verdict.get("reason") or "").strip()
    if not reason:
        raise JudgeParseError("Pairwise judge verdict must include a non-empty 'reason'.")

    raw_confidence = verdict.get("confidence")
    confidence: float | None = None
    if (
        raw_confidence is not None
        and not isinstance(raw_confidence, bool)
        and isinstance(raw_confidence, (int, float))
        and 0.0 <= float(raw_confidence) <= 1.0
    ):
        confidence = round(float(raw_confidence), 4)

    return slot, reason, confidence


def _map_slot_to_candidate(slot: str, *, swapped: bool) -> str:
    if slot == "tie":
        return "tie"
    if not swapped:
        return "A" if slot == "1" else "B"
    return "B" if slot == "1" else "A"


class LLMPairwiseJudgeMetric(Metric):
    name = "llm_pairwise_judge"
    kind = MetricKind.PAIRWISE_JUDGE
    description = (
        "Pairwise A-vs-B LLM judge with position-swap to reduce position bias."
    )

    def evaluate(
        self,
        context: MetricContext,
        config: Mapping[str, Any] | None = None,
    ) -> MetricResult:
        cfg = config or {}
        if context.llm_client is None:
            raise JudgeConfigError(
                "Metric 'llm_pairwise_judge' requires an LLMGatewayClient in context."
            )
        if context.candidate_b_output is None:
            raise JudgeConfigError(
                "Metric 'llm_pairwise_judge' requires 'candidate_b_output' in context."
            )

        rubric = str(
            cfg.get("rubric")
            or "Choose the response that is more accurate, complete, and helpful."
        ).strip()
        judge_model = _resolve_judge_model(
            cfg,
            tested_models=[context.tested_model, context.candidate_b_model],
        )
        temperature = float(cfg.get("temperature", 0.0))
        use_response_format = bool(cfg.get("use_response_format", True))
        swap_positions = bool(cfg.get("swap_positions", True))
        include_expected = bool(cfg.get("include_expected_output", True))

        system_prompt = (
            "You are an impartial pairwise evaluation judge. Compare Response 1 and Response 2 "
            "using the rubric without favoring position or length. "
            'Respond ONLY with a valid JSON object matching: '
            '{"winner": "1" | "2" | "tie", "reason": "<concise justification>"}'
        )

        def _build_user_prompt(first: Any, second: Any) -> str:
            parts = [f"Rubric:\n{rubric}"]
            if context.input is not None:
                parts.append(f"Input:\n{stringify_value(context.input)}")
            if include_expected and context.expected_output is not None:
                parts.append(f"Expected Output:\n{stringify_value(context.expected_output)}")
            parts.append(f"Response 1:\n{stringify_value(first)}")
            parts.append(f"Response 2:\n{stringify_value(second)}")
            return "\n\n".join(parts)

        # Pass 1: A in slot 1, B in slot 2.
        resp_ab = _call_judge(
            context.llm_client,
            judge_model=judge_model,
            system_prompt=system_prompt,
            user_prompt=_build_user_prompt(context.output, context.candidate_b_output),
            temperature=temperature,
            use_response_format=use_response_format,
        )
        slot_ab, reason_ab, conf_ab = _parse_pairwise_verdict(resp_ab.content)
        winner_ab = _map_slot_to_candidate(slot_ab, swapped=False)

        total_latency_ms = resp_ab.latency_ms
        total_cost = _sum_costs(resp_ab.cost)
        cache_hit = resp_ab.cache_hit
        pass_ab_info: dict[str, Any] = {
            "slot_winner": slot_ab,
            "winner": winner_ab,
            "reason": reason_ab,
            "latency_ms": round(resp_ab.latency_ms, 3),
            "cache_hit": resp_ab.cache_hit,
        }
        if conf_ab is not None:
            pass_ab_info["confidence"] = conf_ab

        if not swap_positions:
            score = {"A": 1.0, "tie": 0.5, "B": 0.0}[winner_ab]
            metadata: dict[str, Any] = {
                "metric": self.name,
                "judge_model": resp_ab.model or judge_model,
                "winner": winner_ab,
                "swap_positions": False,
                "consistent": True,
                "position_bias_detected": False,
                "pass_ab": pass_ab_info,
                "latency_ms": round(total_latency_ms, 3),
                "cache_hit": cache_hit,
            }
            if total_cost is not None:
                metadata["cost"] = str(total_cost)
            return MetricResult(score=score, passed=None, reason=reason_ab, metadata=metadata)

        # Pass 2 (swapped): B in slot 1, A in slot 2.
        resp_ba = _call_judge(
            context.llm_client,
            judge_model=judge_model,
            system_prompt=system_prompt,
            user_prompt=_build_user_prompt(context.candidate_b_output, context.output),
            temperature=temperature,
            use_response_format=use_response_format,
        )
        slot_ba, reason_ba, conf_ba = _parse_pairwise_verdict(resp_ba.content)
        winner_ba = _map_slot_to_candidate(slot_ba, swapped=True)

        total_latency_ms += resp_ba.latency_ms
        total_cost = _sum_costs(resp_ab.cost, resp_ba.cost)
        cache_hit = resp_ab.cache_hit and resp_ba.cache_hit
        pass_ba_info: dict[str, Any] = {
            "slot_winner": slot_ba,
            "winner": winner_ba,
            "reason": reason_ba,
            "latency_ms": round(resp_ba.latency_ms, 3),
            "cache_hit": resp_ba.cache_hit,
        }
        if conf_ba is not None:
            pass_ba_info["confidence"] = conf_ba

        consistent = winner_ab == winner_ba
        if consistent:
            final_winner = winner_ab
            reason = (
                f"Consistent verdict ({final_winner}) across AB and BA orders. "
                f"AB: {reason_ab} | BA: {reason_ba}"
            )
        else:
            final_winner = "tie"
            reason = (
                f"Inconsistent verdict across position swap (AB={winner_ab}, BA={winner_ba}); "
                f"resolved as tie. AB: {reason_ab} | BA: {reason_ba}"
            )

        score = {"A": 1.0, "tie": 0.5, "B": 0.0}[final_winner]
        metadata = {
            "metric": self.name,
            "judge_model": resp_ab.model or judge_model,
            "winner": final_winner,
            "swap_positions": True,
            "consistent": consistent,
            "position_bias_detected": not consistent,
            "pass_ab": pass_ab_info,
            "pass_ba": pass_ba_info,
            "latency_ms": round(total_latency_ms, 3),
            "cache_hit": cache_hit,
        }
        if total_cost is not None:
            metadata["cost"] = str(total_cost)

        return MetricResult(score=score, passed=None, reason=reason, metadata=metadata)


JUDGE_METRICS: tuple[Metric, ...] = (
    LLMRubricJudgeMetric(),
    LLMPairwiseJudgeMetric(),
)
