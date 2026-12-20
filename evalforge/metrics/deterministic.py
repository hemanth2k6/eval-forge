"""Deterministic evaluation metrics."""

import json
import math
import re
from collections import Counter
from collections.abc import Mapping
from typing import Any

import jsonschema

from evalforge.metrics.base import (
    Metric,
    MetricConfigError,
    MetricContext,
    MetricKind,
    MetricResult,
    stringify_value,
)

_TOKEN_RE = re.compile(r"\w+")
_CODE_FENCE_RE = re.compile(r"^```(?:json)?\s*(.*?)\s*```$", re.DOTALL | re.IGNORECASE)
_FLAG_MAP = {
    "IGNORECASE": re.IGNORECASE,
    "I": re.IGNORECASE,
    "MULTILINE": re.MULTILINE,
    "M": re.MULTILINE,
    "DOTALL": re.DOTALL,
    "S": re.DOTALL,
}


def _tokenize(text: str) -> list[str]:
    return _TOKEN_RE.findall(text.lower())


def _normalize_text(
    text: str,
    *,
    case_sensitive: bool,
    strip_whitespace: bool,
    normalize_whitespace: bool,
) -> str:
    result = text
    if normalize_whitespace:
        result = " ".join(result.split())
    elif strip_whitespace:
        result = result.strip()
    if not case_sensitive:
        result = result.casefold()
    return result


class ExactMatchMetric(Metric):
    name = "exact_match"
    kind = MetricKind.DETERMINISTIC
    description = "Exact string match between output and expected_output."

    def evaluate(
        self,
        context: MetricContext,
        config: Mapping[str, Any] | None = None,
    ) -> MetricResult:
        cfg = config or {}
        if context.expected_output is None:
            return MetricResult(
                score=0.0,
                passed=False,
                reason="expected_output is missing.",
            )

        case_sensitive = bool(cfg.get("case_sensitive", True))
        strip_whitespace = bool(cfg.get("strip_whitespace", True))
        normalize_whitespace = bool(cfg.get("normalize_whitespace", False))

        actual = _normalize_text(
            stringify_value(context.output),
            case_sensitive=case_sensitive,
            strip_whitespace=strip_whitespace,
            normalize_whitespace=normalize_whitespace,
        )
        expected = _normalize_text(
            stringify_value(context.expected_output),
            case_sensitive=case_sensitive,
            strip_whitespace=strip_whitespace,
            normalize_whitespace=normalize_whitespace,
        )
        matched = actual == expected
        reason = (
            "Output matches expected_output."
            if matched
            else f"Output did not match expected_output (got {actual!r}, expected {expected!r})."
        )
        return MetricResult(
            score=1.0 if matched else 0.0,
            passed=matched,
            reason=reason,
            metadata={
                "case_sensitive": case_sensitive,
                "strip_whitespace": strip_whitespace,
                "normalize_whitespace": normalize_whitespace,
            },
        )


class RegexMetric(Metric):
    name = "regex"
    kind = MetricKind.DETERMINISTIC
    description = "Checks whether output matches a configured regular expression."

    def evaluate(
        self,
        context: MetricContext,
        config: Mapping[str, Any] | None = None,
    ) -> MetricResult:
        cfg = config or {}
        pattern = cfg.get("pattern")
        if not isinstance(pattern, str) or not pattern:
            raise MetricConfigError("Metric 'regex' requires a non-empty 'pattern' string.")

        raw_flags = cfg.get("flags", 0)
        flags = 0
        if isinstance(raw_flags, int):
            flags = raw_flags
        elif isinstance(raw_flags, list):
            for flag_name in raw_flags:
                flag = _FLAG_MAP.get(str(flag_name).upper())
                if flag is None:
                    raise MetricConfigError(f"Unsupported regex flag: {flag_name!r}.")
                flags |= flag
        else:
            raise MetricConfigError("Regex 'flags' must be a list of flag names or an integer.")

        try:
            compiled = re.compile(pattern, flags)
        except re.error as exc:
            raise MetricConfigError(f"Invalid regex pattern: {exc}.") from exc

        full_match = bool(cfg.get("full_match", False))
        invert = bool(cfg.get("invert", False))
        text = stringify_value(context.output)
        match = compiled.fullmatch(text) if full_match else compiled.search(text)
        found = match is not None
        passed = (not found) if invert else found

        if match is not None:
            detail = f"Matched {match.group(0)!r} against /{pattern}/."
        else:
            detail = f"Pattern /{pattern}/ did not match output."
        if invert:
            detail = f"Inverted check: {detail}"

        return MetricResult(
            score=1.0 if passed else 0.0,
            passed=passed,
            reason=detail,
            metadata={"pattern": pattern, "full_match": full_match, "invert": invert},
        )


class JsonSchemaMetric(Metric):
    name = "json_schema"
    kind = MetricKind.DETERMINISTIC
    description = "Validates output JSON against a JSON Schema (Draft 2020-12)."

    def evaluate(
        self,
        context: MetricContext,
        config: Mapping[str, Any] | None = None,
    ) -> MetricResult:
        cfg = config or {}
        schema = cfg.get("schema")
        if not isinstance(schema, dict):
            raise MetricConfigError("Metric 'json_schema' requires a 'schema' object.")

        try:
            jsonschema.Draft202012Validator.check_schema(schema)
        except jsonschema.SchemaError as exc:
            raise MetricConfigError(f"Invalid JSON schema: {exc.message}") from exc

        strip_code_fences = bool(cfg.get("strip_code_fences", False))
        raw_output = context.output
        if isinstance(raw_output, str):
            candidate = raw_output.strip()
            if strip_code_fences:
                fence_match = _CODE_FENCE_RE.match(candidate)
                if fence_match:
                    candidate = fence_match.group(1).strip()
            try:
                parsed = json.loads(candidate)
            except json.JSONDecodeError as exc:
                return MetricResult(
                    score=0.0,
                    passed=False,
                    reason=f"Output is not valid JSON: {exc.msg}.",
                )
        else:
            parsed = raw_output

        validator = jsonschema.Draft202012Validator(schema)
        errors = sorted(validator.iter_errors(parsed), key=lambda err: list(err.path))
        if errors:
            first = errors[0]
            path = ".".join(str(part) for part in first.path) or "$"
            return MetricResult(
                score=0.0,
                passed=False,
                reason=f"JSON schema validation failed at {path}: {first.message}",
                metadata={"error_count": len(errors)},
            )

        return MetricResult(
            score=1.0,
            passed=True,
            reason="Output conforms to JSON schema.",
        )


def _resolve_substrings(
    context: MetricContext,
    cfg: Mapping[str, Any],
    metric_name: str,
) -> list[str]:
    if "substrings" in cfg:
        raw = cfg["substrings"]
        if not isinstance(raw, list) or not raw or not all(isinstance(s, str) and s for s in raw):
            raise MetricConfigError(
                f"Metric '{metric_name}' requires 'substrings' to be a non-empty list of strings."
            )
        return list(raw)
    if "substring" in cfg:
        sub = cfg["substring"]
        if not isinstance(sub, str) or not sub:
            raise MetricConfigError(
                f"Metric '{metric_name}' requires 'substring' to be a non-empty string."
            )
        return [sub]
    if context.expected_output is not None:
        text = stringify_value(context.expected_output)
        if text:
            return [text]
    raise MetricConfigError(
        f"Metric '{metric_name}' requires 'substrings', 'substring', or expected_output."
    )


class ContainsMetric(Metric):
    name = "contains"
    kind = MetricKind.DETERMINISTIC
    description = "Checks whether output contains required substring(s)."

    def evaluate(
        self,
        context: MetricContext,
        config: Mapping[str, Any] | None = None,
    ) -> MetricResult:
        cfg = config or {}
        substrings = _resolve_substrings(context, cfg, self.name)
        case_sensitive = bool(cfg.get("case_sensitive", False))
        match_all = bool(cfg.get("match_all", True))

        haystack = stringify_value(context.output)
        check_haystack = haystack if case_sensitive else haystack.casefold()
        present = [
            sub
            for sub in substrings
            if (sub if case_sensitive else sub.casefold()) in check_haystack
        ]
        missing = [sub for sub in substrings if sub not in present]
        passed = len(missing) == 0 if match_all else len(present) > 0

        if passed:
            reason = f"Output contains required substring(s): {present}."
        else:
            reason = f"Output missing substring(s): {missing}."
        return MetricResult(
            score=1.0 if passed else 0.0,
            passed=passed,
            reason=reason,
            metadata={"matched": present, "missing": missing, "match_all": match_all},
        )


class NotContainsMetric(Metric):
    name = "not_contains"
    kind = MetricKind.DETERMINISTIC
    description = "Checks that output does not contain forbidden substring(s)."

    def evaluate(
        self,
        context: MetricContext,
        config: Mapping[str, Any] | None = None,
    ) -> MetricResult:
        cfg = config or {}
        substrings = _resolve_substrings(context, cfg, self.name)
        case_sensitive = bool(cfg.get("case_sensitive", False))

        haystack = stringify_value(context.output)
        check_haystack = haystack if case_sensitive else haystack.casefold()
        found = [
            sub
            for sub in substrings
            if (sub if case_sensitive else sub.casefold()) in check_haystack
        ]
        passed = len(found) == 0
        reason = (
            "Output does not contain any forbidden substring(s)."
            if passed
            else f"Output contains forbidden substring(s): {found}."
        )
        return MetricResult(
            score=1.0 if passed else 0.0,
            passed=passed,
            reason=reason,
            metadata={"forbidden_found": found},
        )


def _lcs_length(seq_a: list[str], seq_b: list[str]) -> int:
    if not seq_a or not seq_b:
        return 0
    if len(seq_b) > len(seq_a):
        seq_a, seq_b = seq_b, seq_a
    prev = [0] * (len(seq_b) + 1)
    for token_a in seq_a:
        curr = [0] * (len(seq_b) + 1)
        for j, token_b in enumerate(seq_b, start=1):
            if token_a == token_b:
                curr[j] = prev[j - 1] + 1
            else:
                curr[j] = max(prev[j], curr[j - 1])
        prev = curr
    return prev[-1]


class RougeLMetric(Metric):
    name = "rouge_l"
    kind = MetricKind.DETERMINISTIC
    description = "Token-level ROUGE-L F1 score using longest common subsequence."

    def evaluate(
        self,
        context: MetricContext,
        config: Mapping[str, Any] | None = None,
    ) -> MetricResult:
        cfg = config or {}
        if context.expected_output is None:
            return MetricResult(score=0.0, passed=False, reason="expected_output is missing.")

        candidate = _tokenize(stringify_value(context.output))
        reference = _tokenize(stringify_value(context.expected_output))
        if not candidate and not reference:
            return MetricResult(
                score=1.0,
                passed=True,
                reason="Both output and expected_output are empty.",
                metadata={"precision": 1.0, "recall": 1.0, "f1": 1.0},
            )
        if not candidate or not reference:
            return MetricResult(
                score=0.0,
                passed=False,
                reason="Empty tokenized output or expected_output.",
                metadata={"precision": 0.0, "recall": 0.0, "f1": 0.0},
            )

        lcs = _lcs_length(candidate, reference)
        precision = lcs / len(candidate)
        recall = lcs / len(reference)
        f1 = 0.0 if (precision + recall) == 0 else (2 * precision * recall) / (precision + recall)
        threshold = cfg.get("pass_threshold")
        passed = f1 >= float(threshold) if threshold is not None else None

        return MetricResult(
            score=round(f1, 6),
            passed=passed,
            reason=f"ROUGE-L F1={f1:.4f} (precision={precision:.4f}, recall={recall:.4f}).",
            metadata={
                "precision": round(precision, 6),
                "recall": round(recall, 6),
                "f1": round(f1, 6),
                "lcs_length": lcs,
            },
        )


def _ngram_counts(tokens: list[str], n: int) -> Counter[tuple[str, ...]]:
    return Counter(tuple(tokens[i : i + n]) for i in range(len(tokens) - n + 1))


class BleuLiteMetric(Metric):
    name = "bleu_lite"
    kind = MetricKind.DETERMINISTIC
    description = "Smoothed n-gram BLEU-lite score with brevity penalty."

    def evaluate(
        self,
        context: MetricContext,
        config: Mapping[str, Any] | None = None,
    ) -> MetricResult:
        cfg = config or {}
        if context.expected_output is None:
            return MetricResult(score=0.0, passed=False, reason="expected_output is missing.")

        max_n = int(cfg.get("max_n", 4))
        if max_n < 1 or max_n > 4:
            raise MetricConfigError("Metric 'bleu_lite' requires max_n between 1 and 4.")

        candidate = _tokenize(stringify_value(context.output))
        reference = _tokenize(stringify_value(context.expected_output))
        if not candidate and not reference:
            return MetricResult(
                score=1.0,
                passed=True,
                reason="Both output and expected_output are empty.",
            )
        if not candidate or not reference:
            return MetricResult(
                score=0.0,
                passed=False,
                reason="Empty tokenized output or expected_output.",
            )

        effective_n = min(max_n, len(candidate), len(reference))
        precisions: dict[str, float] = {}
        log_sum = 0.0
        for n in range(1, effective_n + 1):
            cand_counts = _ngram_counts(candidate, n)
            ref_counts = _ngram_counts(reference, n)
            clipped = sum(min(count, ref_counts[gram]) for gram, count in cand_counts.items())
            total = sum(cand_counts.values())
            if n == 1 and clipped == 0:
                return MetricResult(
                    score=0.0,
                    passed=False if cfg.get("pass_threshold") is not None else None,
                    reason="BLEU-lite=0.0000 (no unigram overlap).",
                    metadata={"precisions": {"p1": 0.0}, "brevity_penalty": 0.0},
                )
            # Keep unigram precision unsmoothed; add-1 smooth higher-order n-grams.
            precision = (
                (clipped / total if total else 0.0)
                if n == 1
                else (clipped + 1.0) / (total + 1.0)
            )
            precisions[f"p{n}"] = round(precision, 6)
            log_sum += math.log(precision)

        geom_mean = math.exp(log_sum / effective_n)
        if len(candidate) >= len(reference):
            brevity_penalty = 1.0
        else:
            brevity_penalty = math.exp(1.0 - (len(reference) / len(candidate)))

        score = max(0.0, min(1.0, brevity_penalty * geom_mean))
        threshold = cfg.get("pass_threshold")
        passed = score >= float(threshold) if threshold is not None else None

        return MetricResult(
            score=round(score, 6),
            passed=passed,
            reason=f"BLEU-lite={score:.4f} (bp={brevity_penalty:.4f}, n={effective_n}).",
            metadata={
                "precisions": precisions,
                "brevity_penalty": round(brevity_penalty, 6),
                "effective_n": effective_n,
            },
        )


def _cosine_similarity(vec_a: list[float], vec_b: list[float]) -> float:
    if len(vec_a) != len(vec_b) or not vec_a:
        raise MetricConfigError("Embedding vectors must be non-empty and have matching dimensions.")
    dot = sum(a * b for a, b in zip(vec_a, vec_b, strict=True))
    norm_a = math.sqrt(sum(a * a for a in vec_a))
    norm_b = math.sqrt(sum(b * b for b in vec_b))
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    return dot / (norm_a * norm_b)


class EmbeddingSimilarityMetric(Metric):
    name = "embedding_similarity"
    kind = MetricKind.DETERMINISTIC
    description = "Cosine similarity between output and expected_output embeddings via the gateway."

    def evaluate(
        self,
        context: MetricContext,
        config: Mapping[str, Any] | None = None,
    ) -> MetricResult:
        cfg = config or {}
        if context.expected_output is None:
            return MetricResult(score=0.0, passed=False, reason="expected_output is missing.")
        if context.llm_client is None:
            raise MetricConfigError(
                "Metric 'embedding_similarity' requires an LLMGatewayClient in context."
            )

        actual_text = stringify_value(context.output)
        expected_text = stringify_value(context.expected_output)
        embedding_model = cfg.get("model") or cfg.get("embedding_model")

        response = context.llm_client.create_embedding(
            [actual_text, expected_text],
            model=str(embedding_model) if embedding_model else None,
            max_retries=0,
        )
        if len(response.embeddings) != 2:
            raise MetricConfigError("Gateway returned unexpected number of embeddings.")

        cosine = _cosine_similarity(response.embeddings[0], response.embeddings[1])
        score = max(0.0, min(1.0, cosine))
        threshold = cfg.get("pass_threshold")
        passed = score >= float(threshold) if threshold is not None else None

        metadata: dict[str, Any] = {
            "cosine_similarity": round(cosine, 6),
            "embedding_model": response.model,
            "latency_ms": round(response.latency_ms, 3),
            "cache_hit": response.cache_hit,
        }
        if response.cost is not None:
            metadata["cost"] = str(response.cost)
        if response.total_tokens is not None:
            metadata["total_tokens"] = response.total_tokens

        return MetricResult(
            score=round(score, 6),
            passed=passed,
            reason=f"Cosine similarity={cosine:.4f} (model={response.model}).",
            metadata=metadata,
        )


DETERMINISTIC_METRICS: tuple[Metric, ...] = (
    ExactMatchMetric(),
    RegexMetric(),
    JsonSchemaMetric(),
    ContainsMetric(),
    NotContainsMetric(),
    RougeLMetric(),
    BleuLiteMetric(),
    EmbeddingSimilarityMetric(),
)
