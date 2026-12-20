"""Safe `{{variable}}` prompt template validation and rendering."""

import json
import re
from collections.abc import Mapping
from typing import Any

_VAR_NAME_RE = re.compile(r"^[a-zA-Z_][a-zA-Z0-9_.]*$")
_PLACEHOLDER_RE = re.compile(r"\{\{(.*?)\}\}", re.DOTALL)


class PromptTemplateError(ValueError):
    """Raised when a prompt template is malformed or references missing variables."""


def validate_template(template: str) -> list[str]:
    """Validate `{{variable}}` syntax and return unique referenced variable names in order."""
    if not template or not template.strip():
        raise PromptTemplateError("Prompt template must not be blank.")

    variables: list[str] = []
    seen: set[str] = set()
    cursor = 0

    for match in _PLACEHOLDER_RE.finditer(template):
        between = template[cursor : match.start()]
        if "{{" in between or "}}" in between:
            raise PromptTemplateError("Unbalanced '{{' or '}}' in prompt template.")

        raw_name = match.group(1).strip()
        if not raw_name or not _VAR_NAME_RE.match(raw_name):
            raise PromptTemplateError(f"Invalid template variable '{{{{{match.group(1)}}}}}'.")
        if raw_name not in seen:
            seen.add(raw_name)
            variables.append(raw_name)
        cursor = match.end()

    tail = template[cursor:]
    if "{{" in tail or "}}" in tail:
        raise PromptTemplateError("Unbalanced '{{' or '}}' in prompt template.")

    return variables


def _resolve_path(context: Mapping[str, Any], path: str) -> tuple[bool, Any]:
    if path in context:
        return True, context[path]

    current: Any = context
    for part in path.split("."):
        if isinstance(current, Mapping) and part in current:
            current = current[part]
        else:
            return False, None
    return True, current


def _format_value(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, str):
        return value
    if isinstance(value, (dict, list)):
        return json.dumps(value, ensure_ascii=False)
    return str(value)


def build_template_context(
    item_input: Any,
    *,
    expected_output: Any | None = None,
    metadata: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Build the variable lookup mapping from a DatasetItem."""
    context: dict[str, Any] = {}
    if isinstance(item_input, Mapping):
        context.update(item_input)
        context.setdefault("input", item_input)
    else:
        context["input"] = item_input

    context.setdefault("expected_output", expected_output)
    context.setdefault("metadata", dict(metadata) if metadata is not None else {})
    return context


def render_prompt(
    template: str,
    item_input: Any,
    *,
    expected_output: Any | None = None,
    metadata: Mapping[str, Any] | None = None,
) -> str:
    """Render a `{{variable}}` prompt template using a DatasetItem's fields."""
    validate_template(template)
    context = build_template_context(
        item_input,
        expected_output=expected_output,
        metadata=metadata,
    )
    missing: list[str] = []

    def _replace(match: re.Match[str]) -> str:
        name = match.group(1).strip()
        found, value = _resolve_path(context, name)
        if not found:
            missing.append(name)
            return match.group(0)
        return _format_value(value)

    rendered = _PLACEHOLDER_RE.sub(_replace, template)
    if missing:
        unique_missing = list(dict.fromkeys(missing))
        raise PromptTemplateError(
            f"Missing template variable(s): {', '.join(unique_missing)}."
        )
    return rendered
