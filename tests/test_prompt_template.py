"""Tests for safe `{{variable}}` prompt template rendering."""

import pytest

from evalforge.services.prompt_template import PromptTemplateError, render_prompt, validate_template


def test_validate_template_extracts_unique_variables() -> None:
    vars_found = validate_template(
        "Hi {{ name }}, answer {{question}} using {{ name }} ({{meta.k}})"
    )
    assert vars_found == ["name", "question", "meta.k"]


@pytest.mark.parametrize(
    "template",
    [
        "",
        "   ",
        "Unclosed {{variable",
        "Extra closing variable}}",
        "Empty {{   }}",
        "Invalid {{foo-bar}}",
        "Nested {{a {{b}}}}",
    ],
)
def test_validate_template_rejects_malformed_syntax(template: str) -> None:
    with pytest.raises(PromptTemplateError):
        validate_template(template)


def test_render_prompt_supports_scalars_dicts_nested_paths_and_metadata() -> None:
    assert render_prompt("Summarize: {{input}}", "Hello world") == "Summarize: Hello world"

    rendered = render_prompt(
        "Context: {{context}}\nUser: {{user.name}}\nTier: {{metadata.tier}}\nQ: {{question}}",
        {"question": "Capital?", "context": {"country": "France"}, "user": {"name": "Ada"}},
        metadata={"tier": "gold"},
    )
    assert rendered == (
        'Context: {"country": "France"}\n'
        "User: Ada\n"
        "Tier: gold\n"
        "Q: Capital?"
    )


def test_render_prompt_missing_variable_raises() -> None:
    with pytest.raises(PromptTemplateError, match="missing_var"):
        render_prompt("Hello {{missing_var}}", {"other": "value"})
