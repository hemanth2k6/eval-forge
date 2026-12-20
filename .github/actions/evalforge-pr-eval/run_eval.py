"""Stdlib runner invoked by the reusable EvalForge GitHub Action."""

import json
import os
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any


def _http_json(
    method: str,
    url: str,
    *,
    payload: dict[str, Any] | None = None,
    headers: dict[str, str] | None = None,
    timeout: float = 30.0,
) -> dict[str, Any] | list[Any]:
    body = json.dumps(payload).encode("utf-8") if payload is not None else None
    req_headers = {"Accept": "application/json"}
    if body is not None:
        req_headers["Content-Type"] = "application/json"
    if headers:
        req_headers.update(headers)

    req = urllib.request.Request(url, data=body, headers=req_headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            raw = resp.read().decode("utf-8")
            return json.loads(raw) if raw else {}
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"{method} {url} failed ({exc.code}): {detail}") from exc


def _fmt_num(val: float | None, digits: int = 4) -> str:
    return "-" if val is None else f"{val:.{digits}f}"


def render_markdown_report(comparison: dict[str, Any], *, marker: str) -> str:
    """Format a comparison API response into a GitHub PR comment table."""
    passed = bool(comparison.get("passed"))
    badge = "PASS" if passed else "FAIL (Regression detected)"
    lines = [
        marker,
        f"## EvalForge Evaluation: {badge}",
        "",
        (
            f"- **Baseline run:** `{comparison['baseline_run_id']}` "
            f"(`{comparison.get('baseline_model') or '-'}`)"
        ),
        (
            f"- **Candidate run:** `{comparison['candidate_run_id']}` "
            f"(`{comparison.get('candidate_model') or '-'}`)"
        ),
        (
            f"- **Items compared:** {comparison['shared_item_count']} "
            f"(method: `{comparison['method']}`, alpha: `{comparison['alpha']}`)"
        ),
        "",
        "| Metric | Baseline | Candidate | Delta | p-value | Significant | Status |",
        "| --- | ---: | ---: | ---: | ---: | :---: | --- |",
    ]

    metrics = comparison.get("metrics") or []
    if not metrics:
        lines.append("| _(no scored metrics)_ | - | - | - | - | - | - |")
    for m in metrics:
        lines.append(
            f"| `{m['metric']}` | {_fmt_num(m['baseline_mean'])} | "
            f"{_fmt_num(m['candidate_mean'])} | {_fmt_num(m['delta'])} | "
            f"{_fmt_num(m['p_value'])} | {'yes' if m['significant'] else 'no'} | "
            f"`{m['status']}` |"
        )

    lat = comparison["latency"]
    cost = comparison["cost"]
    lines.extend(
        [
            "",
            "| Telemetry | Baseline | Candidate | Delta |",
            "| --- | ---: | ---: | ---: |",
            (
                f"| Latency p50 (ms) | {_fmt_num(lat['baseline_p50_ms'], 2)} | "
                f"{_fmt_num(lat['candidate_p50_ms'], 2)} | {_fmt_num(lat['p50_delta_ms'], 2)} |"
            ),
            (
                f"| Latency p95 (ms) | {_fmt_num(lat['baseline_p95_ms'], 2)} | "
                f"{_fmt_num(lat['candidate_p95_ms'], 2)} | {_fmt_num(lat['p95_delta_ms'], 2)} |"
            ),
            (
                f"| Total Cost ($) | {cost['baseline_total_cost']} | "
                f"{cost['candidate_total_cost']} | {cost['delta_cost']} |"
            ),
            (
                f"| Cache Hit Rate | {cost['baseline_cache_hit_rate']:.2%} | "
                f"{cost['candidate_cache_hit_rate']:.2%} | - |"
            ),
        ]
    )

    failures = comparison.get("failures") or []
    if failures:
        lines.extend(["", "### Threshold Failures"])
        for reason in failures:
            lines.append(f"- {reason}")

    regressed = comparison.get("regressed_items") or []
    if regressed:
        lines.extend(["", f"### Regressed Items ({len(regressed)} total, showing up to 10)"])
        lines.append("| Dataset Item | Metric | Baseline | Candidate | Delta |")
        lines.append("| --- | --- | ---: | ---: | ---: |")
        for item in regressed[:10]:
            lines.append(
                f"| `{item['dataset_item_id']}` | `{item['metric']}` | "
                f"{item['baseline_score']:.4f} | {item['candidate_score']:.4f} | "
                f"{item['delta']:.4f} |"
            )

    return "\n".join(lines) + "\n"


def upsert_pr_comment(
    *,
    api_base: str,
    repo: str,
    pr_number: int,
    token: str,
    body: str,
    marker: str,
) -> None:
    """Create or update the EvalForge comment on the pull request."""
    headers = {
        "Authorization": f"Bearer {token}",
        "X-GitHub-Api-Version": "2022-11-28",
    }
    comments_url = f"{api_base.rstrip('/')}/repos/{repo}/issues/{pr_number}/comments"
    existing = _http_json("GET", f"{comments_url}?per_page=100", headers=headers)
    if isinstance(existing, list):
        for comment in existing:
            if isinstance(comment, dict) and marker in str(comment.get("body") or ""):
                comment_id = comment["id"]
                update_url = f"{api_base.rstrip('/')}/repos/{repo}/issues/comments/{comment_id}"
                _http_json("PATCH", update_url, payload={"body": body}, headers=headers)
                return

    _http_json("POST", comments_url, payload={"body": body}, headers=headers)


def _write_output(name: str, value: str) -> None:
    output_path = os.environ.get("GITHUB_OUTPUT")
    if not output_path:
        return
    with open(output_path, "a", encoding="utf-8") as fh:
        fh.write(f"{name}={value}\n")


def _extract_pr_number() -> int | None:
    event_path = os.environ.get("GITHUB_EVENT_PATH")
    if not event_path or not Path(event_path).is_file():
        return None
    event = json.loads(Path(event_path).read_text(encoding="utf-8"))
    pr = event.get("pull_request")
    if isinstance(pr, dict) and "number" in pr:
        return int(pr["number"])
    return None


def main() -> int:
    api_url = os.environ["EVALFORGE_API_URL"].rstrip("/")
    experiment_id = os.environ["EVALFORGE_EXPERIMENT_ID"].strip()
    baseline_run_id = os.environ["EVALFORGE_BASELINE_RUN_ID"].strip()
    prompt_file = os.environ.get("EVALFORGE_PROMPT_FILE", "").strip()
    model_override = os.environ.get("EVALFORGE_MODEL", "").strip()
    metrics_json = os.environ.get("EVALFORGE_METRICS_JSON", "").strip()
    method = os.environ.get("EVALFORGE_METHOD", "bootstrap").strip()
    alpha = float(os.environ.get("EVALFORGE_ALPHA", "0.05"))
    min_item_drop = float(os.environ.get("EVALFORGE_MIN_ITEM_DROP", "0.0"))
    thresholds_file = os.environ.get("EVALFORGE_THRESHOLDS_FILE", "").strip()
    poll_interval = float(os.environ.get("EVALFORGE_POLL_INTERVAL", "5"))
    timeout_seconds = float(os.environ.get("EVALFORGE_TIMEOUT", "600"))
    post_comment = os.environ.get("EVALFORGE_POST_COMMENT", "true").strip().lower() == "true"
    marker = os.environ.get("EVALFORGE_COMMENT_MARKER", "<!-- evalforge-pr-eval -->").strip()

    run_payload: dict[str, Any] = {}
    if model_override:
        run_payload["model"] = model_override
    if prompt_file:
        run_payload["prompt_template"] = Path(prompt_file).read_text(encoding="utf-8")

    sha = os.environ.get("GITHUB_SHA", "local")[:12]
    pr_num = _extract_pr_number()
    idempotency_key = f"gh-{pr_num or 'manual'}-{sha}"

    run_resp = _http_json(
        "POST",
        f"{api_url}/api/v1/experiments/{experiment_id}/runs",
        payload=run_payload,
        headers={"Idempotency-Key": idempotency_key},
    )
    assert isinstance(run_resp, dict)
    candidate_run_id = str(run_resp["id"])
    _write_output("candidate_run_id", candidate_run_id)

    deadline = time.monotonic() + timeout_seconds
    while True:
        progress = _http_json("GET", f"{api_url}/api/v1/runs/{candidate_run_id}/progress")
        assert isinstance(progress, dict)
        status = str(progress["status"])
        if status in ("completed", "failed", "cancelled"):
            break
        if time.monotonic() >= deadline:
            raise TimeoutError(
                f"Timed out waiting for candidate run {candidate_run_id} (last status={status})."
            )
        time.sleep(poll_interval)

    if status != "completed":
        raise RuntimeError(
            f"Candidate run {candidate_run_id} ended with status '{status}': "
            f"{progress.get('error_message')}"
        )

    if metrics_json:
        metrics = json.loads(metrics_json)
        _http_json(
            "POST",
            f"{api_url}/api/v1/runs/{candidate_run_id}/evaluate",
            payload={"metrics": metrics},
            timeout=180.0,
        )

    compare_payload: dict[str, Any] = {
        "baseline_run_id": baseline_run_id,
        "candidate_run_id": candidate_run_id,
        "method": method,
        "alpha": alpha,
        "min_item_drop": min_item_drop,
    }
    if thresholds_file:
        compare_payload["thresholds"] = json.loads(
            Path(thresholds_file).read_text(encoding="utf-8")
        )

    comparison = _http_json("POST", f"{api_url}/api/v1/compare", payload=compare_payload)
    assert isinstance(comparison, dict)

    markdown = render_markdown_report(comparison, marker=marker)
    report_path = Path("evalforge-comparison.md")
    report_path.write_text(markdown, encoding="utf-8")
    _write_output("report_path", str(report_path))
    _write_output("passed", "true" if comparison.get("passed") else "false")

    summary_path = os.environ.get("GITHUB_STEP_SUMMARY")
    if summary_path:
        with open(summary_path, "a", encoding="utf-8") as fh:
            fh.write(markdown)

    token = os.environ.get("GITHUB_TOKEN", "")
    repo = os.environ.get("GITHUB_REPOSITORY", "")
    gh_api = os.environ.get("GITHUB_API_URL", "https://api.github.com")
    if post_comment and token and repo and pr_num is not None:
        upsert_pr_comment(
            api_base=gh_api,
            repo=repo,
            pr_number=pr_num,
            token=token,
            body=markdown,
            marker=marker,
        )

    print(markdown)
    return 0 if comparison.get("passed") else 1


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:
        print(f"Error: {exc}", file=sys.stderr)
        raise SystemExit(2) from exc
