"""Command-line interface for EvalForge."""

import argparse
import json
import sys
import uuid
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import httpx

from evalforge.db.session import get_session_factory
from evalforge.schemas.comparison import CompareResponse, ProjectThresholds
from evalforge.seed import seed_demo_data
from evalforge.services.experiment_runner import RunNotFoundError
from evalforge.services.run_comparison import compare_run_metrics


def _fmt_float(value: float | None, digits: int = 4) -> str:
    return "-" if value is None else f"{value:.{digits}f}"


def _format_report(data: dict[str, Any]) -> str:
    lines: list[str] = [
        f"Comparison: baseline={data['baseline_run_id']} vs candidate={data['candidate_run_id']}",
        (
            f"Items: shared={data['shared_item_count']}, "
            f"baseline_only={data['baseline_only_items']}, "
            f"candidate_only={data['candidate_only_items']} | "
            f"method={data['method']} (alpha={data['alpha']})"
        ),
        "",
        "Metrics:",
    ]

    metrics = data.get("metrics") or []
    if not metrics:
        lines.append("  (no scored metrics)")
    else:
        lines.append(
            f"  {'metric':<24} {'base':>8} {'cand':>8} {'delta':>9} "
            f"{'p_val':>8} {'sig':>5} {'status':<10}"
        )
        for m in metrics:
            lines.append(
                f"  {m['metric']:<24} "
                f"{_fmt_float(m['baseline_mean']):>8} "
                f"{_fmt_float(m['candidate_mean']):>8} "
                f"{_fmt_float(m['delta']):>9} "
                f"{_fmt_float(m['p_value']):>8} "
                f"{('yes' if m['significant'] else 'no'):>5} "
                f"{m['status']:<10}"
            )

    lat = data["latency"]
    cost = data["cost"]
    lines.extend(
        [
            "",
            (
                f"Latency (ms): p50 {_fmt_float(lat['baseline_p50_ms'], 2)} -> "
                f"{_fmt_float(lat['candidate_p50_ms'], 2)} | "
                f"p95 {_fmt_float(lat['baseline_p95_ms'], 2)} -> "
                f"{_fmt_float(lat['candidate_p95_ms'], 2)}"
            ),
            (
                f"Total Cost: ${cost['baseline_total_cost']} -> ${cost['candidate_total_cost']} "
                f"(delta ${cost['delta_cost']})"
            ),
            f"Regressed Items: {len(data.get('regressed_items') or [])}",
        ]
    )

    for item in (data.get("regressed_items") or [])[:10]:
        lines.append(
            f"  - item={item['dataset_item_id']} metric={item['metric']} "
            f"{item['baseline_score']:.4f} -> {item['candidate_score']:.4f} "
            f"(delta {item['delta']:.4f})"
        )

    failures = data.get("failures") or []
    lines.append("")
    if data["passed"]:
        lines.append("Result: PASS")
    else:
        lines.append("Result: FAIL")
        for failure in failures:
            lines.append(f"  - {failure}")
    return "\n".join(lines)


def _compare_via_api(
    args: argparse.Namespace,
    baseline_id: uuid.UUID,
    candidate_id: uuid.UUID,
    thresholds: ProjectThresholds | None,
) -> dict[str, Any]:
    base_url = args.api_url.rstrip("/")
    payload: dict[str, Any] = {
        "baseline_run_id": str(baseline_id),
        "candidate_run_id": str(candidate_id),
        "method": args.method,
        "alpha": args.alpha,
        "bootstrap_samples": args.bootstrap_samples,
        "seed": args.seed,
        "min_item_drop": args.min_item_drop,
    }
    if thresholds is not None:
        payload["thresholds"] = thresholds.model_dump(mode="json")

    response = httpx.post(f"{base_url}/api/v1/compare", json=payload, timeout=30.0)
    if response.status_code >= 400:
        raise RuntimeError(f"API error ({response.status_code}): {response.text}")
    return response.json()


def _compare_via_db(
    args: argparse.Namespace,
    baseline_id: uuid.UUID,
    candidate_id: uuid.UUID,
    thresholds: ProjectThresholds | None,
) -> dict[str, Any]:
    session = get_session_factory()()
    try:
        report = compare_run_metrics(
            session,
            baseline_id,
            candidate_id,
            method=args.method,
            alpha=args.alpha,
            bootstrap_samples=args.bootstrap_samples,
            seed=args.seed,
            min_item_drop=args.min_item_drop,
            thresholds=thresholds,
        )
    finally:
        session.close()
    return CompareResponse.model_validate(report).model_dump(mode="json")


def _run_compare(args: argparse.Namespace) -> int:
    try:
        baseline_id = uuid.UUID(args.baseline)
        candidate_id = uuid.UUID(args.candidate)
    except ValueError as exc:
        print(f"Error: invalid run UUID ({exc}).", file=sys.stderr)
        return 2

    thresholds: ProjectThresholds | None = None
    if args.thresholds_file is not None:
        try:
            raw = json.loads(Path(args.thresholds_file).read_text(encoding="utf-8"))
            thresholds = ProjectThresholds.model_validate(raw)
        except Exception as exc:
            print(f"Error: failed to load thresholds file: {exc}", file=sys.stderr)
            return 2

    try:
        if args.api_url:
            data = _compare_via_api(args, baseline_id, candidate_id, thresholds)
        else:
            data = _compare_via_db(args, baseline_id, candidate_id, thresholds)
    except (RunNotFoundError, ValueError, RuntimeError, httpx.HTTPError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2

    if args.json:
        print(json.dumps(data, indent=2))
    else:
        print(_format_report(data))

    return 0 if data["passed"] else 1


def build_parser() -> argparse.ArgumentParser:
    """Construct the top-level EvalForge CLI parser."""
    parser = argparse.ArgumentParser(prog="evalforge", description="EvalForge CLI")
    subparsers = parser.add_subparsers(dest="command", required=True)

    cmp_parser = subparsers.add_parser(
        "compare",
        help="Compare a baseline run against a candidate run (exits non-zero on regression).",
    )
    cmp_parser.add_argument("baseline", help="Baseline run UUID")
    cmp_parser.add_argument("candidate", help="Candidate run UUID")
    cmp_parser.add_argument(
        "--api-url",
        default=None,
        help="EvalForge API base URL (e.g. http://localhost:8000). Defaults to direct DB access.",
    )
    cmp_parser.add_argument(
        "--method",
        choices=("bootstrap", "wilcoxon"),
        default="bootstrap",
        help="Paired statistical significance test (default: bootstrap).",
    )
    cmp_parser.add_argument(
        "--alpha",
        type=float,
        default=0.05,
        help="Significance level alpha (default: 0.05).",
    )
    cmp_parser.add_argument(
        "--bootstrap-samples",
        type=int,
        default=2000,
        help="Bootstrap resamples when --method=bootstrap (default: 2000).",
    )
    cmp_parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for bootstrap reproducibility (default: 42).",
    )
    cmp_parser.add_argument(
        "--min-item-drop",
        type=float,
        default=0.0,
        help="Minimum drop required to list an item as regressed (default: 0.0).",
    )
    cmp_parser.add_argument(
        "--thresholds-file",
        default=None,
        help="Path to a JSON ProjectThresholds override file.",
    )
    cmp_parser.add_argument(
        "--json",
        action="store_true",
        help="Emit JSON output instead of a human-readable table.",
    )
    subparsers.add_parser(
        "seed",
        help="Seed the database with the idempotent support-bot demo dataset and runs.",
    )
    return parser


def _run_seed() -> int:
    session = get_session_factory()()
    try:
        result = seed_demo_data(session)
    finally:
        session.close()
    print(
        f"Seeded demo project={result.project_id}, dataset={result.dataset_id}, "
        f"experiment={result.experiment_id} (created_items={result.created_items}, "
        f"created_runs={result.created_runs})"
    )
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command == "compare":
        return _run_compare(args)
    if args.command == "seed":
        return _run_seed()
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
