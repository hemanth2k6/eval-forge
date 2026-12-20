"""Idempotent demo seed creating a support-bot Q&A dataset and historical runs."""

from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from typing import Any

from sqlalchemy import select
from sqlalchemy.orm import Session

from evalforge.db.session import get_session_factory
from evalforge.models import (
    Dataset,
    DatasetItem,
    Experiment,
    Project,
    Run,
    RunResult,
    RunResultStatus,
    RunStatus,
)

DEMO_PROJECT_NAME = "support-bot-demo"
DEMO_DATASET_NAME = "support-bot-qa"
DEMO_EXPERIMENT_NAME = "support-qa-assistant"

DEMO_PROMPT_TEMPLATE = (
    "You are a concise, helpful customer support assistant.\n"
    "Use only the provided policy context to answer the customer's question accurately.\n"
    "If the policy does not cover the question, state clearly that a support agent will follow "
    "up.\n\n"
    "Context:\n{{context}}\n\n"
    "Question:\n{{question}}"
)

DEMO_THRESHOLDS: dict[str, Any] = {
    "metrics": {
        "exact_match": {"max_drop": 0.05, "require_significant": True},
        "faithfulness": {"max_drop": 0.02, "min_score": 0.75, "require_significant": True},
        "rouge_l": {"max_drop": 0.03, "require_significant": True},
    },
    "max_latency_p95_regression_pct": 20.0,
    "max_cost_increase_pct": 25.0,
}

DEMO_ITEMS: tuple[dict[str, Any], ...] = (
    {
        "question": "How long do I have to request a refund on an annual plan?",
        "context": "Annual plans qualify for a full refund within 30 days of purchase.",
        "expected": "You can request a full refund within 30 days of purchasing an annual plan.",
        "metadata": {"category": "billing", "difficulty": "easy"},
    },
    {
        "question": "How do I reset my account password?",
        "context": "Click 'Forgot password' on the sign-in page; reset links expire in 1 hour.",
        "expected": (
            "Click 'Forgot password' on the sign-in page to receive a reset link that expires "
            "after 1 hour."
        ),
        "metadata": {"category": "account", "difficulty": "easy"},
    },
    {
        "question": "Which MFA methods are supported?",
        "context": "We support authenticator apps (TOTP) and FIDO2 hardware security keys.",
        "expected": "We support TOTP authenticator apps and FIDO2 hardware security keys.",
        "metadata": {"category": "security", "difficulty": "easy"},
    },
    {
        "question": "Can I switch from monthly to annual billing mid-cycle?",
        "context": (
            "Switching from monthly to annual applies a prorated credit for unused days on your "
            "current invoice."
        ),
        "expected": (
            "Yes. Switching mid-cycle applies a prorated credit for the remaining days of your "
            "monthly plan."
        ),
        "metadata": {"category": "billing", "difficulty": "medium"},
    },
    {
        "question": "Which SSO protocols are included on Enterprise?",
        "context": "Enterprise plans include SAML 2.0 and OIDC single sign-on with SCIM sync.",
        "expected": "Enterprise plans support SAML 2.0 and OIDC SSO along with SCIM provisioning.",
        "metadata": {"category": "security", "difficulty": "medium"},
    },
    {
        "question": "Where can I download past PDF invoices?",
        "context": "Past invoices are available as PDF downloads under Billing > Invoice History.",
        "expected": "You can download past PDF invoices under Billing > Invoice History.",
        "metadata": {"category": "billing", "difficulty": "easy"},
    },
    {
        "question": "What happens when I add seats mid-month?",
        "context": "Additional seats are billed immediately on a prorated basis for the cycle.",
        "expected": (
            "New seats are billed immediately at a prorated amount for the remainder of the "
            "billing cycle."
        ),
        "metadata": {"category": "billing", "difficulty": "medium"},
    },
    {
        "question": "What is the default API rate limit?",
        "context": "Standard workspaces allow 120 requests per minute; burst limit is 200 rpm.",
        "expected": (
            "The default API rate limit is 120 requests per minute with a burst limit of 200 "
            "requests per minute."
        ),
        "metadata": {"category": "api", "difficulty": "easy"},
    },
    {
        "question": "How long does a GDPR data export take?",
        "context": "GDPR export archives are generated within 48 hours and emailed as a zip.",
        "expected": "GDPR exports complete within 48 hours and are emailed as a zip archive.",
        "metadata": {"category": "privacy", "difficulty": "easy"},
    },
    {
        "question": "When does my subscription stop after cancellation?",
        "context": (
            "Cancelled subscriptions remain active until the end of the current paid billing "
            "period."
        ),
        "expected": (
            "Your subscription remains active until the end of your current paid billing period."
        ),
        "metadata": {"category": "billing", "difficulty": "easy"},
    },
    {
        "question": "How are failed webhook deliveries retried?",
        "context": (
            "Failed webhooks retry with exponential backoff up to 5 times over 24 hours."
        ),
        "expected": (
            "Failed webhooks are retried with exponential backoff up to 5 times over 24 hours."
        ),
        "metadata": {"category": "api", "difficulty": "medium"},
    },
    {
        "question": "Do you offer a phone support hotline for Starter plans?",
        "context": "Starter plans include email support only with a 2-business-day SLA.",
        "expected": (
            "Starter plans include email support only with a 2-business-day response SLA."
        ),
        "metadata": {"category": "account", "difficulty": "medium"},
    },
)


@dataclass(frozen=True, slots=True)
class _RunProfile:
    label: str
    idempotency_key: str
    days_ago: int
    model: str
    base_exact: int
    base_rouge: float
    base_faithfulness: float
    base_latency_ms: float
    unit_cost: Decimal
    cache_every: int


_RUN_PROFILES: tuple[_RunProfile, ...] = (
    _RunProfile(
        label="v1-baseline",
        idempotency_key="demo-v1-baseline",
        days_ago=6,
        model="gateway/gpt-4o-mini",
        base_exact=6,
        base_rouge=0.66,
        base_faithfulness=0.78,
        base_latency_ms=420.0,
        unit_cost=Decimal("0.000520"),
        cache_every=6,
    ),
    _RunProfile(
        label="v2-grounded",
        idempotency_key="demo-v2-grounded",
        days_ago=4,
        model="gateway/gpt-4o-mini",
        base_exact=8,
        base_rouge=0.76,
        base_faithfulness=0.86,
        base_latency_ms=390.0,
        unit_cost=Decimal("0.000480"),
        cache_every=4,
    ),
    _RunProfile(
        label="v3-cached",
        idempotency_key="demo-v3-cached",
        days_ago=2,
        model="gateway/gpt-4o-mini",
        base_exact=9,
        base_rouge=0.81,
        base_faithfulness=0.90,
        base_latency_ms=265.0,
        unit_cost=Decimal("0.000290"),
        cache_every=2,
    ),
    _RunProfile(
        label="v4-tuned",
        idempotency_key="demo-v4-tuned",
        days_ago=0,
        model="gateway/gpt-4o-mini",
        base_exact=10,
        base_rouge=0.87,
        base_faithfulness=0.94,
        base_latency_ms=215.0,
        unit_cost=Decimal("0.000240"),
        cache_every=2,
    ),
)


@dataclass(frozen=True, slots=True)
class SeedResult:
    """Identifiers returned after running the idempotent demo seed."""

    project_id: str
    dataset_id: str
    experiment_id: str
    run_ids: list[str]
    created_items: int
    created_runs: int


def seed_demo_data(db: Session) -> SeedResult:
    """Insert the support-bot demo dataset and trend runs if not already present."""
    project = db.scalar(select(Project).where(Project.name == DEMO_PROJECT_NAME))
    if project is None:
        project = Project(
            name=DEMO_PROJECT_NAME,
            description="Demo customer-support Q&A evaluation workspace.",
            thresholds=DEMO_THRESHOLDS,
        )
        db.add(project)
        db.flush()

    dataset = db.scalar(
        select(Dataset).where(
            Dataset.project_id == project.id,
            Dataset.name == DEMO_DATASET_NAME,
        )
    )
    if dataset is None:
        dataset = Dataset(
            project_id=project.id,
            name=DEMO_DATASET_NAME,
            description="12 customer-support policy Q&A items for prompt regression checks.",
            metadata_={"domain": "customer-support", "demo": True},
        )
        db.add(dataset)
        db.flush()

    existing_items = list(
        db.scalars(
            select(DatasetItem)
            .where(DatasetItem.dataset_id == dataset.id)
            .order_by(DatasetItem.created_at.asc(), DatasetItem.id.asc())
        ).all()
    )
    created_items = 0
    if not existing_items:
        for entry in DEMO_ITEMS:
            item = DatasetItem(
                dataset_id=dataset.id,
                input={"question": entry["question"], "context": entry["context"]},
                expected_output=entry["expected"],
                metadata_=dict(entry["metadata"]),
            )
            db.add(item)
            existing_items.append(item)
            created_items += 1
        db.flush()

    experiment = db.scalar(
        select(Experiment).where(
            Experiment.project_id == project.id,
            Experiment.name == DEMO_EXPERIMENT_NAME,
        )
    )
    if experiment is None:
        experiment = Experiment(
            project_id=project.id,
            dataset_id=dataset.id,
            name=DEMO_EXPERIMENT_NAME,
            description="Policy-grounded customer support Q&A prompt.",
            prompt_template=DEMO_PROMPT_TEMPLATE,
            model="gateway/gpt-4o-mini",
            params={"temperature": 0.0, "max_tokens": 160},
            config={"demo": True},
        )
        db.add(experiment)
        db.flush()

    now = datetime.now(UTC)
    run_ids: list[str] = []
    created_runs = 0

    for profile_idx, profile in enumerate(_RUN_PROFILES):
        existing_run = db.scalar(
            select(Run).where(
                Run.experiment_id == experiment.id,
                Run.idempotency_key == profile.idempotency_key,
            )
        )
        if existing_run is not None:
            run_ids.append(str(existing_run.id))
            continue

        run_time = now - timedelta(days=profile.days_ago, hours=2)
        run = Run(
            experiment_id=experiment.id,
            idempotency_key=profile.idempotency_key,
            status=RunStatus.COMPLETED,
            model=profile.model,
            prompt_template=DEMO_PROMPT_TEMPLATE,
            params={"temperature": 0.0, "max_tokens": 160},
            concurrency=4,
            total_items=len(existing_items),
            config={"label": profile.label, "demo": True},
            summary={},
            created_at=run_time,
            started_at=run_time,
            completed_at=run_time + timedelta(seconds=18),
        )
        db.add(run)
        db.flush()

        total_cost = Decimal("0")
        exact_vals: list[float] = []
        rouge_vals: list[float] = []
        faith_vals: list[float] = []

        for idx, item in enumerate(existing_items):
            exact_ok = idx < profile.base_exact
            cache_hit = (idx % profile.cache_every) == 0
            latency = profile.base_latency_ms * (0.42 if cache_hit else (0.9 + (idx % 5) * 0.14))
            cost = (
                (profile.unit_cost * Decimal("0.2")) if cache_hit else profile.unit_cost
            ).quantize(Decimal("0.000001"))
            total_cost += cost

            raw_rouge = (
                profile.base_rouge + (0.09 if exact_ok else -0.14) + (idx % 3) * 0.02
            )
            rouge_score = round(min(1.0, max(0.2, raw_rouge)), 4)
            faith_score = round(
                min(1.0, max(0.3, profile.base_faithfulness + (0.05 if exact_ok else -0.11))),
                4,
            )
            expected_text = str(item.expected_output or "")
            output_text = (
                expected_text
                if exact_ok
                else f"Based on our policy: {expected_text.split('.')[0]}."
            )

            exact_score = 1.0 if exact_ok else 0.0
            exact_vals.append(exact_score)
            rouge_vals.append(rouge_score)
            faith_vals.append(faith_score)

            prompt_tokens = 120 + (idx % 4) * 18
            completion_tokens = 24 + (idx % 3) * 8

            scores = {
                "exact_match": {
                    "score": exact_score,
                    "passed": exact_ok,
                    "reason": (
                        "Output matches expected_output."
                        if exact_ok
                        else "Response paraphrased expected policy wording."
                    ),
                },
                "rouge_l": {
                    "score": rouge_score,
                    "passed": rouge_score >= 0.6,
                    "reason": f"ROUGE-L F1={rouge_score:.4f}.",
                },
                "faithfulness": {
                    "score": faith_score,
                    "passed": faith_score >= 0.75,
                    "reason": (
                        "Fully grounded in the supplied policy context."
                        if faith_score >= 0.85
                        else "Mostly grounded; omits minor detail from policy context."
                    ),
                    "metadata": {
                        "judge_model": "gateway/judge-model",
                        "raw_score": round(1.0 + faith_score * 4.0, 2),
                        "scale": [1.0, 5.0],
                    },
                },
            }

            db.add(
                RunResult(
                    run_id=run.id,
                    dataset_item_id=item.id,
                    status=RunResultStatus.COMPLETED,
                    attempts=1,
                    output=output_text,
                    scores=scores,
                    latency_ms=round(latency, 2),
                    prompt_tokens=prompt_tokens,
                    completion_tokens=completion_tokens,
                    total_tokens=prompt_tokens + completion_tokens,
                    cost=cost,
                    cache_hit=cache_hit,
                    created_at=run_time + timedelta(seconds=idx + profile_idx),
                )
            )

        run.summary = {
            "total_items": len(existing_items),
            "completed_items": len(existing_items),
            "failed_items": 0,
            "total_cost": str(total_cost.quantize(Decimal("0.000001"))),
            "metrics": {
                "exact_match": {"mean_score": round(sum(exact_vals) / len(exact_vals), 4)},
                "rouge_l": {"mean_score": round(sum(rouge_vals) / len(rouge_vals), 4)},
                "faithfulness": {"mean_score": round(sum(faith_vals) / len(faith_vals), 4)},
            },
        }
        run_ids.append(str(run.id))
        created_runs += 1

    db.commit()
    return SeedResult(
        project_id=str(project.id),
        dataset_id=str(dataset.id),
        experiment_id=str(experiment.id),
        run_ids=run_ids,
        created_items=created_items,
        created_runs=created_runs,
    )


def main() -> int:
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


if __name__ == "__main__":
    raise SystemExit(main())
