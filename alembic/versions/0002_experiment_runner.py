"""Add experiment runner columns, status tracking, and idempotency fields.

Revision ID: 0002_experiment_runner
Revises: 0001_initial_schema
Create Date: 2026-12-20 12:00:00.000000
"""

from collections.abc import Sequence

import sqlalchemy as sa
from sqlalchemy.dialects import postgresql

from alembic import op

revision: str = "0002_experiment_runner"
down_revision: str | Sequence[str] | None = "0001_initial_schema"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None

JSONType = sa.JSON().with_variant(postgresql.JSONB(), "postgresql")


def upgrade() -> None:
    with op.batch_alter_table("experiments", schema=None) as batch_op:
        batch_op.add_column(
            sa.Column("prompt_template", sa.Text(), server_default="", nullable=False)
        )
        batch_op.add_column(
            sa.Column("model", sa.String(length=255), server_default="", nullable=False)
        )
        batch_op.add_column(
            sa.Column("params", JSONType, server_default=sa.text("'{}'"), nullable=False)
        )

    with op.batch_alter_table("runs", schema=None) as batch_op:
        batch_op.add_column(sa.Column("idempotency_key", sa.String(length=255), nullable=True))
        batch_op.add_column(
            sa.Column("prompt_template", sa.Text(), server_default="", nullable=False)
        )
        batch_op.add_column(
            sa.Column("params", JSONType, server_default=sa.text("'{}'"), nullable=False)
        )
        batch_op.add_column(sa.Column("concurrency", sa.Integer(), nullable=True))
        batch_op.add_column(
            sa.Column("total_items", sa.Integer(), server_default="0", nullable=False)
        )
        batch_op.create_unique_constraint(
            "uq_runs_experiment_id_idempotency_key",
            ["experiment_id", "idempotency_key"],
        )
        batch_op.create_check_constraint(
            op.f("ck_runs_total_items_non_negative"),
            "total_items >= 0",
        )
        batch_op.create_check_constraint(
            op.f("ck_runs_concurrency_positive"),
            "concurrency IS NULL OR concurrency >= 1",
        )

    with op.batch_alter_table("run_results", schema=None) as batch_op:
        batch_op.add_column(
            sa.Column(
                "status",
                sa.Enum(
                    "pending",
                    "running",
                    "completed",
                    "failed",
                    name="run_result_status",
                    native_enum=False,
                    length=32,
                ),
                server_default="pending",
                nullable=False,
            )
        )
        batch_op.add_column(
            sa.Column("attempts", sa.Integer(), server_default="0", nullable=False)
        )
        batch_op.add_column(sa.Column("locked_at", sa.DateTime(timezone=True), nullable=True))
        batch_op.add_column(sa.Column("prompt_tokens", sa.Integer(), nullable=True))
        batch_op.add_column(sa.Column("completion_tokens", sa.Integer(), nullable=True))
        batch_op.add_column(sa.Column("total_tokens", sa.Integer(), nullable=True))
        batch_op.create_index(op.f("ix_run_results_status"), ["status"], unique=False)
        batch_op.create_check_constraint(
            op.f("ck_run_results_attempts_non_negative"),
            "attempts >= 0",
        )


def downgrade() -> None:
    with op.batch_alter_table("run_results", schema=None) as batch_op:
        batch_op.drop_constraint(op.f("ck_run_results_attempts_non_negative"), type_="check")
        batch_op.drop_index(op.f("ix_run_results_status"))
        batch_op.drop_column("total_tokens")
        batch_op.drop_column("completion_tokens")
        batch_op.drop_column("prompt_tokens")
        batch_op.drop_column("locked_at")
        batch_op.drop_column("attempts")
        batch_op.drop_column("status")

    with op.batch_alter_table("runs", schema=None) as batch_op:
        batch_op.drop_constraint(op.f("ck_runs_concurrency_positive"), type_="check")
        batch_op.drop_constraint(op.f("ck_runs_total_items_non_negative"), type_="check")
        batch_op.drop_constraint("uq_runs_experiment_id_idempotency_key", type_="unique")
        batch_op.drop_column("total_items")
        batch_op.drop_column("concurrency")
        batch_op.drop_column("params")
        batch_op.drop_column("prompt_template")
        batch_op.drop_column("idempotency_key")

    with op.batch_alter_table("experiments", schema=None) as batch_op:
        batch_op.drop_column("params")
        batch_op.drop_column("model")
        batch_op.drop_column("prompt_template")
