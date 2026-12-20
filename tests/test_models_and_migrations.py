"""Tests for ORM models, constraints, relationships, and Alembic migrations."""

from decimal import Decimal
from pathlib import Path

import pytest
from alembic.autogenerate import compare_metadata
from alembic.runtime.migration import MigrationContext
from sqlalchemy import inspect
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from alembic import command
from evalforge.db.base import Base
from evalforge.db.session import create_db_engine
from evalforge.models import Dataset, DatasetItem, Experiment, Project, Run, RunResult, RunStatus
from tests.conftest import build_alembic_config


def test_migration_upgrade_downgrade_and_no_drift(tmp_path: Path) -> None:
    db_url = f"sqlite:///{tmp_path / 'migration_check.db'}"
    cfg = build_alembic_config(db_url)

    command.upgrade(cfg, "head")
    engine = create_db_engine(db_url)
    try:
        inspector = inspect(engine)
        expected_tables = {
            "alembic_version",
            "projects",
            "datasets",
            "dataset_items",
            "experiments",
            "runs",
            "run_results",
        }
        assert expected_tables.issubset(set(inspector.get_table_names()))

        dataset_item_cols = {col["name"] for col in inspector.get_columns("dataset_items")}
        assert {"input", "expected_output", "metadata"}.issubset(dataset_item_cols)

        run_result_cols = {col["name"] for col in inspector.get_columns("run_results")}
        assert {
            "output",
            "scores",
            "latency_ms",
            "cost",
            "cache_hit",
            "status",
            "attempts",
            "locked_at",
            "prompt_tokens",
            "completion_tokens",
            "total_tokens",
        }.issubset(run_result_cols)

        exp_cols = {col["name"] for col in inspector.get_columns("experiments")}
        assert {"prompt_template", "model", "params"}.issubset(exp_cols)

        run_cols = {col["name"] for col in inspector.get_columns("runs")}
        expected_run_cols = {
            "idempotency_key",
            "prompt_template",
            "params",
            "total_items",
            "concurrency",
        }
        assert expected_run_cols.issubset(run_cols)

        project_cols = {col["name"] for col in inspector.get_columns("projects")}
        assert "thresholds" in project_cols

        with engine.connect() as conn:
            migration_ctx = MigrationContext.configure(
                conn,
                opts={"target_metadata": Base.metadata, "compare_type": True},
            )
            diffs = compare_metadata(migration_ctx, Base.metadata)
            assert diffs == [], f"Unexpected schema drift: {diffs}"
    finally:
        engine.dispose()

    command.downgrade(cfg, "base")
    engine = create_db_engine(db_url)
    try:
        remaining = set(inspect(engine).get_table_names())
        assert "projects" not in remaining
        assert "run_results" not in remaining
    finally:
        engine.dispose()

    # Ensure upgrade works cleanly again from base.
    command.upgrade(cfg, "head")


def test_full_model_graph_and_cascade_semantics(db_session: Session) -> None:
    project = Project(name="alpha", description="Alpha eval project")
    dataset = Dataset(project=project, name="qa", metadata_={"domain": "math"})
    item = DatasetItem(
        dataset=dataset,
        input={"question": "2+2?"},
        expected_output="4",
        metadata_={"difficulty": "easy"},
    )
    experiment = Experiment(
        project=project,
        dataset=dataset,
        name="baseline-v1",
        config={"model": "gpt-4o-mini", "temperature": 0.0},
    )
    run = Run(experiment=experiment, status=RunStatus.RUNNING, model="gpt-4o-mini")
    result = RunResult(
        run=run,
        dataset_item=item,
        output="4",
        scores={"exact_match": 1.0},
        latency_ms=142.5,
        cost=Decimal("0.000125"),
        cache_hit=True,
    )

    db_session.add_all([project, dataset, item, experiment, run, result])
    db_session.commit()

    db_session.refresh(run)
    db_session.refresh(result)
    assert run.status == RunStatus.RUNNING
    assert result.scores == {"exact_match": 1.0}
    assert result.latency_ms == pytest.approx(142.5)
    assert result.cost == Decimal("0.000125")
    assert result.cache_hit is True

    # Deleting a DatasetItem nulls out RunResult.dataset_item_id instead of deleting history.
    result_id = result.id
    db_session.delete(item)
    db_session.commit()
    db_session.expire_all()
    preserved = db_session.get(RunResult, result_id)
    assert preserved is not None
    assert preserved.dataset_item_id is None
    assert preserved.output == "4"

    # Deleting the Project cascades to datasets, experiments, runs, and run results.
    run_id = run.id
    experiment_id = experiment.id
    dataset_id = dataset.id
    db_session.delete(project)
    db_session.commit()
    db_session.expire_all()
    assert db_session.get(RunResult, result_id) is None
    assert db_session.get(Run, run_id) is None
    assert db_session.get(Experiment, experiment_id) is None
    assert db_session.get(Dataset, dataset_id) is None


def test_run_result_constraints(db_session: Session) -> None:
    project = Project(name="constraints")
    dataset = Dataset(project=project, name="ds")
    item = DatasetItem(dataset=dataset, input="hello")
    experiment = Experiment(project=project, dataset=dataset, name="exp")
    run = Run(experiment=experiment)
    db_session.add_all([project, dataset, item, experiment, run])
    db_session.commit()

    # Negative latency rejected.
    bad_latency = RunResult(run=run, dataset_item=item, latency_ms=-1.0)
    db_session.add(bad_latency)
    with pytest.raises(IntegrityError):
        db_session.commit()
    db_session.rollback()

    # Negative cost rejected.
    bad_cost = RunResult(run=run, dataset_item=item, cost=Decimal("-0.01"))
    db_session.add(bad_cost)
    with pytest.raises(IntegrityError):
        db_session.commit()
    db_session.rollback()

    # Duplicate (run_id, dataset_item_id) rejected.
    db_session.add(RunResult(run=run, dataset_item=item, output="ok"))
    db_session.commit()
    db_session.add(RunResult(run=run, dataset_item=item, output="dup"))
    with pytest.raises(IntegrityError):
        db_session.commit()
    db_session.rollback()
