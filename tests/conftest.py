"""Shared pytest fixtures using real Alembic migrations."""

import os
from collections.abc import Generator
from pathlib import Path

import pytest
from alembic.config import Config
from fastapi.testclient import TestClient
from sqlalchemy import Engine
from sqlalchemy.orm import Session, sessionmaker

from alembic import command
from evalforge.config import get_settings
from evalforge.db.session import create_db_engine, get_db
from evalforge.main import create_app

REPO_ROOT = Path(__file__).resolve().parent.parent


def build_alembic_config(database_url: str) -> Config:
    """Create an Alembic Config pointing at the given database URL."""
    cfg = Config(str(REPO_ROOT / "alembic.ini"))
    cfg.set_main_option("script_location", str(REPO_ROOT / "alembic"))
    cfg.set_main_option("sqlalchemy.url", database_url.replace("%", "%%"))
    return cfg


@pytest.fixture
def test_db_url(tmp_path: Path) -> str:
    """Use TEST_DATABASE_URL if provided; otherwise isolate each test in a SQLite file."""
    override = os.environ.get("TEST_DATABASE_URL")
    if override:
        return override
    return f"sqlite:///{tmp_path / 'evalforge_test.db'}"


@pytest.fixture
def migrated_engine(test_db_url: str) -> Generator[Engine, None, None]:
    """Run Alembic migrations to head and yield a SQLAlchemy Engine."""
    cfg = build_alembic_config(test_db_url)
    command.upgrade(cfg, "head")
    engine = create_db_engine(test_db_url)
    try:
        yield engine
    finally:
        engine.dispose()
        if os.environ.get("TEST_DATABASE_URL"):
            command.downgrade(cfg, "base")


@pytest.fixture
def db_session(migrated_engine: Engine) -> Generator[Session, None, None]:
    """Yield a SQLAlchemy Session bound to the migrated database."""
    factory = sessionmaker(bind=migrated_engine, autoflush=False, expire_on_commit=False)
    session = factory()
    try:
        yield session
    finally:
        session.close()


@pytest.fixture
def client(migrated_engine: Engine) -> Generator[TestClient, None, None]:
    """Yield a FastAPI TestClient wired to the migrated test database."""
    get_settings.cache_clear()
    app = create_app()
    factory = sessionmaker(bind=migrated_engine, autoflush=False, expire_on_commit=False)

    def _override_get_db() -> Generator[Session, None, None]:
        session = factory()
        try:
            yield session
        finally:
            session.close()

    app.dependency_overrides[get_db] = _override_get_db
    with TestClient(app) as test_client:
        yield test_client
    app.dependency_overrides.clear()
    get_settings.cache_clear()
