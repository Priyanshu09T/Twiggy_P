"""Shared PostgreSQL integration fixtures."""

import os
from collections.abc import Generator
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.engine import make_url
from sqlalchemy.orm import Session, sessionmaker

from app.core.database import Base, get_db
from app.main import app
from app.services.dataset_service import import_dataset, load_dataset

PROJECT_ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture(scope="session")
def test_session_factory() -> Generator[sessionmaker[Session], None, None]:
    """Use only TEST_DATABASE_URL and refuse databases without a test marker."""
    database_url = os.environ.get("TEST_DATABASE_URL")
    if not database_url:
        pytest.skip("Set TEST_DATABASE_URL to run PostgreSQL integration tests")
    database_name = make_url(database_url).database or ""
    if not database_name.lower().endswith(("_test", "-test")):
        pytest.fail("TEST_DATABASE_URL database name must end with '_test' or '-test'")

    test_engine = create_engine(database_url, pool_pre_ping=True)
    Base.metadata.drop_all(test_engine)
    Base.metadata.create_all(test_engine)
    factory = sessionmaker(bind=test_engine, autoflush=False, expire_on_commit=False)
    dataset = load_dataset(PROJECT_ROOT / "dataset")
    with factory.begin() as session:
        import_dataset(session, dataset)
    yield factory
    Base.metadata.drop_all(test_engine)
    test_engine.dispose()


@pytest.fixture
def client(test_session_factory: sessionmaker[Session]) -> Generator[TestClient, None, None]:
    """Use REST routes without repeatedly starting the process-lifetime MCP manager."""

    def override_get_db() -> Generator[Session, None, None]:
        with test_session_factory() as session:
            yield session

    app.dependency_overrides[get_db] = override_get_db
    test_client = TestClient(app)
    try:
        yield test_client
    finally:
        test_client.close()
        app.dependency_overrides.clear()
