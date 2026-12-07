"""Integration tests for `/health` against a live PostgreSQL 16 container."""

import pytest
from fastapi.testclient import TestClient

from app.main import create_app


@pytest.mark.integration
def test_health_against_live_postgres() -> None:
    """Verify `GET /health` executes `SELECT 1` successfully against Postgres."""
    client = TestClient(create_app())

    response = client.get("/health")

    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "ok"
    assert body["db"] == "connected"
    assert isinstance(body["env"], str)
