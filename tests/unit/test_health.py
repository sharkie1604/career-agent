"""Unit tests for the FastAPI `/health` endpoint."""

import pytest
from fastapi.testclient import TestClient

from app.main import create_app


def test_health_returns_200_when_db_connected(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify `/health` returns 200 with structured payload when DB check succeeds."""
    monkeypatch.setattr("app.main.check_db_connection", lambda: True)
    client = TestClient(create_app())

    response = client.get("/health")

    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "ok"
    assert body["db"] == "connected"
    assert "env" in body


def test_health_returns_503_when_db_unreachable(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify `/health` returns 503 with degraded status when DB check fails."""
    monkeypatch.setattr("app.main.check_db_connection", lambda: False)
    client = TestClient(create_app())

    response = client.get("/health")

    assert response.status_code == 503
    body = response.json()
    assert body["status"] == "degraded"
    assert body["db"] == "unreachable"
    assert "env" in body
