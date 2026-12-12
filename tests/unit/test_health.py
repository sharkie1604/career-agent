"""Unit tests for upgraded FastAPI `/health` index-freshness probes."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

import pytest
from fastapi.testclient import TestClient

from app.db.session import HealthProbeResult
from app.main import create_app


def test_health_returns_200_ok_when_index_fresh(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify `/health` returns `200` + `status='ok'` when DB is connected and index is fresh."""
    recent = datetime.now(UTC) - timedelta(hours=2)
    monkeypatch.setattr(
        "app.main.probe_health_status",
        lambda **_kwargs: HealthProbeResult(
            db_connected=True,
            index_stale=False,
            last_successful_ingestion_at=recent,
            index_age_hours=2.0,
            active_jobs=20000,
            embedded_jobs=3500,
        ),
    )
    client = TestClient(create_app())

    response = client.get("/health")

    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "ok"
    assert body["db"] == "connected"
    assert body["index_stale"] is False
    assert body["index_age_hours"] == 2.0
    assert body["active_jobs"] == 20000
    assert body["embedded_jobs"] == 3500
    assert body["last_successful_ingestion_at"] is not None
    assert "env" in body


def test_health_returns_200_degraded_when_index_stale_or_missing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify `/health` returns `200` + `status='degraded'` when ingestion is missing or stale."""
    stale_ts = datetime.now(UTC) - timedelta(hours=48)
    monkeypatch.setattr(
        "app.main.probe_health_status",
        lambda **_kwargs: HealthProbeResult(
            db_connected=True,
            index_stale=True,
            last_successful_ingestion_at=stale_ts,
            index_age_hours=48.0,
            active_jobs=150,
            embedded_jobs=150,
        ),
    )
    client = TestClient(create_app())

    response = client.get("/health")

    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "degraded"
    assert body["db"] == "connected"
    assert body["index_stale"] is True
    assert body["index_age_hours"] == 48.0
    assert body["active_jobs"] == 150


def test_health_returns_503_unhealthy_when_db_unreachable(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify `/health` returns `503` + `status='unhealthy'` when DB connectivity fails."""
    monkeypatch.setattr(
        "app.main.probe_health_status",
        lambda **_kwargs: HealthProbeResult(db_connected=False, index_stale=True),
    )
    client = TestClient(create_app())

    response = client.get("/health")

    assert response.status_code == 503
    body = response.json()
    assert body["status"] == "unhealthy"
    assert body["db"] == "unreachable"
    assert body["index_stale"] is True
    assert "env" in body
