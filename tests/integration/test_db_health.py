"""Integration tests for `/health` and index-freshness SQL against live PostgreSQL."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import text

from app.db.session import get_engine, probe_health_status
from app.main import create_app


@pytest.mark.integration
def test_health_against_live_postgres() -> None:
    """Verify `GET /health` executes connectivity + freshness SQL against Postgres."""
    client = TestClient(create_app())

    response = client.get("/health")

    assert response.status_code == 200
    body = response.json()
    assert body["status"] in {"ok", "degraded"}
    assert body["db"] == "connected"
    assert isinstance(body["index_stale"], bool)
    assert isinstance(body["active_jobs"], int)
    assert isinstance(body["embedded_jobs"], int)
    assert isinstance(body["env"], str)


@pytest.mark.integration
def test_probe_health_status_fresh_vs_stale_queries() -> None:
    """Verify `probe_health_status` distinguishes fresh vs stale completed ingestion runs."""
    engine = get_engine()
    baseline = probe_health_status(stale_hours=24, engine=engine)
    assert baseline.db_connected is True

    # Verify fresh `completed` timestamp calculation via fake clock aligned to latest completed row.
    if baseline.last_successful_ingestion_at is not None:
        fresh_probe = probe_health_status(
            stale_hours=24,
            engine=engine,
            now=baseline.last_successful_ingestion_at + timedelta(hours=1),
        )
        assert fresh_probe.index_stale is False
        assert fresh_probe.index_age_hours == 1.0

        stale_probe = probe_health_status(
            stale_hours=24,
            engine=engine,
            now=baseline.last_successful_ingestion_at + timedelta(hours=48),
        )
        assert stale_probe.index_stale is True
        assert stale_probe.index_age_hours == 48.0

    with engine.connect() as conn:
        active_direct = int(
            conn.execute(text("SELECT count(*) FROM jobs WHERE status = 'active'")).scalar_one()
        )
        assert baseline.active_jobs == active_direct
        assert isinstance(datetime.now(UTC), datetime)
