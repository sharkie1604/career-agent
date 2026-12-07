"""Integration tests for incremental job sync, heartbeat no-ops, expiry, and 50% guard."""

from collections.abc import Generator
from datetime import UTC, datetime, timedelta

import pytest
from sqlalchemy import text

from app.db.session import get_engine
from app.ingestion.enrich import enrich_job_fields
from app.ingestion.normalize import (
    CompanyRecord,
    NormalizedJob,
    RawJob,
    compute_content_hash,
)
from app.ingestion.sync import run_ingestion, sync_board_jobs


class _FakeAdapter:
    """Deterministic in-memory `SourceAdapter` for integration testing `run_ingestion`."""

    source: str = "test_sync_src"

    def __init__(self, boards: dict[str, list[dict[str, str]]]) -> None:
        self._boards = boards

    def fetch_board(self, company: CompanyRecord) -> list[RawJob]:
        items = self._boards.get(company.board_token, [])
        return [RawJob(external_id=item["id"], payload=item) for item in items]

    def normalize(self, raw: RawJob, company: CompanyRecord) -> NormalizedJob:
        title = raw.payload["title"]
        desc = raw.payload["desc"]
        loc = raw.payload.get("location", "Bengaluru, India")
        enriched = enrich_job_fields(title=title, description_text=desc, location_raw=loc)
        content_hash = compute_content_hash(
            title=title,
            description_text=desc,
            location_raw=loc,
            remote_type=enriched.remote_type,
            employment_type=enriched.employment_type,
            seniority=enriched.seniority,
            skills=enriched.skills,
        )
        return NormalizedJob(
            source=self.source,
            external_id=raw.external_id,
            company_id=company.id,
            company_name=company.name,
            title=title,
            description_text=desc,
            location_raw=loc,
            city=enriched.city,
            country=enriched.country,
            remote_type=enriched.remote_type,
            employment_type=enriched.employment_type,
            seniority=enriched.seniority,
            skills=enriched.skills,
            content_hash=content_hash,
            raw=raw.payload,
        )


@pytest.fixture
def isolated_test_company() -> Generator[CompanyRecord, None, None]:
    """Create a temporary company for `test_sync_src` and clean up all rows afterward."""
    engine = get_engine()
    with engine.begin() as conn:
        row = conn.execute(
            text(
                """
                INSERT INTO companies (source, board_token, name, active)
                VALUES ('test_sync_src', 'sync-test-co', 'Sync Test Co', TRUE)
                ON CONFLICT (source, board_token) DO UPDATE SET active = TRUE
                RETURNING id, source, board_token, name, website, active
                """
            )
        ).fetchone()
        assert row is not None
        company = CompanyRecord(
            id=int(row[0]),
            source=str(row[1]),
            board_token=str(row[2]),
            name=str(row[3]),
            website=row[4],
            active=bool(row[5]),
        )

    try:
        yield company
    finally:
        with engine.begin() as conn:
            conn.execute(text("DELETE FROM jobs WHERE source = 'test_sync_src'"))
            conn.execute(text("DELETE FROM companies WHERE source = 'test_sync_src'"))
            conn.execute(text("DELETE FROM ingestion_runs WHERE source = 'test_sync_src'"))


@pytest.mark.integration
def test_incremental_sync_lifecycle_and_safety_guard(
    isolated_test_company: CompanyRecord,
) -> None:
    """Verify insert, content no-op heartbeat, update, <50% expiry, and >50% safety guard."""
    engine = get_engine()
    token = isolated_test_company.board_token

    initial_items = [
        {"id": "j1", "title": "Backend Engineer", "desc": "Python and FastAPI"},
        {"id": "j2", "title": "Data Engineer", "desc": "PostgreSQL and Spark"},
        {"id": "j3", "title": "ML Engineer", "desc": "PyTorch and LLMs"},
    ]

    # 1. First sync: inserts 3 new jobs and logs ingestion_runs.
    summary1 = run_ingestion(_FakeAdapter({token: initial_items}), engine=engine)
    assert summary1.jobs_seen == 3
    assert summary1.jobs_new == 3
    assert summary1.jobs_updated == 0
    assert summary1.jobs_expired == 0
    assert summary1.status == "completed"

    with engine.connect() as conn:
        run_row = conn.execute(
            text("SELECT jobs_new, jobs_updated, status FROM ingestion_runs WHERE id = :id"),
            {"id": summary1.run_id},
        ).fetchone()
        assert run_row == (3, 0, "completed")

        j1_before = conn.execute(
            text(
                "SELECT last_seen_at FROM jobs "
                "WHERE source = 'test_sync_src' AND external_id = 'j1'"
            )
        ).scalar_one()

    # 2. Re-sync identical jobs: 0 new, 0 updated, last_seen_at advances.
    summary2 = run_ingestion(_FakeAdapter({token: initial_items}), engine=engine)
    assert summary2.jobs_new == 0
    assert summary2.jobs_updated == 0
    assert summary2.jobs_expired == 0

    with engine.connect() as conn:
        j1_after = conn.execute(
            text(
                "SELECT last_seen_at FROM jobs "
                "WHERE source = 'test_sync_src' AND external_id = 'j1'"
            )
        ).scalar_one()
        assert j1_after >= j1_before

    # 3. Re-sync with j2 modified and j3 missing (1/3 = 33% < 50% -> expires j3).
    updated_items = [
        {"id": "j1", "title": "Backend Engineer", "desc": "Python and FastAPI"},
        {"id": "j2", "title": "Senior Data Engineer", "desc": "PostgreSQL, Spark, Kafka"},
    ]
    # Backdate j3.last_seen_at slightly so it is strictly < board_started_at even within same ms.
    with engine.begin() as conn:
        conn.execute(
            text(
                """
                UPDATE jobs
                SET last_seen_at = :old_ts
                WHERE source = 'test_sync_src' AND external_id = 'j3'
                """
            ),
            {"old_ts": datetime.now(UTC) - timedelta(minutes=5)},
        )

    summary3 = run_ingestion(_FakeAdapter({token: updated_items}), engine=engine)
    assert summary3.jobs_new == 0
    assert summary3.jobs_updated == 1
    assert summary3.jobs_expired == 1

    with engine.connect() as conn:
        j3_row = conn.execute(
            text(
                "SELECT status, expired_at FROM jobs "
                "WHERE source = 'test_sync_src' AND external_id = 'j3'"
            )
        ).fetchone()
        assert j3_row is not None
        assert j3_row[0] == "expired"
        assert j3_row[1] is not None

    # 4. 50% Safety Guard: 2 active jobs (j1, j2); if both disappear (100% > 50%), abort expiry.
    with engine.begin() as conn:
        conn.execute(
            text(
                """
                UPDATE jobs
                SET last_seen_at = :old_ts
                WHERE source = 'test_sync_src' AND status = 'active'
                """
            ),
            {"old_ts": datetime.now(UTC) - timedelta(minutes=5)},
        )

    summary4 = run_ingestion(_FakeAdapter({token: []}), engine=engine)
    assert summary4.jobs_expired == 0
    assert any("50% expiry guard triggered" in n for n in summary4.notes)

    with engine.connect() as conn:
        active_count = conn.execute(
            text("SELECT count(*) FROM jobs WHERE source = 'test_sync_src' AND status = 'active'")
        ).scalar_one()
        assert active_count == 2

        notes_db = conn.execute(
            text("SELECT notes FROM ingestion_runs WHERE id = :id"),
            {"id": summary4.run_id},
        ).scalar_one()
        assert notes_db is not None
        assert "50% expiry guard triggered" in notes_db


@pytest.mark.integration
def test_sync_board_jobs_direct_heartbeat_noop(isolated_test_company: CompanyRecord) -> None:
    """Verify `sync_board_jobs` preserves `first_seen_at` on unchanged re-sync."""
    engine = get_engine()
    adapter = _FakeAdapter({})
    job = adapter.normalize(
        RawJob(external_id="hb-1", payload={"id": "hb-1", "title": "SRE", "desc": "Kubernetes"}),
        isolated_test_company,
    )

    t0 = datetime.now(UTC)
    with engine.begin() as conn:
        res1 = sync_board_jobs(conn, company=isolated_test_company, jobs=[job], run_started_at=t0)
        assert res1.jobs_new == 1

    with engine.connect() as conn:
        first_seen_1 = conn.execute(
            text(
                "SELECT first_seen_at FROM jobs "
                "WHERE source = 'test_sync_src' AND external_id = 'hb-1'"
            )
        ).scalar_one()

    t1 = datetime.now(UTC)
    with engine.begin() as conn:
        res2 = sync_board_jobs(conn, company=isolated_test_company, jobs=[job], run_started_at=t1)
        assert res2.jobs_new == 0
        assert res2.jobs_updated == 0

    with engine.connect() as conn:
        first_seen_2 = conn.execute(
            text(
                "SELECT first_seen_at FROM jobs "
                "WHERE source = 'test_sync_src' AND external_id = 'hb-1'"
            )
        ).scalar_one()
        assert first_seen_1 == first_seen_2
