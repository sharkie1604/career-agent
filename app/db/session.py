"""Database engine, session factory, and connectivity health check helpers."""

from collections.abc import Generator
from dataclasses import dataclass
from datetime import UTC, datetime
from functools import lru_cache

from sqlalchemy import Engine, create_engine, text
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session, sessionmaker

from app.config import get_settings

HEALTH_PROBE_SQL = text(
    """
    SELECT
        (
            SELECT MAX(finished_at)
            FROM ingestion_runs
            WHERE status = 'completed'
              AND finished_at IS NOT NULL
        ) AS last_successful_ingestion_at,
        (
            SELECT count(*)
            FROM jobs
            WHERE status = 'active'
        ) AS active_jobs,
        (
            SELECT count(*)
            FROM job_embeddings
        ) AS embedded_jobs
    """
)


@dataclass(frozen=True, slots=True)
class HealthProbeResult:
    """Structured database connectivity and job-index freshness probe snapshot."""

    db_connected: bool
    index_stale: bool
    last_successful_ingestion_at: datetime | None = None
    index_age_hours: float | None = None
    active_jobs: int = 0
    embedded_jobs: int = 0


@lru_cache
def get_engine() -> Engine:
    """Create and cache the SQLAlchemy Engine configured from `Settings.database_url`.

    Uses `pool_pre_ping=True` to discard stale connections and a short `connect_timeout`
    so unreachable database hosts fail fast instead of hanging request threads.
    """
    settings = get_settings()
    return create_engine(
        settings.database_url,
        pool_pre_ping=True,
        connect_args={"connect_timeout": 3},
    )


@lru_cache
def get_session_factory() -> sessionmaker[Session]:
    """Return a cached SQLAlchemy session factory bound to the shared engine."""
    return sessionmaker(bind=get_engine(), autoflush=False, autocommit=False)


def get_db() -> Generator[Session, None, None]:
    """FastAPI dependency that yields a database session and closes it afterward."""
    session = get_session_factory()()
    try:
        yield session
    finally:
        session.close()


def check_db_connection(timeout_seconds: float = 2.0, engine: Engine | None = None) -> bool:
    """Execute a lightweight `SELECT 1` probe with a bounded statement timeout.

    Returns `True` if PostgreSQL responds within the timeout, `False` otherwise.
    """
    target_engine = engine or get_engine()
    timeout_ms = max(1, int(timeout_seconds * 1000))
    try:
        with target_engine.begin() as conn:
            conn.execute(text(f"SET LOCAL statement_timeout = {timeout_ms}"))
            conn.execute(text("SELECT 1"))
        return True
    except (SQLAlchemyError, OSError):
        return False


def probe_health_status(
    *,
    stale_hours: int = 24,
    timeout_seconds: float = 2.0,
    engine: Engine | None = None,
    now: datetime | None = None,
) -> HealthProbeResult:
    """Check DB connectivity (`SELECT 1`), latest completed ingestion age, and job counts."""
    target_engine = engine or get_engine()
    timeout_ms = max(1, int(timeout_seconds * 1000))
    try:
        with target_engine.begin() as conn:
            conn.execute(text(f"SET LOCAL statement_timeout = {timeout_ms}"))
            conn.execute(text("SELECT 1"))
            row = conn.execute(HEALTH_PROBE_SQL).fetchone()
    except (SQLAlchemyError, OSError):
        return HealthProbeResult(db_connected=False, index_stale=True)

    last_ingested: datetime | None = row[0] if row is not None else None
    active_jobs = int(row[1] or 0) if row is not None else 0
    embedded_jobs = int(row[2] or 0) if row is not None else 0

    if last_ingested is None:
        return HealthProbeResult(
            db_connected=True,
            index_stale=True,
            last_successful_ingestion_at=None,
            index_age_hours=None,
            active_jobs=active_jobs,
            embedded_jobs=embedded_jobs,
        )

    ref_now = now or datetime.now(UTC)
    aware_ingested = (
        last_ingested.replace(tzinfo=UTC)
        if last_ingested.tzinfo is None
        else last_ingested.astimezone(UTC)
    )
    age_hours = max(0.0, round((ref_now - aware_ingested).total_seconds() / 3600.0, 2))
    is_stale = age_hours > float(stale_hours)

    return HealthProbeResult(
        db_connected=True,
        index_stale=is_stale,
        last_successful_ingestion_at=aware_ingested,
        index_age_hours=age_hours,
        active_jobs=active_jobs,
        embedded_jobs=embedded_jobs,
    )
