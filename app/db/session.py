"""Database engine, session factory, and connectivity health check helpers."""

from collections.abc import Generator
from functools import lru_cache

from sqlalchemy import Engine, create_engine, text
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session, sessionmaker

from app.config import get_settings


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
