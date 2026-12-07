"""Integration tests for core job schema migration, constraints, FTS trigger, and cascade."""

from collections.abc import Generator

import pytest
from alembic.config import Config
from sqlalchemy import Connection, text
from sqlalchemy.exc import IntegrityError

from alembic import command
from app.db.session import get_engine


@pytest.fixture(scope="module", autouse=True)
def _apply_migrations() -> None:
    """Ensure the database is upgraded to head before running schema tests."""
    alembic_cfg = Config("alembic.ini")
    command.upgrade(alembic_cfg, "head")


@pytest.fixture
def db_conn() -> Generator[Connection, None, None]:
    """Provide a database connection wrapped in a transaction that always rolls back."""
    engine = get_engine()
    with engine.connect() as conn:
        trans = conn.begin()
        try:
            yield conn
        finally:
            trans.rollback()


def _insert_company(conn: Connection, source: str = "greenhouse", token: str = "acme") -> int:
    row = conn.execute(
        text(
            """
            INSERT INTO companies (source, board_token, name)
            VALUES (:source, :token, 'Acme Corp')
            RETURNING id
            """
        ),
        {"source": source, "token": token},
    ).fetchone()
    assert row is not None
    return int(row[0])


def _insert_job(
    conn: Connection,
    company_id: int,
    external_id: str = "job-1",
    title: str = "Senior Python Backend Engineer",
    description: str = "Build distributed search systems with PostgreSQL and pgvector.",
) -> str:
    row = conn.execute(
        text(
            """
            INSERT INTO jobs (
                source, external_id, company_id, company_name,
                title, description_text, location_raw, skills
            )
            VALUES (
                'greenhouse', :external_id, :company_id, 'Acme Corp',
                :title, :description, 'San Francisco, CA', ARRAY['python', 'postgresql']
            )
            RETURNING id::text
            """
        ),
        {
            "external_id": external_id,
            "company_id": company_id,
            "title": title,
            "description": description,
        },
    ).fetchone()
    assert row is not None
    return str(row[0])


@pytest.mark.integration
def test_fts_trigger_populates_search_tsv(db_conn: Connection) -> None:
    """Verify `jobs_tsv_trg` populates `search_tsv` and matches `websearch_to_tsquery`."""
    company_id = _insert_company(db_conn)
    job_id = _insert_job(db_conn, company_id)

    match = db_conn.execute(
        text(
            """
            SELECT id::text, search_tsv IS NOT NULL
            FROM jobs
            WHERE id = CAST(:job_id AS uuid)
              AND search_tsv @@ websearch_to_tsquery('english', 'python pgvector')
            """
        ),
        {"job_id": job_id},
    ).fetchone()

    assert match is not None
    assert match[0] == job_id
    assert match[1] is True


@pytest.mark.integration
@pytest.mark.parametrize(
    ("column", "bad_value"),
    [
        ("remote_type", "anywhere"),
        ("employment_type", "freelance"),
        ("seniority", "principal_staff"),
        ("status", "archived"),
    ],
)
def test_check_constraints_reject_invalid_enums(
    db_conn: Connection,
    column: str,
    bad_value: str,
) -> None:
    """Verify CHECK constraints reject invalid enum-like values."""
    company_id = _insert_company(db_conn, token=f"acme-{column}")

    with pytest.raises(IntegrityError):
        with db_conn.begin_nested():
            db_conn.execute(
                text(
                    f"""
                    INSERT INTO jobs (
                        source, external_id, company_id, company_name,
                        title, description_text, {column}
                    )
                    VALUES (
                        'greenhouse', :ext_id, :company_id, 'Acme Corp',
                        'Backend Engineer', 'Work on APIs', :bad_value
                    )
                    """
                ),
                {
                    "ext_id": f"bad-{column}",
                    "company_id": company_id,
                    "bad_value": bad_value,
                },
            )


@pytest.mark.integration
def test_unique_constraints_enforce_deduplication(db_conn: Connection) -> None:
    """Verify UNIQUE (source, board_token) and UNIQUE (source, external_id) reject duplicates."""
    company_id = _insert_company(db_conn, source="lever", token="uniq-co")

    with pytest.raises(IntegrityError):
        with db_conn.begin_nested():
            _insert_company(db_conn, source="lever", token="uniq-co")

    _insert_job(db_conn, company_id, external_id="dup-1")
    with pytest.raises(IntegrityError):
        with db_conn.begin_nested():
            _insert_job(db_conn, company_id, external_id="dup-1")


@pytest.mark.integration
def test_job_embeddings_vector_insert_and_cascade_delete(db_conn: Connection) -> None:
    """Verify 768-dim vector insertion succeeds and cascades when parent job is deleted."""
    company_id = _insert_company(db_conn, token="vec-co")
    job_id = _insert_job(db_conn, company_id, external_id="vec-job-1")
    vec_literal = "[" + ",".join(["0.01"] * 768) + "]"

    db_conn.execute(
        text(
            """
            INSERT INTO job_embeddings (job_id, model, embedded_hash, embedding)
            VALUES (CAST(:job_id AS uuid), 'BAAI/bge-base-en-v1.5', 'abc123', CAST(:vec AS vector))
            """
        ),
        {"job_id": job_id, "vec": vec_literal},
    )

    count_before = db_conn.execute(
        text("SELECT count(*) FROM job_embeddings WHERE job_id = CAST(:job_id AS uuid)"),
        {"job_id": job_id},
    ).scalar_one()
    assert count_before == 1

    db_conn.execute(text("DELETE FROM jobs WHERE id = CAST(:job_id AS uuid)"), {"job_id": job_id})

    count_after = db_conn.execute(
        text("SELECT count(*) FROM job_embeddings WHERE job_id = CAST(:job_id AS uuid)"),
        {"job_id": job_id},
    ).scalar_one()
    assert count_after == 0
