"""Integration tests for hand-written PostgreSQL full-text and vector retrieval SQL."""

from collections.abc import Generator
from uuid import UUID

import pytest
from sqlalchemy import Connection, text

from app.db.session import get_engine
from app.ingestion.embed import format_vector_literal
from app.retrieval.fulltext import search_fulltext
from app.retrieval.models import HardFilters
from app.retrieval.vector import search_vector, search_vector_by_text


class _FixedQueryEmbedder:
    """Minimal Embedder double returning a fixed 768-dim vector for text search tests."""

    def __init__(self, vector: list[float]) -> None:
        self._vector = vector

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        return [self._vector for _ in texts]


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


def _insert_company(conn: Connection, token: str, name: str) -> int:
    row = conn.execute(
        text(
            """
            INSERT INTO companies (source, board_token, name)
            VALUES ('test_retrieval_src', :token, :name)
            RETURNING id
            """
        ),
        {"token": token, "name": name},
    ).fetchone()
    assert row is not None
    return int(row[0])


def _insert_job(
    conn: Connection,
    *,
    company_id: int,
    company_name: str,
    external_id: str,
    title: str,
    description_text: str,
    skills: list[str] | None = None,
    remote_type: str = "hybrid",
    status: str = "active",
) -> UUID:
    row = conn.execute(
        text(
            """
            INSERT INTO jobs (
                source, external_id, company_id, company_name, title, description_text,
                location_raw, remote_type, employment_type, seniority, skills,
                apply_url, status, content_hash
            )
            VALUES (
                'test_retrieval_src', :external_id, :company_id, :company_name,
                :title, :description_text, 'Bengaluru, India', :remote_type,
                'full_time', 'mid', :skills, 'https://example.com/apply',
                :status, 'hash-1'
            )
            RETURNING id
            """
        ),
        {
            "external_id": external_id,
            "company_id": company_id,
            "company_name": company_name,
            "title": title,
            "description_text": description_text,
            "remote_type": remote_type,
            "skills": skills or [],
            "status": status,
        },
    ).fetchone()
    assert row is not None
    return UUID(str(row[0]))


def _insert_embedding(
    conn: Connection,
    *,
    job_id: UUID,
    model: str,
    vector: list[float],
) -> None:
    conn.execute(
        text(
            """
            INSERT INTO job_embeddings (job_id, model, embedded_hash, embedding)
            VALUES (CAST(:job_id AS uuid), :model, 'hash-1', CAST(:vec AS vector))
            """
        ),
        {
            "job_id": str(job_id),
            "model": model,
            "vec": format_vector_literal(vector),
        },
    )


@pytest.mark.integration
def test_search_fulltext_ranks_title_above_body_and_applies_filters(db_conn: Connection) -> None:
    """Verify FTS ranks title/skill matches above body-only, skips expired, and filters."""
    co_good = _insert_company(db_conn, "ft-good", "GoodTech")
    co_bad = _insert_company(db_conn, "ft-bad", "ExcludedCorp")

    title_match_id = _insert_job(
        db_conn,
        company_id=co_good,
        company_name="GoodTech",
        external_id="ft-title",
        title="Zxqfttoken Platform Engineer",
        description_text="Build reliable distributed APIs.",
        skills=["zxqfttoken", "postgresql"],
    )
    body_match_id = _insert_job(
        db_conn,
        company_id=co_good,
        company_name="GoodTech",
        external_id="ft-body",
        title="Backend Engineer",
        description_text="Work closely with our zxqfttoken platform team.",
        skills=["python"],
    )
    _insert_job(
        db_conn,
        company_id=co_bad,
        company_name="ExcludedCorp",
        external_id="ft-excl-co",
        title="Zxqfttoken Architect",
        description_text="Excluded company role.",
    )
    _insert_job(
        db_conn,
        company_id=co_good,
        company_name="GoodTech",
        external_id="ft-excl-kw",
        title="Zxqfttoken Staff Engineer",
        description_text="Requires crypto trading experience.",
    )
    _insert_job(
        db_conn,
        company_id=co_good,
        company_name="GoodTech",
        external_id="ft-expired",
        title="Zxqfttoken Expired Role",
        description_text="Should never appear.",
        status="expired",
    )

    # Unfiltered active search: title/skill match outranks body-only match; expired excluded.
    all_results = search_fulltext(db_conn, "zxqfttoken", limit=10)
    ids = [r.job_id for r in all_results]
    assert title_match_id in ids
    assert body_match_id in ids
    assert ids.index(title_match_id) < ids.index(body_match_id)
    assert all_results[0].rank == 1
    assert all_results[0].raw_score > all_results[1].raw_score

    # HardFilters: exclude company, exclude keyword, and dismissed job ID.
    filtered = search_fulltext(
        db_conn,
        "zxqfttoken",
        filters=HardFilters(
            exclude_companies=["excludedcorp"],
            exclude_keywords=["crypto"],
            dismissed_job_ids=[body_match_id],
        ),
        limit=10,
    )
    assert [r.job_id for r in filtered] == [title_match_id]


@pytest.mark.integration
def test_search_fulltext_empty_query_returns_empty(db_conn: Connection) -> None:
    """Verify whitespace/punctuation queries return [] cleanly against live Postgres."""
    assert search_fulltext(db_conn, "   ") == []
    assert search_fulltext(db_conn, "?!...") == []


@pytest.mark.integration
def test_search_vector_orders_by_cosine_and_enforces_model_and_filters(
    db_conn: Connection,
) -> None:
    """Verify vector search orders by cosine similarity, filters model, and enforces HardFilters."""
    model = "test-vec-model-v1"
    co_a = _insert_company(db_conn, "vec-a", "AlphaLabs")
    co_b = _insert_company(db_conn, "vec-b", "BetaCorp")

    best_id = _insert_job(
        db_conn,
        company_id=co_a,
        company_name="AlphaLabs",
        external_id="vec-best",
        title="ML Engineer",
        description_text="Train retrieval models.",
        remote_type="remote",
    )
    second_id = _insert_job(
        db_conn,
        company_id=co_a,
        company_name="AlphaLabs",
        external_id="vec-second",
        title="Backend Engineer",
        description_text="Build APIs.",
        remote_type="hybrid",
    )
    excluded_co_id = _insert_job(
        db_conn,
        company_id=co_b,
        company_name="BetaCorp",
        external_id="vec-excl-co",
        title="Staff ML Engineer",
        description_text="Excluded by company.",
    )
    expired_id = _insert_job(
        db_conn,
        company_id=co_a,
        company_name="AlphaLabs",
        external_id="vec-expired",
        title="Expired ML Engineer",
        description_text="Expired role.",
        status="expired",
    )
    wrong_model_id = _insert_job(
        db_conn,
        company_id=co_a,
        company_name="AlphaLabs",
        external_id="vec-wrong-model",
        title="Other Model Role",
        description_text="Stored under a different embedding model.",
    )

    query_vec = [1.0, 0.0] + [0.0] * 766
    near_vec = [0.9, 0.43588989] + [0.0] * 766
    far_vec = [0.2, 0.97979590] + [0.0] * 766

    _insert_embedding(db_conn, job_id=best_id, model=model, vector=near_vec)
    _insert_embedding(db_conn, job_id=second_id, model=model, vector=far_vec)
    _insert_embedding(db_conn, job_id=excluded_co_id, model=model, vector=query_vec)
    _insert_embedding(db_conn, job_id=expired_id, model=model, vector=query_vec)
    _insert_embedding(db_conn, job_id=wrong_model_id, model="other-model", vector=query_vec)

    # Unfiltered (only model + active): best_id and second_id should appear in similarity order.
    results = search_vector(
        db_conn,
        query_vec,
        filters=HardFilters(exclude_companies=["BetaCorp"]),
        limit=10,
        model_name=model,
        expected_dim=768,
    )
    assert [r.job_id for r in results] == [best_id, second_id]
    assert results[0].rank == 1
    assert results[1].rank == 2
    assert results[0].raw_score > results[1].raw_score

    # Strict remote override + text wrapper should return only best_id.
    embedder = _FixedQueryEmbedder(query_vec)
    remote_only = search_vector_by_text(
        db_conn,
        "machine learning engineer",
        embedder,
        filters=HardFilters(exclude_companies=["BetaCorp"], strict_remote_type="remote"),
        limit=10,
        model_name=model,
        expected_dim=768,
    )
    assert [r.job_id for r in remote_only] == [best_id]
