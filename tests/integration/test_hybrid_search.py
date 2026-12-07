"""Integration tests for hybrid retrieval, `< 5` soft-filter fallback, and `GET /search`."""

from collections.abc import Generator
from datetime import UTC, datetime, timedelta
from uuid import UUID

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import Connection, text
from sqlalchemy.orm import Session

from app.api.debug import get_embedder
from app.db.session import get_db, get_engine
from app.ingestion.embed import format_vector_literal
from app.main import create_app
from app.retrieval.fusion import hybrid_search
from app.retrieval.models import HardFilters

TEST_MODEL = "test-hybrid-model-v1"


class _MockQueryEmbedder:
    """Deterministic 768-dim embedder double for integration testing."""

    def __init__(self, vector: list[float]) -> None:
        self._vector = vector
        self.call_count = 0

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        self.call_count += 1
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
            VALUES ('test_hybrid_src', :token, :name)
            RETURNING id
            """
        ),
        {"token": token, "name": name},
    ).fetchone()
    assert row is not None
    return int(row[0])


def _insert_job_with_vec(
    conn: Connection,
    *,
    company_id: int,
    company_name: str,
    external_id: str,
    title: str,
    description_text: str,
    vector: list[float],
    remote_type: str = "hybrid",
    employment_type: str = "full_time",
    seniority: str = "mid",
    posted_at: datetime | None = None,
    model: str = TEST_MODEL,
) -> UUID:
    ts = posted_at or datetime.now(UTC)
    row = conn.execute(
        text(
            """
            INSERT INTO jobs (
                source, external_id, company_id, company_name, title, description_text,
                location_raw, remote_type, employment_type, seniority, skills,
                apply_url, posted_at, status, content_hash
            )
            VALUES (
                'test_hybrid_src', :external_id, :company_id, :company_name,
                :title, :description_text, 'Bengaluru, India', :remote_type,
                :employment_type, :seniority, ARRAY['python', 'postgresql'],
                'https://example.com/apply', :posted_at, 'active', 'hash-h1'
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
            "employment_type": employment_type,
            "seniority": seniority,
            "posted_at": ts,
        },
    ).fetchone()
    assert row is not None
    job_id = UUID(str(row[0]))

    conn.execute(
        text(
            """
            INSERT INTO job_embeddings (job_id, model, embedded_hash, embedding)
            VALUES (CAST(:job_id AS uuid), :model, 'hash-h1', CAST(:vec AS vector))
            """
        ),
        {
            "job_id": str(job_id),
            "model": model,
            "vec": format_vector_literal(vector),
        },
    )
    return job_id


@pytest.mark.integration
def test_hybrid_search_fuses_and_relaxes_filters_under_five(db_conn: Connection) -> None:
    """Verify RRF fusion and `< 5` soft-filter relaxation preserve hard user exclusions."""
    co_good = _insert_company(db_conn, "hyb-good", "GoodHybridCo")
    co_bad = _insert_company(db_conn, "hyb-bad", "ExcludedHybridCo")

    now = datetime.now(UTC)
    old_ts = now - timedelta(days=30)
    query_vec = [1.0, 0.0] + [0.0] * 766
    near_vec = [0.95, 0.3122499] + [0.0] * 766
    mid_vec = [0.8, 0.6] + [0.0] * 766

    # 1. Matches all strict filters (recent, intern, internship, remote)
    j1 = _insert_job_with_vec(
        db_conn,
        company_id=co_good,
        company_name="GoodHybridCo",
        external_id="hyb-1",
        title="Zxqhyb Backend Intern",
        description_text="Python and PostgreSQL internship.",
        vector=query_vec,
        remote_type="remote",
        employment_type="internship",
        seniority="intern",
        posted_at=now,
    )
    # 2. Needs posted_within_days relaxed (30 days old)
    j2 = _insert_job_with_vec(
        db_conn,
        company_id=co_good,
        company_name="GoodHybridCo",
        external_id="hyb-2",
        title="Zxqhyb Platform Intern",
        description_text="Python APIs.",
        vector=near_vec,
        remote_type="remote",
        employment_type="internship",
        seniority="intern",
        posted_at=old_ts,
    )
    # 3. Needs strict_seniority relaxed (junior instead of intern)
    j3 = _insert_job_with_vec(
        db_conn,
        company_id=co_good,
        company_name="GoodHybridCo",
        external_id="hyb-3",
        title="Zxqhyb Junior Engineer",
        description_text="Backend Python systems.",
        vector=near_vec,
        remote_type="remote",
        employment_type="internship",
        seniority="junior",
        posted_at=old_ts,
    )
    # 4 & 5. Need strict_employment_type relaxed (full_time, still remote!)
    j4 = _insert_job_with_vec(
        db_conn,
        company_id=co_good,
        company_name="GoodHybridCo",
        external_id="hyb-4",
        title="Zxqhyb Software Engineer",
        description_text="Remote Python engineer.",
        vector=mid_vec,
        remote_type="remote",
        employment_type="full_time",
        seniority="mid",
        posted_at=old_ts,
    )
    j5 = _insert_job_with_vec(
        db_conn,
        company_id=co_good,
        company_name="GoodHybridCo",
        external_id="hyb-5",
        title="Zxqhyb Data Engineer",
        description_text="Remote data pipelines.",
        vector=mid_vec,
        remote_type="remote",
        employment_type="full_time",
        seniority="senior",
        posted_at=old_ts,
    )
    # Hard-excluded jobs that must NEVER appear even after relaxation
    excluded_co_job = _insert_job_with_vec(
        db_conn,
        company_id=co_bad,
        company_name="ExcludedHybridCo",
        external_id="hyb-excl-co",
        title="Zxqhyb Backend Intern",
        description_text="Should be excluded by company.",
        vector=query_vec,
        remote_type="remote",
        employment_type="internship",
        seniority="intern",
        posted_at=now,
    )
    dismissed_job = _insert_job_with_vec(
        db_conn,
        company_id=co_good,
        company_name="GoodHybridCo",
        external_id="hyb-dismissed",
        title="Zxqhyb Backend Intern",
        description_text="Should be excluded because dismissed.",
        vector=query_vec,
        remote_type="remote",
        employment_type="internship",
        seniority="intern",
        posted_at=now,
    )

    embedder = _MockQueryEmbedder(query_vec)
    response = hybrid_search(
        db_conn,
        "zxqhyb backend",
        embedder,
        filters=HardFilters(
            exclude_companies=["ExcludedHybridCo"],
            dismissed_job_ids=[dismissed_job],
            posted_within_days=7,
            strict_seniority="intern",
            strict_employment_type="internship",
            strict_remote_type="remote",
        ),
        limit=10,
        model_name=TEST_MODEL,
        expected_dim=768,
    )

    # Should stop relaxing once 5 remote jobs are found — strict_remote_type stays intact!
    assert response.relaxed_filters == [
        "posted_within_days",
        "strict_seniority",
        "strict_employment_type",
    ]
    assert embedder.call_count == 1  # Query embedded once despite multiple fallback passes

    returned_ids = {c.job_id for c in response.results}
    assert returned_ids == {j1, j2, j3, j4, j5}
    assert excluded_co_job not in returned_ids
    assert dismissed_job not in returned_ids

    top = response.results[0]
    assert top.ft_rank is not None
    assert top.ft_score is not None
    assert top.vec_rank is not None
    assert top.vec_score is not None
    assert top.rrf_score > 0.0
    assert 0.0 < top.rrf_norm <= 1.0
    assert top.final_rank == 1
    assert set(response.stage_timings_ms.keys()) == {
        "fulltext_ms",
        "vector_ms",
        "fusion_ms",
        "total_ms",
    }


@pytest.mark.integration
def test_debug_search_endpoint_returns_stage_diagnostics(db_conn: Connection) -> None:
    """Verify `GET /search` returns HTTP 200 with per-stage scores, timings, and relaxed_filters."""
    co = _insert_company(db_conn, "hyb-api", "DebugApiCo")
    query_vec = [1.0, 0.0] + [0.0] * 766
    _insert_job_with_vec(
        db_conn,
        company_id=co,
        company_name="DebugApiCo",
        external_id="dbg-1",
        title="Zxqdbg Python Backend Engineer",
        description_text="Build search APIs in FastAPI.",
        vector=query_vec,
        model="BAAI/bge-base-en-v1.5",
    )

    app = create_app()
    mock_embedder = _MockQueryEmbedder(query_vec)

    def _override_db() -> Generator[Session, None, None]:
        session = Session(bind=db_conn)
        try:
            yield session
        finally:
            session.close()

    app.dependency_overrides[get_db] = _override_db
    app.dependency_overrides[get_embedder] = lambda: mock_embedder

    client = TestClient(app)
    resp = client.get("/search", params={"q": "zxqdbg python backend", "limit": 5})

    assert resp.status_code == 200
    payload = resp.json()
    assert payload["query"] == "zxqdbg python backend"
    assert isinstance(payload["relaxed_filters"], list)
    assert set(payload["stage_timings_ms"].keys()) == {
        "fulltext_ms",
        "vector_ms",
        "fusion_ms",
        "total_ms",
    }
    assert payload["candidate_counts"]["returned"] >= 1
    first = payload["results"][0]
    assert first["title"] == "Zxqdbg Python Backend Engineer"
    assert first["company_name"] == "DebugApiCo"
    assert first["ft_rank"] == 1
    assert first["final_rank"] == 1
    assert first["rrf_score"] > 0.0
    assert first["apply_url"] == "https://example.com/apply"
