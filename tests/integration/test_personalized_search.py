"""Integration tests for Stage 3+5 `personalized_search` and `search_queries` logging."""

import json
from collections.abc import Generator
from uuid import UUID

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import Connection, text
from sqlalchemy.orm import Session

from app.api.debug import get_embedder
from app.db.session import get_db, get_engine
from app.ingestion.embed import format_vector_literal
from app.main import create_app
from app.retrieval.scoring import RankingContext, personalized_search

TEST_MODEL = "test-scoring-model-v1"


class _ScoringMockEmbedder:
    """Deterministic 768-dim embedder for personalized search integration tests."""

    def __init__(self, query_vec: list[float]) -> None:
        self._query_vec = query_vec

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        return [self._query_vec for _ in texts]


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


def _insert_job_with_embedding(
    conn: Connection,
    *,
    external_id: str,
    company_name: str,
    title: str,
    skills: list[str],
    seniority: str,
    remote_type: str,
    vector: list[float],
) -> UUID:
    job_id = UUID(
        str(
            conn.execute(
                text(
                    """
                    INSERT INTO jobs (
                        source, external_id, company_name, title, description_text,
                        location_raw, city, country, remote_type, employment_type,
                        seniority, skills, apply_url, status, content_hash
                    )
                    VALUES (
                        'test_scoring_src', :external_id, :company_name, :title,
                        'Build zxqscore backend services.', 'Bengaluru, India',
                        'Bengaluru', 'India', :remote_type, 'full_time', :seniority,
                        :skills, 'https://example.com/apply', 'active', 'hash-s1'
                    )
                    RETURNING id
                    """
                ),
                {
                    "external_id": external_id,
                    "company_name": company_name,
                    "title": title,
                    "remote_type": remote_type,
                    "seniority": seniority,
                    "skills": skills,
                },
            ).scalar_one()
        )
    )
    conn.execute(
        text(
            """
            INSERT INTO job_embeddings (job_id, model, embedded_hash, embedding)
            VALUES (CAST(:job_id AS uuid), :model, 'hash-s1', CAST(:vec AS vector))
            """
        ),
        {
            "job_id": str(job_id),
            "model": TEST_MODEL,
            "vec": format_vector_literal(vector),
        },
    )
    return job_id


@pytest.mark.integration
def test_personalized_search_boosts_profile_and_logs_search_queries(db_conn: Connection) -> None:
    """Verify profile boost and `log_search=True` persistence into `search_queries`."""
    query_vec = [0.70710678, 0.70710678] + [0.0] * 766
    profile_vec = [1.0, 0.0] + [0.0] * 766
    other_vec = [0.0, 1.0] + [0.0] * 766

    # Both match `zxqscore` equally in query_vec, but python_job aligns with profile_vec + skills.
    python_job = _insert_job_with_embedding(
        db_conn,
        external_id="ps-1",
        company_name="PyTech",
        title="Zxqscore Backend Engineer",
        skills=["Python", "FastAPI", "PostgreSQL"],
        seniority="junior",
        remote_type="hybrid",
        vector=profile_vec,
    )
    java_job = _insert_job_with_embedding(
        db_conn,
        external_id="ps-2",
        company_name="JvmTech",
        title="Zxqscore Backend Engineer",
        skills=["Java", "Spring Boot"],
        seniority="senior",
        remote_type="onsite",
        vector=other_vec,
    )

    ctx = RankingContext(
        profile_embedding=profile_vec,
        profile_skills=["Python", "FastAPI", "PostgreSQL"],
        target_location="Bengaluru",
        remote_preference="hybrid",
        target_seniority="junior",
    )

    resp = personalized_search(
        db_conn,
        "zxqscore backend engineer",
        _ScoringMockEmbedder(query_vec),
        context=ctx,
        limit=10,
        model_name=TEST_MODEL,
        expected_dim=768,
        log_search=True,
    )

    assert resp.search_query_id is not None
    assert [r.job_id for r in resp.results[:2]] == [python_job, java_job]
    assert (
        resp.results[0].component_scores["profile_cos"]
        > resp.results[1].component_scores["profile_cos"]
    )
    assert resp.results[0].component_scores["skill_overlap"] > 0.8
    assert resp.results[0].matched_skills == ["FastAPI", "PostgreSQL", "Python"]

    logged = db_conn.execute(
        text(
            "SELECT raw_query, results, latency_ms "
            "FROM search_queries WHERE id = CAST(:id AS uuid)"
        ),
        {"id": str(resp.search_query_id)},
    ).fetchone()
    assert logged is not None
    assert logged.raw_query == "zxqscore backend engineer"
    assert logged.latency_ms >= 0
    results_json = (
        logged.results if isinstance(logged.results, list) else json.loads(logged.results)
    )
    assert results_json[0]["job_id"] == str(python_job)
    assert "profile_cos" in results_json[0]["stage_scores"]
    assert results_json[0]["final_rank"] == 1


@pytest.mark.integration
def test_debug_search_with_scoring_hints_returns_component_scores(db_conn: Connection) -> None:
    """Verify `GET /search` with `use_scoring=true` and hints exposes component_scores."""
    query_vec = [1.0, 0.0] + [0.0] * 766
    _insert_job_with_embedding(
        db_conn,
        external_id="ps-api-1",
        company_name="ApiScoreCo",
        title="Zxqapi Python Backend Engineer",
        skills=["Python", "PostgreSQL"],
        seniority="mid",
        remote_type="remote",
        vector=query_vec,
    )

    app = create_app()

    def _override_db() -> Generator[Session, None, None]:
        session = Session(bind=db_conn)
        try:
            yield session
        finally:
            session.close()

    app.dependency_overrides[get_db] = _override_db
    app.dependency_overrides[get_embedder] = lambda: _ScoringMockEmbedder(query_vec)

    client = TestClient(app)
    resp = client.get(
        "/search",
        params={
            "q": "zxqapi python backend",
            "use_scoring": "true",
            "skills": ["Python"],
            "remote_type": "remote",
            "seniority": "mid",
        },
    )
    assert resp.status_code == 200
    body = resp.json()
    first = body["results"][0]
    assert first["final_score"] is not None
    assert "skill_overlap" in first["component_scores"]
    assert "Python" in first["matched_skills"]
