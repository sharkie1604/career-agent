"""Integration tests for incremental batch embedding worker and HNSW index usage."""

from collections.abc import Generator

import pytest
from sqlalchemy import text

from app.db.session import get_engine
from app.ingestion.embed import format_vector_literal, run_embedding_worker

TEST_SOURCE = "test_embed_src"
TEST_MODEL = "BAAI/bge-base-en-v1.5"


class _DeterministicEmbedder:
    """Fast deterministic 768-dim embedder for CI/integration tests without model weights."""

    def __init__(self, dim: int = 768) -> None:
        self.dim = dim
        self.calls: list[list[str]] = []

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        self.calls.append(texts)
        vectors: list[list[float]] = []
        for idx, content in enumerate(texts):
            vec = [0.0] * self.dim
            vec[0] = float((len(content) % 97) + 1)
            vec[1] = float(idx + 1)
            vectors.append(vec)
        return vectors


@pytest.fixture
def isolated_embed_company() -> Generator[int, None, None]:
    """Create a temporary company for `test_embed_src` and clean up all rows afterward."""
    engine = get_engine()
    with engine.begin() as conn:
        row = conn.execute(
            text(
                """
                INSERT INTO companies (source, board_token, name, active)
                VALUES (:source, 'embed-test-co', 'Embed Test Co', TRUE)
                ON CONFLICT (source, board_token) DO UPDATE SET active = TRUE
                RETURNING id
                """
            ),
            {"source": TEST_SOURCE},
        ).fetchone()
        assert row is not None
        company_id = int(row[0])

    try:
        yield company_id
    finally:
        with engine.begin() as conn:
            conn.execute(text("DELETE FROM jobs WHERE source = :source"), {"source": TEST_SOURCE})
            conn.execute(
                text("DELETE FROM companies WHERE source = :source"), {"source": TEST_SOURCE}
            )


def _insert_test_job(
    *,
    company_id: int,
    external_id: str,
    title: str,
    content_hash: str,
    status: str = "active",
) -> str:
    engine = get_engine()
    with engine.begin() as conn:
        row = conn.execute(
            text(
                """
                INSERT INTO jobs (
                    source, external_id, company_id, company_name, title, description_text,
                    location_raw, remote_type, employment_type, seniority, skills,
                    status, content_hash
                )
                VALUES (
                    :source, :external_id, :company_id, 'Embed Test Co', :title,
                    'Build scalable Python and Postgres backend services.',
                    'Bengaluru, India', 'hybrid', 'full_time', 'mid',
                    ARRAY['python', 'postgresql'], :status, :content_hash
                )
                RETURNING id::text
                """
            ),
            {
                "source": TEST_SOURCE,
                "external_id": external_id,
                "company_id": company_id,
                "title": title,
                "status": status,
                "content_hash": content_hash,
            },
        ).fetchone()
        assert row is not None
        return str(row[0])


@pytest.mark.integration
def test_embedding_worker_inserts_skips_and_reembeds_selectively(
    isolated_embed_company: int,
) -> None:
    """Verify initial embed, no-op re-run, and selective re-embed on content_hash change."""
    job_a_id = _insert_test_job(
        company_id=isolated_embed_company,
        external_id="emb-1",
        title="Backend Engineer",
        content_hash="hash-a-v1",
    )
    job_b_id = _insert_test_job(
        company_id=isolated_embed_company,
        external_id="emb-2",
        title="Data Engineer",
        content_hash="hash-b-v1",
    )
    _insert_test_job(
        company_id=isolated_embed_company,
        external_id="emb-expired",
        title="Expired Role",
        content_hash="hash-exp-v1",
        status="expired",
    )

    embedder = _DeterministicEmbedder(dim=768)

    # 1. First pass embeds the 2 active jobs and skips the expired job.
    first_summary = run_embedding_worker(
        embedder=embedder,
        batch_size=10,
        model_name=TEST_MODEL,
        expected_dim=768,
        source=TEST_SOURCE,
    )
    assert first_summary.embedded_count == 2
    assert first_summary.batches_processed == 1

    engine = get_engine()
    with engine.connect() as conn:
        rows = conn.execute(
            text(
                """
                SELECT job_id::text, model, embedded_hash
                FROM job_embeddings
                WHERE job_id IN (CAST(:a AS uuid), CAST(:b AS uuid))
                """
            ),
            {"a": job_a_id, "b": job_b_id},
        ).fetchall()
    by_id = {str(r[0]): (str(r[1]), str(r[2])) for r in rows}
    assert by_id[job_a_id] == (TEST_MODEL, "hash-a-v1")
    assert by_id[job_b_id] == (TEST_MODEL, "hash-b-v1")

    # 2. Re-running with unchanged hashes skips already-embedded jobs.
    second_summary = run_embedding_worker(
        embedder=embedder,
        batch_size=10,
        model_name=TEST_MODEL,
        expected_dim=768,
        source=TEST_SOURCE,
    )
    assert second_summary.embedded_count == 0
    assert second_summary.batches_processed == 0

    # 3. Updating job_a's content_hash triggers selective re-embedding of only job_a.
    with engine.begin() as conn:
        conn.execute(
            text(
                """
                UPDATE jobs
                SET content_hash = 'hash-a-v2', title = 'Senior Backend Engineer'
                WHERE id = CAST(:job_id AS uuid)
                """
            ),
            {"job_id": job_a_id},
        )

    third_summary = run_embedding_worker(
        embedder=embedder,
        batch_size=10,
        model_name=TEST_MODEL,
        expected_dim=768,
        source=TEST_SOURCE,
    )
    assert third_summary.embedded_count == 1
    assert third_summary.batches_processed == 1

    with engine.connect() as conn:
        updated_hash = conn.execute(
            text("SELECT embedded_hash FROM job_embeddings WHERE job_id = CAST(:id AS uuid)"),
            {"id": job_a_id},
        ).scalar_one()
    assert updated_hash == "hash-a-v2"


@pytest.mark.integration
def test_hnsw_index_used_for_cosine_distance_query(isolated_embed_company: int) -> None:
    """Verify `EXPLAIN` confirms Postgres uses `job_embeddings_hnsw` for cosine search."""
    _insert_test_job(
        company_id=isolated_embed_company,
        external_id="hnsw-1",
        title="Search Engineer",
        content_hash="hash-hnsw-1",
    )
    embedder = _DeterministicEmbedder(dim=768)
    run_embedding_worker(
        embedder=embedder,
        batch_size=10,
        model_name=TEST_MODEL,
        expected_dim=768,
        source=TEST_SOURCE,
    )

    query_vec = format_vector_literal([1.0] + [0.0] * 767)
    engine = get_engine()
    with engine.begin() as conn:
        conn.execute(text("SET LOCAL enable_seqscan = off"))
        plan_rows = conn.execute(
            text(
                """
                EXPLAIN (FORMAT TEXT)
                SELECT job_id
                FROM job_embeddings
                ORDER BY embedding <=> CAST(:vec AS vector)
                LIMIT 10
                """
            ),
            {"vec": query_vec},
        ).fetchall()

    plan_text = "\n".join(str(r[0]) for r in plan_rows)
    assert "job_embeddings_hnsw" in plan_text
