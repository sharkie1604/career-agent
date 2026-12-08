"""Integration tests for eval schema constraints and snapshot export/restore round-trip."""

import json
from collections.abc import Generator
from datetime import UTC, datetime
from pathlib import Path
from uuid import UUID, uuid4

import pytest
from sqlalchemy import Connection, text
from sqlalchemy.exc import IntegrityError

from app.db.session import get_engine
from app.ingestion.embed import format_vector_literal
from evals.schemas import FrozenJobRecord
from evals.snapshot import DEFAULT_GOLDEN_PATH, create_snapshot, restore_snapshot

TEST_MODEL = "test-snapshot-model-v1"


class _DeterministicSnapshotEmbedder:
    """Fast 768-dim embedder double for snapshot integration testing."""

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        vectors: list[list[float]] = []
        for idx, item in enumerate(texts):
            vec = [0.0] * 768
            vec[0] = 1.0
            vec[1] = float((len(item) % 31) + idx + 1) * 0.01
            vectors.append(vec)
        return vectors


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


@pytest.mark.integration
def test_eval_tables_and_check_constraints_exist(db_conn: Connection) -> None:
    """Verify search_queries, eval_queries, eval_relevance, and eval_runs constraints."""
    tables = {
        str(r[0])
        for r in db_conn.execute(
            text("SELECT tablename FROM pg_tables WHERE schemaname = 'public'")
        ).fetchall()
    }
    assert {"search_queries", "eval_queries", "eval_relevance", "eval_runs"} <= tables

    # Invalid split on eval_queries must fail CHECK constraint.
    with pytest.raises(IntegrityError):
        with db_conn.begin_nested():
            db_conn.execute(
                text(
                    """
                    INSERT INTO eval_queries (query, category, split)
                    VALUES ('python engineer', 'title_based', 'validation')
                    """
                )
            )

    # Insert valid eval_query + job + test invalid grade on eval_relevance.
    q_id = db_conn.execute(
        text(
            """
            INSERT INTO eval_queries (query, category, split)
            VALUES ('python engineer', 'title_based', 'dev')
            RETURNING id
            """
        )
    ).scalar_one()

    job_id = db_conn.execute(
        text(
            """
            INSERT INTO jobs (
                source, external_id, company_name, title, description_text
            )
            VALUES ('test_eval_src', 'eval-chk-1', 'EvalCo', 'Python Eng', 'Build APIs')
            RETURNING id
            """
        )
    ).scalar_one()

    with pytest.raises(IntegrityError):
        with db_conn.begin_nested():
            db_conn.execute(
                text(
                    """
                    INSERT INTO eval_relevance (query_id, job_id, grade, labeler)
                    VALUES (:qid, :jid, 4, 'human')
                    """
                ),
                {"qid": q_id, "jid": job_id},
            )


@pytest.mark.integration
def test_snapshot_export_and_restore_roundtrip(tmp_path: Path) -> None:
    """Verify snapshot export + `--restore` round-trip preserves fields, TSV, and vectors."""
    engine = get_engine()
    test_source = "test_snap_src"
    job_uuid = uuid4()
    golden_subset = tmp_path / "golden_subset.jsonl"
    golden_subset.write_text(
        json.dumps(
            {
                "id": 999999,
                "query": "Zxqsnap Python Backend",
                "category": "title_based",
                "split": "dev",
                "profile": None,
                "filters": None,
                "notes": "Snapshot roundtrip test",
            }
        )
        + "\n",
        encoding="utf-8",
    )
    snapshot_path = tmp_path / "frozen_jobs.jsonl"
    manifest_path = tmp_path / "snapshot_manifest.json"

    try:
        with engine.begin() as conn:
            conn.execute(
                text(
                    """
                    INSERT INTO jobs (
                        id, source, external_id, company_name, title, description_text,
                        location_raw, city, country, remote_type, employment_type, seniority,
                        skills, apply_url, posted_at, status, content_hash
                    )
                    VALUES (
                        CAST(:id AS uuid), :source, 'snap-ext-1', 'SnapTestCo',
                        'Zxqsnap Python Backend Engineer',
                        'Build distributed Postgres systems.',
                        'Bengaluru, India', 'Bengaluru', 'India', 'hybrid', 'full_time', 'mid',
                        ARRAY['python', 'postgresql'], 'https://example.com/snap',
                        :posted_at, 'active', 'snap-hash-1'
                    )
                    """
                ),
                {
                    "id": str(job_uuid),
                    "source": test_source,
                    "posted_at": datetime(2026, 12, 1, tzinfo=UTC),
                },
            )

        manifest = create_snapshot(
            engine=engine,
            embedder=_DeterministicSnapshotEmbedder(),
            golden_path=golden_subset,
            snapshot_path=snapshot_path,
            manifest_path=manifest_path,
            per_stage_limit=10,
            background_limit=0,
            model_name=TEST_MODEL,
            expected_dim=768,
        )
        assert manifest.job_count >= 1
        assert manifest.golden_query_count == 1
        assert snapshot_path.exists()
        assert manifest_path.exists()

        records = [
            FrozenJobRecord.model_validate_json(line)
            for line in snapshot_path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        target_rec = next(r for r in records if r.id == job_uuid)
        assert target_rec.title == "Zxqsnap Python Backend Engineer"
        assert len(target_rec.embedding) == 768

        # Delete the job (cascading job_embeddings) and restore from frozen snapshot.
        with engine.begin() as conn:
            conn.execute(
                text("DELETE FROM jobs WHERE id = CAST(:id AS uuid)"),
                {"id": str(job_uuid)},
            )
            assert (
                conn.execute(
                    text("SELECT count(*) FROM job_embeddings WHERE job_id = CAST(:id AS uuid)"),
                    {"id": str(job_uuid)},
                ).scalar_one()
                == 0
            )

        restored = restore_snapshot(
            engine=engine,
            golden_path=golden_subset,
            snapshot_path=snapshot_path,
            seed_queries=True,
        )
        assert restored["jobs_restored"] >= 1
        assert restored["queries_restored"] == 1

        with engine.connect() as conn:
            row = conn.execute(
                text(
                    """
                    SELECT j.title, j.search_tsv IS NOT NULL AS has_tsv,
                           je.model, je.embedding::text AS vec_text
                    FROM jobs j
                    JOIN job_embeddings je ON je.job_id = j.id
                    WHERE j.id = CAST(:id AS uuid)
                    """
                ),
                {"id": str(job_uuid)},
            ).fetchone()
            assert row is not None
            assert row.title == "Zxqsnap Python Backend Engineer"
            assert row.has_tsv is True
            assert row.model == TEST_MODEL
            restored_vec = json.loads(str(row.vec_text))
            assert len(restored_vec) == 768
            assert format_vector_literal(restored_vec).startswith("[")
    finally:
        with engine.begin() as conn:
            conn.execute(text("DELETE FROM jobs WHERE source = :source"), {"source": test_source})
            conn.execute(text("DELETE FROM eval_queries WHERE id = 999999"))
            # Re-sync sequence after deleting synthetic test query id=999999.
            conn.execute(
                text(
                    """
                    SELECT setval(
                        pg_get_serial_sequence('eval_queries', 'id'),
                        COALESCE((SELECT MAX(id) FROM eval_queries), 1),
                        true
                    )
                    """
                )
            )
        # Ensure live eval_queries stays aligned with golden_queries.jsonl
        assert DEFAULT_GOLDEN_PATH.exists()
        assert UUID(str(job_uuid)) == job_uuid
        assert format_vector_literal([0.0]) == "[0.0]"
