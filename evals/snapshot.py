"""Golden query seeder and reproducible frozen job snapshot exporter/restorer."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from uuid import UUID

import structlog
from sqlalchemy import Connection, Engine, text

from app.config import get_settings
from app.db.session import get_engine
from app.ingestion.embed import (
    UPSERT_EMBEDDING_SQL,
    Embedder,
    FastEmbedder,
    format_job_embedding_text,
    format_vector_literal,
    validate_and_normalize_vector,
)
from app.retrieval.fulltext import search_fulltext
from app.retrieval.vector import search_vector
from evals.schemas import FrozenJobRecord, GoldenQuery, SnapshotManifest

logger = structlog.get_logger(__name__)

DEFAULT_GOLDEN_PATH = Path("evals/golden_queries.jsonl")
DEFAULT_SNAPSHOT_PATH = Path("evals/fixtures/frozen_jobs.jsonl")
DEFAULT_MANIFEST_PATH = Path("evals/fixtures/snapshot_manifest.json")

UPSERT_GOLDEN_QUERY_SQL = text(
    """
    INSERT INTO eval_queries (id, query, category, split, profile, filters, notes)
    VALUES (
        :id,
        :query,
        :category,
        :split,
        CAST(:profile_json AS jsonb),
        CAST(:filters_json AS jsonb),
        :notes
    )
    ON CONFLICT (id) DO UPDATE SET
        query    = EXCLUDED.query,
        category = EXCLUDED.category,
        split    = EXCLUDED.split,
        profile  = EXCLUDED.profile,
        filters  = EXCLUDED.filters,
        notes    = EXCLUDED.notes
    """
)

SYNC_EVAL_QUERIES_SEQ_SQL = text(
    """
    SELECT setval(
        pg_get_serial_sequence('eval_queries', 'id'),
        COALESCE((SELECT MAX(id) FROM eval_queries), 1),
        true
    )
    """
)

FETCH_BACKGROUND_IDS_SQL = text(
    """
    SELECT j.id::text
    FROM jobs j
    WHERE j.status = 'active'
    ORDER BY md5(j.id::text || 'careeragent-snapshot-bg')
    LIMIT :bg_limit
    """
)

FETCH_UNEMBEDDED_BY_IDS_SQL = text(
    """
    SELECT
        j.id::text AS id,
        j.title,
        j.company_name,
        j.location_raw,
        j.remote_type,
        j.employment_type,
        j.seniority,
        j.skills,
        j.description_text,
        j.content_hash
    FROM jobs j
    LEFT JOIN job_embeddings je ON je.job_id = j.id AND je.model = :model
    WHERE j.id = ANY(CAST(:job_ids AS uuid[]))
      AND je.job_id IS NULL
    """
)

FETCH_SNAPSHOT_ROWS_SQL = text(
    """
    SELECT
        j.id::text AS id,
        j.source,
        j.external_id,
        j.company_id,
        j.company_name,
        j.title,
        j.description_text,
        j.location_raw,
        j.city,
        j.country,
        j.remote_type,
        j.employment_type,
        j.seniority,
        j.department,
        j.skills,
        j.salary_min,
        j.salary_max,
        j.salary_currency,
        j.apply_url,
        j.posted_at,
        j.content_hash,
        je.model AS embedding_model,
        je.embedding::text AS embedding_text
    FROM jobs j
    JOIN job_embeddings je ON je.job_id = j.id
    WHERE j.id = ANY(CAST(:job_ids AS uuid[]))
      AND je.model = :model
    ORDER BY j.id ASC
    """
)

RESTORE_JOB_SQL = text(
    """
    INSERT INTO jobs (
        id, source, external_id, company_id, company_name, title, description_text,
        location_raw, city, country, remote_type, employment_type, seniority,
        department, skills, salary_min, salary_max, salary_currency, apply_url,
        posted_at, status, content_hash
    )
    VALUES (
        CAST(:id AS uuid), :source, :external_id, :company_id, :company_name, :title,
        :description_text, :location_raw, :city, :country, :remote_type,
        :employment_type, :seniority, :department, :skills, :salary_min, :salary_max,
        :salary_currency, :apply_url, :posted_at, 'active', :content_hash
    )
    ON CONFLICT (id) DO UPDATE SET
        company_id       = EXCLUDED.company_id,
        company_name     = EXCLUDED.company_name,
        title            = EXCLUDED.title,
        description_text = EXCLUDED.description_text,
        location_raw     = EXCLUDED.location_raw,
        city             = EXCLUDED.city,
        country          = EXCLUDED.country,
        remote_type      = EXCLUDED.remote_type,
        employment_type  = EXCLUDED.employment_type,
        seniority        = EXCLUDED.seniority,
        department       = EXCLUDED.department,
        skills           = EXCLUDED.skills,
        salary_min       = EXCLUDED.salary_min,
        salary_max       = EXCLUDED.salary_max,
        salary_currency  = EXCLUDED.salary_currency,
        apply_url        = EXCLUDED.apply_url,
        posted_at        = EXCLUDED.posted_at,
        status           = 'active',
        content_hash     = EXCLUDED.content_hash
    """
)


def load_golden_queries(path: Path = DEFAULT_GOLDEN_PATH) -> list[GoldenQuery]:
    """Load and Pydantic-validate every line from `golden_queries.jsonl`."""
    queries: list[GoldenQuery] = []
    seen_ids: set[int] = set()
    with path.open("r", encoding="utf-8") as handle:
        for line_num, raw_line in enumerate(handle, start=1):
            stripped = raw_line.strip()
            if not stripped:
                continue
            item = GoldenQuery.model_validate_json(stripped)
            if item.id in seen_ids:
                raise ValueError(f"Duplicate GoldenQuery id={item.id} at line {line_num}")
            seen_ids.add(item.id)
            queries.append(item)
    return queries


def seed_golden_queries(
    conn: Connection,
    queries: list[GoldenQuery],
) -> int:
    """Idempotently upsert `GoldenQuery` records into `eval_queries`."""
    if not queries:
        return 0

    params = [
        {
            "id": q.id,
            "query": q.query,
            "category": q.category,
            "split": q.split,
            "profile_json": json.dumps(q.profile) if q.profile is not None else None,
            "filters_json": json.dumps(q.filters) if q.filters is not None else None,
            "notes": q.notes,
        }
        for q in queries
    ]
    conn.execute(UPSERT_GOLDEN_QUERY_SQL, params)
    conn.execute(SYNC_EVAL_QUERIES_SEQ_SQL)
    return len(params)


def _get_git_sha() -> str | None:
    """Return short git commit SHA if inside a git repo, else None."""
    try:
        proc = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            capture_output=True,
            text=True,
            check=True,
            timeout=5,
        )
        sha = proc.stdout.strip()
        return sha or None
    except Exception:
        return None


def _ensure_embeddings_for_ids(
    conn: Connection,
    *,
    job_ids: list[str],
    embedder: Embedder,
    model_name: str,
    expected_dim: int,
    batch_size: int = 64,
) -> int:
    """Compute and upsert embeddings for any snapshot job IDs missing from `job_embeddings`."""
    if not job_ids:
        return 0

    missing_rows = conn.execute(
        FETCH_UNEMBEDDED_BY_IDS_SQL,
        {"job_ids": job_ids, "model": model_name},
    ).fetchall()

    if not missing_rows:
        return 0

    embedded_now = 0
    for start in range(0, len(missing_rows), batch_size):
        chunk = missing_rows[start : start + batch_size]
        texts = [
            format_job_embedding_text(
                title=str(r.title),
                company_name=str(r.company_name),
                location_raw=r.location_raw,
                remote_type=str(r.remote_type),
                employment_type=str(r.employment_type),
                seniority=str(r.seniority),
                skills=r.skills,
                description_text=str(r.description_text),
            )
            for r in chunk
        ]
        vectors = embedder.embed_texts(texts)
        upsert_params = []
        for r, vec in zip(chunk, vectors, strict=True):
            normalized = validate_and_normalize_vector(vec, expected_dim)
            upsert_params.append(
                {
                    "job_id": str(r.id),
                    "model": model_name,
                    "embedded_hash": str(r.content_hash or ""),
                    "embedding": format_vector_literal(normalized),
                }
            )
        conn.execute(UPSERT_EMBEDDING_SQL, upsert_params)
        embedded_now += len(upsert_params)

    return embedded_now


def _collect_candidate_job_ids(
    conn: Connection,
    *,
    queries: list[GoldenQuery],
    embedder: Embedder,
    model_name: str,
    expected_dim: int,
    per_stage_limit: int,
    background_limit: int,
) -> list[str]:
    """Pool top fulltext + vector candidates for all golden queries plus background jobs."""
    unique_query_texts = sorted({q.query.strip() for q in queries if q.query.strip()})
    query_vectors = embedder.embed_texts(unique_query_texts) if unique_query_texts else []
    vec_by_text = dict(zip(unique_query_texts, query_vectors, strict=True))

    pooled_ids: set[str] = set()
    for q_text in unique_query_texts:
        ft_hits = search_fulltext(conn, q_text, limit=per_stage_limit)
        for hit in ft_hits:
            pooled_ids.add(str(hit.job_id))

        vec_hits = search_vector(
            conn,
            vec_by_text[q_text],
            limit=per_stage_limit,
            model_name=model_name,
            expected_dim=expected_dim,
        )
        for hit in vec_hits:
            pooled_ids.add(str(hit.job_id))

    if background_limit > 0:
        bg_rows = conn.execute(
            FETCH_BACKGROUND_IDS_SQL, {"bg_limit": background_limit}
        ).fetchall()
        for row in bg_rows:
            pooled_ids.add(str(row[0]))

    return sorted(pooled_ids)


def create_snapshot(
    *,
    engine: Engine | None = None,
    embedder: Embedder | None = None,
    golden_path: Path = DEFAULT_GOLDEN_PATH,
    snapshot_path: Path = DEFAULT_SNAPSHOT_PATH,
    manifest_path: Path = DEFAULT_MANIFEST_PATH,
    per_stage_limit: int = 30,
    background_limit: int = 300,
    model_name: str | None = None,
    expected_dim: int | None = None,
) -> SnapshotManifest:
    """Seed `eval_queries` and export a reproducible frozen snapshot of candidate + bg jobs."""
    settings = get_settings()
    target_model = model_name or settings.embedding_model
    target_dim = expected_dim or settings.embedding_dim
    target_engine = engine or get_engine()
    target_embedder: Embedder = embedder or FastEmbedder(
        model_name=target_model,
        expected_dim=target_dim,
    )

    queries = load_golden_queries(golden_path)

    with target_engine.begin() as conn:
        seeded_count = seed_golden_queries(conn, queries)
        logger.info("golden_queries_seeded", count=seeded_count)

        pooled_ids = _collect_candidate_job_ids(
            conn,
            queries=queries,
            embedder=target_embedder,
            model_name=target_model,
            expected_dim=target_dim,
            per_stage_limit=per_stage_limit,
            background_limit=background_limit,
        )
        newly_embedded = _ensure_embeddings_for_ids(
            conn,
            job_ids=pooled_ids,
            embedder=target_embedder,
            model_name=target_model,
            expected_dim=target_dim,
        )
        logger.info(
            "snapshot_pool_ready",
            pooled_jobs=len(pooled_ids),
            newly_embedded=newly_embedded,
        )

        rows = (
            conn.execute(
                FETCH_SNAPSHOT_ROWS_SQL,
                {"job_ids": pooled_ids, "model": target_model},
            ).fetchall()
            if pooled_ids
            else []
        )

    snapshot_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.parent.mkdir(parents=True, exist_ok=True)

    exported_count = 0
    with snapshot_path.open("w", encoding="utf-8") as handle:
        for row in rows:
            embedding = [float(x) for x in json.loads(str(row.embedding_text))]
            record = FrozenJobRecord(
                id=UUID(str(row.id)),
                source=str(row.source),
                external_id=str(row.external_id),
                company_id=int(row.company_id) if row.company_id is not None else None,
                company_name=str(row.company_name),
                title=str(row.title),
                description_text=str(row.description_text),
                location_raw=row.location_raw,
                city=row.city,
                country=row.country,
                remote_type=str(row.remote_type),
                employment_type=str(row.employment_type),
                seniority=str(row.seniority),
                department=row.department,
                skills=list(row.skills or []),
                salary_min=int(row.salary_min) if row.salary_min is not None else None,
                salary_max=int(row.salary_max) if row.salary_max is not None else None,
                salary_currency=row.salary_currency,
                apply_url=row.apply_url,
                posted_at=row.posted_at,
                content_hash=row.content_hash,
                embedding_model=str(row.embedding_model),
                embedding=embedding,
            )
            handle.write(record.model_dump_json() + "\n")
            exported_count += 1

    manifest = SnapshotManifest(
        created_at=datetime.now(UTC),
        git_sha=_get_git_sha(),
        job_count=exported_count,
        golden_query_count=len(queries),
        embedding_model=target_model,
        embedding_dim=target_dim,
    )
    manifest_path.write_text(manifest.model_dump_json(indent=2) + "\n", encoding="utf-8")
    logger.info(
        "snapshot_exported",
        job_count=exported_count,
        golden_query_count=len(queries),
        snapshot_path=str(snapshot_path),
    )
    return manifest


def restore_snapshot(
    *,
    engine: Engine | None = None,
    golden_path: Path = DEFAULT_GOLDEN_PATH,
    snapshot_path: Path = DEFAULT_SNAPSHOT_PATH,
    seed_queries: bool = True,
) -> dict[str, int]:
    """Re-hydrate `frozen_jobs.jsonl` (and optionally `golden_queries.jsonl`) into Postgres."""
    target_engine = engine or get_engine()

    records: list[FrozenJobRecord] = []
    with snapshot_path.open("r", encoding="utf-8") as handle:
        for line in handle:
            stripped = line.strip()
            if not stripped:
                continue
            records.append(FrozenJobRecord.model_validate_json(stripped))

    queries_restored = 0
    with target_engine.begin() as conn:
        if seed_queries and golden_path.exists():
            queries = load_golden_queries(golden_path)
            queries_restored = seed_golden_queries(conn, queries)

        existing_company_ids = {
            int(r[0]) for r in conn.execute(text("SELECT id FROM companies")).fetchall()
        }

        if records:
            job_params: list[dict[str, Any]] = []
            emb_params: list[dict[str, Any]] = []
            for rec in records:
                company_id = rec.company_id if rec.company_id in existing_company_ids else None
                job_params.append(
                    {
                        "id": str(rec.id),
                        "source": rec.source,
                        "external_id": rec.external_id,
                        "company_id": company_id,
                        "company_name": rec.company_name,
                        "title": rec.title,
                        "description_text": rec.description_text,
                        "location_raw": rec.location_raw,
                        "city": rec.city,
                        "country": rec.country,
                        "remote_type": rec.remote_type,
                        "employment_type": rec.employment_type,
                        "seniority": rec.seniority,
                        "department": rec.department,
                        "skills": rec.skills,
                        "salary_min": rec.salary_min,
                        "salary_max": rec.salary_max,
                        "salary_currency": rec.salary_currency,
                        "apply_url": rec.apply_url,
                        "posted_at": rec.posted_at,
                        "content_hash": rec.content_hash,
                    }
                )
                emb_params.append(
                    {
                        "job_id": str(rec.id),
                        "model": rec.embedding_model,
                        "embedded_hash": rec.content_hash or "",
                        "embedding": format_vector_literal(rec.embedding),
                    }
                )

            conn.execute(RESTORE_JOB_SQL, job_params)
            conn.execute(UPSERT_EMBEDDING_SQL, emb_params)

    logger.info(
        "snapshot_restored",
        jobs_restored=len(records),
        queries_restored=queries_restored,
    )
    return {"jobs_restored": len(records), "queries_restored": queries_restored}


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint for creating or restoring the frozen evaluation snapshot."""
    parser = argparse.ArgumentParser(
        description="Seed golden eval queries and export/restore frozen job snapshot."
    )
    parser.add_argument(
        "--restore",
        action="store_true",
        help="Restore frozen_jobs.jsonl and golden_queries.jsonl into Postgres.",
    )
    parser.add_argument(
        "--per-stage-limit",
        type=int,
        default=30,
        help="Candidates per stage (fulltext/vector) per golden query (default: 30).",
    )
    parser.add_argument(
        "--background-limit",
        type=int,
        default=300,
        help="Random background active jobs to include as distractors (default: 300).",
    )
    args = parser.parse_args(argv)

    if args.restore:
        restore_snapshot()
    else:
        create_snapshot(
            per_stage_limit=args.per_stage_limit,
            background_limit=args.background_limit,
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
