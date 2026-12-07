"""Hand-written PostgreSQL pgvector cosine similarity search over `job_embeddings`."""

from __future__ import annotations

from collections.abc import Sequence

from sqlalchemy import Connection, text

from app.config import get_settings
from app.ingestion.embed import Embedder, format_vector_literal
from app.retrieval.models import (
    HardFilters,
    RetrievedCandidate,
    build_hard_filter_sql,
    row_to_retrieved_candidate,
)


def search_vector(
    conn: Connection,
    query_vec: Sequence[float],
    filters: HardFilters | None = None,
    limit: int = 100,
    *,
    model_name: str | None = None,
    expected_dim: int | None = None,
    ef_search: int | None = 64,
) -> list[RetrievedCandidate]:
    """Run hand-written pgvector HNSW cosine distance search (`<=>`).

    Validates `query_vec` dimensionality against `Settings.embedding_dim` before
    querying, optionally sets transaction-local `hnsw.ef_search` for higher
    recall under SQL post-filtering, and computes `raw_score = max(0.0, 1.0 - distance)`.
    """
    settings = get_settings()
    target_dim = expected_dim if expected_dim is not None else settings.embedding_dim
    target_model = model_name or settings.embedding_model

    if len(query_vec) != target_dim:
        raise ValueError(
            f"Query vector dimension mismatch: expected {target_dim}, got {len(query_vec)}"
        )

    if limit <= 0:
        return []

    if ef_search is not None:
        if ef_search <= 0:
            raise ValueError("ef_search must be positive")
        # Tune HNSW beam width locally for this transaction to improve recall
        # when HardFilters or status='active' selectively prune graph candidates.
        conn.execute(
            text("SELECT set_config('hnsw.ef_search', :ef_search, true)"),
            {"ef_search": str(ef_search)},
        )

    where_sql, params = build_hard_filter_sql(filters, table_alias="j")
    params["query_vec"] = format_vector_literal(query_vec)
    params["model"] = target_model
    params["limit"] = limit

    sql = text(
        f"""
        SELECT
            j.id AS job_id,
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
            j.skills,
            j.salary_min,
            j.salary_max,
            j.salary_currency,
            j.apply_url,
            j.posted_at,
            j.first_seen_at,
            GREATEST(0.0, 1.0 - (je.embedding <=> CAST(:query_vec AS vector))) AS raw_score
        FROM job_embeddings je
        JOIN jobs j ON j.id = je.job_id
        WHERE {where_sql}
          AND je.model = :model
        ORDER BY je.embedding <=> CAST(:query_vec AS vector) ASC
        LIMIT :limit
        """
    )

    rows = conn.execute(sql, params).fetchall()
    return [
        row_to_retrieved_candidate(row, rank=idx)
        for idx, row in enumerate(rows, start=1)
    ]


def search_vector_by_text(
    conn: Connection,
    query_text: str,
    embedder: Embedder,
    filters: HardFilters | None = None,
    limit: int = 100,
    *,
    model_name: str | None = None,
    expected_dim: int | None = None,
    ef_search: int | None = 64,
) -> list[RetrievedCandidate]:
    """Embed `query_text` via `Embedder` and execute `search_vector`."""
    cleaned = query_text.strip()
    if not cleaned or limit <= 0:
        return []

    vectors = embedder.embed_texts([cleaned])
    if len(vectors) != 1:
        raise ValueError(f"Expected 1 query embedding, got {len(vectors)}")

    return search_vector(
        conn,
        vectors[0],
        filters=filters,
        limit=limit,
        model_name=model_name,
        expected_dim=expected_dim,
        ef_search=ef_search,
    )
