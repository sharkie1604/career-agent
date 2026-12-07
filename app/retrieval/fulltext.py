"""Hand-written PostgreSQL full-text search over `jobs.search_tsv`."""

from __future__ import annotations

from sqlalchemy import Connection, text

from app.retrieval.models import (
    HardFilters,
    RetrievedCandidate,
    build_hard_filter_sql,
    row_to_retrieved_candidate,
)


def _has_searchable_tokens(query: str) -> bool:
    """Return True if `query` contains at least one alphanumeric character."""
    return any(ch.isalnum() for ch in query)


def search_fulltext(
    conn: Connection,
    query: str,
    filters: HardFilters | None = None,
    limit: int = 100,
) -> list[RetrievedCandidate]:
    """Run hand-written PostgreSQL full-text search using `websearch_to_tsquery` and `ts_rank_cd`.

    Uses the GIN-indexed `jobs.search_tsv` column (weighted A=title, B=company/skills,
    C=location, D=description) and applies `HardFilters` in SQL. Blank or
    punctuation-only queries return `[]` cleanly without executing a query.
    """
    if limit <= 0 or not _has_searchable_tokens(query):
        return []

    where_sql, params = build_hard_filter_sql(filters, table_alias="j")
    params["query"] = query.strip()
    params["limit"] = limit

    sql = text(
        f"""
        WITH ts_query AS (
            SELECT websearch_to_tsquery('english', :query) AS q
        )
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
            ts_rank_cd(j.search_tsv, ts_query.q) AS raw_score
        FROM jobs j
        CROSS JOIN ts_query
        WHERE {where_sql}
          AND j.search_tsv @@ ts_query.q
        ORDER BY raw_score DESC, j.posted_at DESC NULLS LAST
        LIMIT :limit
        """
    )

    rows = conn.execute(sql, params).fetchall()
    return [
        row_to_retrieved_candidate(row, rank=idx)
        for idx, row in enumerate(rows, start=1)
    ]
