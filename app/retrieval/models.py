"""Shared retrieval filter schemas, candidate models, and parameterized SQL filter builder."""

from __future__ import annotations

from datetime import datetime
from typing import Any, Literal
from uuid import UUID

from pydantic import BaseModel, Field


class HardFilters(BaseModel):
    """Hard exclusion and optional strict override filters for SQL retrieval.

    By default (Spec Section 7.2), messy fields like location, remote_type, and
    seniority are handled via soft boosts in Stage 3 rather than hard SQL WHERE
    filters, unless explicitly requested via `strict_*` overrides.
    """

    exclude_companies: list[str] = Field(default_factory=list)
    exclude_keywords: list[str] = Field(default_factory=list)
    dismissed_job_ids: list[UUID] = Field(default_factory=list)
    posted_within_days: int | None = Field(default=None, ge=1)
    strict_remote_type: Literal["remote", "hybrid", "onsite"] | None = None
    strict_employment_type: Literal["full_time", "internship", "contract", "part_time"] | None = (
        None
    )
    strict_seniority: Literal["intern", "junior", "mid", "senior", "lead"] | None = None


class RetrievedCandidate(BaseModel):
    """Single job candidate returned by full-text or vector retrieval."""

    job_id: UUID
    source: str
    external_id: str
    company_id: int | None = None
    company_name: str
    title: str
    description_text: str
    location_raw: str | None = None
    city: str | None = None
    country: str | None = None
    remote_type: str
    employment_type: str
    seniority: str
    skills: list[str] = Field(default_factory=list)
    salary_min: int | None = None
    salary_max: int | None = None
    salary_currency: str | None = None
    apply_url: str
    posted_at: datetime | None = None
    first_seen_at: datetime
    raw_score: float
    rank: int = Field(..., ge=1)


def _escape_like_pattern(value: str) -> str:
    """Escape SQL LIKE/ILIKE wildcards so user keywords match literally."""
    return value.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")


def build_hard_filter_sql(
    filters: HardFilters | None = None,
    *,
    table_alias: str = "j",
) -> tuple[str, dict[str, Any]]:
    """Build a parameterized SQL WHERE predicate and bind parameters for `jobs`.

    Always enforces `{table_alias}.status = 'active'`. All user-supplied values
    are passed exclusively via bind parameters to prevent SQL injection.
    """
    clauses: list[str] = [f"{table_alias}.status = 'active'"]
    params: dict[str, Any] = {}

    if filters is None:
        return " AND ".join(clauses), params

    companies = [c.strip().lower() for c in filters.exclude_companies if c and c.strip()]
    if companies:
        clauses.append(f"LOWER({table_alias}.company_name) != ALL(:exclude_companies)")
        params["exclude_companies"] = companies

    keywords = [k.strip() for k in filters.exclude_keywords if k and k.strip()]
    for idx, kw in enumerate(keywords):
        param_name = f"excl_kw_{idx}"
        clauses.append(
            f"({table_alias}.title NOT ILIKE :{param_name} ESCAPE '\\' "
            f"AND {table_alias}.description_text NOT ILIKE :{param_name} ESCAPE '\\')"
        )
        params[param_name] = f"%{_escape_like_pattern(kw)}%"

    if filters.dismissed_job_ids:
        clauses.append(f"{table_alias}.id != ALL(CAST(:dismissed_job_ids AS uuid[]))")
        params["dismissed_job_ids"] = [str(job_id) for job_id in filters.dismissed_job_ids]

    if filters.posted_within_days is not None:
        clauses.append(
            f"COALESCE({table_alias}.posted_at, {table_alias}.first_seen_at) "
            ">= now() - make_interval(days => :posted_within_days)"
        )
        params["posted_within_days"] = filters.posted_within_days

    if filters.strict_remote_type is not None:
        clauses.append(f"{table_alias}.remote_type = :strict_remote_type")
        params["strict_remote_type"] = filters.strict_remote_type

    if filters.strict_employment_type is not None:
        clauses.append(f"{table_alias}.employment_type = :strict_employment_type")
        params["strict_employment_type"] = filters.strict_employment_type

    if filters.strict_seniority is not None:
        clauses.append(f"{table_alias}.seniority = :strict_seniority")
        params["strict_seniority"] = filters.strict_seniority

    return " AND ".join(clauses), params


def row_to_retrieved_candidate(row: Any, *, rank: int) -> RetrievedCandidate:
    """Map a SQLAlchemy result row onto `RetrievedCandidate`."""
    return RetrievedCandidate(
        job_id=UUID(str(row.job_id)),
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
        skills=list(row.skills or []),
        salary_min=int(row.salary_min) if row.salary_min is not None else None,
        salary_max=int(row.salary_max) if row.salary_max is not None else None,
        salary_currency=row.salary_currency,
        apply_url=str(row.apply_url or ""),
        posted_at=row.posted_at,
        first_seen_at=row.first_seen_at,
        raw_score=float(row.raw_score),
        rank=rank,
    )
