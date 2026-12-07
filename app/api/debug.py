"""Temporary non-production debug endpoints for inspecting hybrid retrieval."""

from __future__ import annotations

from typing import Annotated, Literal
from uuid import UUID

from fastapi import APIRouter, Depends, Query, Request
from pydantic import BaseModel
from sqlalchemy.orm import Session

from app.db.session import get_db
from app.ingestion.embed import Embedder, FastEmbedder
from app.retrieval.fusion import hybrid_search
from app.retrieval.models import HardFilters

router = APIRouter(tags=["debug"])


class DebugSearchCandidate(BaseModel):
    """Per-candidate debug payload exposing stage ranks, RRF scores, and metadata."""

    job_id: UUID
    title: str
    company_name: str
    remote_type: str
    seniority: str
    location_raw: str | None = None
    ft_rank: int | None = None
    ft_score: float | None = None
    vec_rank: int | None = None
    vec_score: float | None = None
    rrf_score: float
    rrf_norm: float
    final_rank: int
    apply_url: str


class DebugSearchResponse(BaseModel):
    """Structured debug response returned by `GET /search`."""

    query: str
    relaxed_filters: list[str]
    stage_timings_ms: dict[str, float]
    candidate_counts: dict[str, int]
    results: list[DebugSearchCandidate]


def get_embedder(request: Request) -> Embedder:
    """Return the app-cached `Embedder` instance, initializing it once on first use."""
    embedder: Embedder | None = getattr(request.app.state, "embedder", None)
    if embedder is None:
        embedder = FastEmbedder()
        request.app.state.embedder = embedder
    return embedder


@router.get("/search", response_model=DebugSearchResponse)
def debug_search(
    q: str = Query(..., description="Natural-language or keyword search query."),
    limit: int = Query(default=10, ge=1, le=50),
    strict_remote_type: Literal["remote", "hybrid", "onsite"] | None = Query(default=None),
    strict_employment_type: Literal["full_time", "internship", "contract", "part_time"] | None = (
        Query(default=None)
    ),
    strict_seniority: Literal["intern", "junior", "mid", "senior", "lead"] | None = Query(
        default=None
    ),
    posted_within_days: int | None = Query(default=None, ge=1),
    exclude_companies: Annotated[list[str] | None, Query()] = None,
    exclude_keywords: Annotated[list[str] | None, Query()] = None,
    rrf_k: int = Query(default=60, ge=0),
    db: Session = Depends(get_db),  # noqa: B008
    embedder: Embedder = Depends(get_embedder),  # noqa: B008
) -> DebugSearchResponse:
    """Execute hybrid retrieval (FTS + Vector + RRF) and return per-stage diagnostics."""
    filters = HardFilters(
        exclude_companies=exclude_companies or [],
        exclude_keywords=exclude_keywords or [],
        posted_within_days=posted_within_days,
        strict_remote_type=strict_remote_type,
        strict_employment_type=strict_employment_type,
        strict_seniority=strict_seniority,
    )

    conn = db.connection()
    response = hybrid_search(
        conn,
        q,
        embedder,
        filters=filters,
        limit=limit,
        rrf_k=rrf_k,
    )

    return DebugSearchResponse(
        query=q,
        relaxed_filters=response.relaxed_filters,
        stage_timings_ms=response.stage_timings_ms,
        candidate_counts=response.candidate_counts,
        results=[
            DebugSearchCandidate(
                job_id=c.job_id,
                title=c.title,
                company_name=c.company_name,
                remote_type=c.remote_type,
                seniority=c.seniority,
                location_raw=c.location_raw,
                ft_rank=c.ft_rank,
                ft_score=c.ft_score,
                vec_rank=c.vec_rank,
                vec_score=c.vec_score,
                rrf_score=c.rrf_score,
                rrf_norm=c.rrf_norm,
                final_rank=c.final_rank,
                apply_url=c.apply_url,
            )
            for c in response.results
        ],
    )
