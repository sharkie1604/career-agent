"""Reciprocal Rank Fusion (RRF), hybrid search orchestration, and soft-filter fallback."""

from __future__ import annotations

import time
from dataclasses import dataclass
from datetime import UTC, datetime
from uuid import UUID

from pydantic import BaseModel, Field
from sqlalchemy import Connection

from app.ingestion.embed import Embedder
from app.retrieval.fulltext import search_fulltext
from app.retrieval.models import HardFilters, RetrievedCandidate
from app.retrieval.vector import search_vector

# Deterministic relaxation order from softest to strongest strict constraint (Spec 7.2).
RELAXATION_ORDER: tuple[str, ...] = (
    "posted_within_days",
    "strict_seniority",
    "strict_employment_type",
    "strict_remote_type",
)


class FusedCandidate(BaseModel):
    """Job candidate produced by Stage 2 Reciprocal Rank Fusion."""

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
    ft_rank: int | None = None
    ft_score: float | None = None
    vec_rank: int | None = None
    vec_score: float | None = None
    rrf_score: float
    rrf_norm: float
    final_rank: int = Field(..., ge=1)


class HybridSearchResponse(BaseModel):
    """Structured response from `hybrid_search` with diagnostics and timings."""

    results: list[FusedCandidate]
    relaxed_filters: list[str] = Field(default_factory=list)
    stage_timings_ms: dict[str, float]
    candidate_counts: dict[str, int]


@dataclass(slots=True)
class _FusionAccumulator:
    """Mutable per-job accumulator used during Reciprocal Rank Fusion."""

    candidate: RetrievedCandidate
    rrf_score: float = 0.0
    ft_rank: int | None = None
    ft_score: float | None = None
    vec_rank: int | None = None
    vec_score: float | None = None
    best_rank: int = 0


def _timestamp_desc_key(dt: datetime | None) -> tuple[int, float]:
    """Return a deterministic sort key placing newer timestamps first and None last."""
    if dt is None:
        return (1, 0.0)
    aware = dt if dt.tzinfo is not None else dt.replace(tzinfo=UTC)
    return (0, -aware.timestamp())


def reciprocal_rank_fusion(
    ranked_lists: dict[str, list[RetrievedCandidate]],
    k: int = 60,
    weights: dict[str, float] | None = None,
) -> list[FusedCandidate]:
    """Fuse multiple 1-indexed ranked candidate lists using Reciprocal Rank Fusion (RRF).

    Computes ``rrf_score(d) = sum_s w_s / (k + rank_{s, d})`` across all retrieval
    sources containing document ``d``.

    ``rrf_norm`` is normalized into ``[0.0, 1.0]`` by dividing ``rrf_score`` by the
    theoretical maximum RRF score across all non-empty active sources
    (``sum_s w_s / (k + 1)``). Using the theoretical maximum rather than the top
    candidate's raw score preserves the score gap between dual-source consensus
    matches and single-source matches for downstream Stage 3 scoring.

    Ties are broken deterministically by:
    1. Best (lowest) individual stage rank ascending.
    2. ``posted_at`` descending (``None`` last).
    3. ``str(job_id)`` ascending.
    """
    if k < 0:
        raise ValueError("RRF constant k must be non-negative")

    active_sources = {name: items for name, items in ranked_lists.items() if items}
    if not active_sources:
        return []

    source_weights: dict[str, float] = {}
    for source_name in active_sources:
        weight = 1.0 if weights is None else float(weights.get(source_name, 1.0))
        if weight < 0.0:
            raise ValueError(f"RRF weight for source {source_name!r} must be non-negative")
        source_weights[source_name] = weight

    max_possible_rrf = sum(w / (k + 1) for w in source_weights.values())

    by_job: dict[UUID, _FusionAccumulator] = {}

    for source_name, candidates in active_sources.items():
        weight = source_weights[source_name]
        seen_in_source: set[UUID] = set()

        for candidate in candidates:
            if candidate.job_id in seen_in_source:
                continue
            seen_in_source.add(candidate.job_id)

            entry = by_job.get(candidate.job_id)
            if entry is None:
                entry = _FusionAccumulator(candidate=candidate, best_rank=candidate.rank)
                by_job[candidate.job_id] = entry

            entry.rrf_score += weight / (k + candidate.rank)
            entry.best_rank = min(entry.best_rank, candidate.rank)

            if source_name == "fulltext":
                entry.ft_rank = candidate.rank
                entry.ft_score = candidate.raw_score
            elif source_name == "vector":
                entry.vec_rank = candidate.rank
                entry.vec_score = candidate.raw_score

    sorted_entries = sorted(
        by_job.values(),
        key=lambda item: (
            -item.rrf_score,
            item.best_rank,
            _timestamp_desc_key(item.candidate.posted_at),
            str(item.candidate.job_id),
        ),
    )

    fused: list[FusedCandidate] = []
    for final_rank, item in enumerate(sorted_entries, start=1):
        cand = item.candidate
        rrf_score = item.rrf_score
        rrf_norm = min(1.0, rrf_score / max_possible_rrf) if max_possible_rrf > 0.0 else 0.0

        fused.append(
            FusedCandidate(
                job_id=cand.job_id,
                source=cand.source,
                external_id=cand.external_id,
                company_id=cand.company_id,
                company_name=cand.company_name,
                title=cand.title,
                description_text=cand.description_text,
                location_raw=cand.location_raw,
                city=cand.city,
                country=cand.country,
                remote_type=cand.remote_type,
                employment_type=cand.employment_type,
                seniority=cand.seniority,
                skills=cand.skills,
                salary_min=cand.salary_min,
                salary_max=cand.salary_max,
                salary_currency=cand.salary_currency,
                apply_url=cand.apply_url,
                posted_at=cand.posted_at,
                first_seen_at=cand.first_seen_at,
                ft_rank=item.ft_rank,
                ft_score=item.ft_score,
                vec_rank=item.vec_rank,
                vec_score=item.vec_score,
                rrf_score=rrf_score,
                rrf_norm=rrf_norm,
                final_rank=final_rank,
            )
        )

    return fused


def _execute_retrieval_pass(
    conn: Connection,
    *,
    query: str,
    query_vec: list[float] | None,
    filters: HardFilters,
    stage_limit: int,
    rrf_k: int,
    model_name: str | None,
    expected_dim: int | None,
    ef_search: int | None,
) -> tuple[
    list[RetrievedCandidate],
    list[RetrievedCandidate],
    list[FusedCandidate],
    dict[str, float],
]:
    """Run Stage 1 (FTS + Vector) and Stage 2 (RRF) for a single filter state."""
    t_ft0 = time.perf_counter()
    ft_results = search_fulltext(conn, query, filters=filters, limit=stage_limit)
    ft_ms = (time.perf_counter() - t_ft0) * 1000.0

    t_vec0 = time.perf_counter()
    vec_results = (
        search_vector(
            conn,
            query_vec,
            filters=filters,
            limit=stage_limit,
            model_name=model_name,
            expected_dim=expected_dim,
            ef_search=ef_search,
        )
        if query_vec is not None
        else []
    )
    vec_ms = (time.perf_counter() - t_vec0) * 1000.0

    t_fuse0 = time.perf_counter()
    fused = reciprocal_rank_fusion(
        {"fulltext": ft_results, "vector": vec_results},
        k=rrf_k,
    )
    fusion_ms = (time.perf_counter() - t_fuse0) * 1000.0

    return (
        ft_results,
        vec_results,
        fused,
        {"fulltext_ms": ft_ms, "vector_ms": vec_ms, "fusion_ms": fusion_ms},
    )


def hybrid_search(
    conn: Connection,
    query: str,
    embedder: Embedder,
    filters: HardFilters | None = None,
    *,
    limit: int = 100,
    stage_limit: int = 100,
    rrf_k: int = 60,
    model_name: str | None = None,
    expected_dim: int | None = None,
    ef_search: int | None = 64,
    min_results_before_relax: int = 5,
) -> HybridSearchResponse:
    """Execute hybrid retrieval (FTS + Vector + RRF) with automatic `< 5` soft-filter fallback.

    If initial retrieval returns fewer than `min_results_before_relax` (5) unique
    fused candidates, strict filters are relaxed one at a time in deterministic
    priority order:
        1. `posted_within_days`
        2. `strict_seniority`
        3. `strict_employment_type`
        4. `strict_remote_type`

    Explicit user exclusions (`exclude_companies`, `exclude_keywords`,
    `dismissed_job_ids`, and `status = 'active'`) are never relaxed.
    """
    if limit <= 0:
        return HybridSearchResponse(
            results=[],
            relaxed_filters=[],
            stage_timings_ms={
                "fulltext_ms": 0.0,
                "vector_ms": 0.0,
                "fusion_ms": 0.0,
                "total_ms": 0.0,
            },
            candidate_counts={"fulltext": 0, "vector": 0, "fused": 0, "returned": 0},
        )

    t_total0 = time.perf_counter()
    active_filters = (filters or HardFilters()).model_copy(deep=True)
    cleaned_query = query.strip()

    # Compute the query vector once so any fallback relaxation passes avoid
    # re-running ONNX embedding inference.
    embed_ms = 0.0
    query_vec: list[float] | None = None
    if cleaned_query:
        t_emb0 = time.perf_counter()
        vectors = embedder.embed_texts([cleaned_query])
        embed_ms = (time.perf_counter() - t_emb0) * 1000.0
        if len(vectors) != 1:
            raise ValueError(f"Expected 1 query embedding, got {len(vectors)}")
        query_vec = vectors[0]

    total_ft_ms = 0.0
    total_vec_ms = embed_ms
    total_fusion_ms = 0.0
    relaxed_filters: list[str] = []

    ft_results, vec_results, fused, pass_timings = _execute_retrieval_pass(
        conn,
        query=cleaned_query,
        query_vec=query_vec,
        filters=active_filters,
        stage_limit=stage_limit,
        rrf_k=rrf_k,
        model_name=model_name,
        expected_dim=expected_dim,
        ef_search=ef_search,
    )
    total_ft_ms += pass_timings["fulltext_ms"]
    total_vec_ms += pass_timings["vector_ms"]
    total_fusion_ms += pass_timings["fusion_ms"]

    if cleaned_query and len(fused) < min_results_before_relax:
        for filter_name in RELAXATION_ORDER:
            if getattr(active_filters, filter_name) is None:
                continue
            # Preserve explicit strict_remote_type whenever at least 1 strict match exists so
            # onsite/unknown jobs never dilute an explicit remote-only / onsite-only request.
            if filter_name == "strict_remote_type" and len(fused) >= 1:
                continue
            setattr(active_filters, filter_name, None)
            relaxed_filters.append(filter_name)

            ft_results, vec_results, fused, pass_timings = _execute_retrieval_pass(
                conn,
                query=cleaned_query,
                query_vec=query_vec,
                filters=active_filters,
                stage_limit=stage_limit,
                rrf_k=rrf_k,
                model_name=model_name,
                expected_dim=expected_dim,
                ef_search=ef_search,
            )
            total_ft_ms += pass_timings["fulltext_ms"]
            total_vec_ms += pass_timings["vector_ms"]
            total_fusion_ms += pass_timings["fusion_ms"]

            if len(fused) >= min_results_before_relax:
                break

    returned = fused[:limit]
    total_ms = (time.perf_counter() - t_total0) * 1000.0

    return HybridSearchResponse(
        results=returned,
        relaxed_filters=relaxed_filters,
        stage_timings_ms={
            "fulltext_ms": round(total_ft_ms, 3),
            "vector_ms": round(total_vec_ms, 3),
            "fusion_ms": round(total_fusion_ms, 3),
            "total_ms": round(total_ms, 3),
        },
        candidate_counts={
            "fulltext": len(ft_results),
            "vector": len(vec_results),
            "fused": len(fused),
            "returned": len(returned),
        },
    )
