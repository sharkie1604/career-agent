"""Stage 3 deterministic feature scoring, Stage 5 diversity/dedupe, and search logging."""

from __future__ import annotations

import json
import math
import re
import time
from collections import defaultdict
from collections.abc import Sequence
from datetime import UTC, datetime
from uuid import UUID

from pydantic import BaseModel, Field
from sqlalchemy import Connection, text

from app.config import get_settings
from app.ingestion.embed import Embedder
from app.ingestion.enrich import parse_location
from app.retrieval.fusion import FusedCandidate, hybrid_search
from app.retrieval.models import HardFilters

SENIORITY_ORDER: dict[str, int] = {
    "intern": 0,
    "junior": 1,
    "mid": 2,
    "senior": 3,
    "lead": 4,
}

_DELHI_NCR_CITIES: frozenset[str] = frozenset({"Delhi NCR", "Gurugram", "Noida"})

_SKILL_ALIASES: dict[str, str] = {
    "postgres": "postgresql",
    "postgresql": "postgresql",
    "k8s": "kubernetes",
    "kubernetes": "kubernetes",
    "golang": "go",
    "go": "go",
    "nodejs": "node.js",
    "node": "node.js",
    "node.js": "node.js",
    "nextjs": "next.js",
    "next.js": "next.js",
    "reactjs": "react",
    "react.js": "react",
    "react": "react",
    "vuejs": "vue.js",
    "vue.js": "vue.js",
    "sklearn": "scikit-learn",
    "scikit-learn": "scikit-learn",
    "llm": "llms",
    "llms": "llms",
}

_CORP_SUFFIX_RE = re.compile(
    r"\b(?:inc|llc|ltd|limited|corp|corporation|co|technologies|technology|pvt|gmbh|plc)\b",
    re.IGNORECASE,
)
_TITLE_PARENS_RE = re.compile(r"\([^)]*\)|\[[^\]]*\]")
_NON_ALNUM_RE = re.compile(r"[^a-z0-9]+")
_SENIOR_TITLE_RE = re.compile(
    r"\b(?:staff|principal|lead|director|vp|manager|architect|senior|sr\.?)\b",
    re.IGNORECASE,
)

FETCH_JOB_EMBEDDINGS_SQL = text(
    """
    SELECT job_id::text AS job_id, embedding::text AS embedding_text
    FROM job_embeddings
    WHERE job_id = ANY(CAST(:job_ids AS uuid[]))
      AND model = :model
    """
)

INSERT_SEARCH_QUERY_SQL = text(
    """
    INSERT INTO search_queries (
        user_id,
        conversation_id,
        raw_query,
        parsed_filters,
        retrieval_config,
        results,
        latency_ms
    )
    VALUES (
        CAST(:user_id AS uuid),
        CAST(:conversation_id AS uuid),
        :raw_query,
        CAST(:parsed_filters AS jsonb),
        CAST(:retrieval_config AS jsonb),
        CAST(:results AS jsonb),
        :latency_ms
    )
    RETURNING id
    """
)


class ScoringWeights(BaseModel):
    """Tunable linear feature weights and penalty multipliers for Stage 3 scoring."""

    w_rrf: float = Field(default=0.35, ge=0.0)
    w_profile_cos: float = Field(default=0.20, ge=0.0)
    w_skill_overlap: float = Field(default=0.20, ge=0.0)
    w_seniority: float = Field(default=0.10, ge=0.0)
    w_location_remote: float = Field(default=0.10, ge=0.0)
    w_freshness: float = Field(default=0.05, ge=0.0)
    w_memory: float = Field(default=0.0, ge=0.0)
    penalty_disliked_company: float = Field(default=0.50, ge=0.0)
    penalty_excluded_keyword: float = Field(default=0.35, ge=0.0)
    penalty_dismissed_job: float = Field(default=1.00, ge=0.0)
    penalty_seniority_mismatch: float = Field(default=0.45, ge=0.0)
    penalty_strict_remote_mismatch: float = Field(default=0.45, ge=0.0)


class RankingContext(BaseModel):
    """User profile and query-level soft signals used for deterministic Stage 3 scoring."""

    profile_embedding: list[float] | None = None
    profile_skills: list[str] = Field(default_factory=list)
    must_have_skills: list[str] = Field(default_factory=list)
    preferred_locations: list[str] = Field(default_factory=list)
    target_location: str | None = None
    remote_preference: str | None = None
    strict_remote: bool = False
    target_seniority: str | None = None
    dismissed_job_ids: set[UUID] = Field(default_factory=set)
    disliked_companies: set[str] = Field(default_factory=set)
    exclude_keywords: list[str] = Field(default_factory=list)


class ScoredCandidate(BaseModel):
    """Candidate output after Stage 3 feature scoring and Stage 5 diversity/dedupe."""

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
    component_scores: dict[str, float]
    final_score: float
    final_rank: int = Field(..., ge=1)
    matched_skills: list[str] = Field(default_factory=list)


class PersonalizedSearchResponse(BaseModel):
    """Structured response from `personalized_search` (Stages 1–3 + Stage 5)."""

    results: list[ScoredCandidate]
    relaxed_filters: list[str] = Field(default_factory=list)
    stage_timings_ms: dict[str, float]
    candidate_counts: dict[str, int]
    search_query_id: UUID | None = None


def _normalize_skill(skill: str) -> str:
    cleaned = skill.strip().lower()
    return _SKILL_ALIASES.get(cleaned, cleaned)


def compute_profile_cosine(
    profile_embedding: Sequence[float] | None,
    job_embedding: Sequence[float] | None,
) -> float:
    """Compute cosine similarity clamped to `[0.0, 1.0]`, returning `0.0` on cold start."""
    if (
        profile_embedding is None
        or job_embedding is None
        or not profile_embedding
        or len(profile_embedding) != len(job_embedding)
    ):
        return 0.0

    dot = sum(float(a) * float(b) for a, b in zip(profile_embedding, job_embedding, strict=True))
    norm_a = math.sqrt(sum(float(a) * float(a) for a in profile_embedding))
    norm_b = math.sqrt(sum(float(b) * float(b) for b in job_embedding))
    if norm_a <= 0.0 or norm_b <= 0.0:
        return 0.0

    cos = dot / (norm_a * norm_b)
    return max(0.0, min(1.0, cos))


def _skill_in_text(norm_skill: str, text_lower: str) -> bool:
    if not norm_skill:
        return False
    pattern = rf"(?<![a-z0-9_+#.]){re.escape(norm_skill)}(?![a-z0-9_+#])"
    return re.search(pattern, text_lower) is not None


def compute_skill_overlap(
    candidate_skills: Sequence[str],
    candidate_title: str,
    candidate_description: str,
    context: RankingContext,
) -> tuple[float, list[str]]:
    """Compute weighted skill overlap in `[0.0, 1.0]` and return grounded `matched_skills`."""
    target_weights: dict[str, tuple[str, float]] = {}
    for raw in context.profile_skills:
        norm = _normalize_skill(raw)
        if norm and norm not in target_weights:
            target_weights[norm] = (raw.strip(), 1.0)
    for raw in context.must_have_skills:
        norm = _normalize_skill(raw)
        if norm:
            display = target_weights[norm][0] if norm in target_weights else raw.strip()
            target_weights[norm] = (display, 1.5)

    if not target_weights:
        return 0.0, []

    job_skills_map = {_normalize_skill(s): s for s in candidate_skills if s and s.strip()}
    combined_text_lower = f"{candidate_title}\n{candidate_description}".lower()

    matched_weight = 0.0
    total_weight = sum(weight for _, weight in target_weights.values())
    matched_display: list[str] = []

    for norm_skill, (display_name, weight) in target_weights.items():
        if norm_skill in job_skills_map:
            matched_weight += weight
            matched_display.append(job_skills_map[norm_skill])
        elif _skill_in_text(norm_skill, combined_text_lower):
            matched_weight += weight * 0.85
            matched_display.append(display_name)

    weighted_recall = matched_weight / total_weight if total_weight > 0.0 else 0.0

    # Blend with Jaccard against tagged job.skills when available so focused matches win ties.
    target_set = set(target_weights.keys())
    job_set = set(job_skills_map.keys())
    union_set = target_set | job_set
    jaccard = len(target_set & job_set) / len(union_set) if union_set else 0.0

    score = max(0.0, min(1.0, 0.85 * weighted_recall + 0.15 * jaccard))
    return score, sorted(set(matched_display), key=str.lower)


def compute_seniority_match(job_seniority: str, target_seniority: str | None) -> float:
    """Compute graded seniority alignment in `[0.0, 1.0]`."""
    if not target_seniority or not target_seniority.strip():
        return 0.0

    target_idx = SENIORITY_ORDER.get(target_seniority.strip().lower())
    if target_idx is None:
        return 0.0

    job_sen = job_seniority.strip().lower()
    if job_sen == "unknown":
        return 0.5

    job_idx = SENIORITY_ORDER.get(job_sen)
    if job_idx is None:
        return 0.5

    diff = abs(target_idx - job_idx)
    if diff == 0:
        return 1.0
    if diff == 1:
        return 0.5
    return 0.0


def _city_matches(target_city: str, job_city: str) -> bool:
    if target_city == job_city:
        return True
    return target_city in _DELHI_NCR_CITIES and job_city in _DELHI_NCR_CITIES


def compute_location_remote_match(
    *,
    job_location_raw: str | None,
    job_city: str | None,
    job_country: str | None,
    job_remote_type: str,
    context: RankingContext,
) -> float:
    """Compute soft location and remote-work match in `[0.0, 1.0]`."""
    raw_targets = [
        loc.strip()
        for loc in [*context.preferred_locations, *(
            [context.target_location] if context.target_location else []
        )]
        if loc and loc.strip()
    ]
    pref_remote = (context.remote_preference or "").strip().lower()
    has_remote_pref = pref_remote in {"remote", "hybrid", "onsite"}

    if not raw_targets and not has_remote_pref:
        return 0.0

    # Resolve job's canonical (city, country), falling back to parse_location on raw string.
    resolved_city, resolved_country = job_city, job_country
    if resolved_city is None and resolved_country is None and job_location_raw:
        resolved_city, resolved_country = parse_location(job_location_raw)

    remote_score = 0.0
    if has_remote_pref:
        if job_remote_type == pref_remote:
            remote_score = 1.0
        elif pref_remote == "remote" and job_remote_type == "hybrid":
            remote_score = 0.3
        elif pref_remote == "hybrid" and job_remote_type in {"remote", "onsite"}:
            remote_score = 0.5
        elif job_remote_type == "unknown":
            remote_score = 0.4

    loc_score = 0.0
    if raw_targets:
        best_loc = 0.0
        has_job_location = bool(
            resolved_city or resolved_country or (job_location_raw or "").strip()
        )
        for target in raw_targets:
            t_lower = target.lower()
            if "remote" in t_lower and job_remote_type == "remote":
                best_loc = max(best_loc, 1.0)
                continue

            t_city, t_country = parse_location(target)
            if t_city and resolved_city and _city_matches(t_city, resolved_city):
                best_loc = max(best_loc, 1.0)
            elif t_country and resolved_country and t_country == resolved_country:
                best_loc = max(best_loc, 0.65)
            elif job_location_raw and t_lower in job_location_raw.lower():
                best_loc = max(best_loc, 0.85)
            elif not has_job_location:
                best_loc = max(best_loc, 0.4)
            elif job_remote_type == "remote":
                best_loc = max(best_loc, 0.5)

        loc_score = best_loc

    if raw_targets and has_remote_pref:
        return 0.5 * loc_score + 0.5 * remote_score
    if raw_targets:
        return loc_score
    return remote_score


def compute_freshness(
    posted_at: datetime | None,
    first_seen_at: datetime | None,
    *,
    now: datetime | None = None,
) -> float:
    """Compute exponential recency decay `exp(-age_days / 30.0)` in `(0.0, 1.0]`."""
    ref_ts = posted_at or first_seen_at
    if ref_ts is None:
        return 0.5

    ref_now = now or datetime.now(UTC)
    aware_now = ref_now if ref_now.tzinfo is not None else ref_now.replace(tzinfo=UTC)
    aware_ts = ref_ts if ref_ts.tzinfo is not None else ref_ts.replace(tzinfo=UTC)
    age_days = max(0.0, (aware_now - aware_ts).total_seconds() / 86400.0)
    return float(math.exp(-age_days / 30.0))


def compute_penalties(
    *,
    job_id: UUID,
    company_name: str,
    title: str,
    description_text: str,
    job_seniority: str = "unknown",
    job_remote_type: str = "unknown",
    context: RankingContext,
    weights: ScoringWeights,
) -> float:
    """Compute non-negative penalty for disliked companies, dismissed jobs, or strict mismatches."""
    penalty = 0.0
    disliked = {c.strip().lower() for c in context.disliked_companies if c and c.strip()}
    if company_name.strip().lower() in disliked:
        penalty += weights.penalty_disliked_company

    if job_id in context.dismissed_job_ids:
        penalty += weights.penalty_dismissed_job

    haystack = f"{title} {description_text}".lower()
    for kw in context.exclude_keywords:
        cleaned = kw.strip().lower()
        if cleaned and cleaned in haystack:
            penalty += weights.penalty_excluded_keyword
            break

    target_sen = (context.target_seniority or "").strip().lower()
    job_sen = job_seniority.strip().lower()
    if target_sen == "intern" and (
        job_sen in {"senior", "lead"} or _SENIOR_TITLE_RE.search(title) is not None
    ):
        penalty += weights.penalty_seniority_mismatch

    pref_remote = (context.remote_preference or "").strip().lower()
    if (
        context.strict_remote
        and pref_remote in {"remote", "hybrid", "onsite"}
        and job_remote_type.strip().lower() != pref_remote
    ):
        penalty += weights.penalty_strict_remote_mismatch

    return penalty


def _normalize_company_key(company_name: str) -> str:
    stripped = _CORP_SUFFIX_RE.sub(" ", company_name.lower())
    return _NON_ALNUM_RE.sub(" ", stripped).strip()


def _normalize_title_tokens(title: str) -> tuple[str, set[str], str]:
    lowered = title.lower()
    full_cleaned = _NON_ALNUM_RE.sub(" ", lowered).strip()
    full_tokens = {tok for tok in full_cleaned.split() if tok}
    without_parens = _TITLE_PARENS_RE.sub(" ", lowered)
    base_cleaned = _NON_ALNUM_RE.sub(" ", without_parens).strip()
    return full_cleaned, full_tokens, base_cleaned


def _titles_near_duplicate(
    full_a: str,
    tokens_a: set[str],
    base_a: str,
    full_b: str,
    tokens_b: set[str],
    base_b: str,
) -> bool:
    if full_a == full_b or (base_a and base_a == base_b):
        return True
    if not tokens_a or not tokens_b:
        return False
    union = tokens_a | tokens_b
    jaccard = len(tokens_a & tokens_b) / len(union)
    return jaccard >= 0.85


def score_candidates(
    candidates: Sequence[FusedCandidate],
    *,
    context: RankingContext | None = None,
    weights: ScoringWeights | None = None,
    job_embeddings: dict[UUID, list[float]] | None = None,
    now: datetime | None = None,
) -> list[ScoredCandidate]:
    """Compute Stage 3 deterministic feature scores and sort descending."""
    ctx = context or RankingContext()
    w = weights or ScoringWeights()
    emb_map = job_embeddings or {}
    ref_now = now or datetime.now(UTC)

    scored: list[ScoredCandidate] = []
    for cand in candidates:
        rrf_norm = max(0.0, min(1.0, float(cand.rrf_norm)))
        profile_cos = compute_profile_cosine(ctx.profile_embedding, emb_map.get(cand.job_id))
        skill_overlap, matched_skills = compute_skill_overlap(
            cand.skills,
            cand.title,
            cand.description_text,
            ctx,
        )
        seniority_match = compute_seniority_match(cand.seniority, ctx.target_seniority)
        loc_remote_match = compute_location_remote_match(
            job_location_raw=cand.location_raw,
            job_city=cand.city,
            job_country=cand.country,
            job_remote_type=cand.remote_type,
            context=ctx,
        )
        freshness = compute_freshness(cand.posted_at, cand.first_seen_at, now=ref_now)
        memory_boost = 0.0
        penalties = compute_penalties(
            job_id=cand.job_id,
            company_name=cand.company_name,
            title=cand.title,
            description_text=cand.description_text,
            job_seniority=cand.seniority,
            job_remote_type=cand.remote_type,
            context=ctx,
            weights=w,
        )

        final_score = (
            w.w_rrf * rrf_norm
            + w.w_profile_cos * profile_cos
            + w.w_skill_overlap * skill_overlap
            + w.w_seniority * seniority_match
            + w.w_location_remote * loc_remote_match
            + w.w_freshness * freshness
            + w.w_memory * memory_boost
            - penalties
        )

        components = {
            "rrf_norm": round(rrf_norm, 6),
            "profile_cos": round(profile_cos, 6),
            "skill_overlap": round(skill_overlap, 6),
            "seniority_match": round(seniority_match, 6),
            "location_remote_match": round(loc_remote_match, 6),
            "freshness": round(freshness, 6),
            "memory_boost": round(memory_boost, 6),
            "penalties": round(penalties, 6),
        }

        scored.append(
            ScoredCandidate(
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
                ft_rank=cand.ft_rank,
                ft_score=cand.ft_score,
                vec_rank=cand.vec_rank,
                vec_score=cand.vec_score,
                rrf_score=cand.rrf_score,
                rrf_norm=cand.rrf_norm,
                component_scores=components,
                final_score=final_score,
                final_rank=1,
                matched_skills=matched_skills,
            )
        )

    scored.sort(
        key=lambda c: (
            -c.final_score,
            -c.rrf_score,
            str(c.job_id),
        )
    )
    return [
        c.model_copy(update={"final_rank": rank})
        for rank, c in enumerate(scored, start=1)
    ]


def apply_diversity_and_dedupe(
    candidates: Sequence[ScoredCandidate],
    *,
    max_per_company: int = 2,
) -> list[ScoredCandidate]:
    """Collapse near-duplicate `(company, title)` postings and cap results per company."""
    if max_per_company <= 0:
        raise ValueError("max_per_company must be positive")

    ordered = sorted(
        candidates,
        key=lambda c: (-c.final_score, -c.rrf_score, str(c.job_id)),
    )

    seen_titles_by_company: dict[str, list[tuple[str, set[str], str]]] = defaultdict(list)
    company_counts: dict[str, int] = defaultdict(int)
    kept: list[ScoredCandidate] = []

    for cand in ordered:
        company_key = _normalize_company_key(cand.company_name) or cand.company_name.lower()
        if company_counts[company_key] >= max_per_company:
            continue

        full_title, title_tokens, base_title = _normalize_title_tokens(cand.title)
        is_dup = any(
            _titles_near_duplicate(
                full_title, title_tokens, base_title, prev_full, prev_tokens, prev_base
            )
            for prev_full, prev_tokens, prev_base in seen_titles_by_company[company_key]
        )
        if is_dup:
            continue

        seen_titles_by_company[company_key].append((full_title, title_tokens, base_title))
        company_counts[company_key] += 1
        kept.append(cand.model_copy(update={"final_rank": len(kept) + 1}))

    return kept


def _fetch_candidate_embeddings(
    conn: Connection,
    *,
    job_ids: Sequence[UUID],
    model_name: str,
) -> dict[UUID, list[float]]:
    if not job_ids:
        return {}
    rows = conn.execute(
        FETCH_JOB_EMBEDDINGS_SQL,
        {"job_ids": [str(jid) for jid in job_ids], "model": model_name},
    ).fetchall()
    return {
        UUID(str(row.job_id)): [float(x) for x in json.loads(str(row.embedding_text))]
        for row in rows
    }


def personalized_search(
    conn: Connection,
    query: str,
    embedder: Embedder,
    *,
    filters: HardFilters | None = None,
    context: RankingContext | None = None,
    weights: ScoringWeights | None = None,
    limit: int = 10,
    pool_limit: int = 100,
    stage_limit: int = 100,
    rrf_k: int = 60,
    max_per_company: int = 2,
    model_name: str | None = None,
    expected_dim: int | None = None,
    ef_search: int | None = 64,
    log_search: bool = False,
    user_id: UUID | None = None,
    conversation_id: UUID | None = None,
) -> PersonalizedSearchResponse:
    """Execute Stages 1-2 (hybrid), Stage 3 (feature scoring), and Stage 5 (diversity)."""
    t_total0 = time.perf_counter()
    settings = get_settings()
    target_model = model_name or settings.embedding_model
    ctx = context or RankingContext()
    w = weights or ScoringWeights()

    hybrid_resp = hybrid_search(
        conn,
        query,
        embedder,
        filters=filters,
        limit=pool_limit,
        stage_limit=stage_limit,
        rrf_k=rrf_k,
        model_name=target_model,
        expected_dim=expected_dim,
        ef_search=ef_search,
    )

    t_score0 = time.perf_counter()
    job_embs: dict[UUID, list[float]] = {}
    if ctx.profile_embedding is not None and hybrid_resp.results:
        job_embs = _fetch_candidate_embeddings(
            conn,
            job_ids=[c.job_id for c in hybrid_resp.results],
            model_name=target_model,
        )

    scored = score_candidates(
        hybrid_resp.results,
        context=ctx,
        weights=w,
        job_embeddings=job_embs,
    )
    scoring_ms = (time.perf_counter() - t_score0) * 1000.0

    t_div0 = time.perf_counter()
    diversified = apply_diversity_and_dedupe(scored, max_per_company=max_per_company)
    returned = diversified[:limit] if limit > 0 else []
    diversity_ms = (time.perf_counter() - t_div0) * 1000.0

    total_ms = (time.perf_counter() - t_total0) * 1000.0
    timings = {
        "fulltext_ms": hybrid_resp.stage_timings_ms["fulltext_ms"],
        "vector_ms": hybrid_resp.stage_timings_ms["vector_ms"],
        "fusion_ms": hybrid_resp.stage_timings_ms["fusion_ms"],
        "scoring_ms": round(scoring_ms, 3),
        "diversity_ms": round(diversity_ms, 3),
        "total_ms": round(total_ms, 3),
    }
    counts = {
        "fulltext": hybrid_resp.candidate_counts["fulltext"],
        "vector": hybrid_resp.candidate_counts["vector"],
        "fused": hybrid_resp.candidate_counts["fused"],
        "post_diversity": len(diversified),
        "returned": len(returned),
    }

    search_query_id: UUID | None = None
    if log_search:
        logged_results = [
            {
                "job_id": str(c.job_id),
                "final_rank": c.final_rank,
                "final_score": round(c.final_score, 6),
                "stage_scores": {
                    "ft_rank": c.ft_rank,
                    "ft_score": c.ft_score,
                    "vec_rank": c.vec_rank,
                    "vec_score": c.vec_score,
                    "rrf_score": round(c.rrf_score, 6),
                    **c.component_scores,
                },
            }
            for c in returned
        ]
        retrieval_cfg = {
            "rrf_k": rrf_k,
            "max_per_company": max_per_company,
            "weights": w.model_dump(),
            "relaxed_filters": hybrid_resp.relaxed_filters,
            "stage_timings_ms": timings,
            "candidate_counts": counts,
        }
        parsed_filters = filters.model_dump(mode="json") if filters else None
        inserted_id = conn.execute(
            INSERT_SEARCH_QUERY_SQL,
            {
                "user_id": str(user_id) if user_id else None,
                "conversation_id": str(conversation_id) if conversation_id else None,
                "raw_query": query,
                "parsed_filters": json.dumps(parsed_filters) if parsed_filters else None,
                "retrieval_config": json.dumps(retrieval_cfg),
                "results": json.dumps(logged_results),
                "latency_ms": int(round(total_ms)),
            },
        ).scalar_one()
        search_query_id = UUID(str(inserted_id))

    return PersonalizedSearchResponse(
        results=returned,
        relaxed_filters=hybrid_resp.relaxed_filters,
        stage_timings_ms=timings,
        candidate_counts=counts,
        search_query_id=search_query_id,
    )


_REMOTE_PREF_MAP: dict[str, str | None] = {
    "remote_only": "remote",
    "hybrid_ok": "hybrid",
    "onsite_ok": "onsite",
    "any": None,
}

FETCH_USER_PROFILE_CONTEXT_SQL = text(
    """
    SELECT
        skills,
        preferred_locations,
        remote_preference,
        seniority,
        profile_embedding::text AS embedding_text
    FROM profiles
    WHERE user_id = CAST(:user_id AS uuid)
    """
)

FETCH_DISMISSED_JOBS_SQL = text(
    """
    SELECT DISTINCT job_id::text AS job_id
    FROM job_interactions
    WHERE user_id = CAST(:user_id AS uuid)
      AND event = 'dismissed'
    """
)


def get_user_ranking_context(conn: Connection, user_id: UUID) -> RankingContext:
    """Load a user's `profiles` signals and dismissed job IDs into a `RankingContext`."""
    prof_row = conn.execute(
        FETCH_USER_PROFILE_CONTEXT_SQL,
        {"user_id": str(user_id)},
    ).fetchone()

    dismissed_rows = conn.execute(
        FETCH_DISMISSED_JOBS_SQL,
        {"user_id": str(user_id)},
    ).fetchall()
    dismissed_ids = {UUID(str(r.job_id)) for r in dismissed_rows}

    if prof_row is None:
        return RankingContext(dismissed_job_ids=dismissed_ids)

    profile_embedding: list[float] | None = None
    if prof_row.embedding_text is not None:
        profile_embedding = [float(x) for x in json.loads(str(prof_row.embedding_text))]

    remote_pref = (
        _REMOTE_PREF_MAP.get(str(prof_row.remote_preference))
        if prof_row.remote_preference
        else None
    )

    return RankingContext(
        profile_embedding=profile_embedding,
        profile_skills=list(prof_row.skills or []),
        preferred_locations=list(prof_row.preferred_locations or []),
        remote_preference=remote_pref,
        target_seniority=prof_row.seniority,
        dismissed_job_ids=dismissed_ids,
    )
