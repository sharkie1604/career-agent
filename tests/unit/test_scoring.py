"""Unit tests for Stage 3 deterministic feature scoring and Stage 5 diversity/dedupe."""

import math
from datetime import UTC, datetime, timedelta
from uuid import UUID, uuid4

import pytest

from app.retrieval.fusion import FusedCandidate
from app.retrieval.scoring import (
    RankingContext,
    ScoringWeights,
    apply_diversity_and_dedupe,
    compute_freshness,
    compute_location_remote_match,
    compute_penalties,
    compute_profile_cosine,
    compute_seniority_match,
    compute_skill_overlap,
    score_candidates,
)


def _make_fused(
    *,
    job_id: UUID | None = None,
    company_name: str = "Acme Corp",
    title: str = "Backend Engineer",
    description_text: str = "Build distributed Python and PostgreSQL services.",
    location_raw: str | None = "Bengaluru, India",
    city: str | None = "Bengaluru",
    country: str | None = "India",
    remote_type: str = "hybrid",
    seniority: str = "mid",
    skills: list[str] | None = None,
    posted_at: datetime | None = None,
    rrf_norm: float = 0.8,
) -> FusedCandidate:
    now = datetime(2026, 12, 9, tzinfo=UTC)
    return FusedCandidate(
        job_id=job_id or uuid4(),
        source="greenhouse",
        external_id=str(uuid4()),
        company_id=1,
        company_name=company_name,
        title=title,
        description_text=description_text,
        location_raw=location_raw,
        city=city,
        country=country,
        remote_type=remote_type,
        employment_type="full_time",
        seniority=seniority,
        skills=skills if skills is not None else ["Python", "PostgreSQL"],
        apply_url="https://example.com/apply",
        posted_at=posted_at or now,
        first_seen_at=now,
        ft_rank=1,
        ft_score=0.8,
        vec_rank=1,
        vec_score=0.9,
        rrf_score=0.032,
        rrf_norm=rrf_norm,
        final_rank=1,
    )


def test_profile_cosine_and_cold_start() -> None:
    """Verify profile cosine similarity clamps to [0, 1] and handles cold-start None."""
    assert compute_profile_cosine(None, [1.0, 0.0]) == 0.0
    assert compute_profile_cosine([1.0, 0.0], None) == 0.0
    assert compute_profile_cosine([1.0, 0.0], [1.0, 0.0]) == 1.0
    assert compute_profile_cosine([1.0, 0.0], [-1.0, 0.0]) == 0.0
    assert math.isclose(
        compute_profile_cosine([1.0, 1.0], [1.0, 0.0]),
        math.sqrt(0.5),
        rel_tol=1e-6,
    )


def test_skill_overlap_weights_must_haves_and_aliases() -> None:
    """Verify weighted overlap, alias matching (`k8s` <-> `Kubernetes`), and grounded skills."""
    ctx = RankingContext(
        profile_skills=["python", "k8s"],
        must_have_skills=["postgres"],
    )
    score, matched = compute_skill_overlap(
        ["Python", "PostgreSQL", "Kubernetes", "Docker"],
        "Backend Engineer",
        "Build services.",
        ctx,
    )
    assert 0.85 <= score <= 1.0
    assert matched == ["Kubernetes", "PostgreSQL", "Python"]

    cold_score, cold_matched = compute_skill_overlap(["Python"], "SWE", "Desc", RankingContext())
    assert cold_score == 0.0
    assert cold_matched == []


def test_seniority_match_exact_adjacent_unknown_and_mismatch() -> None:
    """Verify graded seniority scoring across exact, adjacent, unknown, and mismatch."""
    assert compute_seniority_match("intern", None) == 0.0
    assert compute_seniority_match("intern", "intern") == 1.0
    assert compute_seniority_match("junior", "intern") == 0.5
    assert compute_seniority_match("unknown", "intern") == 0.5
    assert compute_seniority_match("senior", "intern") == 0.0
    assert compute_seniority_match("lead", "intern") == 0.0


def test_location_remote_match_aliases_and_unspecified_fallback() -> None:
    """Verify city alias normalization (Bengaluru<->Bangalore, NCR) and unspecified credit."""
    ctx_blr = RankingContext(preferred_locations=["Bangalore"], remote_preference="hybrid")
    assert (
        compute_location_remote_match(
            job_location_raw="Bengaluru, India",
            job_city="Bengaluru",
            job_country="India",
            job_remote_type="hybrid",
            context=ctx_blr,
        )
        == 1.0
    )

    ctx_ncr = RankingContext(target_location="Gurgaon")
    assert (
        compute_location_remote_match(
            job_location_raw="Delhi NCR, India",
            job_city="Delhi NCR",
            job_country="India",
            job_remote_type="onsite",
            context=ctx_ncr,
        )
        == 1.0
    )

    # Unspecified location still gets partial credit (0.4) rather than 0.0
    assert math.isclose(
        compute_location_remote_match(
            job_location_raw=None,
            job_city=None,
            job_country=None,
            job_remote_type="unknown",
            context=RankingContext(target_location="Bengaluru"),
        ),
        0.4,
    )


def test_freshness_and_penalties() -> None:
    """Verify exponential freshness decay and non-negative penalty calculations."""
    now = datetime(2026, 12, 9, tzinfo=UTC)
    assert math.isclose(compute_freshness(now, now, now=now), 1.0)
    assert math.isclose(
        compute_freshness(now - timedelta(days=30), now, now=now),
        math.exp(-1.0),
        rel_tol=1e-6,
    )
    assert compute_freshness(None, None, now=now) == 0.5

    jid = uuid4()
    ctx = RankingContext(
        disliked_companies={"BadCorp"},
        dismissed_job_ids={jid},
        exclude_keywords=["blockchain"],
    )
    w = ScoringWeights()
    pen = compute_penalties(
        job_id=jid,
        company_name="BadCorp",
        title="Blockchain Lead",
        description_text="Crypto systems",
        context=ctx,
        weights=w,
    )
    expected_pen = (
        w.penalty_disliked_company + w.penalty_dismissed_job + w.penalty_excluded_keyword
    )
    assert math.isclose(pen, expected_pen)


def test_score_candidates_cold_start_and_component_completeness() -> None:
    """Verify cold-start scoring populates all 8 component keys and deterministic order."""
    now = datetime(2026, 12, 9, tzinfo=UTC)
    c_high = _make_fused(rrf_norm=0.9, posted_at=now)
    c_low = _make_fused(rrf_norm=0.4, posted_at=now - timedelta(days=20))

    scored = score_candidates([c_low, c_high], now=now)
    assert [s.job_id for s in scored] == [c_high.job_id, c_low.job_id]
    assert scored[0].final_rank == 1
    assert scored[1].final_rank == 2
    assert set(scored[0].component_scores.keys()) == {
        "rrf_norm",
        "profile_cos",
        "skill_overlap",
        "seniority_match",
        "location_remote_match",
        "freshness",
        "memory_boost",
        "penalties",
    }
    assert scored[0].component_scores["profile_cos"] == 0.0


def test_diversity_collapses_near_duplicates_and_caps_per_company() -> None:
    """Verify near-duplicate `(company, title)` collapsing and `max_per_company=2` capping."""
    # 2 near-duplicate titles at Acme + 3 distinct titles at Acme + 1 at Beta
    c1 = _make_fused(
        company_name="Acme Inc.",
        title="Senior Backend Engineer (Python)",
        rrf_norm=0.95,
    )
    c2 = _make_fused(
        company_name="Acme Corp",
        title="Senior Backend Engineer - Python",
        rrf_norm=0.90,
    )
    c3 = _make_fused(company_name="Acme", title="Data Platform Engineer", rrf_norm=0.85)
    c4 = _make_fused(company_name="Acme", title="Frontend React Engineer", rrf_norm=0.80)
    c5 = _make_fused(company_name="BetaLabs", title="ML Engineer", rrf_norm=0.70)

    scored = score_candidates([c1, c2, c3, c4, c5])
    kept = apply_diversity_and_dedupe(scored, max_per_company=2)

    kept_ids = [c.job_id for c in kept]
    # c2 is near-duplicate of c1 (collapsed); c4 exceeds max_per_company=2 for Acme (capped).
    assert kept_ids == [c1.job_id, c3.job_id, c5.job_id]
    assert [c.final_rank for c in kept] == [1, 2, 3]

    with pytest.raises(ValueError, match="positive"):
        apply_diversity_and_dedupe(scored, max_per_company=0)


def test_strict_intern_and_remote_penalties() -> None:
    """Verify intern searches penalize staff/senior roles and strict remote penalizes unknown."""
    intern_cand = _make_fused(
        title="Backend Engineering Intern",
        remote_type="remote",
        seniority="intern",
        rrf_norm=0.75,
    )
    staff_cand = _make_fused(
        title="Staff Backend Developer",
        remote_type="unknown",
        seniority="lead",
        rrf_norm=0.95,
    )
    ctx = RankingContext(
        target_seniority="intern",
        remote_preference="remote",
        strict_remote=True,
    )
    scored = score_candidates([staff_cand, intern_cand], context=ctx)
    assert scored[0].job_id == intern_cand.job_id
    assert scored[1].component_scores["penalties"] >= 0.85
