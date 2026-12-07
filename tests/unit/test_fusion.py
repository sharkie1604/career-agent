"""Unit tests for Reciprocal Rank Fusion (RRF), normalization, tie-breaking, and gating."""

import math
from datetime import UTC, datetime, timedelta
from uuid import UUID

import pytest
from fastapi.testclient import TestClient

from app.config import Settings
from app.main import create_app
from app.retrieval.fusion import reciprocal_rank_fusion
from app.retrieval.models import RetrievedCandidate


def _make_candidate(
    job_uuid: str,
    *,
    rank: int,
    raw_score: float,
    posted_at: datetime | None = None,
) -> RetrievedCandidate:
    now = datetime(2026, 12, 1, tzinfo=UTC)
    return RetrievedCandidate(
        job_id=UUID(job_uuid),
        source="greenhouse",
        external_id=job_uuid,
        company_id=1,
        company_name="Acme",
        title="Backend Engineer",
        description_text="Python and Postgres.",
        location_raw="Bengaluru, India",
        city="Bengaluru",
        country="India",
        remote_type="hybrid",
        employment_type="full_time",
        seniority="mid",
        skills=["python"],
        apply_url="https://example.com/apply",
        posted_at=posted_at,
        first_seen_at=now,
        raw_score=raw_score,
        rank=rank,
    )


def test_rrf_exact_math_for_both_vs_single_source() -> None:
    """Verify exact k=60 RRF scores and theoretical-max normalization."""
    both_id = "00000000-0000-0000-0000-000000000001"
    ft_only_id = "00000000-0000-0000-0000-000000000002"
    vec_only_id = "00000000-0000-0000-0000-000000000003"

    ft = [
        _make_candidate(both_id, rank=1, raw_score=0.9),
        _make_candidate(ft_only_id, rank=2, raw_score=0.5),
    ]
    vec = [
        _make_candidate(vec_only_id, rank=1, raw_score=0.95),
        _make_candidate(both_id, rank=2, raw_score=0.88),
    ]

    fused = reciprocal_rank_fusion({"fulltext": ft, "vector": vec}, k=60)
    by_id = {str(c.job_id): c for c in fused}

    expected_both = 1.0 / 61.0 + 1.0 / 62.0
    expected_vec_only = 1.0 / 61.0
    expected_ft_only = 1.0 / 62.0
    max_possible = 2.0 / 61.0

    assert [str(c.job_id) for c in fused] == [both_id, vec_only_id, ft_only_id]
    assert math.isclose(by_id[both_id].rrf_score, expected_both, rel_tol=1e-12)
    assert math.isclose(by_id[both_id].rrf_norm, expected_both / max_possible, rel_tol=1e-12)
    assert by_id[both_id].ft_rank == 1
    assert by_id[both_id].ft_score == 0.9
    assert by_id[both_id].vec_rank == 2
    assert by_id[both_id].vec_score == 0.88

    assert math.isclose(by_id[vec_only_id].rrf_score, expected_vec_only, rel_tol=1e-12)
    assert by_id[vec_only_id].ft_rank is None
    assert by_id[vec_only_id].vec_rank == 1

    assert math.isclose(by_id[ft_only_id].rrf_score, expected_ft_only, rel_tol=1e-12)
    assert by_id[ft_only_id].ft_rank == 2
    assert by_id[ft_only_id].vec_rank is None


def test_rrf_rank_2_in_both_outranks_rank_1_in_one() -> None:
    """Verify 2/(60+2) > 1/(60+1) so dual #2 consensus beats single #1."""
    dual_second = "00000000-0000-0000-0000-000000000010"
    single_first = "00000000-0000-0000-0000-000000000020"
    filler = "00000000-0000-0000-0000-000000000030"

    ft = [
        _make_candidate(single_first, rank=1, raw_score=1.0),
        _make_candidate(dual_second, rank=2, raw_score=0.8),
    ]
    vec = [
        _make_candidate(filler, rank=1, raw_score=0.99),
        _make_candidate(dual_second, rank=2, raw_score=0.95),
    ]

    fused = reciprocal_rank_fusion({"fulltext": ft, "vector": vec}, k=60)
    assert str(fused[0].job_id) == dual_second
    assert fused[0].final_rank == 1
    assert fused[0].rrf_score > fused[1].rrf_score


def test_rrf_deterministic_tie_breaking() -> None:
    """Verify ties break by best stage rank, then posted_at DESC, then job_id ASC."""
    older = datetime(2026, 11, 1, tzinfo=UTC)
    newer = older + timedelta(days=5)

    # All three appear only once at rank 1 (identical rrf_score and best_rank=1)
    # Wait: if they are in two sources at rank 1, best_rank is 1 for both.
    id_a = "00000000-0000-0000-0000-00000000000a"
    id_b = "00000000-0000-0000-0000-00000000000b"
    id_c = "00000000-0000-0000-0000-00000000000c"

    # id_b is rank 1 in ft (newer), id_c is rank 1 in vec (same newer, larger UUID),
    # id_a is rank 1 in third source (older).
    fused = reciprocal_rank_fusion(
        {
            "fulltext": [_make_candidate(id_b, rank=1, raw_score=0.5, posted_at=newer)],
            "vector": [_make_candidate(id_c, rank=1, raw_score=0.5, posted_at=newer)],
            "extra": [_make_candidate(id_a, rank=1, raw_score=0.5, posted_at=older)],
        },
        k=60,
    )
    assert [str(c.job_id) for c in fused] == [id_b, id_c, id_a]


def test_rrf_empty_and_single_source_edge_cases() -> None:
    """Verify empty inputs return [] and negative k raises ValueError."""
    assert reciprocal_rank_fusion({"fulltext": [], "vector": []}) == []
    assert reciprocal_rank_fusion({}) == []

    only_id = "00000000-0000-0000-0000-000000000099"
    fused = reciprocal_rank_fusion(
        {"fulltext": [_make_candidate(only_id, rank=1, raw_score=0.7)], "vector": []},
        k=60,
    )
    assert len(fused) == 1
    assert math.isclose(fused[0].rrf_norm, 1.0, rel_tol=1e-12)

    with pytest.raises(ValueError, match="non-negative"):
        reciprocal_rank_fusion({"fulltext": []}, k=-1)


def test_debug_search_route_gated_in_production(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify `/search` is mounted in dev/test and disabled when `env == 'production'`."""
    monkeypatch.setattr("app.main.get_settings", lambda: Settings(env="production"))
    prod_client = TestClient(create_app())
    assert prod_client.get("/search?q=python").status_code == 404

    monkeypatch.setattr("app.main.get_settings", lambda: Settings(env="development"))
    dev_app = create_app()
    assert "/search" in dev_app.openapi()["paths"]
