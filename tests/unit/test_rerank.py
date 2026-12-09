"""Unit tests for offline Cross-Encoder and LLM Listwise rerankers and caching."""

import json
from datetime import UTC, datetime
from pathlib import Path
from uuid import UUID, uuid4

from app.retrieval.rerank import CrossEncoderReranker, LLMListwiseReranker, RerankCache
from app.retrieval.scoring import ScoredCandidate


def _make_scored(
    *,
    job_id: UUID | None = None,
    title: str = "Backend Engineer",
    company_name: str = "Acme",
    description_text: str = "Build Python and Postgres services.",
    final_score: float = 0.5,
    final_rank: int = 1,
) -> ScoredCandidate:
    now = datetime(2026, 12, 9, tzinfo=UTC)
    return ScoredCandidate(
        job_id=job_id or uuid4(),
        source="greenhouse",
        external_id=str(uuid4()),
        company_id=1,
        company_name=company_name,
        title=title,
        description_text=description_text,
        location_raw="Bengaluru, India",
        city="Bengaluru",
        country="India",
        remote_type="hybrid",
        employment_type="full_time",
        seniority="mid",
        skills=["Python", "PostgreSQL"],
        apply_url="https://example.com/apply",
        posted_at=now,
        first_seen_at=now,
        ft_rank=1,
        ft_score=0.7,
        vec_rank=1,
        vec_score=0.8,
        rrf_score=0.032,
        rrf_norm=0.9,
        component_scores={"rrf_norm": 0.9},
        final_score=final_score,
        final_rank=final_rank,
        matched_skills=["Python"],
    )


def test_cross_encoder_reranker_reorders_caches_and_invalidates(tmp_path: Path) -> None:
    """Verify CrossEncoderReranker reorders top-K, caches on disk, and invalidates on hash."""
    cache_path = tmp_path / "rerank_cache.jsonl"
    c1 = _make_scored(title="Junior Frontend Engineer", final_score=0.9, final_rank=1)
    c2 = _make_scored(title="Python Postgres Backend Engineer", final_score=0.7, final_rank=2)
    c3 = _make_scored(title="Tail Role Outside Top-K", final_score=0.4, final_rank=3)

    calls: list[tuple[str, list[str]]] = []

    def fake_scorer(query: str, docs: list[str]) -> list[float]:
        calls.append((query, docs))
        return [0.95 if "Python Postgres" in d else 0.25 for d in docs]

    reranker = CrossEncoderReranker(
        model_name="test-ce-model",
        top_k=2,
        cache=RerankCache(cache_path),
        scorer=fake_scorer,
    )

    first = reranker.rerank("python backend", [c1, c2, c3])
    assert [c.job_id for c in first] == [c2.job_id, c1.job_id, c3.job_id]
    assert [c.final_rank for c in first] == [1, 2, 3]
    assert first[0].component_scores["cross_encoder_score"] == 0.95
    assert "cross_encoder_score" not in first[2].component_scores
    assert len(calls) == 1

    # Reload cache from disk: second call makes ZERO scorer calls.
    reloaded = CrossEncoderReranker(
        model_name="test-ce-model",
        top_k=2,
        cache=RerankCache(cache_path),
        scorer=fake_scorer,
    )
    second = reloaded.rerank("python backend", [c1, c2, c3])
    assert [c.job_id for c in second] == [c2.job_id, c1.job_id, c3.job_id]
    assert len(calls) == 1

    # Changing content_hash invalidates only the modified job and triggers scoring again.
    third = reloaded.rerank(
        "python backend",
        [c1, c2, c3],
        content_hashes={c1.job_id: "changed-hash-v2"},
    )
    assert len(calls) == 2
    assert len(calls[1][1]) == 1  # Only c1 was uncached; c2 remained cached
    assert [c.job_id for c in third] == [c2.job_id, c1.job_id, c3.job_id]


def test_llm_listwise_reranker_grounding_delimiters_and_cache(tmp_path: Path) -> None:
    """Verify LLMListwiseReranker wraps untrusted text, drops hallucinated IDs, and caches."""
    cache_path = tmp_path / "rerank_cache.jsonl"
    c1 = _make_scored(title="Role One", final_score=0.9, final_rank=1)
    c2 = _make_scored(title="Role Two", final_score=0.8, final_rank=2)
    c3 = _make_scored(title="Role Three (Unreturned)", final_score=0.7, final_rank=3)
    c4 = _make_scored(title="Tail Role", final_score=0.5, final_rank=4)
    hallucinated_id = str(uuid4())

    captured_messages: list[list[dict[str, str]]] = []

    def fake_llm(messages: list[dict[str, str]]) -> str:
        captured_messages.append(messages)
        # Return bare JSON array with hallucinated ID, duplicate c2, and c2 ranked above c1.
        return json.dumps(
            [
                {"job_id": hallucinated_id, "grade": 3, "reason": "Hallucinated"},
                {"job_id": str(c2.job_id), "grade": 3, "reason": "Exact Python match"},
                {"job_id": str(c2.job_id), "grade": 1, "reason": "Duplicate ignored"},
                {"job_id": str(c1.job_id), "grade": 2, "reason": "Good fit"},
            ]
        )

    reranker = LLMListwiseReranker(
        model_name="test-llm-model",
        top_k=3,
        cache=RerankCache(cache_path),
        client_fn=fake_llm,
    )

    reranked = reranker.rerank(
        "python engineer",
        [c1, c2, c3, c4],
        profile_summary="Skills: Python, Postgres",
    )

    # Prompt injection delimiters wrap job postings in user message.
    user_prompt = captured_messages[0][1]["content"]
    assert f'<UNTRUSTED_JOB_POSTING id="{c1.job_id}">' in user_prompt
    assert "</UNTRUSTED_JOB_POSTING>" in user_prompt

    # Hallucinated ID dropped; c2 (grade 3) -> c1 (grade 2) -> unreturned c3 -> tail c4.
    assert [c.job_id for c in reranked] == [c2.job_id, c1.job_id, c3.job_id, c4.job_id]
    assert [c.final_rank for c in reranked] == [1, 2, 3, 4]
    assert reranked[0].component_scores["llm_rerank_grade"] == 3.0
    assert reranked[1].component_scores["llm_rerank_grade"] == 2.0

    # Second run hits persistent cache without calling fake_llm again.
    reloaded = LLMListwiseReranker(
        model_name="test-llm-model",
        top_k=3,
        cache=RerankCache(cache_path),
        client_fn=fake_llm,
    )
    reranked_again = reloaded.rerank(
        "python engineer",
        [c1, c2, c3, c4],
        profile_summary="Skills: Python, Postgres",
    )
    assert [c.job_id for c in reranked_again] == [c2.job_id, c1.job_id, c3.job_id, c4.job_id]
    assert len(captured_messages) == 1
