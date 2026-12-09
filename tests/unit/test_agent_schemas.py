"""Unit tests for Phase 9.2 agent Pydantic schemas and ToolRegistry."""

import asyncio
from uuid import uuid4

import pytest
from pydantic import ValidationError
from sqlalchemy import Connection

from app.agent.schemas import (
    CompareJobsArgs,
    FinalAnswer,
    JobCard,
    SearchJobsArgs,
)
from app.agent.tools import ToolExecutionContext, ToolRegistry


class _UnusedEmbedder:
    """Stub embedder for unit tests that fail before invoking embedding."""

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        return [[0.0] * 768 for _ in texts]


def test_search_jobs_args_bounds_and_enums() -> None:
    """Verify SearchJobsArgs enforces limit bounds and valid enum literals."""
    valid = SearchJobsArgs(
        query="python backend engineer",
        remote_type="remote",
        employment_type="full_time",
        seniority="junior",
        limit=12,
    )
    assert valid.limit == 12
    assert valid.strict_remote is False

    with pytest.raises(ValidationError):
        SearchJobsArgs(query="   ")

    with pytest.raises(ValidationError):
        SearchJobsArgs(query="backend", limit=0)

    with pytest.raises(ValidationError):
        SearchJobsArgs(query="backend", limit=21)

    with pytest.raises(ValidationError):
        SearchJobsArgs(query="backend", remote_type="telecommute")  # type: ignore[arg-type]

    with pytest.raises(ValidationError):
        SearchJobsArgs(query="backend", seniority="principal")  # type: ignore[arg-type]


def test_compare_jobs_job_card_and_final_answer_bounds() -> None:
    """Verify CompareJobsArgs, JobCard, and FinalAnswer schema constraints."""
    j1, j2 = uuid4(), uuid4()
    cmp_args = CompareJobsArgs(job_ids=[j1, j2])
    assert len(cmp_args.job_ids) == 2

    with pytest.raises(ValidationError):
        CompareJobsArgs(job_ids=[j1])

    with pytest.raises(ValidationError):
        CompareJobsArgs(job_ids=[uuid4() for _ in range(6)])

    card = JobCard(job_id=j1, why_match="Strong FastAPI + PostgreSQL overlap", match_score=88)
    assert card.match_score == 88

    with pytest.raises(ValidationError):
        JobCard(job_id=j1, why_match="invalid low", match_score=-1)

    with pytest.raises(ValidationError):
        JobCard(job_id=j1, why_match="invalid high", match_score=101)

    ans = FinalAnswer(message="Here are two matches.", jobs=[card])
    assert len(ans.jobs) == 1
    assert ans.memory_updates == []


def test_tool_registry_specs_and_error_handling() -> None:
    """Verify ToolRegistry exports all 9 V1 tool specs and handles invalid args cleanly."""
    registry = ToolRegistry()
    expected_names = (
        "search_jobs",
        "get_job_details",
        "find_similar_jobs",
        "compare_jobs",
        "get_user_profile",
        "update_user_profile",
        "save_job",
        "dismiss_job",
        "list_saved_jobs",
    )
    assert registry.tool_names == expected_names

    specs = registry.get_tool_specs()
    assert len(specs) == 9
    assert [spec.name for spec in specs] == list(expected_names)
    for spec in specs:
        assert spec.description
        assert isinstance(spec.parameters, dict)
        assert spec.parameters.get("type") == "object"

    ctx = ToolExecutionContext(
        conn=None,  # type: ignore[arg-type]
        user_id=uuid4(),
        embedder=_UnusedEmbedder(),
    )

    unknown = asyncio.run(registry.execute("nonexistent_tool", {}, ctx))
    assert unknown.error is not None
    assert "Unknown tool" in unknown.error
    assert unknown.referenced_job_ids == set()

    bad_json = asyncio.run(registry.execute("search_jobs", "{not-json", ctx))
    assert bad_json.error is not None
    assert "Invalid arguments for search_jobs" in bad_json.error
    assert bad_json.payload == {"error": bad_json.error}

    bad_validation = asyncio.run(
        registry.execute("search_jobs", {"query": "python", "limit": 99}, ctx)
    )
    assert bad_validation.error is not None
    assert "Invalid arguments" in bad_validation.error
    assert isinstance(Connection, type)
