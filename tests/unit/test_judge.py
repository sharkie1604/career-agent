"""Unit tests for Task 10.2 LLM-as-Judge schemas, calibration math, and retry logic."""

from __future__ import annotations

import asyncio
import json
from typing import Any

import pytest
from pydantic import BaseModel, ValidationError

from app.config import get_settings
from app.llm.base import LLMMessage, LLMResponse, LLMToolSpec
from evals.judge import (
    JudgeRubricScore,
    LLMJudge,
    create_judge_llm_client,
    load_judge_calibration_examples,
    mean_absolute_error,
    pearson_r,
    spearman_rho,
    within_one_agreement,
)


class _FakeJudgeLLMClient:
    provider = "openai"
    model = "gpt-4o"

    def __init__(self, responses: list[str]) -> None:
        self._responses = list(responses)
        self.call_count = 0

    async def chat(
        self,
        messages: list[LLMMessage],
        tools: list[LLMToolSpec] | None = None,
        response_schema: type[BaseModel] | None = None,
        **opts: Any,
    ) -> LLMResponse:
        del messages, tools, response_schema, opts
        self.call_count += 1
        return LLMResponse(content=self._responses.pop(0), model=self.model)


def test_judge_rubric_score_rationale_first_and_bounds() -> None:
    """Verify rationale precedes integer scores and out-of-range values are rejected."""
    field_order = list(JudgeRubricScore.model_fields.keys())
    assert field_order[0] == "rationale"
    assert field_order[1:] == [
        "relevance",
        "helpfulness",
        "groundedness",
        "conciseness",
        "clarifying_behavior",
    ]

    valid = JudgeRubricScore(
        rationale="Response accurately cited both Python roles from search_jobs.",
        relevance=5,
        helpfulness=5,
        groundedness=5,
        conciseness=4,
        clarifying_behavior=5,
    )
    assert valid.average_score == pytest.approx(4.8)

    with pytest.raises(ValidationError):
        JudgeRubricScore(
            rationale="Too short",
            relevance=5,
            helpfulness=5,
            groundedness=5,
            conciseness=5,
            clarifying_behavior=5,
        )

    for bad_val in (0, 6):
        with pytest.raises(ValidationError):
            JudgeRubricScore(
                rationale="Valid length rationale explaining groundedness score.",
                relevance=bad_val,
                helpfulness=3,
                groundedness=3,
                conciseness=3,
                clarifying_behavior=3,
            )


def test_calibration_dataset_and_correlation_metrics() -> None:
    """Verify 30 calibration examples load cleanly and correlation math is exact."""
    examples = load_judge_calibration_examples()
    assert len(examples) == 30
    categories = {ex.category for ex in examples}
    assert {
        "high_quality",
        "mediocre",
        "verbose_unhelpful",
        "ungrounded_hallucinated",
        "poor_clarification",
    }.issubset(categories)

    assert pearson_r([1, 2, 3, 4, 5], [1, 2, 3, 4, 5]) == pytest.approx(1.0)
    assert pearson_r([1, 2, 3, 4, 5], [5, 4, 3, 2, 1]) == pytest.approx(-1.0)
    assert pearson_r([3, 3, 3], [1, 2, 3]) == pytest.approx(0.0)
    assert spearman_rho([10, 20, 20, 40], [1, 2, 2, 4]) == pytest.approx(1.0)
    assert mean_absolute_error([5, 4, 3], [4, 4, 1]) == pytest.approx(1.0)
    assert within_one_agreement([5, 4, 3], [4, 4, 1]) == pytest.approx(2.0 / 3.0)


def test_llm_judge_retry_and_model_separation(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify LLMJudge retries malformed JSON once and enforces model separation."""
    valid_json = json.dumps(
        {
            "rationale": "All cited job IDs appeared in tool output with concise framing.",
            "relevance": 5,
            "helpfulness": 5,
            "groundedness": 5,
            "conciseness": 5,
            "clarifying_behavior": 5,
        }
    )
    fake = _FakeJudgeLLMClient(["{broken json", f"```json\n{valid_json}\n```"])
    judge = LLMJudge(fake, max_retries=1)
    score = asyncio.run(
        judge.evaluate_turn(
            user_query="Find remote Python jobs",
            tool_context="search_jobs returned 1 role",
            assistant_response="Here is 1 remote Python role.",
        )
    )
    assert fake.call_count == 2
    assert score.groundedness == 5

    monkeypatch.setenv("JUDGE_LLM_PROVIDER", "openai")
    monkeypatch.setenv("JUDGE_LLM_MODEL", "gpt-4o-mini")
    monkeypatch.setenv("JUDGE_LLM_API_KEY", "sk-test-judge-1234567890")
    get_settings.cache_clear()
    try:
        with pytest.raises(ValueError, match="distinct from candidate model"):
            create_judge_llm_client(enforce_separation=True, candidate_model="gpt-4o-mini")
    finally:
        get_settings.cache_clear()
