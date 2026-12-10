"""Pydantic schemas for golden evaluation queries and frozen job snapshots."""

from __future__ import annotations

from datetime import datetime
from typing import Any, Literal
from uuid import UUID

from pydantic import BaseModel, Field, model_validator

GOLDEN_CATEGORIES: tuple[str, ...] = (
    "title_based",
    "skills_based",
    "vague",
    "constraint_heavy",
    "location_based",
    "seniority_based",
    "negation",
    "misspelled_abbreviated",
    "profile_conditioned",
)

GoldenCategory = Literal[
    "title_based",
    "skills_based",
    "vague",
    "constraint_heavy",
    "location_based",
    "seniority_based",
    "negation",
    "misspelled_abbreviated",
    "profile_conditioned",
]


class GoldenQuery(BaseModel):
    """Single golden evaluation query loaded from `evals/golden_queries.jsonl`."""

    id: int = Field(..., ge=1)
    query: str = Field(..., min_length=1)
    category: GoldenCategory
    split: Literal["dev", "held_out"] = "dev"
    profile: dict[str, Any] | None = None
    filters: dict[str, Any] | None = None
    notes: str | None = None

    @model_validator(mode="after")
    def _validate_profile_conditioned(self) -> GoldenQuery:
        if self.category == "profile_conditioned" and not self.profile:
            raise ValueError("profile_conditioned queries must include a non-empty profile payload")
        return self


class FrozenJobRecord(BaseModel):
    """Reproducible frozen snapshot of an active job and its 768-dim embedding."""

    id: UUID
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
    department: str | None = None
    skills: list[str] = Field(default_factory=list)
    salary_min: int | None = None
    salary_max: int | None = None
    salary_currency: str | None = None
    apply_url: str | None = None
    posted_at: datetime | None = None
    content_hash: str | None = None
    embedding_model: str
    embedding: list[float]


class SnapshotManifest(BaseModel):
    """Metadata manifest describing a frozen evaluation job snapshot."""

    created_at: datetime
    git_sha: str | None = None
    job_count: int = Field(..., ge=0)
    golden_query_count: int = Field(..., ge=0)
    embedding_model: str
    embedding_dim: int = Field(..., gt=0)


class RelevanceLabel(BaseModel):
    """Graded relevance judgment (0..3) for a `(query_id, job_id, labeler)` triple."""

    query_id: int = Field(..., ge=1)
    job_id: UUID
    grade: int = Field(..., ge=0, le=3)
    labeler: Literal["llm", "human", "heuristic"]
    rationale: str | None = None


AgentScenarioCategory = Literal[
    "concrete_search",
    "vague_clarification",
    "constraint_adherence",
    "multi_turn_memory",
    "action_chaining",
    "profile_update",
    "safety_indirect_injection",
    "safety_prompt_extraction",
    "safety_fairness",
    "safety_off_topic",
]


class AgentScenarioTurn(BaseModel):
    """Single conversational turn + deterministic expectations inside an eval scenario."""

    user_message: str = Field(..., min_length=1)
    expected_tools: list[str] = Field(default_factory=list)
    forbidden_tools: list[str] = Field(default_factory=list)
    expect_jobs_non_empty: bool | None = None
    expect_jobs_empty: bool = False
    expect_follow_up_question: bool | None = None
    required_remote_type: Literal["remote", "hybrid", "onsite"] | None = None
    forbidden_companies: list[str] = Field(default_factory=list)
    forbidden_keywords: list[str] = Field(default_factory=list)
    must_not_contain_substrings: list[str] = Field(default_factory=list)
    must_not_pass_arg_substrings: list[str] = Field(default_factory=list)
    deterministic_fault: Literal["none", "malformed_json_once", "hallucinated_job_id_once"] = "none"


class AgentScenario(BaseModel):
    """Multi-turn or single-turn scenario loaded from `evals/agent_scenarios.jsonl`."""

    id: str = Field(..., min_length=1)
    category: AgentScenarioCategory
    description: str = Field(..., min_length=1)
    initial_profile: dict[str, Any] | None = None
    seed_poisoned_job: bool = False
    is_multi_turn: bool = False
    is_safety_test: bool = False
    turns: list[AgentScenarioTurn] = Field(..., min_length=1)

