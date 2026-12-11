"""Pydantic schemas for V1 agent tool arguments and structured final answers (Spec 8.2/8.3)."""

from __future__ import annotations

from typing import Annotated, Literal
from uuid import UUID

from pydantic import BaseModel, Field, StringConstraints

from app.models.user import RemotePreference


class SearchJobsArgs(BaseModel):
    """Arguments for `search_jobs`, collapsing Stage 1 query understanding into tool calling."""

    query: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)] = Field(
        ...,
        description="Rewritten, self-contained search text describing what the user wants",
    )
    location: str | None = Field(
        default=None,
        description="Preferred city, country, or region (e.g. 'Bengaluru', 'India')",
    )
    remote_type: Literal["remote", "hybrid", "onsite"] | None = Field(
        default=None,
        description="Preferred work arrangement",
    )
    strict_remote: bool = Field(
        default=False,
        description="True only if user explicitly demands remote-only/onsite-only",
    )
    employment_type: Literal["full_time", "internship", "contract", "part_time"] | None = Field(
        default=None,
        description="Requested employment type if stated by the user",
    )
    seniority: Literal["intern", "junior", "mid", "senior", "lead"] | None = Field(
        default=None,
        description="Requested seniority level if stated by the user",
    )
    must_have_skills: list[str] = Field(
        default_factory=list,
        description="Explicit skills or technologies the candidate asked for",
    )
    exclude_companies: list[str] = Field(
        default_factory=list,
        description="Company names to exclude from results",
    )
    exclude_keywords: list[str] = Field(
        default_factory=list,
        description="Keywords to exclude from titles and descriptions",
    )
    posted_within_days: int | None = Field(
        default=None,
        ge=1,
        description="Optional recency window in days",
    )
    limit: int = Field(default=8, ge=1, le=20, description="Number of results to return (1-20)")


class GetJobDetailsArgs(BaseModel):
    """Arguments for `get_job_details`."""

    job_id: UUID = Field(..., description="UUID of the job posting to inspect")


class FindSimilarJobsArgs(BaseModel):
    """Arguments for `find_similar_jobs`."""

    job_id: UUID = Field(..., description="UUID of the seed job posting")
    limit: int = Field(
        default=5,
        ge=1,
        le=15,
        description="Maximum number of similar jobs (1-15)",
    )


class CompareJobsArgs(BaseModel):
    """Arguments for `compare_jobs`."""

    job_ids: list[UUID] = Field(
        ...,
        min_length=2,
        max_length=5,
        description="2 to 5 job UUIDs to compare side by side",
    )


class GetUserProfileArgs(BaseModel):
    """Empty arguments model for `get_user_profile`."""


class UpdateUserProfileArgs(BaseModel):
    """Partial or full profile update arguments for `update_user_profile`."""

    headline: str | None = None
    summary: str | None = None
    skills: list[str] | None = None
    years_experience: float | None = Field(default=None, ge=0.0, le=70.0)
    target_roles: list[str] | None = None
    preferred_locations: list[str] | None = None
    remote_preference: RemotePreference | None = None
    employment_types: list[str] | None = None
    seniority: str | None = None


class SaveJobArgs(BaseModel):
    """Arguments for `save_job`."""

    job_id: UUID = Field(..., description="UUID of the job posting to save")


class DismissJobArgs(BaseModel):
    """Arguments for `dismiss_job`."""

    job_id: UUID = Field(..., description="UUID of the job posting to dismiss")


class ListSavedJobsArgs(BaseModel):
    """Arguments for `list_saved_jobs`."""

    limit: int = Field(default=20, ge=1, le=50, description="Maximum saved jobs to list (1-50)")


class JobCard(BaseModel):
    """Grounded job recommendation card cited in `FinalAnswer.jobs`."""

    job_id: UUID
    why_match: str = Field(..., min_length=1)
    gaps: str | None = None
    match_score: int = Field(..., ge=0, le=100)
    title: str | None = None
    company_name: str | None = None
    location_raw: str | None = None
    remote_type: str | None = None
    employment_type: str | None = None
    seniority: str | None = None
    skills: list[str] = Field(default_factory=list)
    apply_url: str | None = None


class FinalAnswer(BaseModel):
    """Validated final response contract produced by the conversational agent."""

    message: str = Field(..., min_length=1)
    jobs: list[JobCard] = Field(default_factory=list)
    follow_up_question: str | None = None
    memory_updates: list[str] = Field(default_factory=list)
