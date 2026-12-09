"""User profile endpoints (`GET /profile`, `PUT /profile`) with embedding recomputation."""

from __future__ import annotations

import json
from datetime import datetime
from typing import Any
from uuid import UUID

from fastapi import APIRouter, Depends, HTTPException, status
from pydantic import BaseModel, Field
from sqlalchemy import Connection, text
from sqlalchemy.orm import Session

from app.api.deps import get_current_user, get_embedder
from app.config import get_settings
from app.db.session import get_db
from app.ingestion.embed import Embedder, format_vector_literal, validate_and_normalize_vector
from app.models.user import RemotePreference, UserRecord

router = APIRouter(tags=["profile"])

_PROFILE_SELECT_COLS = """
    user_id,
    headline,
    summary,
    skills,
    years_experience,
    education,
    experience,
    target_roles,
    preferred_locations,
    remote_preference,
    employment_types,
    seniority,
    resume_text,
    (profile_embedding IS NOT NULL) AS has_profile_embedding,
    version,
    updated_at
"""


class ProfileResponse(BaseModel):
    """Structured profile response exposed by `GET /profile` and `PUT /profile`."""

    user_id: UUID
    headline: str | None = None
    summary: str | None = None
    skills: list[str] = Field(default_factory=list)
    years_experience: float | None = None
    education: list[dict[str, Any]] = Field(default_factory=list)
    experience: list[dict[str, Any]] = Field(default_factory=list)
    target_roles: list[str] = Field(default_factory=list)
    preferred_locations: list[str] = Field(default_factory=list)
    remote_preference: RemotePreference | None = None
    employment_types: list[str] = Field(default_factory=list)
    seniority: str | None = None
    resume_text: str | None = None
    has_profile_embedding: bool = False
    version: int
    updated_at: datetime


class ProfileUpdateRequest(BaseModel):
    """Partial or full user profile update payload."""

    headline: str | None = None
    summary: str | None = None
    skills: list[str] | None = None
    years_experience: float | None = Field(default=None, ge=0.0, le=70.0)
    education: list[dict[str, Any]] | None = None
    experience: list[dict[str, Any]] | None = None
    target_roles: list[str] | None = None
    preferred_locations: list[str] | None = None
    remote_preference: RemotePreference | None = None
    employment_types: list[str] | None = None
    seniority: str | None = None
    resume_text: str | None = None


def build_profile_embedding_text(
    *,
    headline: str | None,
    summary: str | None,
    target_roles: list[str],
    skills: list[str],
    seniority: str | None,
    preferred_locations: list[str],
    remote_preference: str | None,
    employment_types: list[str],
    resume_text: str | None = None,
) -> str | None:
    """Build deterministic profile text for `FastEmbedder`, or return `None` if empty."""
    lines: list[str] = []
    if headline and headline.strip():
        lines.append(f"Headline: {headline.strip()}")
    if summary and summary.strip():
        lines.append(f"Summary: {' '.join(summary.split())[:600]}")
    if target_roles:
        cleaned_roles = [r.strip() for r in target_roles if r and r.strip()]
        if cleaned_roles:
            lines.append(f"Target roles: {', '.join(cleaned_roles)}")
    if skills:
        cleaned_skills = [s.strip() for s in skills if s and s.strip()]
        if cleaned_skills:
            lines.append(f"Skills: {', '.join(cleaned_skills)}")
    if seniority and seniority.strip():
        lines.append(f"Seniority: {seniority.strip()}")
    if preferred_locations:
        cleaned_locs = [loc.strip() for loc in preferred_locations if loc and loc.strip()]
        if cleaned_locs:
            lines.append(f"Preferred locations: {', '.join(cleaned_locs)}")
    if remote_preference and remote_preference.strip():
        lines.append(f"Remote preference: {remote_preference.strip()}")
    if employment_types:
        cleaned_types = [t.strip() for t in employment_types if t and t.strip()]
        if cleaned_types:
            lines.append(f"Employment types: {', '.join(cleaned_types)}")
    if resume_text and resume_text.strip() and not lines:
        lines.append(f"Resume: {' '.join(resume_text.split())[:1000]}")

    return "\n".join(lines) if lines else None


def _row_to_profile_response(row: Any) -> ProfileResponse:
    return ProfileResponse(
        user_id=UUID(str(row.user_id)),
        headline=row.headline,
        summary=row.summary,
        skills=list(row.skills or []),
        years_experience=float(row.years_experience) if row.years_experience is not None else None,
        education=list(row.education or []),
        experience=list(row.experience or []),
        target_roles=list(row.target_roles or []),
        preferred_locations=list(row.preferred_locations or []),
        remote_preference=row.remote_preference,
        employment_types=list(row.employment_types or []),
        seniority=row.seniority,
        resume_text=row.resume_text,
        has_profile_embedding=bool(row.has_profile_embedding),
        version=int(row.version),
        updated_at=row.updated_at,
    )


def fetch_profile_for_user(conn: Connection, user_id: UUID) -> ProfileResponse | None:
    """Fetch a user's `ProfileResponse` row, or return `None` if absent."""
    row = conn.execute(
        text(f"SELECT {_PROFILE_SELECT_COLS} FROM profiles WHERE user_id = CAST(:uid AS uuid)"),
        {"uid": str(user_id)},
    ).fetchone()
    return _row_to_profile_response(row) if row is not None else None


def update_profile_for_user(
    conn: Connection,
    *,
    user_id: UUID,
    payload: ProfileUpdateRequest,
    embedder: Embedder,
) -> ProfileResponse | None:
    """Merge profile updates, bump version, and recompute `profile_embedding`."""
    existing = conn.execute(
        text(f"SELECT {_PROFILE_SELECT_COLS} FROM profiles WHERE user_id = CAST(:uid AS uuid)"),
        {"uid": str(user_id)},
    ).fetchone()
    if existing is None:
        return None

    fields_set = payload.model_fields_set
    headline = payload.headline if "headline" in fields_set else existing.headline
    summary = payload.summary if "summary" in fields_set else existing.summary
    skills = (
        list(payload.skills or []) if "skills" in fields_set else list(existing.skills or [])
    )
    years_exp = (
        payload.years_experience
        if "years_experience" in fields_set
        else (float(existing.years_experience) if existing.years_experience is not None else None)
    )
    education = (
        list(payload.education or [])
        if "education" in fields_set
        else list(existing.education or [])
    )
    experience = (
        list(payload.experience or [])
        if "experience" in fields_set
        else list(existing.experience or [])
    )
    target_roles = (
        list(payload.target_roles or [])
        if "target_roles" in fields_set
        else list(existing.target_roles or [])
    )
    preferred_locations = (
        list(payload.preferred_locations or [])
        if "preferred_locations" in fields_set
        else list(existing.preferred_locations or [])
    )
    remote_pref = (
        payload.remote_preference
        if "remote_preference" in fields_set
        else existing.remote_preference
    )
    employment_types = (
        list(payload.employment_types or [])
        if "employment_types" in fields_set
        else list(existing.employment_types or [])
    )
    seniority = payload.seniority if "seniority" in fields_set else existing.seniority
    resume_text = payload.resume_text if "resume_text" in fields_set else existing.resume_text

    profile_text = build_profile_embedding_text(
        headline=headline,
        summary=summary,
        target_roles=target_roles,
        skills=skills,
        seniority=seniority,
        preferred_locations=preferred_locations,
        remote_preference=remote_pref,
        employment_types=employment_types,
        resume_text=resume_text,
    )

    vector_literal: str | None = None
    if profile_text is not None:
        settings = get_settings()
        raw_vecs = embedder.embed_texts([profile_text])
        if len(raw_vecs) != 1:
            raise ValueError(f"Expected 1 profile embedding, got {len(raw_vecs)}")
        normalized = validate_and_normalize_vector(raw_vecs[0], settings.embedding_dim)
        vector_literal = format_vector_literal(normalized)

    updated = conn.execute(
        text(
            f"""
            UPDATE profiles
            SET
                headline            = :headline,
                summary             = :summary,
                skills              = :skills,
                years_experience    = :years_experience,
                education           = CAST(:education_json AS jsonb),
                experience          = CAST(:experience_json AS jsonb),
                target_roles        = :target_roles,
                preferred_locations = :preferred_locations,
                remote_preference   = :remote_preference,
                employment_types    = :employment_types,
                seniority           = :seniority,
                resume_text         = :resume_text,
                profile_embedding   = CAST(:profile_embedding AS vector),
                version             = version + 1,
                updated_at          = now()
            WHERE user_id = CAST(:uid AS uuid)
            RETURNING {_PROFILE_SELECT_COLS}
            """
        ),
        {
            "uid": str(user_id),
            "headline": headline,
            "summary": summary,
            "skills": skills,
            "years_experience": years_exp,
            "education_json": json.dumps(education),
            "experience_json": json.dumps(experience),
            "target_roles": target_roles,
            "preferred_locations": preferred_locations,
            "remote_preference": remote_pref,
            "employment_types": employment_types,
            "seniority": seniority,
            "resume_text": resume_text,
            "profile_embedding": vector_literal,
        },
    ).fetchone()
    assert updated is not None
    return _row_to_profile_response(updated)


@router.get("/profile", response_model=ProfileResponse)
def get_profile(
    current_user: UserRecord = Depends(get_current_user),  # noqa: B008
    db: Session = Depends(get_db),  # noqa: B008
) -> ProfileResponse:
    """Fetch the authenticated user's profile."""
    profile = fetch_profile_for_user(db.connection(), current_user.id)
    if profile is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Profile not found")
    return profile


@router.put("/profile", response_model=ProfileResponse)
def update_profile(
    payload: ProfileUpdateRequest,
    current_user: UserRecord = Depends(get_current_user),  # noqa: B008
    db: Session = Depends(get_db),  # noqa: B008
    embedder: Embedder = Depends(get_embedder),  # noqa: B008
) -> ProfileResponse:
    """Update profile fields, increment version, and eagerly recompute `profile_embedding`."""
    profile = update_profile_for_user(
        db.connection(),
        user_id=current_user.id,
        payload=payload,
        embedder=embedder,
    )
    if profile is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Profile not found")
    db.commit()
    return profile
