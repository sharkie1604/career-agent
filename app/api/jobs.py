"""Job detail, saved jobs, and user job interaction endpoints (`/jobs/...`)."""

from __future__ import annotations

from datetime import datetime
from uuid import UUID

from fastapi import APIRouter, Depends, HTTPException, status
from pydantic import BaseModel, Field
from sqlalchemy import text
from sqlalchemy.orm import Session

from app.api.deps import get_current_user
from app.db.session import get_db
from app.models.user import InteractionEvent, JobInteractionRecord, UserRecord

router = APIRouter(tags=["jobs"])


class JobDetailResponse(BaseModel):
    """Full job posting details returned by `GET /jobs/{job_id}`."""

    id: UUID
    source: str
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
    status: str


class SavedJobItem(BaseModel):
    """Summary of a currently saved active job posting."""

    id: UUID
    source: str
    company_name: str
    title: str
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
    apply_url: str | None = None
    posted_at: datetime | None = None
    status: str
    saved_at: datetime


class SavedJobsResponse(BaseModel):
    """Response payload for `GET /jobs/saved`."""

    items: list[SavedJobItem]


class JobInteractionCreateRequest(BaseModel):
    """Payload for `POST /jobs/{job_id}/interactions`."""

    event: InteractionEvent
    search_query_id: UUID | None = None
    rank_position: int | None = Field(default=None, ge=1)


# IMPORTANT: `/jobs/saved` must be registered BEFORE `/jobs/{job_id}` so FastAPI
# does not attempt to parse `"saved"` as a UUID path parameter.
@router.get("/jobs/saved", response_model=SavedJobsResponse)
def list_saved_jobs(
    current_user: UserRecord = Depends(get_current_user),  # noqa: B008
    db: Session = Depends(get_db),  # noqa: B008
) -> SavedJobsResponse:
    """Return the authenticated user's currently saved active jobs, newest save first."""
    conn = db.connection()
    rows = conn.execute(
        text(
            """
            WITH latest_save_or_dismiss AS (
                SELECT DISTINCT ON (ji.job_id)
                    ji.job_id,
                    ji.event,
                    ji.created_at AS saved_at
                FROM job_interactions ji
                WHERE ji.user_id = CAST(:user_id AS uuid)
                  AND ji.event IN ('saved', 'dismissed')
                ORDER BY ji.job_id, ji.created_at DESC, ji.id DESC
            )
            SELECT
                j.id,
                j.source,
                j.company_name,
                j.title,
                j.location_raw,
                j.city,
                j.country,
                j.remote_type,
                j.employment_type,
                j.seniority,
                j.skills,
                j.salary_min,
                j.salary_max,
                j.salary_currency,
                j.apply_url,
                j.posted_at,
                j.status,
                l.saved_at
            FROM latest_save_or_dismiss l
            JOIN jobs j ON j.id = l.job_id
            WHERE l.event = 'saved'
              AND j.status = 'active'
            ORDER BY l.saved_at DESC
            """
        ),
        {"user_id": str(current_user.id)},
    ).fetchall()

    items = [
        SavedJobItem(
            id=UUID(str(r.id)),
            source=str(r.source),
            company_name=str(r.company_name),
            title=str(r.title),
            location_raw=r.location_raw,
            city=r.city,
            country=r.country,
            remote_type=str(r.remote_type),
            employment_type=str(r.employment_type),
            seniority=str(r.seniority),
            skills=list(r.skills or []),
            salary_min=int(r.salary_min) if r.salary_min is not None else None,
            salary_max=int(r.salary_max) if r.salary_max is not None else None,
            salary_currency=r.salary_currency,
            apply_url=r.apply_url,
            posted_at=r.posted_at,
            status=str(r.status),
            saved_at=r.saved_at,
        )
        for r in rows
    ]
    return SavedJobsResponse(items=items)


@router.get("/jobs/{job_id}", response_model=JobDetailResponse)
def get_job_detail(
    job_id: UUID,
    db: Session = Depends(get_db),  # noqa: B008
) -> JobDetailResponse:
    """Return full details for a single job posting by UUID."""
    conn = db.connection()
    row = conn.execute(
        text(
            """
            SELECT
                id, source, company_name, title, description_text,
                location_raw, city, country, remote_type, employment_type,
                seniority, department, skills, salary_min, salary_max,
                salary_currency, apply_url, posted_at, status
            FROM jobs
            WHERE id = CAST(:job_id AS uuid)
            """
        ),
        {"job_id": str(job_id)},
    ).fetchone()

    if row is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Job not found")

    return JobDetailResponse(
        id=UUID(str(row.id)),
        source=str(row.source),
        company_name=str(row.company_name),
        title=str(row.title),
        description_text=str(row.description_text),
        location_raw=row.location_raw,
        city=row.city,
        country=row.country,
        remote_type=str(row.remote_type),
        employment_type=str(row.employment_type),
        seniority=str(row.seniority),
        department=row.department,
        skills=list(row.skills or []),
        salary_min=int(row.salary_min) if row.salary_min is not None else None,
        salary_max=int(row.salary_max) if row.salary_max is not None else None,
        salary_currency=row.salary_currency,
        apply_url=row.apply_url,
        posted_at=row.posted_at,
        status=str(row.status),
    )


@router.post(
    "/jobs/{job_id}/interactions",
    response_model=JobInteractionRecord,
    status_code=status.HTTP_201_CREATED,
)
def log_job_interaction(
    job_id: UUID,
    payload: JobInteractionCreateRequest,
    current_user: UserRecord = Depends(get_current_user),  # noqa: B008
    db: Session = Depends(get_db),  # noqa: B008
) -> JobInteractionRecord:
    """Record a user interaction event (`shown`, `clicked`, `saved`, `dismissed`, etc.)."""
    conn = db.connection()
    exists = conn.execute(
        text("SELECT 1 FROM jobs WHERE id = CAST(:job_id AS uuid)"),
        {"job_id": str(job_id)},
    ).fetchone()
    if exists is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Job not found")

    if payload.search_query_id is not None:
        sq_exists = conn.execute(
            text("SELECT 1 FROM search_queries WHERE id = CAST(:sq_id AS uuid)"),
            {"sq_id": str(payload.search_query_id)},
        ).fetchone()
        if sq_exists is None:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail="search_query_id not found",
            )

    row = conn.execute(
        text(
            """
            INSERT INTO job_interactions (
                user_id, job_id, search_query_id, event, rank_position
            )
            VALUES (
                CAST(:user_id AS uuid),
                CAST(:job_id AS uuid),
                CAST(:search_query_id AS uuid),
                :event,
                :rank_position
            )
            RETURNING id, user_id, job_id, search_query_id, event, rank_position, created_at
            """
        ),
        {
            "user_id": str(current_user.id),
            "job_id": str(job_id),
            "search_query_id": str(payload.search_query_id) if payload.search_query_id else None,
            "event": payload.event,
            "rank_position": payload.rank_position,
        },
    ).fetchone()
    assert row is not None
    db.commit()
    return JobInteractionRecord.model_validate(row)
