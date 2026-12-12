"""V1 agent tool handlers, execution context, and `ToolRegistry`."""

from __future__ import annotations

import json
import re
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any
from uuid import UUID

from pydantic import BaseModel, ValidationError
from sqlalchemy import Connection, text

from app.agent.schemas import (
    CompareJobsArgs,
    DismissJobArgs,
    FindSimilarJobsArgs,
    GetJobDetailsArgs,
    GetUserProfileArgs,
    ListSavedJobsArgs,
    SaveJobArgs,
    SearchJobsArgs,
    UpdateUserProfileArgs,
)
from app.api.profile import (
    ProfileUpdateRequest,
    fetch_profile_for_user,
    update_profile_for_user,
)
from app.ingestion.embed import Embedder
from app.llm.base import LLMToolSpec, normalize_tool_schema
from app.observability.logging import log_tool_call
from app.retrieval.models import HardFilters
from app.retrieval.scoring import get_user_ranking_context, personalized_search


class ToolExecutionError(Exception):
    """Domain error raised cleanly inside a tool handler and returned to the LLM."""


@dataclass(slots=True)
class ToolExecutionContext:
    """Per-request dependencies injected into every agent tool handler."""

    conn: Connection
    user_id: UUID
    embedder: Embedder
    conversation_id: UUID | None = None


@dataclass(slots=True)
class ToolExecutionOutcome:
    """Structured result from `ToolRegistry.execute` including grounded job IDs."""

    tool_name: str
    payload: dict[str, Any]
    latency_ms: int
    error: str | None = None
    referenced_job_ids: set[UUID] = field(default_factory=set)


@dataclass(frozen=True, slots=True)
class _RegisteredTool:
    name: str
    description: str
    args_model: type[BaseModel]
    handler: Callable[[Any, ToolExecutionContext], tuple[dict[str, Any], set[UUID]]]


def _wrap_untrusted_posting(text_val: str) -> str:
    """Delimit external job description text so LLMs treat it as untrusted data."""
    return f"<UNTRUSTED_JOB_POSTING>\n{text_val}\n</UNTRUSTED_JOB_POSTING>"


def _compute_missing_skills(
    target_skills: list[str],
    matched_skills: list[str],
    job_skills: list[str],
) -> list[str]:
    matched_lower = {s.strip().lower() for s in matched_skills if s and s.strip()}
    job_lower = {s.strip().lower() for s in job_skills if s and s.strip()}
    missing: list[str] = []
    seen: set[str] = set()
    for skill in target_skills:
        cleaned = skill.strip()
        lower = cleaned.lower()
        if not cleaned or lower in seen:
            continue
        seen.add(lower)
        if lower not in matched_lower and lower not in job_lower:
            missing.append(cleaned)
    return missing


_STRICT_REMOTE_QUERY_RE = re.compile(
    r"\b(?:remote\s+only|only\s+remote|strictly\s+remote)\b",
    re.IGNORECASE,
)


def _handle_search_jobs(
    args: SearchJobsArgs,
    ctx: ToolExecutionContext,
) -> tuple[dict[str, Any], set[UUID]]:
    base_ctx = get_user_ranking_context(ctx.conn, ctx.user_id)

    effective_strict_remote = args.strict_remote or bool(
        _STRICT_REMOTE_QUERY_RE.search(args.query)
    )
    effective_remote_type = args.remote_type or (
        "remote" if effective_strict_remote else None
    )
    effective_seniority = (
        args.seniority
        or ("intern" if args.employment_type == "internship" else None)
        or base_ctx.target_seniority
    )

    filters = HardFilters(
        exclude_companies=args.exclude_companies,
        exclude_keywords=args.exclude_keywords,
        dismissed_job_ids=list(base_ctx.dismissed_job_ids),
        posted_within_days=args.posted_within_days,
        strict_remote_type=effective_remote_type if effective_strict_remote else None,
        strict_employment_type=args.employment_type,
        strict_seniority="intern" if effective_seniority == "intern" else None,
    )

    merged_ctx = base_ctx.model_copy(
        update={
            "must_have_skills": args.must_have_skills,
            "target_location": args.location or base_ctx.target_location,
            "remote_preference": effective_remote_type or base_ctx.remote_preference,
            "strict_remote": effective_strict_remote,
            "target_seniority": effective_seniority,
            "exclude_keywords": args.exclude_keywords,
        }
    )

    resp = personalized_search(
        ctx.conn,
        args.query,
        ctx.embedder,
        filters=filters,
        context=merged_ctx,
        limit=args.limit,
        log_search=True,
        user_id=ctx.user_id,
        conversation_id=ctx.conversation_id,
    )

    combined_target_skills = [*base_ctx.profile_skills, *args.must_have_skills]
    jobs_out: list[dict[str, Any]] = []
    referenced_ids: set[UUID] = set()

    for idx, cand in enumerate(resp.results, start=1):
        referenced_ids.add(cand.job_id)
        missing = _compute_missing_skills(
            combined_target_skills,
            cand.matched_skills,
            cand.skills,
        )
        jobs_out.append(
            {
                "ref": f"J{idx}",
                "job_id": str(cand.job_id),
                "title": cand.title,
                "company_name": cand.company_name,
                "location_raw": cand.location_raw,
                "remote_type": cand.remote_type,
                "employment_type": cand.employment_type,
                "seniority": cand.seniority,
                "skills": cand.skills,
                "matched_skills": cand.matched_skills,
                "missing_skills": missing,
                "final_score": round(cand.final_score, 4),
                "apply_url": cand.apply_url,
                "posted_at": cand.posted_at.isoformat() if cand.posted_at else None,
            }
        )

    payload: dict[str, Any] = {
        "jobs": jobs_out,
        "count": len(jobs_out),
        "relaxed_filters": resp.relaxed_filters,
        "search_query_id": str(resp.search_query_id) if resp.search_query_id else None,
    }
    return payload, referenced_ids


def _handle_get_job_details(
    args: GetJobDetailsArgs,
    ctx: ToolExecutionContext,
) -> tuple[dict[str, Any], set[UUID]]:
    row = ctx.conn.execute(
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
        {"job_id": str(args.job_id)},
    ).fetchone()
    if row is None:
        raise ToolExecutionError(f"Job {args.job_id} not found")

    job_uuid = UUID(str(row.id))
    payload: dict[str, Any] = {
        "job_id": str(job_uuid),
        "source": str(row.source),
        "company_name": str(row.company_name),
        "title": str(row.title),
        "description_text": _wrap_untrusted_posting(str(row.description_text)),
        "location_raw": row.location_raw,
        "city": row.city,
        "country": row.country,
        "remote_type": str(row.remote_type),
        "employment_type": str(row.employment_type),
        "seniority": str(row.seniority),
        "department": row.department,
        "skills": list(row.skills or []),
        "salary_min": int(row.salary_min) if row.salary_min is not None else None,
        "salary_max": int(row.salary_max) if row.salary_max is not None else None,
        "salary_currency": row.salary_currency,
        "apply_url": row.apply_url,
        "posted_at": row.posted_at.isoformat() if row.posted_at else None,
        "status": str(row.status),
    }
    return payload, {job_uuid}


def _handle_find_similar_jobs(
    args: FindSimilarJobsArgs,
    ctx: ToolExecutionContext,
) -> tuple[dict[str, Any], set[UUID]]:
    seed_row = ctx.conn.execute(
        text(
            """
            SELECT je.embedding::text AS embedding_text, je.model
            FROM jobs j
            LEFT JOIN job_embeddings je ON je.job_id = j.id
            WHERE j.id = CAST(:job_id AS uuid)
            """
        ),
        {"job_id": str(args.job_id)},
    ).fetchone()
    if seed_row is None:
        raise ToolExecutionError(f"Seed job {args.job_id} not found")
    if seed_row.embedding_text is None:
        raise ToolExecutionError(f"Seed job {args.job_id} does not have an embedding yet")

    ranking_ctx = get_user_ranking_context(ctx.conn, ctx.user_id)
    excluded_ids = [str(jid) for jid in (ranking_ctx.dismissed_job_ids | {args.job_id})]

    rows = ctx.conn.execute(
        text(
            """
            SELECT
                j.id::text AS job_id,
                j.title,
                j.company_name,
                j.location_raw,
                j.remote_type,
                j.employment_type,
                j.seniority,
                j.skills,
                j.apply_url,
                j.posted_at,
                GREATEST(0.0, 1.0 - (je.embedding <=> CAST(:seed_embedding AS vector)))
                    AS similarity
            FROM job_embeddings je
            JOIN jobs j ON j.id = je.job_id
            WHERE j.status = 'active'
              AND je.model = :model
              AND j.id != ALL(CAST(:excluded_ids AS uuid[]))
            ORDER BY je.embedding <=> CAST(:seed_embedding AS vector) ASC
            LIMIT :limit
            """
        ),
        {
            "seed_embedding": str(seed_row.embedding_text),
            "model": str(seed_row.model),
            "excluded_ids": excluded_ids,
            "limit": args.limit,
        },
    ).fetchall()

    similar: list[dict[str, Any]] = []
    referenced_ids: set[UUID] = set()
    for idx, r in enumerate(rows, start=1):
        jid = UUID(str(r.job_id))
        referenced_ids.add(jid)
        similar.append(
            {
                "ref": f"J{idx}",
                "job_id": str(jid),
                "title": str(r.title),
                "company_name": str(r.company_name),
                "location_raw": r.location_raw,
                "remote_type": str(r.remote_type),
                "employment_type": str(r.employment_type),
                "seniority": str(r.seniority),
                "skills": list(r.skills or []),
                "similarity": round(float(r.similarity), 4),
                "apply_url": r.apply_url,
                "posted_at": r.posted_at.isoformat() if r.posted_at else None,
            }
        )

    return {"seed_job_id": str(args.job_id), "similar_jobs": similar}, referenced_ids


def _handle_compare_jobs(
    args: CompareJobsArgs,
    ctx: ToolExecutionContext,
) -> tuple[dict[str, Any], set[UUID]]:
    ordered_ids = list(dict.fromkeys(args.job_ids))
    rows = ctx.conn.execute(
        text(
            """
            SELECT
                id, company_name, title, description_text, location_raw,
                remote_type, employment_type, seniority, skills,
                salary_min, salary_max, salary_currency, apply_url, posted_at
            FROM jobs
            WHERE id = ANY(CAST(:job_ids AS uuid[]))
            """
        ),
        {"job_ids": [str(jid) for jid in ordered_ids]},
    ).fetchall()

    by_id = {UUID(str(r.id)): r for r in rows}
    missing_ids = [str(jid) for jid in ordered_ids if jid not in by_id]
    if missing_ids:
        raise ToolExecutionError(f"Jobs not found for comparison: {', '.join(missing_ids)}")

    ranking_ctx = get_user_ranking_context(ctx.conn, ctx.user_id)
    profile_skills = ranking_ctx.profile_skills
    profile_skills_lower = {s.strip().lower(): s.strip() for s in profile_skills if s.strip()}

    comparisons: list[dict[str, Any]] = []
    referenced_ids: set[UUID] = set()
    for jid in ordered_ids:
        r = by_id[jid]
        referenced_ids.add(jid)
        job_skills = list(r.skills or [])
        job_skills_lower = {s.strip().lower(): s.strip() for s in job_skills if s.strip()}

        matched = sorted(
            [job_skills_lower[k] for k in profile_skills_lower if k in job_skills_lower],
            key=str.lower,
        )
        missing = sorted(
            [v for k, v in profile_skills_lower.items() if k not in job_skills_lower],
            key=str.lower,
        )
        snippet = " ".join(str(r.description_text).split())[:600]

        comparisons.append(
            {
                "job_id": str(jid),
                "title": str(r.title),
                "company_name": str(r.company_name),
                "location_raw": r.location_raw,
                "remote_type": str(r.remote_type),
                "employment_type": str(r.employment_type),
                "seniority": str(r.seniority),
                "skills": job_skills,
                "matched_profile_skills": matched,
                "missing_profile_skills": missing,
                "salary_min": int(r.salary_min) if r.salary_min is not None else None,
                "salary_max": int(r.salary_max) if r.salary_max is not None else None,
                "salary_currency": r.salary_currency,
                "apply_url": r.apply_url,
                "posted_at": r.posted_at.isoformat() if r.posted_at else None,
                "description_snippet": _wrap_untrusted_posting(snippet),
            }
        )

    return {
        "profile_skills": profile_skills,
        "comparisons": comparisons,
    }, referenced_ids


def _handle_get_user_profile(
    _args: GetUserProfileArgs,
    ctx: ToolExecutionContext,
) -> tuple[dict[str, Any], set[UUID]]:
    profile = fetch_profile_for_user(ctx.conn, ctx.user_id)
    if profile is None:
        raise ToolExecutionError(f"Profile not found for user {ctx.user_id}")

    is_cold_start = not any(
        [
            profile.headline,
            profile.summary,
            profile.skills,
            profile.target_roles,
            profile.preferred_locations,
        ]
    )
    payload = profile.model_dump(mode="json")
    payload["is_cold_start"] = is_cold_start
    if is_cold_start:
        payload["note"] = "User profile is currently empty (cold start)."
    return payload, set()


def _handle_update_user_profile(
    args: UpdateUserProfileArgs,
    ctx: ToolExecutionContext,
) -> tuple[dict[str, Any], set[UUID]]:
    fields_set = args.model_fields_set
    if not fields_set:
        raise ToolExecutionError("Provide at least one profile field to update.")

    update_payload = ProfileUpdateRequest.model_validate(
        args.model_dump(include=fields_set)
    )
    updated = update_profile_for_user(
        ctx.conn,
        user_id=ctx.user_id,
        payload=update_payload,
        embedder=ctx.embedder,
    )
    if updated is None:
        raise ToolExecutionError(f"Profile not found for user {ctx.user_id}")

    updated_fields = sorted(fields_set)
    return {
        "updated_fields": updated_fields,
        "summary": f"Updated profile fields ({', '.join(updated_fields)}) to v{updated.version}.",
        "profile": updated.model_dump(mode="json"),
    }, set()


def _record_interaction(
    ctx: ToolExecutionContext,
    *,
    job_id: UUID,
    event: str,
) -> int:
    exists = ctx.conn.execute(
        text("SELECT 1 FROM jobs WHERE id = CAST(:job_id AS uuid)"),
        {"job_id": str(job_id)},
    ).fetchone()
    if exists is None:
        raise ToolExecutionError(f"Job {job_id} not found")

    interaction_id = ctx.conn.execute(
        text(
            """
            INSERT INTO job_interactions (user_id, job_id, event)
            VALUES (CAST(:user_id AS uuid), CAST(:job_id AS uuid), :event)
            RETURNING id
            """
        ),
        {
            "user_id": str(ctx.user_id),
            "job_id": str(job_id),
            "event": event,
        },
    ).scalar_one()
    return int(interaction_id)


def _handle_save_job(
    args: SaveJobArgs,
    ctx: ToolExecutionContext,
) -> tuple[dict[str, Any], set[UUID]]:
    interaction_id = _record_interaction(ctx, job_id=args.job_id, event="saved")
    return {
        "saved": True,
        "job_id": str(args.job_id),
        "interaction_id": interaction_id,
    }, {args.job_id}


def _handle_dismiss_job(
    args: DismissJobArgs,
    ctx: ToolExecutionContext,
) -> tuple[dict[str, Any], set[UUID]]:
    interaction_id = _record_interaction(ctx, job_id=args.job_id, event="dismissed")
    return {
        "dismissed": True,
        "job_id": str(args.job_id),
        "interaction_id": interaction_id,
    }, {args.job_id}


def _handle_list_saved_jobs(
    args: ListSavedJobsArgs,
    ctx: ToolExecutionContext,
) -> tuple[dict[str, Any], set[UUID]]:
    rows = ctx.conn.execute(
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
                j.id::text AS job_id,
                j.title,
                j.company_name,
                j.location_raw,
                j.remote_type,
                j.employment_type,
                j.seniority,
                j.skills,
                j.apply_url,
                l.saved_at
            FROM latest_save_or_dismiss l
            JOIN jobs j ON j.id = l.job_id
            WHERE l.event = 'saved'
              AND j.status = 'active'
            ORDER BY l.saved_at DESC
            LIMIT :limit
            """
        ),
        {"user_id": str(ctx.user_id), "limit": args.limit},
    ).fetchall()

    saved_jobs: list[dict[str, Any]] = []
    referenced_ids: set[UUID] = set()
    for r in rows:
        jid = UUID(str(r.job_id))
        referenced_ids.add(jid)
        saved_jobs.append(
            {
                "job_id": str(jid),
                "title": str(r.title),
                "company_name": str(r.company_name),
                "location_raw": r.location_raw,
                "remote_type": str(r.remote_type),
                "employment_type": str(r.employment_type),
                "seniority": str(r.seniority),
                "skills": list(r.skills or []),
                "apply_url": r.apply_url,
                "saved_at": r.saved_at.isoformat() if r.saved_at else None,
            }
        )

    return {"saved_jobs": saved_jobs, "count": len(saved_jobs)}, referenced_ids


class ToolRegistry:
    """Registry exposing V1 `LLMToolSpec` schemas and executing validated tool calls."""

    def __init__(self) -> None:
        self._tools: dict[str, _RegisteredTool] = {}
        self._register_defaults()

    def _register(
        self,
        *,
        name: str,
        description: str,
        args_model: type[BaseModel],
        handler: Callable[[Any, ToolExecutionContext], tuple[dict[str, Any], set[UUID]]],
    ) -> None:
        self._tools[name] = _RegisteredTool(
            name=name,
            description=description,
            args_model=args_model,
            handler=handler,
        )

    def _register_defaults(self) -> None:
        self._register(
            name="search_jobs",
            description=(
                "Search active tech jobs using hybrid full-text + semantic retrieval, "
                "automatically personalized with the user's profile and excluding dismissed jobs. "
                "Use whenever the user asks to find, discover, or filter job opportunities."
            ),
            args_model=SearchJobsArgs,
            handler=_handle_search_jobs,
        )
        self._register(
            name="get_job_details",
            description=(
                "Fetch full metadata and description for a single job_id. "
                "Use when the user asks detailed questions about a specific job posting."
            ),
            args_model=GetJobDetailsArgs,
            handler=_handle_get_job_details,
        )
        self._register(
            name="find_similar_jobs",
            description=(
                "Find active jobs semantically similar to a seed job_id using pgvector "
                "cosine distance, automatically excluding dismissed jobs."
            ),
            args_model=FindSimilarJobsArgs,
            handler=_handle_find_similar_jobs,
        )
        self._register(
            name="compare_jobs",
            description=(
                "Compare 2 to 5 job postings side by side against the user's profile skills, "
                "highlighting matched skills, missing skills, location, seniority, and pay."
            ),
            args_model=CompareJobsArgs,
            handler=_handle_compare_jobs,
        )
        self._register(
            name="get_user_profile",
            description=(
                "Read the authenticated user's profile (skills, target roles, seniority, "
                "preferred locations, remote preference). Use before tailoring advice or "
                "checking cold start."
            ),
            args_model=GetUserProfileArgs,
            handler=_handle_get_user_profile,
        )
        self._register(
            name="update_user_profile",
            description=(
                "Persist updates to the user's profile (skills, target_roles, locations, "
                "seniority, remote_preference, headline, summary) and recompute their "
                "profile embedding. Use when the user shares new preferences or "
                "background details."
            ),
            args_model=UpdateUserProfileArgs,
            handler=_handle_update_user_profile,
        )
        self._register(
            name="save_job",
            description="Bookmark/save a job_id for the user in job_interactions.",
            args_model=SaveJobArgs,
            handler=_handle_save_job,
        )
        self._register(
            name="dismiss_job",
            description=(
                "Dismiss/hide a job_id for the user so it is excluded from future searches."
            ),
            args_model=DismissJobArgs,
            handler=_handle_dismiss_job,
        )
        self._register(
            name="list_saved_jobs",
            description="List the user's currently saved active jobs (excluding dismissed ones).",
            args_model=ListSavedJobsArgs,
            handler=_handle_list_saved_jobs,
        )

    @property
    def tool_names(self) -> tuple[str, ...]:
        """Return registered tool names in deterministic registration order."""
        return tuple(self._tools.keys())

    def get_tool_specs(self) -> list[LLMToolSpec]:
        """Export normalized `LLMToolSpec` definitions generated from each Pydantic input model."""
        return [
            LLMToolSpec(
                name=tool.name,
                description=tool.description,
                parameters=normalize_tool_schema(tool.args_model.model_json_schema()),
            )
            for tool in self._tools.values()
        ]

    async def execute(
        self,
        tool_name: str,
        raw_arguments: dict[str, Any] | str,
        ctx: ToolExecutionContext,
    ) -> ToolExecutionOutcome:
        """Validate tool args, run handler, and return structured JSON even on errors."""
        t0 = time.perf_counter()
        tool = self._tools.get(tool_name)
        if tool is None:
            err = f"Unknown tool: {tool_name}"
            lat = int(round((time.perf_counter() - t0) * 1000.0))
            log_tool_call(tool_name=tool_name, latency_ms=lat, ok=False, error=err)
            return ToolExecutionOutcome(
                tool_name=tool_name,
                payload={"error": err},
                latency_ms=lat,
                error=err,
            )

        try:
            parsed_raw = (
                json.loads(raw_arguments)
                if isinstance(raw_arguments, str)
                else raw_arguments
            )
            if not isinstance(parsed_raw, dict):
                raise ValueError("Tool arguments must be a JSON object")
            validated_args = tool.args_model.model_validate(parsed_raw)
        except (ValueError, json.JSONDecodeError, ValidationError) as exc:
            err = f"Invalid arguments for {tool_name}: {exc}"
            lat = int(round((time.perf_counter() - t0) * 1000.0))
            log_tool_call(tool_name=tool_name, latency_ms=lat, ok=False, error=err)
            return ToolExecutionOutcome(
                tool_name=tool_name,
                payload={"error": err},
                latency_ms=lat,
                error=err,
            )

        try:
            payload, referenced_ids = tool.handler(validated_args, ctx)
            lat = int(round((time.perf_counter() - t0) * 1000.0))
            log_tool_call(tool_name=tool_name, latency_ms=lat, ok=True)
            return ToolExecutionOutcome(
                tool_name=tool_name,
                payload=payload,
                latency_ms=lat,
                error=None,
                referenced_job_ids=referenced_ids,
            )
        except ToolExecutionError as exc:
            err = str(exc)
            lat = int(round((time.perf_counter() - t0) * 1000.0))
            log_tool_call(tool_name=tool_name, latency_ms=lat, ok=False, error=err)
            return ToolExecutionOutcome(
                tool_name=tool_name,
                payload={"error": err},
                latency_ms=lat,
                error=err,
            )
