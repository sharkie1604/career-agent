"""Incremental job ingestion sync engine with safe expiry and audit logging."""

import argparse
import json
import sys
import time
from dataclasses import dataclass, field
from datetime import UTC, datetime

import structlog
from sqlalchemy import Connection, Engine, text

from app.db.session import get_engine
from app.ingestion.adapters.greenhouse import GreenhouseAdapter
from app.ingestion.adapters.lever import LeverAdapter
from app.ingestion.normalize import CompanyRecord, NormalizedJob, SourceAdapter

logger = structlog.get_logger(__name__)

FETCH_ACTIVE_COMPANIES_SQL = text(
    """
    SELECT id, source, board_token, name, website, active
    FROM companies
    WHERE source = :source AND active = TRUE
    ORDER BY id ASC
    """
)

INSERT_RUN_SQL = text(
    """
    INSERT INTO ingestion_runs (source, started_at, status)
    VALUES (:source, :started_at, 'running')
    RETURNING id
    """
)

FINISH_RUN_SQL = text(
    """
    UPDATE ingestion_runs
    SET
        finished_at  = :finished_at,
        jobs_seen    = :jobs_seen,
        jobs_new     = :jobs_new,
        jobs_updated = :jobs_updated,
        jobs_expired = :jobs_expired,
        errors       = :errors,
        status       = :status,
        notes        = :notes
    WHERE id = :run_id
    """
)

FETCH_EXISTING_BOARD_JOBS_SQL = text(
    """
    SELECT external_id, content_hash, status
    FROM jobs
    WHERE source = :source AND company_id = :company_id
    """
)

UPSERT_JOB_FULL_SQL = text(
    """
    INSERT INTO jobs (
        source, external_id, company_id, company_name, title, description_text,
        location_raw, city, country, remote_type, employment_type, seniority,
        department, skills, salary_min, salary_max, salary_currency,
        apply_url, posted_at, first_seen_at, last_seen_at, status, expired_at,
        content_hash, raw
    )
    VALUES (
        :source, :external_id, :company_id, :company_name, :title, :description_text,
        :location_raw, :city, :country, :remote_type, :employment_type, :seniority,
        :department, :skills, :salary_min, :salary_max, :salary_currency,
        :apply_url, :posted_at, :now_ts, :now_ts, 'active', NULL,
        :content_hash, CAST(:raw_json AS jsonb)
    )
    ON CONFLICT (source, external_id) DO UPDATE
    SET
        company_id       = EXCLUDED.company_id,
        company_name     = EXCLUDED.company_name,
        title            = EXCLUDED.title,
        description_text = EXCLUDED.description_text,
        location_raw     = EXCLUDED.location_raw,
        city             = EXCLUDED.city,
        country          = EXCLUDED.country,
        remote_type      = EXCLUDED.remote_type,
        employment_type  = EXCLUDED.employment_type,
        seniority        = EXCLUDED.seniority,
        department       = EXCLUDED.department,
        skills           = EXCLUDED.skills,
        salary_min       = EXCLUDED.salary_min,
        salary_max       = EXCLUDED.salary_max,
        salary_currency  = EXCLUDED.salary_currency,
        apply_url        = EXCLUDED.apply_url,
        posted_at        = EXCLUDED.posted_at,
        last_seen_at     = EXCLUDED.last_seen_at,
        status           = 'active',
        expired_at       = NULL,
        content_hash     = EXCLUDED.content_hash,
        raw              = EXCLUDED.raw
    """
)

HEARTBEAT_JOB_SQL = text(
    """
    UPDATE jobs
    SET last_seen_at = :now_ts
    WHERE source = :source AND external_id = :external_id
    """
)

COUNT_WOULD_EXPIRE_SQL = text(
    """
    SELECT count(*)
    FROM jobs
    WHERE company_id = :company_id
      AND source = :source
      AND status = 'active'
      AND last_seen_at < :run_started_at
    """
)

EXPIRE_STALE_JOBS_SQL = text(
    """
    UPDATE jobs
    SET status = 'expired',
        expired_at = :now_ts
    WHERE company_id = :company_id
      AND source = :source
      AND status = 'active'
      AND last_seen_at < :run_started_at
    """
)


@dataclass
class BoardSyncResult:
    """Counters and notes produced by syncing a single company board."""

    jobs_seen: int = 0
    jobs_new: int = 0
    jobs_updated: int = 0
    jobs_expired: int = 0
    guard_note: str | None = None


@dataclass
class IngestionSummary:
    """Aggregate summary for an entire ingestion run across all boards."""

    run_id: int
    source: str
    companies_processed: int = 0
    jobs_seen: int = 0
    jobs_new: int = 0
    jobs_updated: int = 0
    jobs_expired: int = 0
    errors: int = 0
    status: str = "completed"
    notes: list[str] = field(default_factory=list)


def sync_board_jobs(
    conn: Connection,
    *,
    company: CompanyRecord,
    jobs: list[NormalizedJob],
    run_started_at: datetime,
) -> BoardSyncResult:
    """Incrementally upsert a board's jobs and expire stale postings with a 50% safety guard."""
    now_ts = datetime.now(UTC)
    if now_ts < run_started_at:
        now_ts = run_started_at

    existing_rows = conn.execute(
        FETCH_EXISTING_BOARD_JOBS_SQL,
        {"source": company.source, "company_id": company.id},
    ).fetchall()

    existing_by_ext: dict[str, tuple[str | None, str]] = {
        str(row[0]): (row[1], str(row[2])) for row in existing_rows
    }
    total_active_before = sum(1 for _, (_, status) in existing_by_ext.items() if status == "active")

    result = BoardSyncResult(jobs_seen=len(jobs))

    for job in jobs:
        prev = existing_by_ext.get(job.external_id)
        if prev is not None and prev[0] == job.content_hash and prev[1] == "active":
            # Content unchanged and active: touch only last_seen_at.
            conn.execute(
                HEARTBEAT_JOB_SQL,
                {"now_ts": now_ts, "source": job.source, "external_id": job.external_id},
            )
            continue

        params = {
            "source": job.source,
            "external_id": job.external_id,
            "company_id": job.company_id,
            "company_name": job.company_name,
            "title": job.title,
            "description_text": job.description_text,
            "location_raw": job.location_raw,
            "city": job.city,
            "country": job.country,
            "remote_type": job.remote_type,
            "employment_type": job.employment_type,
            "seniority": job.seniority,
            "department": job.department,
            "skills": job.skills,
            "salary_min": job.salary_min,
            "salary_max": job.salary_max,
            "salary_currency": job.salary_currency,
            "apply_url": job.apply_url,
            "posted_at": job.posted_at,
            "now_ts": now_ts,
            "content_hash": job.content_hash,
            "raw_json": json.dumps(job.raw),
        }
        conn.execute(UPSERT_JOB_FULL_SQL, params)

        if prev is None:
            result.jobs_new += 1
        else:
            result.jobs_updated += 1

    # Safe expiry + 50% safety guard.
    would_expire = int(
        conn.execute(
            COUNT_WOULD_EXPIRE_SQL,
            {
                "company_id": company.id,
                "source": company.source,
                "run_started_at": run_started_at,
            },
        ).scalar_one()
    )

    if (
        would_expire > 0
        and total_active_before >= 2
        and (would_expire / total_active_before) > 0.50
    ):
        note = (
            f"50% expiry guard triggered for {company.board_token}: "
            f"{would_expire}/{total_active_before} active jobs missing; expiry aborted."
        )
        logger.warning(
            "expiry_safety_guard_triggered",
            source=company.source,
            board_token=company.board_token,
            would_expire=would_expire,
            total_active_before=total_active_before,
        )
        result.guard_note = note
        return result

    if would_expire > 0:
        expired_res = conn.execute(
            EXPIRE_STALE_JOBS_SQL,
            {
                "now_ts": now_ts,
                "company_id": company.id,
                "source": company.source,
                "run_started_at": run_started_at,
            },
        )
        result.jobs_expired = int(expired_res.rowcount or 0)

    return result


def run_ingestion(
    adapter: SourceAdapter,
    *,
    engine: Engine | None = None,
    limit: int | None = None,
) -> IngestionSummary:
    """Fetch, normalize, and sync all active companies for `adapter.source`."""
    target_engine = engine or get_engine()
    run_started_at = datetime.now(UTC)

    with target_engine.begin() as conn:
        run_id = int(
            conn.execute(
                INSERT_RUN_SQL,
                {"source": adapter.source, "started_at": run_started_at},
            ).scalar_one()
        )
        company_rows = conn.execute(
            FETCH_ACTIVE_COMPANIES_SQL,
            {"source": adapter.source},
        ).fetchall()

    companies = [
        CompanyRecord(
            id=int(r[0]),
            source=str(r[1]),
            board_token=str(r[2]),
            name=str(r[3]),
            website=r[4],
            active=bool(r[5]),
        )
        for r in company_rows
    ]
    if limit is not None:
        companies = companies[:limit]

    summary = IngestionSummary(run_id=run_id, source=adapter.source)

    for idx, company in enumerate(companies):
        if idx > 0:
            time.sleep(0.05)
        board_started_at = datetime.now(UTC)
        try:
            raw_jobs = adapter.fetch_board(company)
            normalized_jobs = [adapter.normalize(raw, company) for raw in raw_jobs]
            with target_engine.begin() as conn:
                board_res = sync_board_jobs(
                    conn,
                    company=company,
                    jobs=normalized_jobs,
                    run_started_at=board_started_at,
                )
            summary.companies_processed += 1
            summary.jobs_seen += board_res.jobs_seen
            summary.jobs_new += board_res.jobs_new
            summary.jobs_updated += board_res.jobs_updated
            summary.jobs_expired += board_res.jobs_expired
            if board_res.guard_note:
                summary.notes.append(board_res.guard_note)
        except Exception as exc:
            summary.errors += 1
            err_msg = f"{company.board_token}: {type(exc).__name__}: {exc}"
            summary.notes.append(err_msg)
            logger.warning(
                "board_sync_failed",
                source=adapter.source,
                board_token=company.board_token,
                error=str(exc),
            )

    if summary.errors > 0 and summary.companies_processed == 0 and companies:
        summary.status = "failed"

    with target_engine.begin() as conn:
        conn.execute(
            FINISH_RUN_SQL,
            {
                "run_id": run_id,
                "finished_at": datetime.now(UTC),
                "jobs_seen": summary.jobs_seen,
                "jobs_new": summary.jobs_new,
                "jobs_updated": summary.jobs_updated,
                "jobs_expired": summary.jobs_expired,
                "errors": summary.errors,
                "status": summary.status,
                "notes": "\n".join(summary.notes) if summary.notes else None,
            },
        )

    logger.info(
        "ingestion_run_finished",
        run_id=summary.run_id,
        source=summary.source,
        companies_processed=summary.companies_processed,
        jobs_seen=summary.jobs_seen,
        jobs_new=summary.jobs_new,
        jobs_updated=summary.jobs_updated,
        jobs_expired=summary.jobs_expired,
        errors=summary.errors,
        status=summary.status,
    )
    return summary


def _build_adapters(source: str) -> list[SourceAdapter]:
    registry: dict[str, type[GreenhouseAdapter] | type[LeverAdapter]] = {
        "greenhouse": GreenhouseAdapter,
        "lever": LeverAdapter,
    }
    if source == "all":
        return [GreenhouseAdapter(), LeverAdapter()]
    adapter_cls = registry.get(source)
    if adapter_cls is None:
        raise ValueError(f"Unsupported ingestion source: {source}")
    return [adapter_cls()]


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint for running incremental job ingestion."""
    parser = argparse.ArgumentParser(description="Run CareerAgent job ingestion sync.")
    parser.add_argument(
        "--source",
        default="all",
        choices=["all", "greenhouse", "lever"],
        help="Source adapter to sync (default: all).",
    )
    parser.add_argument("--limit", type=int, default=None, help="Limit number of boards to sync.")
    args = parser.parse_args(argv)

    failed = False
    for adapter in _build_adapters(args.source):
        summary = run_ingestion(adapter, limit=args.limit)
        if summary.status == "failed":
            failed = True
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
