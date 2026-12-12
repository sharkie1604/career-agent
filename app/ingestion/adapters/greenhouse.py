"""Greenhouse public job board API adapter."""

from datetime import datetime
from typing import Any

import httpx
from tenacity import (
    retry,
    retry_if_exception,
    stop_after_attempt,
    wait_exponential_jitter,
)

from app.ingestion.enrich import enrich_job_fields
from app.ingestion.normalize import (
    CompanyRecord,
    NormalizedJob,
    RawJob,
    compute_content_hash,
    strip_html,
)

GREENHOUSE_BOARD_URL = "https://boards-api.greenhouse.io/v1/boards/{board_token}/jobs"
DEFAULT_USER_AGENT = "CareerAgent-JobIndexer/0.1 (+https://github.com/sharkie1604/career-agent)"
DEFAULT_TIMEOUT = httpx.Timeout(connect=5.0, read=15.0, write=5.0, pool=5.0)


def _is_retryable_error(exc: BaseException) -> bool:
    """Retry only transient transport errors, 429 rate limits, and 5xx server errors."""
    if isinstance(exc, (httpx.TimeoutException, httpx.TransportError)):
        return True
    if isinstance(exc, httpx.HTTPStatusError):
        code = exc.response.status_code
        return code == 429 or code >= 500
    return False


def _parse_iso_datetime(value: Any) -> datetime | None:
    """Parse an ISO-8601 timestamp string from Greenhouse, returning None if invalid."""
    if not isinstance(value, str) or not value.strip():
        return None
    try:
        return datetime.fromisoformat(value.strip())
    except ValueError:
        return None


class GreenhouseAdapter:
    """`SourceAdapter` implementation for the Greenhouse Job Board API."""

    source: str = "greenhouse"

    def __init__(self, client: httpx.Client | None = None) -> None:
        self._client = client

    @retry(
        stop=stop_after_attempt(3),
        wait=wait_exponential_jitter(multiplier=0.5, max=8.0, jitter=0.5),
        retry=retry_if_exception(_is_retryable_error),
        reraise=True,
    )
    def _get_board_json(self, board_token: str) -> dict[str, Any]:
        """Fetch board JSON with explicit timeouts, User-Agent, and transient retries."""
        url = GREENHOUSE_BOARD_URL.format(board_token=board_token)
        headers = {"User-Agent": DEFAULT_USER_AGENT, "Accept": "application/json"}
        params = {"content": "true"}

        if self._client is not None:
            response = self._client.get(
                url,
                params=params,
                headers=headers,
                timeout=DEFAULT_TIMEOUT,
            )
            response.raise_for_status()
            data = response.json()
            return data if isinstance(data, dict) else {}

        with httpx.Client(timeout=DEFAULT_TIMEOUT, follow_redirects=True) as client:
            response = client.get(url, params=params, headers=headers)
            response.raise_for_status()
            data = response.json()
            return data if isinstance(data, dict) else {}

    def fetch_board(self, company: CompanyRecord) -> list[RawJob]:
        """Fetch all active postings for a Greenhouse board."""
        data = self._get_board_json(company.board_token)
        raw_jobs = data.get("jobs", [])
        if not isinstance(raw_jobs, list):
            return []

        return [
            RawJob(external_id=str(item["id"]), payload=item)
            for item in raw_jobs
            if isinstance(item, dict) and item.get("id") is not None
        ]

    def normalize(self, raw: RawJob, company: CompanyRecord) -> NormalizedJob:
        """Normalize a raw Greenhouse job payload into a validated `NormalizedJob`."""
        payload = raw.payload
        title = str(payload.get("title") or "").strip()
        description_text = strip_html(payload.get("content"))

        loc_obj = payload.get("location")
        location_raw: str | None = None
        if isinstance(loc_obj, dict) and loc_obj.get("name"):
            location_raw = str(loc_obj["name"]).strip()

        department: str | None = None
        departments = payload.get("departments")
        if isinstance(departments, list) and departments:
            first_dept = departments[0]
            if isinstance(first_dept, dict) and first_dept.get("name"):
                department = str(first_dept["name"]).strip()

        apply_url_raw = payload.get("absolute_url")
        apply_url = str(apply_url_raw).strip() if apply_url_raw else None

        posted_at = _parse_iso_datetime(
            payload.get("updated_at") or payload.get("first_published")
        )

        enriched = enrich_job_fields(
            title=title,
            description_text=description_text,
            location_raw=location_raw,
        )

        content_hash = compute_content_hash(
            title=title,
            description_text=description_text,
            location_raw=location_raw,
            remote_type=enriched.remote_type,
            employment_type=enriched.employment_type,
            seniority=enriched.seniority,
            skills=enriched.skills,
            apply_url=apply_url,
        )

        return NormalizedJob(
            source=self.source,
            external_id=raw.external_id,
            company_id=company.id,
            company_name=company.name,
            title=title,
            description_text=description_text,
            location_raw=location_raw,
            city=enriched.city,
            country=enriched.country,
            remote_type=enriched.remote_type,
            employment_type=enriched.employment_type,
            seniority=enriched.seniority,
            department=department,
            skills=enriched.skills,
            apply_url=apply_url,
            posted_at=posted_at,
            content_hash=content_hash,
            raw=payload,
        )
