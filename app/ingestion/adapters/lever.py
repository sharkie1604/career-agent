"""Lever public postings API adapter."""

from datetime import UTC, datetime
from typing import Any

import httpx
from tenacity import (
    retry,
    retry_if_exception,
    stop_after_attempt,
    wait_exponential_jitter,
)

from app.ingestion.adapters.greenhouse import (
    DEFAULT_TIMEOUT,
    DEFAULT_USER_AGENT,
    _is_retryable_error,
)
from app.ingestion.enrich import RemoteType, enrich_job_fields
from app.ingestion.normalize import (
    CompanyRecord,
    NormalizedJob,
    RawJob,
    compute_content_hash,
    strip_html,
)

LEVER_POSTINGS_URL = "https://api.lever.co/v0/postings/{board_token}"


def _parse_epoch_ms(value: Any) -> datetime | None:
    """Convert a Lever millisecond epoch timestamp to a UTC datetime."""
    if not isinstance(value, (int, float)) or value <= 0:
        return None
    try:
        return datetime.fromtimestamp(float(value) / 1000.0, tz=UTC)
    except (OverflowError, OSError, ValueError):
        return None


def _build_lever_description(payload: dict[str, Any]) -> str:
    """Combine Lever description, section lists, and additional blocks into clean text."""
    sections: list[str] = []

    main_desc = payload.get("descriptionPlain") or strip_html(payload.get("description"))
    if isinstance(main_desc, str) and main_desc.strip():
        sections.append(main_desc.strip())

    raw_lists = payload.get("lists")
    if isinstance(raw_lists, list):
        for block in raw_lists:
            if not isinstance(block, dict):
                continue
            heading = str(block.get("text") or "").strip()
            body = strip_html(block.get("content"))
            if heading and body:
                sections.append(f"{heading}\n{body}")
            elif body:
                sections.append(body)

    additional = payload.get("additionalPlain") or strip_html(payload.get("additional"))
    if isinstance(additional, str) and additional.strip():
        sections.append(additional.strip())

    return "\n\n".join(sections)


class LeverAdapter:
    """`SourceAdapter` implementation for the Lever Postings API."""

    source: str = "lever"

    def __init__(self, client: httpx.Client | None = None) -> None:
        self._client = client

    @retry(
        stop=stop_after_attempt(3),
        wait=wait_exponential_jitter(multiplier=0.5, max=8.0, jitter=0.5),
        retry=retry_if_exception(_is_retryable_error),
        reraise=True,
    )
    def _get_postings_json(self, board_token: str) -> list[dict[str, Any]]:
        """Fetch Lever postings JSON with explicit timeouts, User-Agent, and retries."""
        url = LEVER_POSTINGS_URL.format(board_token=board_token)
        headers = {"User-Agent": DEFAULT_USER_AGENT, "Accept": "application/json"}
        params = {"mode": "json"}

        if self._client is not None:
            response = self._client.get(
                url,
                params=params,
                headers=headers,
                timeout=DEFAULT_TIMEOUT,
            )
            response.raise_for_status()
            data = response.json()
            return data if isinstance(data, list) else []

        with httpx.Client(timeout=DEFAULT_TIMEOUT, follow_redirects=True) as client:
            response = client.get(url, params=params, headers=headers)
            response.raise_for_status()
            data = response.json()
            return data if isinstance(data, list) else []

    def fetch_board(self, company: CompanyRecord) -> list[RawJob]:
        """Fetch all active postings for a Lever board."""
        items = self._get_postings_json(company.board_token)
        return [
            RawJob(external_id=str(item["id"]), payload=item)
            for item in items
            if isinstance(item, dict) and item.get("id") is not None
        ]

    def normalize(self, raw: RawJob, company: CompanyRecord) -> NormalizedJob:
        """Normalize a raw Lever posting into a validated `NormalizedJob`."""
        payload = raw.payload
        title = str(payload.get("text") or payload.get("title") or "").strip()
        description_text = _build_lever_description(payload)

        categories = payload.get("categories")
        location_raw: str | None = None
        employment_raw: str | None = None
        department: str | None = None

        if isinstance(categories, dict):
            if categories.get("location"):
                location_raw = str(categories["location"]).strip()
            if categories.get("commitment"):
                employment_raw = str(categories["commitment"]).strip()
            dept_val = categories.get("team") or categories.get("department")
            if dept_val:
                department = str(dept_val).strip()

        apply_raw = payload.get("hostedUrl") or payload.get("applyUrl")
        apply_url = str(apply_raw).strip() if apply_raw else None
        posted_at = _parse_epoch_ms(payload.get("createdAt"))

        enriched = enrich_job_fields(
            title=title,
            description_text=description_text,
            location_raw=location_raw,
            employment_raw=employment_raw,
        )

        remote_type: RemoteType = enriched.remote_type
        workplace_type = str(payload.get("workplaceType") or "").strip().lower()
        if remote_type == "unknown" and workplace_type in {"remote", "hybrid", "onsite"}:
            remote_type = workplace_type  # type: ignore[assignment]

        content_hash = compute_content_hash(
            title=title,
            description_text=description_text,
            location_raw=location_raw,
            remote_type=remote_type,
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
            remote_type=remote_type,
            employment_type=enriched.employment_type,
            seniority=enriched.seniority,
            department=department,
            skills=enriched.skills,
            apply_url=apply_url,
            posted_at=posted_at,
            content_hash=content_hash,
            raw=payload,
        )
