"""Normalization schemas, HTML sanitization, content hashing, and adapter protocol."""

import hashlib
import html as html_lib
import json
import re
from datetime import datetime
from typing import Any, Protocol, runtime_checkable

from bs4 import BeautifulSoup
from pydantic import BaseModel, Field

from app.ingestion.enrich import EmploymentType, RemoteType, SeniorityLevel


class CompanyRecord(BaseModel):
    """Subset of `companies` row fields passed to ingestion adapters."""

    id: int
    source: str
    board_token: str
    name: str
    website: str | None = None
    active: bool = True


class RawJob(BaseModel):
    """Raw job payload container returned by a `SourceAdapter`."""

    external_id: str
    payload: dict[str, Any]


class NormalizedJob(BaseModel):
    """Canonical job schema aligned with the `jobs` PostgreSQL table."""

    source: str
    external_id: str
    company_id: int
    company_name: str
    title: str
    description_text: str
    location_raw: str | None = None
    city: str | None = None
    country: str | None = None
    remote_type: RemoteType = "unknown"
    employment_type: EmploymentType = "unknown"
    seniority: SeniorityLevel = "unknown"
    department: str | None = None
    skills: list[str] = Field(default_factory=list)
    salary_min: int | None = None
    salary_max: int | None = None
    salary_currency: str | None = None
    apply_url: str | None = None
    posted_at: datetime | None = None
    content_hash: str
    raw: dict[str, Any] = Field(default_factory=dict)


@runtime_checkable
class SourceAdapter(Protocol):
    """Contract that every ATS/job-board ingestion adapter must implement."""

    source: str

    def fetch_board(self, company: CompanyRecord) -> list[RawJob]:
        """Fetch raw job postings for a single company board."""
        ...

    def normalize(self, raw: RawJob, company: CompanyRecord) -> NormalizedJob:
        """Transform a `RawJob` into a validated `NormalizedJob`."""
        ...


def strip_html(raw_html: str | None) -> str:
    """Sanitize untrusted HTML job descriptions into clean, readable plain text.

    Strips `<script>`, `<style>`, and `<noscript>` tags, decodes HTML entities
    (including double-escaped tags common in ATS APIs), preserves line breaks,
    and collapses excessive whitespace.
    """
    if not raw_html:
        return ""

    text_input = raw_html
    if "&lt;" in text_input or "&gt;" in text_input:
        text_input = html_lib.unescape(text_input)

    soup = BeautifulSoup(text_input, "html.parser")
    for tag in soup(["script", "style", "noscript"]):
        tag.decompose()

    extracted = soup.get_text(separator="\n")
    extracted = html_lib.unescape(extracted)

    # Normalize horizontal whitespace per line and collapse 3+ newlines to 2.
    lines = [re.sub(r"[ \t\r\f\v]+", " ", line).strip() for line in extracted.splitlines()]
    collapsed = "\n".join(lines)
    collapsed = re.sub(r"\n{3,}", "\n\n", collapsed)
    return collapsed.strip()


def compute_content_hash(
    *,
    title: str,
    description_text: str,
    location_raw: str | None = None,
    remote_type: RemoteType = "unknown",
    employment_type: EmploymentType = "unknown",
    seniority: SeniorityLevel = "unknown",
    skills: list[str] | None = None,
    salary_min: int | None = None,
    salary_max: int | None = None,
    salary_currency: str | None = None,
    apply_url: str | None = None,
) -> str:
    """Compute a deterministic SHA-256 hex digest over canonical job fields."""
    canonical = {
        "title": title.strip(),
        "description_text": description_text.strip(),
        "location_raw": location_raw.strip() if location_raw else None,
        "remote_type": remote_type,
        "employment_type": employment_type,
        "seniority": seniority,
        "skills": sorted(set(skills or [])),
        "salary_min": salary_min,
        "salary_max": salary_max,
        "salary_currency": salary_currency.strip().upper() if salary_currency else None,
        "apply_url": apply_url.strip() if apply_url else None,
    }
    encoded = json.dumps(canonical, sort_keys=True, ensure_ascii=False).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()
