"""Unit tests for `GreenhouseAdapter` fetching, retry behavior, and normalization."""

import json

import httpx
import pytest

from app.ingestion.adapters.greenhouse import GreenhouseAdapter
from app.ingestion.normalize import CompanyRecord, RawJob


def _sample_company() -> CompanyRecord:
    return CompanyRecord(
        id=42,
        source="greenhouse",
        board_token="razorpay",
        name="Razorpay",
        website="https://razorpay.com",
    )


def test_greenhouse_normalize_extracts_and_enriches_fields() -> None:
    """Verify `GreenhouseAdapter.normalize` strips HTML and enriches metadata."""
    adapter = GreenhouseAdapter()
    company = _sample_company()
    raw = RawJob(
        external_id="987654",
        payload={
            "id": 987654,
            "title": "SDE-1 Backend Engineer",
            "content": (
                "&lt;p&gt;Build scalable payment APIs with Python, FastAPI, "
                "and PostgreSQL on AWS.&lt;/p&gt;"
            ),
            "location": {"name": "Hybrid - Bangalore, India"},
            "departments": [{"id": 10, "name": "Payments Platform"}],
            "absolute_url": "https://boards.greenhouse.io/razorpay/jobs/987654",
            "updated_at": "2026-12-01T10:30:00+05:30",
        },
    )

    job = adapter.normalize(raw, company)

    assert job.source == "greenhouse"
    assert job.external_id == "987654"
    assert job.company_id == 42
    assert job.company_name == "Razorpay"
    assert job.title == "SDE-1 Backend Engineer"
    assert "Build scalable payment APIs" in job.description_text
    assert "<p>" not in job.description_text
    assert job.city == "Bengaluru"
    assert job.country == "India"
    assert job.remote_type == "hybrid"
    assert job.seniority == "junior"
    assert job.department == "Payments Platform"
    assert job.skills == ["AWS", "FastAPI", "PostgreSQL", "Python"]
    assert job.apply_url == "https://boards.greenhouse.io/razorpay/jobs/987654"
    assert job.posted_at is not None
    assert len(job.content_hash) == 64


def test_greenhouse_fetch_board_does_not_retry_404() -> None:
    """Verify permanent 404 responses fail immediately without retrying."""
    attempts = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal attempts
        attempts += 1
        return httpx.Response(404, json={"error": "Not Found"})

    client = httpx.Client(transport=httpx.MockTransport(handler))
    adapter = GreenhouseAdapter(client=client)

    with pytest.raises(httpx.HTTPStatusError):
        adapter.fetch_board(_sample_company())

    assert attempts == 1


def test_greenhouse_fetch_board_retries_transient_503() -> None:
    """Verify transient 503 responses are retried and succeed when recovered."""
    attempts = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            return httpx.Response(503, text="Service Unavailable")
        payload = {
            "jobs": [
                {"id": 111, "title": "Backend Intern", "content": "<p>Python</p>"},
            ]
        }
        return httpx.Response(
            200,
            content=json.dumps(payload).encode("utf-8"),
            headers={"content-type": "application/json"},
        )

    client = httpx.Client(transport=httpx.MockTransport(handler))
    adapter = GreenhouseAdapter(client=client)

    raw_jobs = adapter.fetch_board(_sample_company())

    assert attempts == 2
    assert len(raw_jobs) == 1
    assert raw_jobs[0].external_id == "111"
