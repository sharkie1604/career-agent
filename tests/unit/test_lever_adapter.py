"""Unit tests for `LeverAdapter` fetching, retry behavior, and normalization."""

import json
from datetime import UTC, datetime

import httpx
import pytest

from app.ingestion.adapters.lever import LeverAdapter
from app.ingestion.normalize import CompanyRecord, RawJob


def _sample_lever_company() -> CompanyRecord:
    return CompanyRecord(
        id=99,
        source="lever",
        board_token="plaid",
        name="Plaid",
        website="https://plaid.com",
    )


def test_lever_normalize_extracts_nested_categories_lists_and_epoch() -> None:
    """Verify `LeverAdapter.normalize` parses description, lists, categories, and createdAt."""
    adapter = LeverAdapter()
    company = _sample_lever_company()
    created_ms = 1733011200000  # 2024-12-01T00:00:00Z

    raw = RawJob(
        external_id="lever-uuid-123",
        payload={
            "id": "lever-uuid-123",
            "text": "Software Engineer Intern",
            "description": "<p>Join our core API team.</p>",
            "lists": [
                {
                    "text": "Requirements",
                    "content": "<ul><li>Python and FastAPI</li><li>PostgreSQL</li></ul>",
                }
            ],
            "additional": "<p>Equal opportunity employer.</p>",
            "categories": {
                "commitment": "Internship",
                "location": "Bengaluru, India",
                "team": "Core Infrastructure",
            },
            "workplaceType": "hybrid",
            "hostedUrl": "https://jobs.lever.co/plaid/lever-uuid-123",
            "createdAt": created_ms,
        },
    )

    job = adapter.normalize(raw, company)

    assert job.source == "lever"
    assert job.external_id == "lever-uuid-123"
    assert job.company_id == 99
    assert job.company_name == "Plaid"
    assert job.title == "Software Engineer Intern"
    assert "Join our core API team." in job.description_text
    assert "Requirements" in job.description_text
    assert "Python and FastAPI" in job.description_text
    assert "Equal opportunity employer." in job.description_text
    assert "<p>" not in job.description_text
    assert job.city == "Bengaluru"
    assert job.country == "India"
    assert job.employment_type == "internship"
    assert job.seniority == "intern"
    assert job.remote_type == "hybrid"
    assert job.department == "Core Infrastructure"
    assert job.skills == ["FastAPI", "PostgreSQL", "Python"]
    assert job.apply_url == "https://jobs.lever.co/plaid/lever-uuid-123"
    assert job.posted_at == datetime.fromtimestamp(created_ms / 1000.0, tz=UTC)
    assert len(job.content_hash) == 64


def test_lever_fetch_board_does_not_retry_404() -> None:
    """Verify permanent 404 responses fail immediately without retrying."""
    attempts = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal attempts
        attempts += 1
        return httpx.Response(404, json={"ok": False})

    client = httpx.Client(transport=httpx.MockTransport(handler))
    adapter = LeverAdapter(client=client)

    with pytest.raises(httpx.HTTPStatusError):
        adapter.fetch_board(_sample_lever_company())

    assert attempts == 1


def test_lever_fetch_board_retries_transient_503() -> None:
    """Verify transient 503 responses are retried and succeed when recovered."""
    attempts = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            return httpx.Response(503, text="Service Unavailable")
        payload = [{"id": "lv-1", "text": "Backend Engineer"}]
        return httpx.Response(
            200,
            content=json.dumps(payload).encode("utf-8"),
            headers={"content-type": "application/json"},
        )

    client = httpx.Client(transport=httpx.MockTransport(handler))
    adapter = LeverAdapter(client=client)

    raw_jobs = adapter.fetch_board(_sample_lever_company())

    assert attempts == 2
    assert len(raw_jobs) == 1
    assert raw_jobs[0].external_id == "lv-1"
