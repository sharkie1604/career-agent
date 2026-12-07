"""Unit tests for canonical job embedding text formatting, normalization, and validation."""

import math

import pytest

from app.ingestion.embed import (
    MAX_DESCRIPTION_CHARS,
    format_job_embedding_text,
    format_vector_literal,
    validate_and_normalize_vector,
)


def test_format_job_embedding_text_canonical_template() -> None:
    """Verify canonical template matches Spec Section 5.5 field order and labels."""
    text = format_job_embedding_text(
        title="Backend Engineer",
        company_name="Acme Corp",
        location_raw="Bengaluru, India",
        remote_type="hybrid",
        employment_type="full_time",
        seniority="mid",
        skills=["python", "postgresql", "fastapi"],
        description_text="Build   distributed   search\n\nsystems with pgvector.",
    )

    assert text == (
        "Title: Backend Engineer\n"
        "Company: Acme Corp\n"
        "Location: Bengaluru, India (hybrid)\n"
        "Type: full_time | Level: mid\n"
        "Skills: python, postgresql, fastapi\n"
        "Description: Build distributed search systems with pgvector."
    )


def test_format_job_embedding_text_truncates_description_at_1500_chars() -> None:
    """Verify long descriptions are whitespace-collapsed and truncated to 1500 chars."""
    long_desc = "a" * 2500
    text = format_job_embedding_text(
        title="SWE",
        company_name="Acme",
        location_raw="Remote",
        remote_type="remote",
        employment_type="full_time",
        seniority="junior",
        skills=["python"],
        description_text=long_desc,
    )

    desc_line = text.splitlines()[-1]
    assert desc_line.startswith("Description: ")
    desc_payload = desc_line.removeprefix("Description: ")
    assert len(desc_payload) == MAX_DESCRIPTION_CHARS


def test_format_job_embedding_text_handles_empty_skills_and_missing_location() -> None:
    """Verify empty/None skills and missing location produce clean fallback values."""
    text = format_job_embedding_text(
        title="ML Intern",
        company_name="Startup",
        location_raw=None,
        remote_type="unknown",
        employment_type="internship",
        seniority="intern",
        skills=[],
        description_text="Work on NLP models.",
    )

    assert "Location: Unspecified (unknown)" in text
    assert "Skills: None" in text


def test_validate_and_normalize_vector_l2_normalizes_and_checks_dim() -> None:
    """Verify L2 normalization yields unit norm and wrong dimensions raise ValueError."""
    raw = [3.0, 4.0] + [0.0] * 766
    normalized = validate_and_normalize_vector(raw, expected_dim=768)

    assert len(normalized) == 768
    norm = math.sqrt(sum(x * x for x in normalized))
    assert math.isclose(norm, 1.0, rel_tol=1e-9)
    assert math.isclose(normalized[0], 0.6, rel_tol=1e-9)
    assert math.isclose(normalized[1], 0.8, rel_tol=1e-9)

    with pytest.raises(ValueError, match="dimension mismatch"):
        validate_and_normalize_vector([0.1] * 384, expected_dim=768)

    with pytest.raises(ValueError, match="zero-norm"):
        validate_and_normalize_vector([0.0] * 768, expected_dim=768)


def test_format_vector_literal() -> None:
    """Verify pgvector literal serialization format."""
    assert format_vector_literal([0.5, -0.25, 0.0]) == "[0.5,-0.25,0.0]"
