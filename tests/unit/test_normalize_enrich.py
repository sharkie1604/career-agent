"""Unit tests for HTML sanitization, rule-based enrichment, and content hashing."""

import pytest
from pydantic import ValidationError

from app.ingestion.enrich import (
    enrich_job_fields,
    extract_skills,
    infer_employment_type,
    infer_remote_type,
    infer_seniority,
    parse_location,
)
from app.ingestion.normalize import NormalizedJob, compute_content_hash, strip_html


def test_strip_html_removes_scripts_styles_and_decodes_entities() -> None:
    """Verify `strip_html` removes unsafe tags, decodes entities, and normalizes spacing."""
    raw = (
        "<style>.x{color:red}</style>"
        "<script>alert('xss')</script>"
        "&lt;p&gt;Build &amp; scale APIs.&lt;/p&gt;"
        "<ul><li>Python</li>   <li>PostgreSQL</li></ul>\n\n\n\n<p>Apply now!</p>"
    )
    cleaned = strip_html(raw)

    assert "alert" not in cleaned
    assert "color:red" not in cleaned
    assert cleaned == "Build & scale APIs.\nPython\n\nPostgreSQL\n\nApply now!"
    assert strip_html(None) == ""


@pytest.mark.parametrize(
    ("title", "location_raw", "desc", "expected"),
    [
        ("Backend Engineer", "Hybrid - Bengaluru", "Work on services", "hybrid"),
        ("Software Engineer", "Remote (India)", "Distributed team", "remote"),
        ("Platform Engineer", "San Francisco, CA", "This is a 100% remote role.", "remote"),
        ("Systems Engineer", "Pune, India", "This position is not remote.", "unknown"),
        ("Frontend Engineer", "On-site, Mumbai", "Collaborate in person", "onsite"),
        ("Product Engineer", "Hyderabad, India", "Build great products", "unknown"),
    ],
)
def test_infer_remote_type(
    title: str,
    location_raw: str | None,
    desc: str,
    expected: str,
) -> None:
    """Verify remote_type inference across title, location, and description signals."""
    assert infer_remote_type(title, location_raw, desc) == expected


@pytest.mark.parametrize(
    ("title", "emp_raw", "desc", "expected"),
    [
        ("Software Engineer Intern", None, "Summer internship", "internship"),
        ("Backend Engineer", "Full-time", "Standard benefits", "full_time"),
        ("ML Contractor", "Contract", "6 month engagement", "contract"),
        ("QA Analyst", "Part-Time", "20 hours per week", "part_time"),
        ("Data Engineer", None, "Join our data platform team", "unknown"),
    ],
)
def test_infer_employment_type(
    title: str,
    emp_raw: str | None,
    desc: str,
    expected: str,
) -> None:
    """Verify employment_type inference across raw metadata and title."""
    assert infer_employment_type(title, emp_raw, desc) == expected


@pytest.mark.parametrize(
    ("title", "desc", "expected"),
    [
        ("Software Engineer Intern", "", "intern"),
        ("SDE-1 (Backend)", "", "junior"),
        ("Junior Data Analyst", "", "junior"),
        ("SDE-2, Platform", "", "mid"),
        ("Senior Backend Engineer", "", "senior"),
        ("Staff Software Engineer", "", "lead"),
        ("Engineering Manager", "", "lead"),
        ("Software Engineer", "Great for 0-2 years of experience.", "junior"),
        ("Software Engineer", "Build backend services.", "unknown"),
    ],
)
def test_infer_seniority(title: str, desc: str, expected: str) -> None:
    """Verify seniority inference from titles and fallback experience signals."""
    assert infer_seniority(title, desc) == expected


@pytest.mark.parametrize(
    ("location_raw", "expected"),
    [
        ("Bangalore, Karnataka, India", ("Bengaluru", "India")),
        ("Hybrid - Bengaluru", ("Bengaluru", "India")),
        ("Hyderabad, IN", ("Hyderabad", "India")),
        ("Gurgaon, Haryana", ("Gurugram", "India")),
        ("Noida, UP", ("Noida", "India")),
        ("New Delhi, India", ("Delhi NCR", "India")),
        ("Remote (India)", (None, "India")),
        ("San Francisco, CA", ("San Francisco", "United States")),
        ("London, UK", ("London", "United Kingdom")),
        (None, (None, None)),
    ],
)
def test_parse_location(location_raw: str | None, expected: tuple[str | None, str | None]) -> None:
    """Verify Indian hub normalization, international hubs, and remote-country strings."""
    assert parse_location(location_raw) == expected


def test_extract_skills_aliases_and_boundary_safety() -> None:
    """Verify alias normalization, deduplication, and zero false-positive substring matches."""
    title = "Senior Backend Engineer (Python / FastAPI)"
    desc = (
        "At Google, we build with Postgres, PostgreSQL, Node.js, k8s, and CI/CD pipelines. "
        "Experience with React and REST APIs is a plus. We do not use Go or C."
    )
    skills = extract_skills(title, desc)

    assert "Python" in skills
    assert "FastAPI" in skills
    assert "PostgreSQL" in skills
    assert "Node.js" in skills
    assert "Kubernetes" in skills
    assert "CI/CD" in skills
    assert "React" in skills
    assert skills.count("PostgreSQL") == 1

    # Verify boundary-sensitive skills
    desc_false_positives = "Join Google to build React apps with CI/CD and Django."
    fp_skills = extract_skills("Software Engineer", desc_false_positives)
    assert "Go" not in fp_skills
    assert "C" not in fp_skills


def test_enrich_job_fields_combines_all_extractors() -> None:
    """Verify `enrich_job_fields` returns a complete, consistent enrichment bundle."""
    enriched = enrich_job_fields(
        title="SDE-1 Backend Engineer",
        location_raw="Hybrid - Bangalore, India",
        description_text="Build FastAPI microservices with PostgreSQL and Docker.",
        employment_raw="Full-time",
    )
    assert enriched.city == "Bengaluru"
    assert enriched.country == "India"
    assert enriched.remote_type == "hybrid"
    assert enriched.employment_type == "full_time"
    assert enriched.seniority == "junior"
    assert enriched.skills == ["Docker", "FastAPI", "PostgreSQL"]


def test_compute_content_hash_determinism_and_sensitivity() -> None:
    """Verify SHA-256 content hash is deterministic across skill order and detects edits."""
    h1 = compute_content_hash(
        title="Backend Engineer",
        description_text="Build APIs",
        location_raw="Bengaluru",
        remote_type="hybrid",
        employment_type="full_time",
        seniority="mid",
        skills=["Python", "PostgreSQL"],
        salary_currency="inr",
    )
    h2 = compute_content_hash(
        title=" Backend Engineer ",
        description_text="Build APIs",
        location_raw="Bengaluru",
        remote_type="hybrid",
        employment_type="full_time",
        seniority="mid",
        skills=["PostgreSQL", "Python", "Python"],
        salary_currency="INR",
    )
    h3 = compute_content_hash(
        title="Senior Backend Engineer",
        description_text="Build APIs",
        location_raw="Bengaluru",
        remote_type="hybrid",
        employment_type="full_time",
        seniority="senior",
        skills=["Python", "PostgreSQL"],
        salary_currency="INR",
    )

    assert h1 == h2
    assert len(h1) == 64
    assert h1 != h3


def test_normalized_job_rejects_invalid_enum_literals() -> None:
    """Verify NormalizedJob enforces Postgres CHECK-matching literal values."""
    with pytest.raises(ValidationError):
        NormalizedJob(
            source="greenhouse",
            external_id="123",
            company_id=1,
            company_name="Acme",
            title="Engineer",
            description_text="Build systems",
            remote_type="anywhere",  # type: ignore[arg-type]
            content_hash="abc",
        )
