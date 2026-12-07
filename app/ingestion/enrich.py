"""Deterministic, zero-LLM rule-based enrichment for normalized job postings."""

import re
from dataclasses import dataclass
from typing import Literal

RemoteType = Literal["onsite", "hybrid", "remote", "unknown"]
EmploymentType = Literal["full_time", "part_time", "contract", "internship", "unknown"]
SeniorityLevel = Literal["intern", "junior", "mid", "senior", "lead", "unknown"]

_HYBRID_TITLE_LOC_RE = re.compile(r"\bhybrid\b", re.IGNORECASE)
_HYBRID_DESC_RE = re.compile(
    r"\b(?:hybrid\s+(?:work|role|schedule|model|environment)|days?\s+(?:a|per)\s+week\s+in\s+office)\b",
    re.IGNORECASE,
)
_REMOTE_NEGATION_RE = re.compile(r"\b(?:not\s+remote|no\s+remote|non-remote)\b", re.IGNORECASE)
_REMOTE_TITLE_LOC_RE = re.compile(
    r"\b(?:remote|work\s+from\s+home|wfh|distributed|anywhere)\b",
    re.IGNORECASE,
)
_REMOTE_DESC_RE = re.compile(
    r"\b(?:100%\s+remote|fully\s+remote|remote[- ]first|work\s+from\s+anywhere)\b",
    re.IGNORECASE,
)
_ONSITE_TITLE_LOC_RE = re.compile(
    r"\b(?:on-?site|in-?office|in-?person)\b",
    re.IGNORECASE,
)
_ONSITE_DESC_RE = re.compile(
    r"\b(?:fully\s+on-?site|in-?office\s+role|work\s+from\s+(?:our|the)\s+office)\b",
    re.IGNORECASE,
)

_INTERNSHIP_RE = re.compile(
    r"\b(?:intern|internship|co-?op|apprentice(?:ship)?|trainee)\b",
    re.IGNORECASE,
)
_CONTRACT_RE = re.compile(
    r"\b(?:contract(?:or)?|freelance|consulting|fixed[- ]term|c2c|1099)\b",
    re.IGNORECASE,
)
_PART_TIME_RE = re.compile(r"\bpart[- ]time\b", re.IGNORECASE)
_FULL_TIME_RE = re.compile(r"\b(?:full[- ]time|permanent|fte)\b", re.IGNORECASE)

_LEAD_TITLE_RE = re.compile(
    r"\b(?:principal|staff|lead|architect|distinguished|head\s+of|vp|director|"
    r"engineering\s+manager)\b",
    re.IGNORECASE,
)
_SENIOR_TITLE_RE = re.compile(
    r"\b(?:senior|sr\.?|sde[- ]?(?:3|iii)|iii|l5|l6)\b",
    re.IGNORECASE,
)
_JUNIOR_TITLE_RE = re.compile(
    r"\b(?:junior|jr\.?|entry[- ]?level|associate|new\s+grad(?:uate)?|graduate|"
    r"fresher|sde[- ]?(?:1|i)|l3)\b",
    re.IGNORECASE,
)
_MID_TITLE_RE = re.compile(
    r"\b(?:mid[- ]?level|intermediate|sde[- ]?(?:2|ii)|ii|l4)\b",
    re.IGNORECASE,
)

# Normalized city -> (canonical_city, canonical_country)
_CITY_HUBS: dict[str, tuple[str, str]] = {
    # India tech hubs
    "bengaluru": ("Bengaluru", "India"),
    "bangalore": ("Bengaluru", "India"),
    "blr": ("Bengaluru", "India"),
    "hyderabad": ("Hyderabad", "India"),
    "hyd": ("Hyderabad", "India"),
    "pune": ("Pune", "India"),
    "mumbai": ("Mumbai", "India"),
    "bombay": ("Mumbai", "India"),
    "navi mumbai": ("Mumbai", "India"),
    "gurugram": ("Gurugram", "India"),
    "gurgaon": ("Gurugram", "India"),
    "noida": ("Noida", "India"),
    "greater noida": ("Noida", "India"),
    "new delhi": ("Delhi NCR", "India"),
    "delhi": ("Delhi NCR", "India"),
    "delhi ncr": ("Delhi NCR", "India"),
    "ncr": ("Delhi NCR", "India"),
    "chennai": ("Chennai", "India"),
    "madras": ("Chennai", "India"),
    "kolkata": ("Kolkata", "India"),
    "calcutta": ("Kolkata", "India"),
    "ahmedabad": ("Ahmedabad", "India"),
    "kochi": ("Kochi", "India"),
    "cochin": ("Kochi", "India"),
    "jaipur": ("Jaipur", "India"),
    "chandigarh": ("Chandigarh", "India"),
    "indore": ("Indore", "India"),
    # Global tech hubs
    "san francisco": ("San Francisco", "United States"),
    "new york": ("New York", "United States"),
    "nyc": ("New York", "United States"),
    "seattle": ("Seattle", "United States"),
    "austin": ("Austin", "United States"),
    "boston": ("Boston", "United States"),
    "los angeles": ("Los Angeles", "United States"),
    "chicago": ("Chicago", "United States"),
    "london": ("London", "United Kingdom"),
    "dublin": ("Dublin", "Ireland"),
    "berlin": ("Berlin", "Germany"),
    "munich": ("Munich", "Germany"),
    "amsterdam": ("Amsterdam", "Netherlands"),
    "paris": ("Paris", "France"),
    "singapore": ("Singapore", "Singapore"),
    "toronto": ("Toronto", "Canada"),
    "vancouver": ("Vancouver", "Canada"),
    "sydney": ("Sydney", "Australia"),
    "melbourne": ("Melbourne", "Australia"),
    "tokyo": ("Tokyo", "Japan"),
}

_COUNTRY_ALIASES: list[tuple[re.Pattern[str], str]] = [
    (re.compile(r"\bindia\b", re.IGNORECASE), "India"),
    (re.compile(r"\b(?:united\s+states|usa|u\.s\.a?\.?)\b", re.IGNORECASE), "United States"),
    (re.compile(r"\b(?:united\s+kingdom|uk|u\.k\.)\b", re.IGNORECASE), "United Kingdom"),
    (re.compile(r"\bcanada\b", re.IGNORECASE), "Canada"),
    (re.compile(r"\bgermany\b", re.IGNORECASE), "Germany"),
    (re.compile(r"\bsingapore\b", re.IGNORECASE), "Singapore"),
    (re.compile(r"\baustralia\b", re.IGNORECASE), "Australia"),
    (re.compile(r"\bireland\b", re.IGNORECASE), "Ireland"),
    (re.compile(r"\bnetherlands\b", re.IGNORECASE), "Netherlands"),
    (re.compile(r"\bfrance\b", re.IGNORECASE), "France"),
    (re.compile(r"\bjapan\b", re.IGNORECASE), "Japan"),
]

_LOCATION_NOISE_RE = re.compile(
    r"\b(?:remote|hybrid|on-?site|in-?office|wfh)\b",
    re.IGNORECASE,
)


def _skill_pattern(expr: str, *, case_sensitive: bool = False) -> re.Pattern[str]:
    """Compile a token-boundary-aware regex that avoids partial substring matches."""
    flags = 0 if case_sensitive else re.IGNORECASE
    return re.compile(rf"(?<![A-Za-z0-9_+#.]){expr}(?![A-Za-z0-9_+#])", flags)


# Canonical skill -> compiled regex pattern
_SKILL_PATTERNS: dict[str, re.Pattern[str]] = {
    # Languages
    "Python": _skill_pattern(r"python"),
    "TypeScript": _skill_pattern(r"typescript"),
    "JavaScript": _skill_pattern(r"javascript"),
    "Go": _skill_pattern(r"(?:golang|Go)", case_sensitive=True),
    "Rust": _skill_pattern(r"rust"),
    "Java": _skill_pattern(r"java"),
    "C++": re.compile(r"(?<![A-Za-z0-9_+#.])c\+\+(?![A-Za-z0-9_+#.])", re.IGNORECASE),
    "C#": re.compile(r"(?<![A-Za-z0-9_+#.])c#(?![A-Za-z0-9_+#.])", re.IGNORECASE),
    "C": re.compile(r"(?<![A-Za-z0-9_+#./-])C(?![A-Za-z0-9_+#.])"),
    "SQL": _skill_pattern(r"sql"),
    "Scala": _skill_pattern(r"scala"),
    "Kotlin": _skill_pattern(r"kotlin"),
    "Swift": _skill_pattern(r"swift"),
    "Ruby": _skill_pattern(r"ruby"),
    # Backend & Frontend Frameworks
    "FastAPI": _skill_pattern(r"fastapi"),
    "Django": _skill_pattern(r"django"),
    "Flask": _skill_pattern(r"flask"),
    "Node.js": _skill_pattern(r"node(?:\.?js)?"),
    "Next.js": _skill_pattern(r"next\.?js"),
    "React": _skill_pattern(r"react(?:\.?js)?"),
    "Vue.js": _skill_pattern(r"vue(?:\.?js)?"),
    "Angular": _skill_pattern(r"angular"),
    "Spring Boot": _skill_pattern(r"spring\s*boot"),
    "GraphQL": _skill_pattern(r"graphql"),
    "gRPC": _skill_pattern(r"grpc"),
    # Databases & Storage
    "PostgreSQL": _skill_pattern(r"postgres(?:ql)?"),
    "pgvector": _skill_pattern(r"pgvector"),
    "MySQL": _skill_pattern(r"mysql"),
    "MongoDB": _skill_pattern(r"mongodb"),
    "Redis": _skill_pattern(r"redis"),
    "Elasticsearch": _skill_pattern(r"elasticsearch"),
    "ClickHouse": _skill_pattern(r"clickhouse"),
    "Snowflake": _skill_pattern(r"snowflake"),
    "BigQuery": _skill_pattern(r"bigquery"),
    # Cloud, Data & DevOps
    "AWS": _skill_pattern(r"(?:aws|amazon\s+web\s+services)"),
    "GCP": _skill_pattern(r"(?:gcp|google\s+cloud(?:\s+platform)?)"),
    "Azure": _skill_pattern(r"(?:microsoft\s+)?azure"),
    "Docker": _skill_pattern(r"docker"),
    "Kubernetes": _skill_pattern(r"(?:kubernetes|k8s)"),
    "Terraform": _skill_pattern(r"terraform"),
    "Kafka": _skill_pattern(r"(?:apache\s+)?kafka"),
    "Spark": _skill_pattern(r"(?:apache\s+|py)?spark"),
    "Airflow": _skill_pattern(r"(?:apache\s+)?airflow"),
    "dbt": _skill_pattern(r"dbt"),
    "Linux": _skill_pattern(r"linux"),
    "Git": _skill_pattern(r"git"),
    "CI/CD": re.compile(r"(?<![A-Za-z0-9_])ci/cd(?![A-Za-z0-9_])", re.IGNORECASE),
    # AI / ML / LLM
    "PyTorch": _skill_pattern(r"pytorch"),
    "TensorFlow": _skill_pattern(r"tensorflow"),
    "scikit-learn": _skill_pattern(r"scikit-learn|sklearn"),
    "LLMs": _skill_pattern(r"(?:llms?|large\s+language\s+models?)"),
    "RAG": _skill_pattern(r"(?:rag|retrieval[- ]augmented\s+generation)"),
    "LangChain": _skill_pattern(r"langchain"),
    "Hugging Face": _skill_pattern(r"hugging\s*face"),
}


@dataclass(frozen=True)
class EnrichedFields:
    """Container for all rule-based enriched metadata fields."""

    city: str | None
    country: str | None
    remote_type: RemoteType
    employment_type: EmploymentType
    seniority: SeniorityLevel
    skills: list[str]


def infer_remote_type(
    title: str,
    location_raw: str | None,
    description_text: str,
) -> RemoteType:
    """Infer work-arrangement (`remote`, `hybrid`, `onsite`, `unknown`) deterministically."""
    header = f"{title} {location_raw or ''}"
    if _HYBRID_TITLE_LOC_RE.search(header):
        return "hybrid"
    if not _REMOTE_NEGATION_RE.search(header) and _REMOTE_TITLE_LOC_RE.search(header):
        return "remote"
    if _ONSITE_TITLE_LOC_RE.search(header):
        return "onsite"

    if _HYBRID_DESC_RE.search(description_text):
        return "hybrid"
    if not _REMOTE_NEGATION_RE.search(description_text) and _REMOTE_DESC_RE.search(
        description_text
    ):
        return "remote"
    if _ONSITE_DESC_RE.search(description_text):
        return "onsite"

    return "unknown"


def infer_employment_type(
    title: str,
    employment_raw: str | None,
    description_text: str,
) -> EmploymentType:
    """Infer employment type (`internship`, `contract`, `part_time`, `full_time`, `unknown`)."""
    header = f"{employment_raw or ''} {title}"
    if _INTERNSHIP_RE.search(header):
        return "internship"
    if _CONTRACT_RE.search(header):
        return "contract"
    if _PART_TIME_RE.search(header):
        return "part_time"
    if _FULL_TIME_RE.search(header):
        return "full_time"

    if _PART_TIME_RE.search(description_text):
        return "part_time"
    if _FULL_TIME_RE.search(description_text):
        return "full_time"

    return "unknown"


def infer_seniority(title: str, description_text: str) -> SeniorityLevel:
    """Infer seniority level from job title with clear fallback signals."""
    if _INTERNSHIP_RE.search(title):
        return "intern"
    if _LEAD_TITLE_RE.search(title):
        return "lead"
    if _SENIOR_TITLE_RE.search(title):
        return "senior"
    if _JUNIOR_TITLE_RE.search(title):
        return "junior"
    if _MID_TITLE_RE.search(title):
        return "mid"

    if re.search(r"\b(?:new\s+grad|0\s*[-–]\s*2\s+years)\b", description_text, re.IGNORECASE):
        return "junior"

    return "unknown"


def parse_location(location_raw: str | None) -> tuple[str | None, str | None]:
    """Extract normalized `(city, country)` from a raw location string."""
    if not location_raw or not location_raw.strip():
        return None, None

    cleaned = _LOCATION_NOISE_RE.sub(" ", location_raw)
    cleaned = re.sub(r"[()\[\]|/;]+", ",", cleaned)
    parts = [re.sub(r"\s+", " ", part).strip(" -") for part in cleaned.split(",")]
    parts = [p for p in parts if p]

    # 1. Exact hub match on any comma-separated segment.
    for part in parts:
        hub = _CITY_HUBS.get(part.lower())
        if hub is not None:
            return hub

    # 2. Substring hub match for strings like "Bengaluru Urban".
    lower_full = location_raw.lower()
    for alias, hub in _CITY_HUBS.items():
        if len(alias) >= 4 and re.search(rf"\b{re.escape(alias)}\b", lower_full):
            return hub

    # 3. Country-only match (e.g., "Remote (India)").
    for pattern, country in _COUNTRY_ALIASES:
        if pattern.search(location_raw):
            return None, country

    return None, None


def extract_skills(title: str, description_text: str) -> list[str]:
    """Extract deduplicated, sorted canonical tech skills using boundary-aware matching."""
    combined = f"{title}\n{description_text}"
    found = [skill for skill, pattern in _SKILL_PATTERNS.items() if pattern.search(combined)]
    return sorted(found)


def enrich_job_fields(
    *,
    title: str,
    description_text: str,
    location_raw: str | None = None,
    employment_raw: str | None = None,
) -> EnrichedFields:
    """Run all deterministic enrichment extractors on a normalized job posting."""
    city, country = parse_location(location_raw)
    return EnrichedFields(
        city=city,
        country=country,
        remote_type=infer_remote_type(title, location_raw, description_text),
        employment_type=infer_employment_type(title, employment_raw, description_text),
        seniority=infer_seniority(title, description_text),
        skills=extract_skills(title, description_text),
    )
