"""Unit tests for HardFilters SQL builder, parameterization, and input validation."""

from typing import Any
from uuid import uuid4

import pytest

from app.retrieval.fulltext import search_fulltext
from app.retrieval.models import HardFilters, build_hard_filter_sql
from app.retrieval.vector import search_vector


class _NoCallConn:
    """Dummy connection that fails if any SQL is executed."""

    def execute(self, *args: Any, **kwargs: Any) -> Any:
        raise AssertionError("Database should not be queried for invalid/empty inputs")


def test_build_hard_filter_sql_defaults_to_active_only() -> None:
    """Verify default filters only enforce `status = 'active'` without location/seniority."""
    where_sql, params = build_hard_filter_sql()
    assert where_sql == "j.status = 'active'"
    assert params == {}

    where_empty, params_empty = build_hard_filter_sql(HardFilters())
    assert where_empty == "j.status = 'active'"
    assert params_empty == {}


def test_build_hard_filter_sql_parameterizes_all_user_values() -> None:
    """Verify user-supplied exclusions are bound via parameters, never interpolated."""
    dismissed_id = uuid4()
    malicious_kw = "senior'; DROP TABLE jobs; -- 100%_off"
    filters = HardFilters(
        exclude_companies=["  BadCorp ", "Evil Inc"],
        exclude_keywords=[malicious_kw],
        dismissed_job_ids=[dismissed_id],
        posted_within_days=14,
    )

    where_sql, params = build_hard_filter_sql(filters)

    assert "BadCorp" not in where_sql
    assert "DROP TABLE" not in where_sql
    assert str(dismissed_id) not in where_sql

    assert params["exclude_companies"] == ["badcorp", "evil inc"]
    assert params["excl_kw_0"] == "%senior'; DROP TABLE jobs; -- 100\\%\\_off%"
    assert params["dismissed_job_ids"] == [str(dismissed_id)]
    assert params["posted_within_days"] == 14


def test_build_hard_filter_sql_strict_overrides_only_when_set() -> None:
    """Verify strict enum filters appear only when explicitly provided."""
    filters = HardFilters(
        strict_remote_type="remote",
        strict_employment_type="internship",
        strict_seniority="intern",
    )
    where_sql, params = build_hard_filter_sql(filters, table_alias="jobs")

    assert "jobs.remote_type = :strict_remote_type" in where_sql
    assert "jobs.employment_type = :strict_employment_type" in where_sql
    assert "jobs.seniority = :strict_seniority" in where_sql
    assert params["strict_remote_type"] == "remote"
    assert params["strict_employment_type"] == "internship"
    assert params["strict_seniority"] == "intern"


@pytest.mark.parametrize("query", ["", "   ", "!!! --- ???", "\n\t"])
def test_search_fulltext_skips_db_on_blank_or_punctuation_queries(query: str) -> None:
    """Verify blank or punctuation-only queries return [] without executing SQL."""
    conn: Any = _NoCallConn()
    assert search_fulltext(conn, query) == []


def test_search_vector_validates_query_dimension_before_querying() -> None:
    """Verify query vector dimension mismatch raises ValueError before DB access."""
    conn: Any = _NoCallConn()
    with pytest.raises(ValueError, match="dimension mismatch"):
        search_vector(conn, [0.1] * 384, expected_dim=768)
