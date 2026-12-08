"""Unit tests validating `evals/golden_queries.jsonl` and `GoldenQuery` schema."""

from pathlib import Path

import pytest

from evals.schemas import GOLDEN_CATEGORIES, GoldenQuery
from evals.snapshot import DEFAULT_GOLDEN_PATH, load_golden_queries


def test_golden_queries_file_meets_count_category_and_split_requirements() -> None:
    """Verify golden_queries.jsonl has 80-100 valid queries across all 9 categories and splits."""
    queries = load_golden_queries(DEFAULT_GOLDEN_PATH)

    assert 80 <= len(queries) <= 100

    ids = [q.id for q in queries]
    assert len(set(ids)) == len(queries)

    categories_present = {q.category for q in queries}
    assert categories_present == set(GOLDEN_CATEGORIES)

    held_out = [q for q in queries if q.split == "held_out"]
    dev = [q for q in queries if q.split == "dev"]
    assert 18 <= len(held_out) <= 25
    assert len(dev) + len(held_out) == len(queries)

    profile_conditioned = [q for q in queries if q.category == "profile_conditioned"]
    assert len(profile_conditioned) >= 6
    for q in profile_conditioned:
        assert isinstance(q.profile, dict) and len(q.profile) > 0


def test_golden_query_rejects_empty_profile_for_profile_conditioned() -> None:
    """Verify `profile_conditioned` queries require a non-empty `profile` dict."""
    with pytest.raises(ValueError, match="non-empty profile"):
        GoldenQuery(
            id=1,
            query="backend role",
            category="profile_conditioned",
            split="dev",
            profile=None,
        )


def test_load_golden_queries_rejects_duplicate_ids(tmp_path: Path) -> None:
    """Verify loader rejects duplicate IDs across lines."""
    bad_file = tmp_path / "dup.jsonl"
    bad_file.write_text(
        '{"id": 1, "query": "python dev", "category": "title_based", "split": "dev"}\n'
        '{"id": 1, "query": "go dev", "category": "title_based", "split": "dev"}\n',
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="Duplicate GoldenQuery id=1"):
        load_golden_queries(bad_file)
