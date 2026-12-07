"""Unit tests validating the curated company seed list schema and uniqueness."""

from scripts.seed_companies import DEFAULT_SEEDS_PATH, load_company_seeds


def test_company_seeds_schema_and_uniqueness() -> None:
    """Verify `company_seeds.json` has 150-250 valid, unique entries."""
    seeds = load_company_seeds(DEFAULT_SEEDS_PATH)

    assert 150 <= len(seeds) <= 250

    seen_keys: set[tuple[str, str]] = set()
    for seed in seeds:
        assert seed.source in {"greenhouse", "lever"}
        assert seed.board_token.strip() != ""
        assert seed.name.strip() != ""

        key = (seed.source, seed.board_token)
        assert key not in seen_keys, f"Duplicate seed key found: {key}"
        seen_keys.add(key)
