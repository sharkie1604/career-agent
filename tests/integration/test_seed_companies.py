"""Integration tests verifying idempotent `companies` seeding against Postgres."""

from collections.abc import Generator

import pytest
from sqlalchemy import Connection, text

from app.db.session import get_engine
from scripts.seed_companies import CompanySeed, load_company_seeds, seed_companies


@pytest.fixture
def db_conn() -> Generator[Connection, None, None]:
    """Provide a database connection wrapped in a transaction that always rolls back."""
    engine = get_engine()
    with engine.connect() as conn:
        trans = conn.begin()
        try:
            yield conn
        finally:
            trans.rollback()


@pytest.mark.integration
def test_seed_companies_is_idempotent_and_updates_on_conflict(db_conn: Connection) -> None:
    """Verify running `seed_companies` twice does not duplicate rows and preserves website."""
    initial_seeds = [
        CompanySeed(
            source="greenhouse",
            board_token="test-co-1",
            name="Test Co One",
            website="https://testco1.example",
        ),
        CompanySeed(
            source="lever",
            board_token="test-co-2",
            name="Test Co Two",
            website=None,
        ),
    ]

    seed_companies(db_conn, initial_seeds)
    count_after_first = db_conn.execute(
        text("SELECT count(*) FROM companies WHERE board_token IN ('test-co-1', 'test-co-2')")
    ).scalar_one()
    assert count_after_first == 2

    updated_seeds = [
        CompanySeed(
            source="greenhouse",
            board_token="test-co-1",
            name="Test Co One Renamed",
            website=None,
        ),
        CompanySeed(
            source="lever",
            board_token="test-co-2",
            name="Test Co Two",
            website="https://testco2.example",
        ),
    ]

    seed_companies(db_conn, updated_seeds)
    count_after_second = db_conn.execute(
        text("SELECT count(*) FROM companies WHERE board_token IN ('test-co-1', 'test-co-2')")
    ).scalar_one()
    assert count_after_second == 2

    row1 = db_conn.execute(
        text("SELECT name, website FROM companies WHERE board_token = 'test-co-1'")
    ).fetchone()
    assert row1 == ("Test Co One Renamed", "https://testco1.example")

    row2 = db_conn.execute(
        text("SELECT name, website FROM companies WHERE board_token = 'test-co-2'")
    ).fetchone()
    assert row2 == ("Test Co Two", "https://testco2.example")


@pytest.mark.integration
def test_seed_companies_full_seed_file_twice(db_conn: Connection) -> None:
    """Verify the full `company_seeds.json` seeds cleanly and idempotently."""
    seeds = load_company_seeds()

    seed_companies(db_conn, seeds)
    count_first = db_conn.execute(text("SELECT count(*) FROM companies")).scalar_one()

    seed_companies(db_conn, seeds)
    count_second = db_conn.execute(text("SELECT count(*) FROM companies")).scalar_one()

    assert count_first == count_second
    assert count_first >= len(seeds)
