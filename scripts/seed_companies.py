"""Idempotent seeder for populating the `companies` table from `scripts/company_seeds.json`."""

import json
import sys
from collections import Counter
from pathlib import Path
from typing import Literal

import structlog
from pydantic import BaseModel, Field
from sqlalchemy import Connection, text

from app.db.session import get_engine

logger = structlog.get_logger(__name__)

DEFAULT_SEEDS_PATH = Path(__file__).with_name("company_seeds.json")

UPSERT_COMPANY_SQL = text(
    """
    INSERT INTO companies (source, board_token, name, website, active)
    VALUES (:source, :board_token, :name, :website, TRUE)
    ON CONFLICT (source, board_token) DO UPDATE
    SET
        name = EXCLUDED.name,
        website = COALESCE(EXCLUDED.website, companies.website),
        active = TRUE;
    """
)


class CompanySeed(BaseModel):
    """Validated schema for a single company ATS board seed entry."""

    source: Literal["greenhouse", "lever"]
    board_token: str = Field(min_length=1)
    name: str = Field(min_length=1)
    website: str | None = None


def load_company_seeds(path: Path = DEFAULT_SEEDS_PATH) -> list[CompanySeed]:
    """Load and validate company seed entries from JSON."""
    raw = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(raw, list):
        raise ValueError(f"Expected a JSON array in {path}")
    return [CompanySeed.model_validate(item) for item in raw]


def seed_companies(conn: Connection, seeds: list[CompanySeed]) -> dict[str, int]:
    """Upsert validated company seeds into `companies` using explicit SQL."""
    params = [seed.model_dump() for seed in seeds]
    if params:
        conn.execute(UPSERT_COMPANY_SQL, params)

    counts = Counter(seed.source for seed in seeds)
    return {
        "total": len(seeds),
        "greenhouse": counts.get("greenhouse", 0),
        "lever": counts.get("lever", 0),
    }


def main(seeds_path: Path = DEFAULT_SEEDS_PATH) -> int:
    """CLI entrypoint to seed `companies` idempotently."""
    seeds = load_company_seeds(seeds_path)
    engine = get_engine()
    with engine.begin() as conn:
        summary = seed_companies(conn, seeds)

    logger.info(
        "companies_seeded",
        total=summary["total"],
        greenhouse=summary["greenhouse"],
        lever=summary["lever"],
        seeds_path=str(seeds_path),
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
