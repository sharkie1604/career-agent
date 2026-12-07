.PHONY: up down migrate seed ingest embed eval test lint format

up:
	docker compose up -d

down:
	docker compose down

migrate:
	alembic upgrade head

seed:
	python scripts/seed_companies.py

ingest:
	python -m app.ingestion.sync --source all

embed:
	python -m app.ingestion.embed --batch-size 64

eval:
	@echo "TODO: Run retrieval & agent evaluation suite"

test:
	pytest

lint:
	ruff check .
	mypy app worker evals tests

format:
	ruff format .
	ruff check --fix .
