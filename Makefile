.PHONY: up down migrate seed ingest eval test lint format

up:
	docker compose up -d

down:
	docker compose down

migrate:
	alembic upgrade head

seed:
	python scripts/seed_companies.py

ingest:
	python -m app.ingestion.sync --source greenhouse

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
