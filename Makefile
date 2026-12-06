.PHONY: up down migrate ingest eval test lint format

up:
	docker compose up -d

down:
	docker compose down

migrate:
	@echo "TODO: Run database migrations (alembic upgrade head)"

ingest:
	@echo "TODO: Run job ingestion worker"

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
