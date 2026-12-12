.PHONY: up down migrate seed ingest embed eval agent-eval judge-eval ci-gate load-test test lint format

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
	python -m evals.retrieval_eval

agent-eval:
	python -m evals.agent_eval

judge-eval:
	python -m evals.judge

ci-gate:
	python -m evals.ci_gate

load-test:
	python scripts/load_test_search.py

test:
	pytest

lint:
	ruff check .
	mypy app worker evals tests

format:
	ruff format .
	ruff check --fix .
