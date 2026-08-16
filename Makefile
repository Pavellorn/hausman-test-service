.PHONY: install run test lint format format-check typecheck check docker-build

install:
	uv sync --frozen

run:
	uv run uvicorn hausman_service.main:app --host 0.0.0.0 --port 8000 --reload

test:
	uv run pytest

lint:
	uv run ruff check .

format:
	uv run ruff format .

format-check:
	uv run ruff format --check .

typecheck:
	uv run mypy

check: lint format-check typecheck test

docker-build:
	docker compose build
