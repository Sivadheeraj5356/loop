.PHONY: check test lint arch

check: lint arch test

lint:
	uv run ruff check src tests examples
	uv run lint-imports
	uv run vulture src/loop --min-confidence 80

arch:
	uv run pytest tests/test_architecture.py -q

test:
	uv run pytest -q
