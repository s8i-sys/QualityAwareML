.PHONY: sync reproduce test lint check clean-artifacts

sync:
	uv sync --locked

reproduce:
	uv run --locked qualityawareml --config configs/study.toml

test:
	uv run --locked pytest -q

lint:
	uv run --locked ruff check src tests

check: lint test reproduce

clean-artifacts:
	rm -rf artifacts
