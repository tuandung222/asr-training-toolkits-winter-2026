.PHONY: setup gate lint test render clean

PYTHON := uv run python

setup:
	uv sync

gate:
	$(PYTHON) -m asr_toolkits.evaluation --report-md reports/latest-training-gate.qmd

lint:
	uv run ruff check .
	uv run ruff format --check .

test:
	MPLBACKEND=Agg uv run pytest -v

render:
	QUARTO_PYTHON=.venv/bin/python quarto render

clean:
	rm -rf artifacts _site .quarto .pytest_cache .ruff_cache
