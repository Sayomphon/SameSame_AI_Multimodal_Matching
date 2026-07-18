.PHONY: setup setup-dev test lint format app smoke clean

PYTHON ?= python3.11
VENV = .venv
BIN = $(VENV)/bin

setup:
	$(PYTHON) -m venv $(VENV)
	$(BIN)/pip install --upgrade pip
	$(BIN)/pip install -e ".[dev]"

setup-full: setup
	$(BIN)/pip install -e ".[faiss,app]"

test:
	$(BIN)/pytest

lint:
	$(BIN)/ruff check src tests app scripts

format:
	$(BIN)/ruff check --fix src tests app scripts

smoke:
	$(BIN)/pytest tests/test_smoke.py -v

app:
	$(BIN)/python app/app.py

clean:
	rm -rf .pytest_cache .ruff_cache **/__pycache__ src/*.egg-info
