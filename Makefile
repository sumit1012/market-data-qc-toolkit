.PHONY: install install-dev test lint format run-pipeline run-dashboard clean help

install:
	pip install -r requirements.txt

install-dev:
	pip install -r requirements-dev.txt
	pre-commit install

test:
	pytest tests/ -v --tb=short

test-cov:
	pytest tests/ -v --cov=src/qc_toolkit --cov-report=html

lint:
	ruff check src/ tests/

format:
	ruff format src/ tests/
	ruff check --fix src/ tests/

run-pipeline:
	python run_pipeline.py --config config/default_config.yaml

run-dashboard:
	streamlit run src/qc_toolkit/dashboard/app.py

clean:
	rm -rf __pycache__ .pytest_cache .ruff_cache .coverage htmlcov/
	find . -type d -name "__pycache__" -exec rm -rf {} +

help:
	@echo "Available commands:"
	@echo "  make install        - Install production dependencies"
	@echo "  make install-dev    - Install dev dependencies + pre-commit"
	@echo "  make test           - Run pytest"
	@echo "  make test-cov       - Run pytest with coverage"
	@echo "  make lint           - Run ruff linter"
	@echo "  make format         - Format code with ruff"
	@echo "  make run-pipeline   - Run QC pipeline with default config"
	@echo "  make run-dashboard  - Launch Streamlit dashboard"
	@echo "  make clean          - Remove cache files"
