PYTHON ?= python3
PIP ?= pip3

.PHONY: install run test clean lint help

help: ## Show this help
	@grep -E '^[a-zA-Z_-]+:.*?## .*$$' $(MAKEFILE_LIST) | awk 'BEGIN {FS = ":.*?## "}; {printf "  %-12s %s\n", $$1, $$2}'

install: ## Install Python dependencies
	$(PIP) install -r requirements.txt

run: ## Run the full ETL pipeline
	$(PYTHON) run_pipeline.py

test: ## Run the test suite
	$(PYTHON) -m pytest tests/ -v

clean: ## Remove generated output data
	rm -rf data/source data/sdtm data/adam
	find . -type d -name __pycache__ -exec rm -rf {} + 2>/dev/null || true

lint: ## Check Python code with basic syntax validation
	$(PYTHON) -m py_compile pipeline/utils.py
	$(PYTHON) -m py_compile pipeline/preprocessing.py
	$(PYTHON) -m py_compile pipeline/sdtm.py
	$(PYTHON) -m py_compile pipeline/adam.py
	$(PYTHON) -m py_compile run_pipeline.py
	@echo "All Python files compile successfully."

all: install run test ## Install, run pipeline, and test
