PYTHON ?= python
DATABASE_URL ?= postgresql+asyncpg://rag:rag@localhost:5432/rag
TEST_DATABASE_URL ?= postgresql+asyncpg://rag:rag@localhost:5432/rag_test
MINI_RESULTS ?= evals/reports/results-mini.md

.DEFAULT_GOAL := help
.PHONY: help up db down demo migrate index eval eval-mini baseline bench rerank-sweep test-db test test-unit lint

help: ## List the available targets
	@grep -E '^[a-z-]+:.*## ' $(MAKEFILE_LIST) | awk -F ':.*## ' '{printf "  %-10s %s\n", $$1, $$2}'

up: ## Build and start the full stack (db, migrate, seed, api) and wait until it is ready
	docker compose up -d --build --wait

db: ## Start only the database and wait until it is healthy (needed by index, test-db, test)
	docker compose up -d --wait db

down: ## Stop the stack (volumes are kept)
	docker compose down

demo: ## Query the running API with the example client
	$(PYTHON) examples/search_client.py

migrate: ## Apply database migrations
	RAG_DATABASE_URL=$(DATABASE_URL) $(PYTHON) -m alembic upgrade head

index: migrate ## Download SciFact and build the full index (requires `make db`)
	RAG_DATABASE_URL=$(DATABASE_URL) $(PYTHON) -m rag_eval_lab.evaluation --dataset scifact --ingest-only

eval: ## Evaluate all strategies, check the baseline and write docs/results.md
	RAG_DATABASE_URL=$(DATABASE_URL) $(PYTHON) -m rag_eval_lab.evaluation --dataset scifact --check --write-results

eval-mini: migrate ## Evaluate the mini fixture offline (hash embedder), check evals/baseline-mini.json and write the page under evals/reports
	RAG_DATABASE_URL=$(DATABASE_URL) RAG_EMBEDDER=hash $(PYTHON) -m rag_eval_lab.evaluation --dataset-path tests/fixtures/mini_beir --ingest --check --baseline evals/baseline-mini.json --write-results $(MINI_RESULTS)

baseline: ## Re-record evals/baseline.json and docs/results.md
	RAG_DATABASE_URL=$(DATABASE_URL) $(PYTHON) -m rag_eval_lab.evaluation --dataset scifact --update-baseline --write-results

bench: ## Time every strategy against the running API and write docs/benchmarks.md (needs BENCH_ARGS with --hardware)
	$(PYTHON) -m rag_eval_lab.bench --dataset scifact --output docs/benchmarks.md $(BENCH_ARGS)

rerank-sweep: ## Sweep the reranker (input length, depth, threads, batch), slow; writes docs/reranker-sweep.md (needs SWEEP_ARGS with --hardware)
	$(PYTHON) -m rag_eval_lab.evaluation.rerank_sweep --dataset scifact --output docs/reranker-sweep.md $(SWEEP_ARGS)

test-db: ## Create the throwaway test database if missing (requires `make db`)
	docker compose exec -T db psql -U rag -d postgres -tAc "SELECT 1 FROM pg_database WHERE datname = 'rag_test'" | grep -q 1 || docker compose exec -T db createdb -U rag rag_test

test: test-db ## Run the full test suite against the test database
	RAG_DATABASE_URL=$(TEST_DATABASE_URL) $(PYTHON) -m pytest

test-unit: ## Run the tests that need no database
	$(PYTHON) -m pytest -m "not integration"

lint: ## Ruff, format check and mypy
	$(PYTHON) -m ruff check .
	$(PYTHON) -m ruff format --check .
	$(PYTHON) -m mypy
